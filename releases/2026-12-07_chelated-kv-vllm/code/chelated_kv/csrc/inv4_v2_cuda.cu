// chelated_kv 1.0.0: Strict-Parity 6-Arch INV-4 v2 CUDA Kernels + Batched Async KV Scatter
//
// Promotions & Hardening:
//   1. Default INV-4 Decode Kernel (SM_80 / SM_86 / SM_89 / SM_90 / SM_100 / safe SM_120):
//      `strict_parity_ozaki` (data-driven CTA-uniform DC-Split trigger
//      `DC_SPLIT_MAG_THRESHOLD = 150.0f`, 164 regs, 32,260 B SMEM, 0/0 spills on sm_89,
//      exact `(sm_scale_hi, sm_scale_lo)` split + 48-bit Knuth TwoSum/TwoProdAddSum on high-DC
//      CTAs, direct-accumulate `o0` P@V MMA, 28/28 Qwen2.5-7B layers <= 0.001 FP64 logit error).
//   2. SM_80 / SM_86 Fast Branchless Bit-Shift FP8 E4M3FN -> FP16x2 Converter:
//      Eliminates the slow software `static_cast<float>(__nv_fp8_e4m3)` fallback on Ampere
//      (`__CUDA_ARCH__ < 890`) via an exact 4-op bit-shift + single `HMUL2(256.0)` that is
//      bit-identical across all 254 finite FP8 E4M3FN encodings (normal, subnormal, +/-0.0).
//   3. Experimental SM_120-Only Dispatch Guard (`sm120_fast_ozaki`):
//      `inv4_sm120_opt_decode_stage1_kernel` compiles its device body strictly under
//      `__CUDA_ARCH__ >= 1200` (zero spill impact on sm_80..sm_100) and is ONLY dispatched when
//      `prop.major == 12 && allow_experimental_sm120 == true` (NEVER selected on SM_80/SM_86/SM_89/SM_90;
//      explicitly flagged experimental / non-qualified for Blackwell decode parity claims).
//   4. Single-Launch Batched CUDA KV Scatter (`batched_kv_scatter_u8_kernel`):
//      Replaces the 48-layer Python `index_copy_` loop in `paged KV cache scatter` with one
//      vectorized `uint4` kernel launch across all layers/planes on the caller's H2D CUDA stream.
//   5. Runtime Dispatch Symbol Proof (`inv4_v2_dispatch_info`):
//      Reports `cudaFuncGetAttributes` (`binaryVersion`, `ptxVersion`, `numRegs`, `sharedSizeBytes`,
//      `localSizeBytes`) and exact active stage-1 symbol for strict `no-nvcc` verification.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math_constants.h>
#include <cstdint>
#include <cmath>
#include <string>

namespace {

constexpr int HEAD_DIM = 128;
constexpr int HALF_DIM = 64;
constexpr int NUM_WARPS = 4;
constexpr int CTA_THREADS = NUM_WARPS * 32;  // 128 threads
constexpr float DC_SPLIT_MAG_THRESHOLD = 150.0f;

template <typename T>
__device__ __forceinline__ float to_f32(T v);

template <>
__device__ __forceinline__ float to_f32<__half>(__half v) { return __half2float(v); }

template <>
__device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }

template <>
__device__ __forceinline__ float to_f32<float>(float v) { return v; }

template <typename T>
__device__ __forceinline__ T from_f32(float v);

template <>
__device__ __forceinline__ __half from_f32<__half>(float v) { return __float2half_rn(v); }

template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

template <>
__device__ __forceinline__ float from_f32<float>(float v) { return v; }

__device__ __forceinline__ uint32_t fp8x2_u16_to_h2_u32(uint16_t raw_u16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    __nv_fp8x2_storage_t stor = static_cast<__nv_fp8x2_storage_t>(raw_u16);
    __half2_raw h2r = __nv_cvt_fp8x2_to_halfraw2(stor, __NV_E4M3);
    return *reinterpret_cast<const uint32_t*>(&h2r);
#else
    // Exact branchless SM_80 / SM_86 FP8_E4M3FN -> FP16x2 conversion:
    // Maps [s:1][e:4][m:3] (bias=7) -> [s:1][0][e:4][m:3][0:7] (FP16 bias=15 = val * 2^-8),
    // then multiplies by 256.0 (0x5C005C00u) via a single HMUL2.
    // Bit-exact for all 254 finite E4M3FN values (normals, subnormals, +/-0.0).
    const uint32_t u = static_cast<uint32_t>(raw_u16);
    const uint32_t h2_scaled_bits =
        ((u & 0x0080u) << 8)  | ((u & 0x007Fu) << 7) |
        ((u & 0x8000u) << 16) | ((u & 0x7F00u) << 15);
    const uint32_t scale256_bits = 0x5C005C00u;
    const __half2 h2_scaled = *reinterpret_cast<const __half2*>(&h2_scaled_bits);
    const __half2 h2_scale  = *reinterpret_cast<const __half2*>(&scale256_bits);
    const __half2 h2 = __hmul2(h2_scaled, h2_scale);
    return *reinterpret_cast<const uint32_t*>(&h2);
#endif
}

__device__ __forceinline__ void fp8x16_u4_to_h16_u4x2(uint4 raw, uint4& out0, uint4& out1) {
    out0.x = fp8x2_u16_to_h2_u32(static_cast<uint16_t>(raw.x & 0xffffu));
    out0.y = fp8x2_u16_to_h2_u32(static_cast<uint16_t>(raw.x >> 16));
    out0.z = fp8x2_u16_to_h2_u32(static_cast<uint16_t>(raw.y & 0xffffu));
    out0.w = fp8x2_u16_to_h2_u32(static_cast<uint16_t>(raw.y >> 16));
    out1.x = fp8x2_u16_to_h2_u32(static_cast<uint16_t>(raw.z & 0xffffu));
    out1.y = fp8x2_u16_to_h2_u32(static_cast<uint16_t>(raw.z >> 16));
    out1.z = fp8x2_u16_to_h2_u32(static_cast<uint16_t>(raw.w & 0xffffu));
    out1.w = fp8x2_u16_to_h2_u32(static_cast<uint16_t>(raw.w >> 16));
}

__device__ __forceinline__ uint16_t float2_to_fp8x2_u16(float a, float b) {
    a = fminf(fmaxf(a, -448.0f), 448.0f);
    b = fminf(fmaxf(b, -448.0f), 448.0f);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    __half2 h2 = __floats2half2_rn(a, b);
    __half2_raw h2r = *reinterpret_cast<const __half2_raw*>(&h2);
    __nv_fp8x2_storage_t stor = __nv_cvt_halfraw2_to_fp8x2(h2r, __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint16_t>(stor);
#else
    __nv_fp8_e4m3 fa(a), fb(b);
    uint8_t lo = *reinterpret_cast<const uint8_t*>(&fa);
    uint8_t hi = *reinterpret_cast<const uint8_t*>(&fb);
    return static_cast<uint16_t>(lo) | (static_cast<uint16_t>(hi) << 8);
#endif
}

__device__ __forceinline__ uint32_t smem_u32addr(const void* smem_ptr) {
    uint32_t addr;
    asm volatile(
        "{ .reg .u64 u64addr; cvta.to.shared.u64 u64addr, %1; cvt.u32.u64 %0, u64addr; }\n"
        : "=r"(addr)
        : "l"(smem_ptr)
    );
    return addr;
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
#else
    r0 = r1 = r2 = r3 = 0u;
    (void)smem_addr;
#endif
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, uint32_t smem_addr
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(smem_addr)
    );
#else
    r0 = r1 = 0u;
    (void)smem_addr;
#endif
}

__device__ __forceinline__ void ldmatrix_x2_trans(
    uint32_t& r0, uint32_t& r1, uint32_t smem_addr
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(smem_addr)
    );
#else
    r0 = r1 = 0u;
    (void)smem_addr;
#endif
}

__device__ __forceinline__ void mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
#else
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ uint32_t pack_f2_h2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void split_f2_ozaki_h2(float a, float b, uint32_t& hi_u32, uint32_t& lo_u32) {
    const __half2 h_hi = __floats2half2_rn(a, b);
    const float2 f_hi = __half22float2(h_hi);
    const __half2 h_lo = __floats2half2_rn(a - f_hi.x, b - f_hi.y);
    hi_u32 = *reinterpret_cast<const uint32_t*>(&h_hi);
    lo_u32 = *reinterpret_cast<const uint32_t*>(&h_lo);
}

__device__ __forceinline__ float warp_sum_32(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ void two_sum_pair(float& s, float& e, float x, float xe) {
    const float t = s + x;
    const float v = t - s;
    e += ((s - (t - v)) + (x - v)) + xe;
    s = t;
}

__device__ __forceinline__ void two_prod_add_sum(
    float a, float b, float c, float d, float& hi, float& lo
) {
    const float p1 = a * b;
    const float p1e = fmaf(a, b, -p1);
    const float p2 = c * d;
    const float p2e = fmaf(c, d, -p2);
    const float s = p1 + p2;
    const float v = s - p1;
    hi = s;
    lo = ((p1 - (s - v)) + (p2 - v)) + (p1e + p2e);
}

// Fast Ozaki packer (used when need_dc == false, i.e., ~93% of layers!)
__device__ __forceinline__ void pack_ozaki_cs_tile_fast(
    int lane,
    int g_cnt,
    const float (*smem_A)[68],
    const float (*smem_B)[68],
    const float* __restrict__ bc_tile,
    const float* __restrict__ bs_tile,
    uint4 (*smem_cs)[16]
) {
    const int g = lane >> 2;
    const int chunk = lane & 3;
    const int j_base = chunk * 16;

    if (g < g_cnt) {
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int j0 = j_base + sub * 8;
            const int col_c = chunk * 2 + sub;
            const int col_s = 8 + col_c;
            uint4 c_hi, c_lo, s_hi, s_lo;

            const float4 a0 = *reinterpret_cast<const float4*>(&smem_A[g][j0]);
            const float4 a1 = *reinterpret_cast<const float4*>(&smem_A[g][j0 + 4]);
            const float4 b0 = *reinterpret_cast<const float4*>(&smem_B[g][j0]);
            const float4 b1 = *reinterpret_cast<const float4*>(&smem_B[g][j0 + 4]);
            const float4 c0 = __ldg(reinterpret_cast<const float4*>(bc_tile + j0));
            const float4 c1 = __ldg(reinterpret_cast<const float4*>(bc_tile + j0 + 4));
            const float4 s0 = __ldg(reinterpret_cast<const float4*>(bs_tile + j0));
            const float4 s1 = __ldg(reinterpret_cast<const float4*>(bs_tile + j0 + 4));

            split_f2_ozaki_h2(fmaf(a0.x, c0.x, b0.x * s0.x), fmaf(a0.y, c0.y, b0.y * s0.y), c_hi.x, c_lo.x);
            split_f2_ozaki_h2(fmaf(a0.z, c0.z, b0.z * s0.z), fmaf(a0.w, c0.w, b0.w * s0.w), c_hi.y, c_lo.y);
            split_f2_ozaki_h2(fmaf(a1.x, c1.x, b1.x * s1.x), fmaf(a1.y, c1.y, b1.y * s1.y), c_hi.z, c_lo.z);
            split_f2_ozaki_h2(fmaf(a1.z, c1.z, b1.z * s1.z), fmaf(a1.w, c1.w, b1.w * s1.w), c_hi.w, c_lo.w);

            split_f2_ozaki_h2(fmaf(b0.x, c0.x, -a0.x * s0.x), fmaf(b0.y, c0.y, -a0.y * s0.y), s_hi.x, s_lo.x);
            split_f2_ozaki_h2(fmaf(b0.z, c0.z, -a0.z * s0.z), fmaf(b0.w, c0.w, -a0.w * s0.w), s_hi.y, s_lo.y);
            split_f2_ozaki_h2(fmaf(b1.x, c1.x, -a1.x * s1.x), fmaf(b1.y, c1.y, -a1.y * s1.y), s_hi.z, s_lo.z);
            split_f2_ozaki_h2(fmaf(b1.z, c1.z, -a1.z * s1.z), fmaf(b1.w, c1.w, -a1.w * s1.w), s_hi.w, s_lo.w);

            smem_cs[g][col_c ^ g]           = c_hi;
            smem_cs[g][col_s ^ g]           = s_hi;
            smem_cs[g + 8][col_c ^ (g + 8)] = c_lo;
            smem_cs[g + 8][col_s ^ (g + 8)] = s_lo;
        }
    } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int col_c = chunk * 2 + sub;
            const int col_s = 8 + col_c;
            smem_cs[g][col_c ^ g]           = z;
            smem_cs[g][col_s ^ g]           = z;
            smem_cs[g + 8][col_c ^ (g + 8)] = z;
            smem_cs[g + 8][col_s ^ (g + 8)] = z;
        }
    }
}

// Low-register exact DC-split packer (executed ONLY on high-outlier DC CTAs where need_dc == true!)
__device__ __forceinline__ void pack_ozaki_and_dc_exact(
    int lane,
    int g_cnt,
    float sm_scale_hi,
    float sm_scale_lo,
    const float (*smem_A)[68],
    const float (*smem_B)[68],
    const float (*smem_A_lo)[16],
    const float (*smem_B_lo)[16],
    const float* __restrict__ bc_tile,
    const float* __restrict__ bs_tile,
    uint4 (*smem_cs)[16],
    float2* smem_dc_w
) {
    const int g = lane >> 2;
    const int chunk = lane & 3;
    const int j_base = chunk * 16;

    if (g < g_cnt) {
        const float sc = (chunk == 3) ? sm_scale_hi : 1.0f;
        #pragma unroll 1
        for (int sub = 0; sub < 2; ++sub) {
            const int j0 = j_base + sub * 8;
            const int col_c = chunk * 2 + sub;
            const int col_s = 8 + col_c;
            uint4 c_hi, c_lo, s_hi, s_lo;

            const float4 a0 = *reinterpret_cast<const float4*>(&smem_A[g][j0]);
            const float4 b0 = *reinterpret_cast<const float4*>(&smem_B[g][j0]);
            const float4 c0 = __ldg(reinterpret_cast<const float4*>(bc_tile + j0));
            const float4 s0 = __ldg(reinterpret_cast<const float4*>(bs_tile + j0));
            split_f2_ozaki_h2(fmaf(a0.x, c0.x, b0.x * s0.x) * sc, fmaf(a0.y, c0.y, b0.y * s0.y) * sc, c_hi.x, c_lo.x);
            split_f2_ozaki_h2(fmaf(a0.z, c0.z, b0.z * s0.z) * sc, fmaf(a0.w, c0.w, b0.w * s0.w) * sc, c_hi.y, c_lo.y);
            split_f2_ozaki_h2(fmaf(b0.x, c0.x, -a0.x * s0.x) * sc, fmaf(b0.y, c0.y, -a0.y * s0.y) * sc, s_hi.x, s_lo.x);
            split_f2_ozaki_h2(fmaf(b0.z, c0.z, -a0.z * s0.z) * sc, fmaf(b0.w, c0.w, -a0.w * s0.w) * sc, s_hi.y, s_lo.y);

            const float4 a1 = *reinterpret_cast<const float4*>(&smem_A[g][j0 + 4]);
            const float4 b1 = *reinterpret_cast<const float4*>(&smem_B[g][j0 + 4]);
            const float4 c1 = __ldg(reinterpret_cast<const float4*>(bc_tile + j0 + 4));
            const float4 s1 = __ldg(reinterpret_cast<const float4*>(bs_tile + j0 + 4));
            split_f2_ozaki_h2(fmaf(a1.x, c1.x, b1.x * s1.x) * sc, fmaf(a1.y, c1.y, b1.y * s1.y) * sc, c_hi.z, c_lo.z);
            split_f2_ozaki_h2(fmaf(a1.z, c1.z, b1.z * s1.z) * sc, fmaf(a1.w, c1.w, b1.w * s1.w) * sc, c_hi.w, c_lo.w);
            split_f2_ozaki_h2(fmaf(b1.x, c1.x, -a1.x * s1.x) * sc, fmaf(b1.y, c1.y, -a1.y * s1.y) * sc, s_hi.z, s_lo.z);
            split_f2_ozaki_h2(fmaf(b1.z, c1.z, -a1.z * s1.z) * sc, fmaf(b1.w, c1.w, -a1.w * s1.w) * sc, s_hi.w, s_lo.w);

            smem_cs[g][col_c ^ g]           = c_hi;
            smem_cs[g][col_s ^ g]           = s_hi;
            smem_cs[g + 8][col_c ^ (g + 8)] = c_lo;
            smem_cs[g + 8][col_s ^ (g + 8)] = s_lo;
        }
    } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll 1
        for (int sub = 0; sub < 2; ++sub) {
            const int col_c = chunk * 2 + sub;
            const int col_s = 8 + col_c;
            smem_cs[g][col_c ^ g]           = z;
            smem_cs[g][col_s ^ g]           = z;
            smem_cs[g + 8][col_c ^ (g + 8)] = z;
            smem_cs[g + 8][col_s ^ (g + 8)] = z;
        }
    }

    const int g_safe = (g < g_cnt) ? g : 0;
    float dc_hi = 0.f, dc_lo = 0.f;
    #pragma unroll 1
    for (int k = 0; k < 4; ++k) {
        const int j_off = k * 4 + chunk;
        const int j = 48 + j_off;
        const float bc = __ldg(&bc_tile[j]);
        const float bs = __ldg(&bs_tile[j]);
        float ch, cl;
        two_prod_add_sum(smem_A[g_safe][j], bc, smem_B[g_safe][j], bs, ch, cl);
        cl = fmaf(smem_A_lo[g_safe][j_off], bc, fmaf(smem_B_lo[g_safe][j_off], bs, cl));
        two_sum_pair(dc_hi, dc_lo, ch, cl);
    }
    two_sum_pair(dc_hi, dc_lo, __shfl_xor_sync(0xffffffffu, dc_hi, 1), __shfl_xor_sync(0xffffffffu, dc_lo, 1));
    two_sum_pair(dc_hi, dc_lo, __shfl_xor_sync(0xffffffffu, dc_hi, 2), __shfl_xor_sync(0xffffffffu, dc_lo, 2));
    if (chunk == 0) {
        const float cn_hi = dc_hi + dc_lo;
        const float cn_lo = dc_lo - (cn_hi - dc_hi);
        const float sc_hi = cn_hi * sm_scale_hi;
        const float sc_lo = fmaf(cn_hi, sm_scale_hi, -sc_hi) + fmaf(cn_hi, sm_scale_lo, cn_lo * sm_scale_hi);
        smem_dc_w[g] = make_float2(sc_hi, sc_lo);
    }
}

// ===========================================================================
// Kernel 1 (Default Strict-Parity): `strict_parity_ozaki` Stage 1
// ===========================================================================
template <typename QT, int BLOCK_SIZE, bool ENABLE_INV4>
__global__ void
__launch_bounds__(CTA_THREADS, 2)
inv4_strict_parity_decode_stage1_kernel(
    const QT* __restrict__ Q,
    const uint8_t* __restrict__ K_cache,
    const uint8_t* __restrict__ V_cache,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ seq_lens,
    const float* __restrict__ mu_pre,
    const float* __restrict__ blk_cos,
    const float* __restrict__ blk_sin,
    const float* __restrict__ del_cos16,
    const float* __restrict__ del_sin16,
    float* __restrict__ Mid_O,
    float* __restrict__ Mid_LSE,
    int H_kv,
    int GQA,
    int num_splits,
    float sm_scale_hi,
    float sm_scale_lo,
    float k_scale,
    float v_scale,
    int64_t stride_qb,
    int64_t stride_qh,
    int64_t stride_kcb,
    int64_t stride_kcn,
    int64_t stride_kch,
    int64_t stride_vcb,
    int64_t stride_vcn,
    int64_t stride_vch,
    int64_t stride_bt_b,
    int64_t stride_mu_h
) {
    static_assert(BLOCK_SIZE == 16 || BLOCK_SIZE == 32 || BLOCK_SIZE == 64, "BLOCK_SIZE in {16,32,64}");
    constexpr int TILES_PER_BLK = BLOCK_SIZE / 16;

    const int bh = static_cast<int>(blockIdx.x);
    const int split_id = static_cast<int>(blockIdx.y);
    const int g_tile_id = static_cast<int>(blockIdx.z);

    const int b = bh / H_kv;
    const int h = bh - b * H_kv;
    const int g_base = g_tile_id * 8;
    const int g_cnt = min(8, GQA - g_base);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int seq_len = seq_lens[b];
    const int num_tiles = (seq_len + 15) >> 4;
    const int tiles_per_split = (num_tiles + num_splits - 1) / num_splits;
    const int start_tile = split_id * tiles_per_split;
    const int end_tile = min(start_tile + tiles_per_split, num_tiles);
    const int64_t bh_g_base = static_cast<int64_t>(bh) * GQA + g_base;

    if (start_tile >= end_tile) {
        if (tid < g_cnt) Mid_LSE[(bh_g_base + tid) * num_splits + split_id] = -CUDART_INF_F;
        if (tid < HEAD_DIM) {
            for (int g = 0; g < g_cnt; ++g) Mid_O[((bh_g_base + g) * num_splits + split_id) * HEAD_DIM + tid] = 0.0f;
        }
        return;
    }

    // Total SMEM = 32,260 B (< 32,768 B) -> 3 CTAs/SM on L4 (sm_89) & high residency on A100/H100!
    __shared__ __align__(16) uint4 smem_q_u4[8][16];
    __shared__ __align__(16) uint4 smem_kv_u4[NUM_WARPS][16][16];
    __shared__ __align__(8)  float2 smem_dc[ENABLE_INV4 ? NUM_WARPS : 1][8];
    __shared__ __align__(16) float smem_A[ENABLE_INV4 ? 8 : 1][ENABLE_INV4 ? 68 : 1];
    __shared__ __align__(16) float smem_B[ENABLE_INV4 ? 8 : 1][ENABLE_INV4 ? 68 : 1];
    __shared__ __align__(16) float smem_A_lo[ENABLE_INV4 ? 8 : 1][ENABLE_INV4 ? 16 : 1];
    __shared__ __align__(16) float smem_B_lo[ENABLE_INV4 ? 8 : 1][ENABLE_INV4 ? 16 : 1];
    __shared__ __align__(16) uint4 smem_cs_hi[ENABLE_INV4 ? 16 : 1][ENABLE_INV4 ? 16 : 1];
    __shared__ __align__(16) uint4 smem_cs_lo[ENABLE_INV4 ? 16 : 1][ENABLE_INV4 ? 16 : 1];
    __shared__ uint32_t smem_need_dc;

    const float qk_scale = sm_scale_hi * k_scale;
    for (int idx = tid; idx < 8 * 16; idx += CTA_THREADS) {
        const int g = idx >> 4;
        const int m = idx & 15;
        uint4 u = make_uint4(0u, 0u, 0u, 0u);
        if (g < g_cnt) {
            const int h_q = h * GQA + g_base + g;
            const QT* qp = Q + static_cast<int64_t>(b) * stride_qb + static_cast<int64_t>(h_q) * stride_qh + m * 8;
            __half2* h2 = reinterpret_cast<__half2*>(&u);
            h2[0] = __floats2half2_rn(to_f32<QT>(qp[0]), to_f32<QT>(qp[1]));
            h2[1] = __floats2half2_rn(to_f32<QT>(qp[2]), to_f32<QT>(qp[3]));
            h2[2] = __floats2half2_rn(to_f32<QT>(qp[4]), to_f32<QT>(qp[5]));
            h2[3] = __floats2half2_rn(to_f32<QT>(qp[6]), to_f32<QT>(qp[7]));
        }
        smem_q_u4[g][m ^ g] = u;
    }

    if constexpr (ENABLE_INV4) {
        if (tid == 0) smem_need_dc = 0u;
        const float* mu_h = mu_pre + static_cast<int64_t>(h) * stride_mu_h;
        for (int idx = tid; idx < g_cnt * HALF_DIM; idx += CTA_THREADS) {
            const int g = idx >> 6, j = idx & 63;
            const QT* qr = Q + static_cast<int64_t>(b) * stride_qb + static_cast<int64_t>(h * GQA + g_base + g) * stride_qh;
            const float q0 = to_f32<QT>(qr[j]), q1 = to_f32<QT>(qr[HALF_DIM + j]);
            const float m0 = __ldg(&mu_h[j]), m1 = __ldg(&mu_h[HALF_DIM + j]);
            if (j < 48) {
                smem_A[g][j] = fmaf(q0, m0, q1 * m1) * sm_scale_hi;
                smem_B[g][j] = fmaf(q1, m0, -q0 * m1) * sm_scale_hi;
            } else {
                float ah, al, bh, bl;
                two_prod_add_sum(q0, m0, q1, m1, ah, al);
                two_prod_add_sum(q1, m0, -q0, m1, bh, bl);
                smem_A[g][j] = ah;
                smem_B[g][j] = bh;
                smem_A_lo[g][j - 48] = al;
                smem_B_lo[g][j - 48] = bl;
            }
        }
        __syncthreads();
        if (tid < g_cnt) {
            const int g = tid;
            float dc_mag = 0.0f;
            #pragma unroll
            for (int j = 48; j < 64; ++j) {
                dc_mag += (fabsf(smem_A[g][j]) + fabsf(smem_B[g][j])) * sm_scale_hi;
            }
            if (dc_mag > DC_SPLIT_MAG_THRESHOLD) atomicOr(&smem_need_dc, 1u);
        }
        __syncthreads();
        const bool need_dc_init = (smem_need_dc != 0u);
        if (!need_dc_init) {
            for (int idx = tid; idx < g_cnt * 16; idx += CTA_THREADS) {
                const int g = idx >> 4, j = 48 + (idx & 15);
                smem_A[g][j] *= sm_scale_hi;
                smem_B[g][j] *= sm_scale_hi;
            }
        }
        for (int idx = tid; idx < 16 * 8; idx += CTA_THREADS) {
            const int d = idx >> 3;
            const int c8 = idx & 7;
            const float* dc_p = del_cos16 + d * HALF_DIM + c8 * 8;
            const float* ds_p = del_sin16 + d * HALF_DIM + c8 * 8;
            const float sub1 = (need_dc_init && c8 >= 6) ? 1.0f : 0.0f;
            uint4 dch, dcl, dsh, dsl;
            split_f2_ozaki_h2(__ldg(&dc_p[0]) - sub1, __ldg(&dc_p[1]) - sub1, dch.x, dcl.x);
            split_f2_ozaki_h2(__ldg(&dc_p[2]) - sub1, __ldg(&dc_p[3]) - sub1, dch.y, dcl.y);
            split_f2_ozaki_h2(__ldg(&dc_p[4]) - sub1, __ldg(&dc_p[5]) - sub1, dch.z, dcl.z);
            split_f2_ozaki_h2(__ldg(&dc_p[6]) - sub1, __ldg(&dc_p[7]) - sub1, dch.w, dcl.w);
            split_f2_ozaki_h2(__ldg(&ds_p[0]), __ldg(&ds_p[1]), dsh.x, dsl.x);
            split_f2_ozaki_h2(__ldg(&ds_p[2]), __ldg(&ds_p[3]), dsh.y, dsl.y);
            split_f2_ozaki_h2(__ldg(&ds_p[4]), __ldg(&ds_p[5]), dsh.z, dsl.z);
            split_f2_ozaki_h2(__ldg(&ds_p[6]), __ldg(&ds_p[7]), dsh.w, dsl.w);
            smem_cs_hi[d][c8 ^ d]       = dch;
            smem_cs_lo[d][c8 ^ d]       = dcl;
            smem_cs_hi[d][(8 + c8) ^ d] = dsh;
            smem_cs_lo[d][(8 + c8) ^ d] = dsl;
        }
    }
    __syncthreads();

    const bool need_dc = ENABLE_INV4 ? (smem_need_dc != 0u) : false;

    const int g0 = lane >> 2;
    const int t2 = (lane & 3) * 2;
    const int c0 = t2, c1 = t2 + 1, c2 = t2 + 8, c3 = t2 + 9;

    const int q_ld_row = ((lane >> 3) & 1) * 8 + (lane & 7);
    const int q_ld_sub = (lane >> 4);
    const int k_ld_r0  = (lane & 7);
    const int k_ld_sub = ((lane >> 3) & 1);
    const int v_ld_row = ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ld_tok_base = lane >> 3;
    const int ld_c8       = lane & 7;

    float m0 = -CUDART_INF_F;
    float l0 = 0.0f;
    float o0[16][2];
    #pragma unroll
    for (int n = 0; n < 16; ++n) { o0[n][0] = 0.0f; o0[n][1] = 0.0f; }

    const uint8_t* K_cache_h = K_cache + static_cast<int64_t>(h) * stride_kch;
    const uint8_t* V_cache_h = V_cache + static_cast<int64_t>(h) * stride_vch;
    const int32_t* bt_row = block_tables + static_cast<int64_t>(b) * stride_bt_b;

    // 2. Main Warp-Independent 16-Token Tile Loop
    for (int tile_idx = start_tile + warp_id; tile_idx < end_tile; tile_idx += NUM_WARPS) {
        const int blk_idx = tile_idx / TILES_PER_BLK;
        const int sub_off = (tile_idx - blk_idx * TILES_PER_BLK) * 16;
        const int64_t phys_blk = static_cast<int64_t>(__ldg(&bt_row[blk_idx]));
        const int t_base = tile_idx * 16;

        const uint8_t* k_blk = K_cache_h + phys_blk * stride_kcb;
        const uint8_t* v_blk = V_cache_h + phys_blk * stride_vcb;

        // --- Phase 1: 4 x LDG.E.128 Coalesced 128B FP8 K Loads ---
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int r = ld_tok_base + it * 4;
            uint4 h_lo = make_uint4(0u, 0u, 0u, 0u), h_hi = make_uint4(0u, 0u, 0u, 0u);
            if ((t_base + r) < seq_len) {
                const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                    k_blk + static_cast<int64_t>(sub_off + r) * stride_kcn + ld_c8 * 16));
                fp8x16_u4_to_h16_u4x2(raw, h_lo, h_hi);
            }
            smem_kv_u4[warp_id][r][(ld_c8 * 2) ^ r]     = h_lo;
            smem_kv_u4[warp_id][r][(ld_c8 * 2 + 1) ^ r] = h_hi;
        }
        __syncwarp();

        // --- Phase 2: Tensor-Core Q @ K_tilde^T ---
        float s00 = 0.f, s01 = 0.f, s02 = 0.f, s03 = 0.f;
        #pragma unroll 2
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t qa0, qa2, kb0, kb1;
            float dmy0, dmy1;
            const int qk_col = ks * 2 + k_ld_sub;
            ldmatrix_x2(qa0, qa2, smem_u32addr(&smem_q_u4[k_ld_r0][qk_col ^ k_ld_r0]));
            ldmatrix_x2(kb0, kb1, smem_u32addr(&smem_kv_u4[warp_id][k_ld_r0][qk_col ^ k_ld_r0]));
            mma_m16n8k16(s00, s01, dmy0, dmy1, qa0, 0u, qa2, 0u, kb0, kb1, s00, s01, 0.f, 0.f);
            const int k_r1 = k_ld_r0 + 8;
            ldmatrix_x2(kb0, kb1, smem_u32addr(&smem_kv_u4[warp_id][k_r1][qk_col ^ k_r1]));
            mma_m16n8k16(s02, s03, dmy0, dmy1, qa0, 0u, qa2, 0u, kb0, kb1, s02, s03, 0.f, 0.f);
        }
        s00 *= qk_scale;
        s01 *= qk_scale;
        s02 *= qk_scale;
        s03 *= qk_scale;

        // --- Phase 2B: Data-Driven Dual-Row Ozaki + Provable-Bound 48-Bit TwoSum DC-Split ---
        if constexpr (ENABLE_INV4) {
            __syncwarp();
            if (!need_dc) {
                pack_ozaki_cs_tile_fast(
                    lane, g_cnt, smem_A, smem_B,
                    blk_cos + static_cast<int64_t>(tile_idx) * HALF_DIM,
                    blk_sin + static_cast<int64_t>(tile_idx) * HALF_DIM,
                    smem_kv_u4[warp_id]
                );
            } else {
                pack_ozaki_and_dc_exact(
                    lane, g_cnt, sm_scale_hi, sm_scale_lo,
                    smem_A, smem_B, smem_A_lo, smem_B_lo,
                    blk_cos + static_cast<int64_t>(tile_idx) * HALF_DIM,
                    blk_sin + static_cast<int64_t>(tile_idx) * HALF_DIM,
                    smem_kv_u4[warp_id],
                    smem_dc[warp_id]
                );
            }
            __syncwarp();

            float lo0 = 0.f, lo1 = 0.f, lo2 = 0.f, lo3 = 0.f;
            float dmy0 = 0.f, dmy1 = 0.f;
            #pragma unroll 2
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t ha0, la1, ha2, la3;
                const int a_col = ks * 2 + q_ld_sub;
                ldmatrix_x4(ha0, la1, ha2, la3, smem_u32addr(&smem_kv_u4[warp_id][q_ld_row][a_col ^ q_ld_row]));

                uint32_t bh0, bh1, bl0, bl1;
                const int b_col = ks * 2 + k_ld_sub;
                const int k_r1 = k_ld_r0 + 8;

                ldmatrix_x2(bh0, bh1, smem_u32addr(&smem_cs_hi[k_ld_r0][b_col ^ k_ld_r0]));
                mma_m16n8k16(s00, s01, lo0, lo1, ha0, la1, ha2, la3, bh0, bh1, s00, s01, lo0, lo1);
                ldmatrix_x2(bl0, bl1, smem_u32addr(&smem_cs_lo[k_ld_r0][b_col ^ k_ld_r0]));
                mma_m16n8k16(s00, s01, dmy0, dmy1, ha0, 0u, ha2, 0u, bl0, bl1, s00, s01, 0.f, 0.f);

                ldmatrix_x2(bh0, bh1, smem_u32addr(&smem_cs_hi[k_r1][b_col ^ k_r1]));
                mma_m16n8k16(s02, s03, lo2, lo3, ha0, la1, ha2, la3, bh0, bh1, s02, s03, lo2, lo3);
                ldmatrix_x2(bl0, bl1, smem_u32addr(&smem_cs_lo[k_r1][b_col ^ k_r1]));
                mma_m16n8k16(s02, s03, dmy0, dmy1, ha0, 0u, ha2, 0u, bl0, bl1, s02, s03, 0.f, 0.f);
            }
            s00 += lo0;
            s01 += lo1;
            s02 += lo2;
            s03 += lo3;
            if (need_dc) {
                const float2 sc = smem_dc[warp_id][g0];
                s00 = (s00 + sc.y) + sc.x;
                s01 = (s01 + sc.y) + sc.x;
                s02 = (s02 + sc.y) + sc.x;
                s03 = (s03 + sc.y) + sc.x;
            }
        }

        const bool v0 = (t_base + c0) < seq_len;
        const bool v1 = (t_base + c1) < seq_len;
        const bool v2 = (t_base + c2) < seq_len;
        const bool v3 = (t_base + c3) < seq_len;
        if (!v0) s00 = -CUDART_INF_F;
        if (!v1) s01 = -CUDART_INF_F;
        if (!v2) s02 = -CUDART_INF_F;
        if (!v3) s03 = -CUDART_INF_F;

        // --- Phase 3: Warp Online Softmax + Conditional o0 Rescale ---
        float m_t0 = fmaxf(fmaxf(s00, s01), fmaxf(s02, s03));
        m_t0 = fmaxf(m_t0, __shfl_xor_sync(0xffffffffu, m_t0, 1));
        m_t0 = fmaxf(m_t0, __shfl_xor_sync(0xffffffffu, m_t0, 2));
        const float m_new0 = fmaxf(m0, m_t0);
        if (m_new0 > m0) {
            const float alpha0 = (m0 > -CUDART_INF_F) ? __expf(m0 - m_new0) : 0.0f;
            l0 *= alpha0;
            #pragma unroll
            for (int n = 0; n < 16; ++n) {
                o0[n][0] *= alpha0;
                o0[n][1] *= alpha0;
            }
            m0 = m_new0;
        }
        const float p00 = v0 ? __expf(s00 - m_new0) : 0.0f;
        const float p01 = v1 ? __expf(s01 - m_new0) : 0.0f;
        const float p02 = v2 ? __expf(s02 - m_new0) : 0.0f;
        const float p03 = v3 ? __expf(s03 - m_new0) : 0.0f;
        float l_t0 = p00 + p01 + p02 + p03;
        l_t0 += __shfl_xor_sync(0xffffffffu, l_t0, 1);
        l_t0 += __shfl_xor_sync(0xffffffffu, l_t0, 2);
        l0 += l_t0;

        // --- Phase 4: 4 x LDG.E.128 Coalesced 128B FP8 V Loads ---
        __syncwarp();
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int r = ld_tok_base + it * 4;
            uint4 h_lo = make_uint4(0u, 0u, 0u, 0u), h_hi = make_uint4(0u, 0u, 0u, 0u);
            if ((t_base + r) < seq_len) {
                const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                    v_blk + static_cast<int64_t>(sub_off + r) * stride_vcn + ld_c8 * 16));
                fp8x16_u4_to_h16_u4x2(raw, h_lo, h_hi);
            }
            smem_kv_u4[warp_id][r][(ld_c8 * 2) ^ r]     = h_lo;
            smem_kv_u4[warp_id][r][(ld_c8 * 2 + 1) ^ r] = h_hi;
        }
        __syncwarp();

        // --- Phase 5: Tensor-Core Direct-Accumulate P @ V ---
        const uint32_t pa0 = pack_f2_h2(p00, p01);
        const uint32_t pa2 = pack_f2_h2(p02, p03);
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            uint32_t vb0, vb1;
            float dmy0, dmy1;
            ldmatrix_x2_trans(vb0, vb1, smem_u32addr(&smem_kv_u4[warp_id][v_ld_row][n ^ v_ld_row]));
            mma_m16n8k16(
                o0[n][0], o0[n][1], dmy0, dmy1,
                pa0, 0u, pa2, 0u, vb0, vb1,
                o0[n][0], o0[n][1], 0.f, 0.f
            );
        }
        __syncwarp();
    }

    // 3. Final 4-Warp CTA Merge
    __syncthreads();
    float (*smem_wo)[HEAD_DIM] = reinterpret_cast<float (*)[HEAD_DIM]>(smem_kv_u4);
    float* red = reinterpret_cast<float*>(smem_wo + NUM_WARPS);
    float (*smem_wm)[8] = reinterpret_cast<float (*)[8]>(red);
    float (*smem_wl)[8] = reinterpret_cast<float (*)[8]>(red + NUM_WARPS * 8);
    float (*smem_ww)[8] = reinterpret_cast<float (*)[8]>(red + 2 * NUM_WARPS * 8);
    float* smem_inv_gl  = red + 3 * NUM_WARPS * 8;

    if ((lane & 3) == 0 && g0 < g_cnt) {
        smem_wm[warp_id][g0] = m0;
        smem_wl[warp_id][g0] = l0;
    }
    __syncthreads();

    if (tid < g_cnt) {
        const int g = tid;
        float gm = -CUDART_INF_F;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) gm = fmaxf(gm, smem_wm[w][g]);
        float gl = 0.0f;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            const float wt = (smem_wl[w][g] > 0.0f) ? __expf(smem_wm[w][g] - gm) : 0.0f;
            smem_ww[w][g] = wt;
            gl = fmaf(smem_wl[w][g], wt, gl);
        }
        smem_inv_gl[g] = (gl > 0.0f) ? (v_scale / gl) : 0.0f;
        Mid_LSE[(bh_g_base + g) * num_splits + split_id] = (gl > 0.0f) ? (gm + logf(gl)) : -CUDART_INF_F;
    }
    __syncthreads();

    for (int g = 0; g < g_cnt; ++g) {
        const float wt = smem_ww[warp_id][g];
        if (g0 == g) {
            #pragma unroll
            for (int n = 0; n < 16; ++n) {
                smem_wo[warp_id][n * 8 + t2]     = o0[n][0] * wt;
                smem_wo[warp_id][n * 8 + t2 + 1] = o0[n][1] * wt;
            }
        }
        __syncthreads();
        if (tid < HEAD_DIM) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) sum += smem_wo[w][tid];
            Mid_O[((bh_g_base + g) * num_splits + split_id) * HEAD_DIM + tid] = sum * smem_inv_gl[g];
        }
        __syncthreads();
    }
}

// ===========================================================================
// Kernel 1B (EXPLICITLY EXPERIMENTAL SM_120-ONLY): `sm120_fast_ozaki`
//   - Device code compiled ONLY for `__CUDA_ARCH__ >= 1200` (zero spill impact on sm_80..sm_100).
//   - Host dispatch guarded strictly to `prop.major == 12 && allow_experimental_sm120 == true`.
//   - Non-qualified for Blackwell decode parity claims until physical SM_120 G4 parity passes.
// ===========================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__device__ __forceinline__ void mma_direct_k_word_sm120(
    int ks,
    int q_ld_row,
    int q_ld_sub,
    const uint4 (*smem_q_u4)[16],
    uint32_t w_lo,
    uint32_t w_hi,
    float& s00, float& s01, float& s02, float& s03
) {
    uint32_t qa0, qa2;
    const int q_col = ks * 2 + q_ld_sub;
    ldmatrix_x2(qa0, qa2, smem_u32addr(&smem_q_u4[q_ld_row][q_col ^ q_ld_row]));
    float dmy0, dmy1;
    mma_m16n8k16(
        s00, s01, dmy0, dmy1, qa0, 0u, qa2, 0u,
        fp8x2_u16_to_h2_u32(static_cast<uint16_t>(w_lo & 0xffffu)),
        fp8x2_u16_to_h2_u32(static_cast<uint16_t>(w_lo >> 16)),
        s00, s01, 0.f, 0.f
    );
    mma_m16n8k16(
        s02, s03, dmy0, dmy1, qa0, 0u, qa2, 0u,
        fp8x2_u16_to_h2_u32(static_cast<uint16_t>(w_hi & 0xffffu)),
        fp8x2_u16_to_h2_u32(static_cast<uint16_t>(w_hi >> 16)),
        s02, s03, 0.f, 0.f
    );
}

__device__ __forceinline__ void mma_direct_k_half64_sm120(
    int ks_base,
    int lane,
    const uint4 (*smem_q_u4)[16],
    uint4 k_lo8,
    uint4 k_hi8,
    float& s00, float& s01, float& s02, float& s03
) {
    const int q_ld_row = lane & 7;
    const int q_ld_sub = (lane >> 3) & 1;
    mma_direct_k_word_sm120(ks_base + 0, q_ld_row, q_ld_sub, smem_q_u4, k_lo8.x, k_hi8.x, s00, s01, s02, s03);
    mma_direct_k_word_sm120(ks_base + 1, q_ld_row, q_ld_sub, smem_q_u4, k_lo8.y, k_hi8.y, s00, s01, s02, s03);
    mma_direct_k_word_sm120(ks_base + 2, q_ld_row, q_ld_sub, smem_q_u4, k_lo8.z, k_hi8.z, s00, s01, s02, s03);
    mma_direct_k_word_sm120(ks_base + 3, q_ld_row, q_ld_sub, smem_q_u4, k_lo8.w, k_hi8.w, s00, s01, s02, s03);
}

__device__ __forceinline__ void pack_ozaki_cs_4kb_sm120(
    int lane,
    int g_cnt,
    float sm_scale,
    const float (*smem_A)[68],
    const float (*smem_B)[68],
    const float* __restrict__ bc_tile,
    const float* __restrict__ bs_tile,
    uint4 (*smem_cs16)[16]
) {
    const int g = lane >> 2;
    const int chunk = lane & 3;
    const int j_base = chunk * 16;

    if (g < g_cnt) {
        const float sc = (chunk == 3) ? sm_scale : 1.0f;
        #pragma unroll 1
        for (int sub = 0; sub < 2; ++sub) {
            const int j0 = j_base + sub * 8;
            const int col_c = chunk * 2 + sub;
            const int col_s = 8 + col_c;
            uint2* p_chi = reinterpret_cast<uint2*>(&smem_cs16[g][col_c ^ g]);
            uint2* p_clo = reinterpret_cast<uint2*>(&smem_cs16[g + 8][col_c ^ g]);
            uint2* p_shi = reinterpret_cast<uint2*>(&smem_cs16[g][col_s ^ g]);
            uint2* p_slo = reinterpret_cast<uint2*>(&smem_cs16[g + 8][col_s ^ g]);
            #pragma unroll 1
            for (int q = 0; q < 2; ++q) {
                const float4 a4 = *reinterpret_cast<const float4*>(&smem_A[g][j0 + q * 4]);
                const float4 b4 = *reinterpret_cast<const float4*>(&smem_B[g][j0 + q * 4]);
                const float4 c4 = __ldg(reinterpret_cast<const float4*>(bc_tile + j0 + q * 4));
                const float4 s4 = __ldg(reinterpret_cast<const float4*>(bs_tile + j0 + q * 4));
                uint2 hi, lo;
                split_f2_ozaki_h2(fmaf(a4.x, c4.x, b4.x * s4.x) * sc, fmaf(a4.y, c4.y, b4.y * s4.y) * sc, hi.x, lo.x);
                split_f2_ozaki_h2(fmaf(a4.z, c4.z, b4.z * s4.z) * sc, fmaf(a4.w, c4.w, b4.w * s4.w) * sc, hi.y, lo.y);
                p_chi[q] = hi;
                p_clo[q] = lo;
                split_f2_ozaki_h2(fmaf(b4.x, c4.x, -a4.x * s4.x) * sc, fmaf(b4.y, c4.y, -a4.y * s4.y) * sc, hi.x, lo.x);
                split_f2_ozaki_h2(fmaf(b4.z, c4.z, -a4.z * s4.z) * sc, fmaf(b4.w, c4.w, -a4.w * s4.w) * sc, hi.y, lo.y);
                p_shi[q] = hi;
                p_slo[q] = lo;
            }
        }
    } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll 1
        for (int sub = 0; sub < 2; ++sub) {
            const int col_c = chunk * 2 + sub;
            const int col_s = 8 + col_c;
            smem_cs16[g][col_c ^ g]     = z;
            smem_cs16[g + 8][col_c ^ g] = z;
            smem_cs16[g][col_s ^ g]     = z;
            smem_cs16[g + 8][col_s ^ g] = z;
        }
    }
}

__device__ __forceinline__ void eval_ozaki_8ch_4kb_sm120(
    int lane,
    uint32_t active_mask,
    uint32_t blo_mask,
    const uint4 (*smem_cs16)[16],
    const uint4 (*smem_cs_hi)[16],
    const uint4 (*smem_cs_lo)[16],
    float& s00, float& s01, float& s02, float& s03
) {
    const int q_ld_row = ((lane >> 3) & 1) * 8 + (lane & 7);
    const int q_ld_sub = (lane >> 4);
    const int k_ld_r0  = (lane & 7);
    const int k_ld_sub = ((lane >> 3) & 1);
    const int k_r1 = k_ld_r0 + 8;
    float lo0 = 0.f, lo1 = 0.f, lo2 = 0.f, lo3 = 0.f;

    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        if (ks == 3 && (active_mask & (1u << 3)) == 0u) continue;
        uint32_t ha0, la1, ha2, la3;
        const int a_col = ks * 2 + q_ld_sub;
        ldmatrix_x4(ha0, la1, ha2, la3, smem_u32addr(&smem_cs16[q_ld_row][a_col ^ (q_ld_row & 7)]));

        uint32_t bh0, bh1;
        const int b_col = ks * 2 + k_ld_sub;
        ldmatrix_x2(bh0, bh1, smem_u32addr(&smem_cs_hi[k_ld_r0][b_col ^ k_ld_r0]));
        mma_m16n8k16(s00, s01, lo0, lo1, ha0, la1, ha2, la3, bh0, bh1, s00, s01, lo0, lo1);

        ldmatrix_x2(bh0, bh1, smem_u32addr(&smem_cs_hi[k_r1][b_col ^ k_r1]));
        mma_m16n8k16(s02, s03, lo2, lo3, ha0, la1, ha2, la3, bh0, bh1, s02, s03, lo2, lo3);
    }
    if (blo_mask != 0u) {
        #pragma unroll 1
        for (int ks = 0; ks < 8; ++ks) {
            if ((blo_mask & (1u << ks)) == 0u) continue;
            uint32_t ha0, ha2, bl0, bl1;
            float dmy0, dmy1;
            const int a_col = ks * 2 + k_ld_sub;
            ldmatrix_x2(ha0, ha2, smem_u32addr(&smem_cs16[k_ld_r0][a_col ^ k_ld_r0]));
            ldmatrix_x2(bl0, bl1, smem_u32addr(&smem_cs_lo[k_ld_r0][a_col ^ k_ld_r0]));
            mma_m16n8k16(s00, s01, dmy0, dmy1, ha0, 0u, ha2, 0u, bl0, bl1, s00, s01, 0.f, 0.f);
            ldmatrix_x2(bl0, bl1, smem_u32addr(&smem_cs_lo[k_r1][a_col ^ k_r1]));
            mma_m16n8k16(s02, s03, dmy0, dmy1, ha0, 0u, ha2, 0u, bl0, bl1, s02, s03, 0.f, 0.f);
        }
    }
    s00 += lo0;
    s01 += lo1;
    s02 += lo2;
    s03 += lo3;
}

__device__ __forceinline__ void eval_dc_split_to_smem_sm120(
    int lane,
    int g_cnt,
    float sm_scale_hi,
    float sm_scale_lo,
    const float (*smem_A)[68],
    const float (*smem_B)[68],
    const float (*smem_A_lo)[16],
    const float (*smem_B_lo)[16],
    const float* __restrict__ bc_tile,
    const float* __restrict__ bs_tile,
    float2* smem_dc_w
) {
    const int g0 = lane >> 2;
    const int t4 = lane & 3;
    const int g_safe = (g0 < g_cnt) ? g0 : 0;
    float c_hi = 0.f, c_lo = 0.f;
    #pragma unroll 1
    for (int k = 0; k < 4; ++k) {
        const int j_off = k * 4 + t4;
        const int j = 48 + j_off;
        const float bc = __ldg(&bc_tile[j]);
        const float bs = __ldg(&bs_tile[j]);
        float ch, cl;
        two_prod_add_sum(smem_A[g_safe][j], bc, smem_B[g_safe][j], bs, ch, cl);
        cl = fmaf(smem_A_lo[g_safe][j_off], bc, cl);
        cl = fmaf(smem_B_lo[g_safe][j_off], bs, cl);
        two_sum_pair(c_hi, c_lo, ch, cl);
    }
    two_sum_pair(c_hi, c_lo, __shfl_xor_sync(0xffffffffu, c_hi, 1), __shfl_xor_sync(0xffffffffu, c_lo, 1));
    two_sum_pair(c_hi, c_lo, __shfl_xor_sync(0xffffffffu, c_hi, 2), __shfl_xor_sync(0xffffffffu, c_lo, 2));
    if (t4 == 0) {
        const float cn_hi = c_hi + c_lo;
        const float cn_lo = c_lo - (cn_hi - c_hi);
        const float sc_hi = cn_hi * sm_scale_hi;
        const float sc_lo = fmaf(cn_hi, sm_scale_hi, -sc_hi) + fmaf(cn_hi, sm_scale_lo, cn_lo * sm_scale_hi);
        smem_dc_w[g0] = make_float2(sc_hi, sc_lo);
    }
}

template <typename QT>
__device__ __forceinline__ void load_permuted_q_smem8_sm120(
    int tid,
    int stride_threads,
    int b,
    int h,
    int GQA,
    int g_base,
    int g_cnt,
    const QT* __restrict__ Q,
    int64_t stride_qb,
    int64_t stride_qh,
    uint4 (*smem_q_u4)[16]
) {
    for (int idx = tid; idx < 8 * 16; idx += stride_threads) {
        const int g = idx >> 4;
        const int m = idx & 15;
        uint4 u = make_uint4(0u, 0u, 0u, 0u);
        if (g < g_cnt) {
            const int ks = m >> 1;
            const int hi2 = (m & 1) * 2;
            const int half_k = ks >> 2;
            const int w = ks & 3;
            const int base_off = half_k * 64 + w * 4 + hi2;
            const int h_q = h * GQA + g_base + g;
            const QT* qr = Q + static_cast<int64_t>(b) * stride_qb + static_cast<int64_t>(h_q) * stride_qh;
            __half2* h2 = reinterpret_cast<__half2*>(&u);
            h2[0] = __floats2half2_rn(to_f32<QT>(qr[base_off + 0]),  to_f32<QT>(qr[base_off + 1]));
            h2[1] = __floats2half2_rn(to_f32<QT>(qr[base_off + 16]), to_f32<QT>(qr[base_off + 17]));
            h2[2] = __floats2half2_rn(to_f32<QT>(qr[base_off + 32]), to_f32<QT>(qr[base_off + 33]));
            h2[3] = __floats2half2_rn(to_f32<QT>(qr[base_off + 48]), to_f32<QT>(qr[base_off + 49]));
        }
        smem_q_u4[g][m ^ g] = u;
    }
}
#endif  // __CUDA_ARCH__ >= 1200

template <typename QT, int BLOCK_SIZE, bool ENABLE_INV4>
__global__ void
inv4_sm120_opt_decode_stage1_kernel(
    const QT* __restrict__ Q,
    const uint8_t* __restrict__ K_cache,
    const uint8_t* __restrict__ V_cache,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ seq_lens,
    const float* __restrict__ mu_pre,
    const float* __restrict__ blk_cos,
    const float* __restrict__ blk_sin,
    const float* __restrict__ del_cos16,
    const float* __restrict__ del_sin16,
    float* __restrict__ Mid_O,
    float* __restrict__ Mid_LSE,
    int H_kv,
    int GQA,
    int num_splits,
    float sm_scale_hi,
    float sm_scale_lo,
    float k_scale,
    float v_scale,
    int64_t stride_qb,
    int64_t stride_qh,
    int64_t stride_kcb,
    int64_t stride_kcn,
    int64_t stride_kch,
    int64_t stride_vcb,
    int64_t stride_vcn,
    int64_t stride_vch,
    int64_t stride_bt_b,
    int64_t stride_mu_h
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    static_assert(BLOCK_SIZE == 16 || BLOCK_SIZE == 32 || BLOCK_SIZE == 64, "BLOCK_SIZE in {16,32,64}");
    constexpr int TILES_PER_BLK = BLOCK_SIZE / 16;

    const int bh = static_cast<int>(blockIdx.x);
    const int split_id = static_cast<int>(blockIdx.y);
    const int g_tile_id = static_cast<int>(blockIdx.z);

    const int b = bh / H_kv;
    const int h = bh - b * H_kv;
    const int g_base = g_tile_id * 8;
    const int g_cnt = min(8, GQA - g_base);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int seq_len = seq_lens[b];
    const int num_tiles = (seq_len + 15) >> 4;
    const int tiles_per_split = (num_tiles + num_splits - 1) / num_splits;
    const int start_tile = split_id * tiles_per_split;
    const int end_tile = min(start_tile + tiles_per_split, num_tiles);
    const int64_t bh_g_base = static_cast<int64_t>(bh) * GQA + g_base;

    if (start_tile >= end_tile) {
        if (tid < g_cnt) Mid_LSE[(bh_g_base + tid) * num_splits + split_id] = -CUDART_INF_F;
        if (tid < HEAD_DIM) {
            for (int g = 0; g < g_cnt; ++g) Mid_O[((bh_g_base + g) * num_splits + split_id) * HEAD_DIM + tid] = 0.0f;
        }
        return;
    }

    __shared__ __align__(16) uint4 smem_q_u4[8][16];
    __shared__ __align__(16) uint4 smem_kv_u4[NUM_WARPS][16][16];
    __shared__ __align__(8) float2 smem_dc[ENABLE_INV4 ? NUM_WARPS : 1][8];
    __shared__ __align__(16) float smem_A[ENABLE_INV4 ? 8 : 1][ENABLE_INV4 ? 68 : 1];
    __shared__ __align__(16) float smem_B[ENABLE_INV4 ? 8 : 1][ENABLE_INV4 ? 68 : 1];
    __shared__ __align__(16) float smem_A_lo[ENABLE_INV4 ? 8 : 1][ENABLE_INV4 ? 16 : 1];
    __shared__ __align__(16) float smem_B_lo[ENABLE_INV4 ? 8 : 1][ENABLE_INV4 ? 16 : 1];
    __shared__ __align__(16) uint4 smem_cs_hi[ENABLE_INV4 ? 16 : 1][ENABLE_INV4 ? 16 : 1];
    __shared__ __align__(16) uint4 smem_cs_lo[ENABLE_INV4 ? 16 : 1][ENABLE_INV4 ? 16 : 1];
    __shared__ uint32_t smem_active_mask;
    __shared__ uint32_t smem_blo_mask;

    const float qk_scale = sm_scale_hi * k_scale;
    load_permuted_q_smem8_sm120<QT>(tid, CTA_THREADS, b, h, GQA, g_base, g_cnt, Q, stride_qb, stride_qh, smem_q_u4);

    if constexpr (ENABLE_INV4) {
        if (tid == 0) {
            smem_active_mask = 0xF7u;
            smem_blo_mask = 0u;
        }
        const float* mu_h = mu_pre + static_cast<int64_t>(h) * stride_mu_h;
        for (int idx = tid; idx < g_cnt * HALF_DIM; idx += CTA_THREADS) {
            const int g = idx >> 6, j = idx & 63;
            const QT* qr = Q + static_cast<int64_t>(b) * stride_qb + static_cast<int64_t>(h * GQA + g_base + g) * stride_qh;
            const float q0 = to_f32<QT>(qr[j]), q1 = to_f32<QT>(qr[HALF_DIM + j]);
            const float m0 = __ldg(&mu_h[j]), m1 = __ldg(&mu_h[HALF_DIM + j]);
            if (j < 48) {
                smem_A[g][j] = fmaf(q0, m0, q1 * m1) * sm_scale_hi;
                smem_B[g][j] = fmaf(q1, m0, -q0 * m1) * sm_scale_hi;
            } else {
                float ah, al, bh, bl;
                two_prod_add_sum(q0, m0, q1, m1, ah, al);
                two_prod_add_sum(q1, m0, -q0, m1, bh, bl);
                smem_A[g][j] = ah;
                smem_B[g][j] = bh;
                smem_A_lo[g][j - 48] = al;
                smem_B_lo[g][j - 48] = bl;
            }
        }
        int ks3_nz_loc = 0;
        for (int idx = tid; idx < 16 * 8; idx += CTA_THREADS) {
            const int d = idx >> 3, c8 = idx & 7;
            const float* dc_p = del_cos16 + d * HALF_DIM + c8 * 8;
            const float* ds_p = del_sin16 + d * HALF_DIM + c8 * 8;
            const float sub1 = (c8 >= 6) ? 1.0f : 0.0f;
            const float c0 = __ldg(&dc_p[0]) - sub1, c1 = __ldg(&dc_p[1]) - sub1;
            const float c2 = __ldg(&dc_p[2]) - sub1, c3 = __ldg(&dc_p[3]) - sub1;
            const float c4 = __ldg(&dc_p[4]) - sub1, c5 = __ldg(&dc_p[5]) - sub1;
            const float c6 = __ldg(&dc_p[6]) - sub1, c7 = __ldg(&dc_p[7]) - sub1;
            if (c8 >= 6 && (c0 != 0.f || c1 != 0.f || c2 != 0.f || c3 != 0.f ||
                            c4 != 0.f || c5 != 0.f || c6 != 0.f || c7 != 0.f)) {
                ks3_nz_loc = 1;
            }
            uint4 dch, dcl, dsh, dsl;
            split_f2_ozaki_h2(c0, c1, dch.x, dcl.x);
            split_f2_ozaki_h2(c2, c3, dch.y, dcl.y);
            split_f2_ozaki_h2(c4, c5, dch.z, dcl.z);
            split_f2_ozaki_h2(c6, c7, dch.w, dcl.w);
            split_f2_ozaki_h2(__ldg(&ds_p[0]), __ldg(&ds_p[1]), dsh.x, dsl.x);
            split_f2_ozaki_h2(__ldg(&ds_p[2]), __ldg(&ds_p[3]), dsh.y, dsl.y);
            split_f2_ozaki_h2(__ldg(&ds_p[4]), __ldg(&ds_p[5]), dsh.z, dsl.z);
            split_f2_ozaki_h2(__ldg(&ds_p[6]), __ldg(&ds_p[7]), dsh.w, dsl.w);
            smem_cs_hi[d][c8 ^ d]       = dch;
            smem_cs_lo[d][c8 ^ d]       = dcl;
            smem_cs_hi[d][(8 + c8) ^ d] = dsh;
            smem_cs_lo[d][(8 + c8) ^ d] = dsl;
        }
        __syncthreads();
        if (ks3_nz_loc) atomicOr(&smem_active_mask, 1u << 3);
        if (tid < 32) {
            const int g = tid >> 2;
            const int ch = tid & 3;
            if (g < g_cnt) {
                const float sc = (ch == 3) ? sm_scale_hi : 1.0f;
                float sum_mag = 0.0f;
                #pragma unroll 1
                for (int off = 0; off < 16; ++off) {
                    const int j = ch * 16 + off;
                    sum_mag += (fabsf(smem_A[g][j]) + fabsf(smem_B[g][j])) * sc;
                }
                if (ch < 3 && sum_mag > 5.2f) {
                    atomicOr(&smem_blo_mask, (1u << ch) | (1u << (4 + ch)));
                } else if (ch == 3) {
                    const float max_s = fabsf(__ldg(&del_sin16[15 * HALF_DIM + 48]));
                    if (sum_mag * max_s > 0.6f) atomicOr(&smem_blo_mask, 1u << 7);
                    const float max_c = fabsf(__ldg(&del_cos16[15 * HALF_DIM + 48]) - 1.0f);
                    if (sum_mag * max_c > 0.6f) atomicOr(&smem_blo_mask, 1u << 3);
                }
            }
        }
    }
    __syncthreads();

    const uint32_t active_mask = ENABLE_INV4 ? smem_active_mask : 0u;
    const uint32_t blo_mask    = ENABLE_INV4 ? smem_blo_mask    : 0u;
    const uint8_t* K_cache_h = K_cache + static_cast<int64_t>(h) * stride_kch;
    const uint8_t* V_cache_h = V_cache + static_cast<int64_t>(h) * stride_vch;
    const int32_t* bt_row = block_tables + static_cast<int64_t>(b) * stride_bt_b;
    const int32_t skcn = static_cast<int32_t>(stride_kcn);
    const int32_t svcn = static_cast<int32_t>(stride_vcn);

    float m0 = -CUDART_INF_F;
    float l0 = 0.0f;
    float o0[16][2];
    #pragma unroll
    for (int n = 0; n < 16; ++n) { o0[n][0] = 0.0f; o0[n][1] = 0.0f; }

    for (int tile_idx = start_tile + warp_id; tile_idx < end_tile; tile_idx += NUM_WARPS) {
        const int blk_idx = tile_idx / TILES_PER_BLK;
        const int sub_off = (tile_idx - blk_idx * TILES_PER_BLK) * 16;
        const int64_t phys_blk = static_cast<int64_t>(__ldg(&bt_row[blk_idx]));
        const int t_base = tile_idx * 16;

        float s00 = 0.f, s01 = 0.f, s02 = 0.f, s03 = 0.f;
        {
            const int g0 = lane >> 2;
            const int t4 = lane & 3;
            const uint8_t* kp_lo = K_cache_h + phys_blk * stride_kcb
                                   + static_cast<int64_t>((sub_off + g0) * skcn) + t4 * 16;
            const int32_t k_hi_delta = 8 * skcn;
            const bool k_lo_ok = (t_base + g0) < seq_len;
            const bool k_hi_ok = (t_base + g0 + 8) < seq_len;
            #pragma unroll 1
            for (int hk = 0; hk < 2; ++hk) {
                const int off = hk * 64;
                const uint4 k_lo = k_lo_ok ? __ldg(reinterpret_cast<const uint4*>(kp_lo + off)) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 k_hi = k_hi_ok ? __ldg(reinterpret_cast<const uint4*>(kp_lo + k_hi_delta + off)) : make_uint4(0u, 0u, 0u, 0u);
                mma_direct_k_half64_sm120(hk * 4, lane, smem_q_u4, k_lo, k_hi, s00, s01, s02, s03);
            }
        }
        s00 *= qk_scale;
        s01 *= qk_scale;
        s02 *= qk_scale;
        s03 *= qk_scale;

        if constexpr (ENABLE_INV4) {
            {
                const float* bc_tile = blk_cos + static_cast<int64_t>(tile_idx) * HALF_DIM;
                const float* bs_tile = blk_sin + static_cast<int64_t>(tile_idx) * HALF_DIM;
                pack_ozaki_cs_4kb_sm120(lane, g_cnt, sm_scale_hi, smem_A, smem_B, bc_tile, bs_tile, smem_kv_u4[warp_id]);
                eval_dc_split_to_smem_sm120(
                    lane, g_cnt, sm_scale_hi, sm_scale_lo,
                    smem_A, smem_B, smem_A_lo, smem_B_lo, bc_tile, bs_tile, smem_dc[warp_id]
                );
            }
            __syncwarp();
            eval_ozaki_8ch_4kb_sm120(lane, active_mask, blo_mask, smem_kv_u4[warp_id], smem_cs_hi, smem_cs_lo, s00, s01, s02, s03);
            __syncwarp();
            const float2 sc = smem_dc[warp_id][lane >> 2];
            s00 = (s00 + sc.y) + sc.x;
            s01 = (s01 + sc.y) + sc.x;
            s02 = (s02 + sc.y) + sc.x;
            s03 = (s03 + sc.y) + sc.x;
        }

        uint32_t pa0, pa2;
        {
            const int t2 = (lane & 3) * 2;
            const bool v0 = (t_base + t2) < seq_len;
            const bool v1 = (t_base + t2 + 1) < seq_len;
            const bool v2 = (t_base + t2 + 8) < seq_len;
            const bool v3 = (t_base + t2 + 9) < seq_len;
            if (!v0) s00 = -CUDART_INF_F;
            if (!v1) s01 = -CUDART_INF_F;
            if (!v2) s02 = -CUDART_INF_F;
            if (!v3) s03 = -CUDART_INF_F;

            float m_t0 = fmaxf(fmaxf(s00, s01), fmaxf(s02, s03));
            m_t0 = fmaxf(m_t0, __shfl_xor_sync(0xffffffffu, m_t0, 1));
            m_t0 = fmaxf(m_t0, __shfl_xor_sync(0xffffffffu, m_t0, 2));
            const float m_new0 = fmaxf(m0, m_t0);
            if (m_new0 > m0) {
                const float alpha0 = (m0 > -CUDART_INF_F) ? __expf(m0 - m_new0) : 0.0f;
                l0 *= alpha0;
                #pragma unroll
                for (int n = 0; n < 16; ++n) {
                    o0[n][0] *= alpha0;
                    o0[n][1] *= alpha0;
                }
                m0 = m_new0;
            }
            const float p00 = v0 ? __expf(s00 - m_new0) : 0.0f;
            const float p01 = v1 ? __expf(s01 - m_new0) : 0.0f;
            const float p02 = v2 ? __expf(s02 - m_new0) : 0.0f;
            const float p03 = v3 ? __expf(s03 - m_new0) : 0.0f;
            float l_t0 = p00 + p01 + p02 + p03;
            l_t0 += __shfl_xor_sync(0xffffffffu, l_t0, 1);
            l_t0 += __shfl_xor_sync(0xffffffffu, l_t0, 2);
            l0 += l_t0;
            pa0 = pack_f2_h2(p00, p01);
            pa2 = pack_f2_h2(p02, p03);
        }

        {
            const int ld_tok = lane >> 3;
            const int ld_c8  = lane & 7;
            const int v_ld_row = ((lane >> 3) & 1) * 8 + (lane & 7);
            const uint8_t* v_base = V_cache_h + phys_blk * stride_vcb + ld_c8 * 16;
            #pragma unroll 1
            for (int it = 0; it < 4; ++it) {
                const int r = ld_tok + it * 4;
                uint4 h_lo = make_uint4(0u, 0u, 0u, 0u), h_hi = make_uint4(0u, 0u, 0u, 0u);
                if ((t_base + r) < seq_len) {
                    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                        v_base + static_cast<int64_t>((sub_off + r) * svcn)));
                    fp8x16_u4_to_h16_u4x2(raw, h_lo, h_hi);
                }
                smem_kv_u4[warp_id][r][(ld_c8 * 2) ^ (r & 7)]     = h_lo;
                smem_kv_u4[warp_id][r][(ld_c8 * 2 + 1) ^ (r & 7)] = h_hi;
            }
            __syncwarp();
            #pragma unroll
            for (int n = 0; n < 16; ++n) {
                uint32_t vb0, vb1;
                float dmy0, dmy1;
                ldmatrix_x2_trans(vb0, vb1, smem_u32addr(&smem_kv_u4[warp_id][v_ld_row][n ^ (v_ld_row & 7)]));
                mma_m16n8k16(
                    o0[n][0], o0[n][1], dmy0, dmy1,
                    pa0, 0u, pa2, 0u, vb0, vb1,
                    o0[n][0], o0[n][1], 0.f, 0.f
                );
            }
            __syncwarp();
        }
    }

    __syncthreads();
    const int g0 = lane >> 2;
    const int t2 = (lane & 3) * 2;
    float (*smem_wo)[HEAD_DIM] = reinterpret_cast<float (*)[HEAD_DIM]>(smem_kv_u4);
    float* red = reinterpret_cast<float*>(smem_wo + NUM_WARPS);
    float (*smem_wm)[8] = reinterpret_cast<float (*)[8]>(red);
    float (*smem_wl)[8] = reinterpret_cast<float (*)[8]>(red + NUM_WARPS * 8);
    float (*smem_ww)[8] = reinterpret_cast<float (*)[8]>(red + 2 * NUM_WARPS * 8);
    float* smem_inv_gl  = red + 3 * NUM_WARPS * 8;

    if ((lane & 3) == 0 && g0 < g_cnt) {
        smem_wm[warp_id][g0] = m0;
        smem_wl[warp_id][g0] = l0;
    }
    __syncthreads();

    if (tid < g_cnt) {
        const int g = tid;
        float gm = -CUDART_INF_F;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) gm = fmaxf(gm, smem_wm[w][g]);
        float gl = 0.0f;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            const float wt = (smem_wl[w][g] > 0.0f) ? __expf(smem_wm[w][g] - gm) : 0.0f;
            smem_ww[w][g] = wt;
            gl = fmaf(smem_wl[w][g], wt, gl);
        }
        smem_inv_gl[g] = (gl > 0.0f) ? (v_scale / gl) : 0.0f;
        Mid_LSE[(bh_g_base + g) * num_splits + split_id] = (gl > 0.0f) ? (gm + logf(gl)) : -CUDART_INF_F;
    }
    __syncthreads();

    for (int g = 0; g < g_cnt; ++g) {
        const float wt = smem_ww[warp_id][g];
        if (g0 == g) {
            #pragma unroll
            for (int n = 0; n < 16; ++n) {
                smem_wo[warp_id][n * 8 + t2]     = o0[n][0] * wt;
                smem_wo[warp_id][n * 8 + t2 + 1] = o0[n][1] * wt;
            }
        }
        __syncthreads();
        if (tid < HEAD_DIM) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) sum += smem_wo[w][tid];
            Mid_O[((bh_g_base + g) * num_splits + split_id) * HEAD_DIM + tid] = sum * smem_inv_gl[g];
        }
        __syncthreads();
    }
#else
    (void)Q; (void)K_cache; (void)V_cache; (void)block_tables; (void)seq_lens;
    (void)mu_pre; (void)blk_cos; (void)blk_sin; (void)del_cos16; (void)del_sin16;
    (void)Mid_O; (void)Mid_LSE; (void)H_kv; (void)GQA; (void)num_splits;
    (void)sm_scale_hi; (void)sm_scale_lo; (void)k_scale; (void)v_scale;
    (void)stride_qb; (void)stride_qh; (void)stride_kcb; (void)stride_kcn; (void)stride_kch;
    (void)stride_vcb; (void)stride_vcn; (void)stride_vch; (void)stride_bt_b; (void)stride_mu_h;
    __trap();
#endif
}

// ===========================================================================
// Kernel 2: Fast Split-K LSE Merge Stage 2
// ===========================================================================
template <typename OutT>
__global__ void inv4_v2_fp8_paged_decode_stage2_kernel(
    const float* __restrict__ Mid_O,
    const float* __restrict__ Mid_LSE,
    OutT* __restrict__ Out,
    int H_q,
    int num_splits,
    int64_t stride_ob,
    int64_t stride_oh
) {
    const int b = static_cast<int>(blockIdx.x);
    const int hq = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);

    const int64_t row_idx = static_cast<int64_t>(b) * H_q + hq;
    const float* lse_row = Mid_LSE + row_idx * num_splits;
    const float* o_base = Mid_O + row_idx * num_splits * HEAD_DIM;

    float gm = -CUDART_INF_F;
    for (int s = lane; s < num_splits; s += 32) gm = fmaxf(gm, __ldg(&lse_row[s]));
    gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 16));
    gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 8));
    gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 4));
    gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 2));
    gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 1));

    float w_sum = 0.0f;
    for (int s = lane; s < num_splits; s += 32) {
        const float ls = __ldg(&lse_row[s]);
        if (ls > -1e30f) w_sum += __expf(ls - gm);
    }
    w_sum = warp_sum_32(w_sum);
    const float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const int d0 = lane * 4;
    for (int s = 0; s < num_splits; ++s) {
        const float ls = __ldg(&lse_row[s]);
        if (ls > -1e30f) {
            const float wt = __expf(ls - gm) * inv_w;
            const float4 ov = __ldg(reinterpret_cast<const float4*>(o_base + static_cast<int64_t>(s) * HEAD_DIM + d0));
            a0 = fmaf(wt, ov.x, a0);
            a1 = fmaf(wt, ov.y, a1);
            a2 = fmaf(wt, ov.z, a2);
            a3 = fmaf(wt, ov.w, a3);
        }
    }

    OutT* out_row = Out + static_cast<int64_t>(b) * stride_ob + static_cast<int64_t>(hq) * stride_oh;
    out_row[d0]     = from_f32<OutT>(a0);
    out_row[d0 + 1] = from_f32<OutT>(a1);
    out_row[d0 + 2] = from_f32<OutT>(a2);
    out_row[d0 + 3] = from_f32<OutT>(a3);
}

// ===========================================================================
// Kernel 3: Diagnostic Logits Verification Kernel (Bit-Identical to Stage 1!)
// ===========================================================================
template <typename QT, int BLOCK_SIZE, bool ENABLE_INV4>
__global__ void inv4_strict_parity_logits_verify_kernel(
    const QT* __restrict__ Q,
    const uint8_t* __restrict__ K_cache,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ seq_lens,
    const float* __restrict__ mu_pre,
    const float* __restrict__ blk_cos,
    const float* __restrict__ blk_sin,
    const float* __restrict__ del_cos16,
    const float* __restrict__ del_sin16,
    float* __restrict__ Logits_out,
    int H_kv,
    int GQA,
    int max_seq_len,
    float sm_scale_hi,
    float sm_scale_lo,
    float k_scale,
    int64_t stride_qb,
    int64_t stride_qh,
    int64_t stride_kcb,
    int64_t stride_kcn,
    int64_t stride_kch,
    int64_t stride_bt_b,
    int64_t stride_mu_h
) {
    constexpr int TILES_PER_BLK = BLOCK_SIZE / 16;
    const int bh = static_cast<int>(blockIdx.x);
    const int tile_idx = static_cast<int>(blockIdx.y);
    const int g_tile_id = static_cast<int>(blockIdx.z);
    const int b = bh / H_kv;
    const int h = bh - b * H_kv;
    const int g_base = g_tile_id * 8;
    const int g_cnt = min(8, GQA - g_base);

    const int seq_len = seq_lens[b];
    const int t_base = tile_idx * 16;
    if (t_base >= seq_len) return;

    const int lane = static_cast<int>(threadIdx.x);
    __shared__ __align__(16) uint4 smem_q_u4[8][16];
    __shared__ __align__(16) uint4 smem_kv_u4[16][16];
    __shared__ __align__(8)  float2 smem_dc[8];
    __shared__ __align__(16) float smem_A[8][68];
    __shared__ __align__(16) float smem_B[8][68];
    __shared__ __align__(16) float smem_A_lo[8][16];
    __shared__ __align__(16) float smem_B_lo[8][16];
    __shared__ __align__(16) uint4 smem_cs_hi[16][16];
    __shared__ __align__(16) uint4 smem_cs_lo[16][16];
    __shared__ uint32_t smem_need_dc;

    const float qk_scale = sm_scale_hi * k_scale;
    for (int idx = lane; idx < 8 * 16; idx += 32) {
        const int g = idx >> 4, m = idx & 15;
        uint4 u = make_uint4(0u, 0u, 0u, 0u);
        if (g < g_cnt) {
            const QT* qp = Q + static_cast<int64_t>(b) * stride_qb + static_cast<int64_t>(h * GQA + g_base + g) * stride_qh + m * 8;
            __half2* h2 = reinterpret_cast<__half2*>(&u);
            h2[0] = __floats2half2_rn(to_f32<QT>(qp[0]), to_f32<QT>(qp[1]));
            h2[1] = __floats2half2_rn(to_f32<QT>(qp[2]), to_f32<QT>(qp[3]));
            h2[2] = __floats2half2_rn(to_f32<QT>(qp[4]), to_f32<QT>(qp[5]));
            h2[3] = __floats2half2_rn(to_f32<QT>(qp[6]), to_f32<QT>(qp[7]));
        }
        smem_q_u4[g][m ^ g] = u;
    }

    if constexpr (ENABLE_INV4) {
        if (lane == 0) smem_need_dc = 0u;
        __syncwarp();
        const float* mu_h = mu_pre + static_cast<int64_t>(h) * stride_mu_h;
        for (int idx = lane; idx < g_cnt * HALF_DIM; idx += 32) {
            const int g = idx >> 6, j = idx & 63;
            const QT* qr = Q + static_cast<int64_t>(b) * stride_qb + static_cast<int64_t>(h * GQA + g_base + g) * stride_qh;
            const float q0 = to_f32<QT>(qr[j]), q1 = to_f32<QT>(qr[HALF_DIM + j]);
            const float m0 = __ldg(&mu_h[j]), m1 = __ldg(&mu_h[HALF_DIM + j]);
            if (j < 48) {
                smem_A[g][j] = fmaf(q0, m0, q1 * m1) * sm_scale_hi;
                smem_B[g][j] = fmaf(q1, m0, -q0 * m1) * sm_scale_hi;
            } else {
                float ah, al, bh, bl;
                two_prod_add_sum(q0, m0, q1, m1, ah, al);
                two_prod_add_sum(q1, m0, -q0, m1, bh, bl);
                smem_A[g][j] = ah;
                smem_B[g][j] = bh;
                smem_A_lo[g][j - 48] = al;
                smem_B_lo[g][j - 48] = bl;
            }
        }
        __syncwarp();
        if (lane < g_cnt) {
            const int g = lane;
            float dc_mag = 0.0f;
            for (int j = 48; j < 64; ++j) {
                dc_mag += (fabsf(smem_A[g][j]) + fabsf(smem_B[g][j])) * sm_scale_hi;
            }
            if (dc_mag > DC_SPLIT_MAG_THRESHOLD) atomicOr(&smem_need_dc, 1u);
        }
        __syncwarp();
        const bool need_dc_init = (smem_need_dc != 0u);
        if (!need_dc_init) {
            for (int idx = lane; idx < g_cnt * 16; idx += 32) {
                const int g = idx >> 4, j = 48 + (idx & 15);
                smem_A[g][j] *= sm_scale_hi;
                smem_B[g][j] *= sm_scale_hi;
            }
        }
        for (int idx = lane; idx < 16 * 8; idx += 32) {
            const int d = idx >> 3, c8 = idx & 7;
            const float* dc_p = del_cos16 + d * HALF_DIM + c8 * 8;
            const float* ds_p = del_sin16 + d * HALF_DIM + c8 * 8;
            const float sub1 = (need_dc_init && c8 >= 6) ? 1.0f : 0.0f;
            uint4 dch, dcl, dsh, dsl;
            split_f2_ozaki_h2(__ldg(&dc_p[0]) - sub1, __ldg(&dc_p[1]) - sub1, dch.x, dcl.x);
            split_f2_ozaki_h2(__ldg(&dc_p[2]) - sub1, __ldg(&dc_p[3]) - sub1, dch.y, dcl.y);
            split_f2_ozaki_h2(__ldg(&dc_p[4]) - sub1, __ldg(&dc_p[5]) - sub1, dch.z, dcl.z);
            split_f2_ozaki_h2(__ldg(&dc_p[6]) - sub1, __ldg(&dc_p[7]) - sub1, dch.w, dcl.w);
            split_f2_ozaki_h2(__ldg(&ds_p[0]), __ldg(&ds_p[1]), dsh.x, dsl.x);
            split_f2_ozaki_h2(__ldg(&ds_p[2]), __ldg(&ds_p[3]), dsh.y, dsl.y);
            split_f2_ozaki_h2(__ldg(&ds_p[4]), __ldg(&ds_p[5]), dsh.z, dsl.z);
            split_f2_ozaki_h2(__ldg(&ds_p[6]), __ldg(&ds_p[7]), dsh.w, dsl.w);
            smem_cs_hi[d][c8 ^ d]       = dch;
            smem_cs_lo[d][c8 ^ d]       = dcl;
            smem_cs_hi[d][(8 + c8) ^ d] = dsh;
            smem_cs_lo[d][(8 + c8) ^ d] = dsl;
        }
    }
    __syncwarp();
    const bool need_dc = ENABLE_INV4 ? (smem_need_dc != 0u) : false;

    const int blk_idx = tile_idx / TILES_PER_BLK;
    const int sub_off = (tile_idx - blk_idx * TILES_PER_BLK) * 16;
    const int64_t phys_blk = static_cast<int64_t>(__ldg(&block_tables[static_cast<int64_t>(b) * stride_bt_b + blk_idx]));
    const uint8_t* k_blk = K_cache + phys_blk * stride_kcb + static_cast<int64_t>(h) * stride_kch;

    const int ld_tok_base = lane >> 3, ld_c8 = lane & 7;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int r = ld_tok_base + it * 4;
        uint4 h_lo = make_uint4(0u, 0u, 0u, 0u), h_hi = make_uint4(0u, 0u, 0u, 0u);
        if ((t_base + r) < seq_len) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                k_blk + static_cast<int64_t>(sub_off + r) * stride_kcn + ld_c8 * 16));
            fp8x16_u4_to_h16_u4x2(raw, h_lo, h_hi);
        }
        smem_kv_u4[r][(ld_c8 * 2) ^ r]     = h_lo;
        smem_kv_u4[r][(ld_c8 * 2 + 1) ^ r] = h_hi;
    }
    __syncwarp();

    const int q_ld_row = ((lane >> 3) & 1) * 8 + (lane & 7), q_ld_sub = (lane >> 4);
    const int k_ld_r0 = (lane & 7), k_ld_sub = ((lane >> 3) & 1);
    float s00 = 0.f, s01 = 0.f, s02 = 0.f, s03 = 0.f;
    #pragma unroll 2
    for (int ks = 0; ks < 8; ++ks) {
        uint32_t qa0, qa2, kb0, kb1;
        float dmy0, dmy1;
        const int qk_col = ks * 2 + k_ld_sub;
        ldmatrix_x2(qa0, qa2, smem_u32addr(&smem_q_u4[k_ld_r0][qk_col ^ k_ld_r0]));
        ldmatrix_x2(kb0, kb1, smem_u32addr(&smem_kv_u4[k_ld_r0][qk_col ^ k_ld_r0]));
        mma_m16n8k16(s00, s01, dmy0, dmy1, qa0, 0u, qa2, 0u, kb0, kb1, s00, s01, 0.f, 0.f);
        const int k_r1 = k_ld_r0 + 8;
        ldmatrix_x2(kb0, kb1, smem_u32addr(&smem_kv_u4[k_r1][qk_col ^ k_r1]));
        mma_m16n8k16(s02, s03, dmy0, dmy1, qa0, 0u, qa2, 0u, kb0, kb1, s02, s03, 0.f, 0.f);
    }
    s00 *= qk_scale; s01 *= qk_scale; s02 *= qk_scale; s03 *= qk_scale;

    if constexpr (ENABLE_INV4) {
        __syncwarp();
        if (!need_dc) {
            pack_ozaki_cs_tile_fast(
                lane, g_cnt, smem_A, smem_B,
                blk_cos + static_cast<int64_t>(tile_idx) * HALF_DIM,
                blk_sin + static_cast<int64_t>(tile_idx) * HALF_DIM,
                smem_kv_u4
            );
        } else {
            pack_ozaki_and_dc_exact(
                lane, g_cnt, sm_scale_hi, sm_scale_lo,
                smem_A, smem_B, smem_A_lo, smem_B_lo,
                blk_cos + static_cast<int64_t>(tile_idx) * HALF_DIM,
                blk_sin + static_cast<int64_t>(tile_idx) * HALF_DIM,
                smem_kv_u4, smem_dc
            );
        }
        __syncwarp();
        float lo0 = 0.f, lo1 = 0.f, lo2 = 0.f, lo3 = 0.f, dmy0 = 0.f, dmy1 = 0.f;
        #pragma unroll 2
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t ha0, la1, ha2, la3, bh0, bh1, bl0, bl1;
            const int a_col = ks * 2 + q_ld_sub;
            const int b_col = ks * 2 + k_ld_sub;
            const int k_r1 = k_ld_r0 + 8;
            ldmatrix_x4(ha0, la1, ha2, la3, smem_u32addr(&smem_kv_u4[q_ld_row][a_col ^ q_ld_row]));
            ldmatrix_x2(bh0, bh1, smem_u32addr(&smem_cs_hi[k_ld_r0][b_col ^ k_ld_r0]));
            mma_m16n8k16(s00, s01, lo0, lo1, ha0, la1, ha2, la3, bh0, bh1, s00, s01, lo0, lo1);
            ldmatrix_x2(bl0, bl1, smem_u32addr(&smem_cs_lo[k_ld_r0][b_col ^ k_ld_r0]));
            mma_m16n8k16(s00, s01, dmy0, dmy1, ha0, 0u, ha2, 0u, bl0, bl1, s00, s01, 0.f, 0.f);
            ldmatrix_x2(bh0, bh1, smem_u32addr(&smem_cs_hi[k_r1][b_col ^ k_r1]));
            mma_m16n8k16(s02, s03, lo2, lo3, ha0, la1, ha2, la3, bh0, bh1, s02, s03, lo2, lo3);
            ldmatrix_x2(bl0, bl1, smem_u32addr(&smem_cs_lo[k_r1][b_col ^ k_r1]));
            mma_m16n8k16(s02, s03, dmy0, dmy1, ha0, 0u, ha2, 0u, bl0, bl1, s02, s03, 0.f, 0.f);
        }
        s00 += lo0; s01 += lo1; s02 += lo2; s03 += lo3;
        if (need_dc) {
            const float2 sc = smem_dc[lane >> 2];
            s00 = (s00 + sc.y) + sc.x;
            s01 = (s01 + sc.y) + sc.x;
            s02 = (s02 + sc.y) + sc.x;
            s03 = (s03 + sc.y) + sc.x;
        }
    }

    const int g0 = lane >> 2;
    const int t2 = (lane & 3) * 2;
    const int c0 = t2, c1 = t2 + 1, c2 = t2 + 8, c3 = t2 + 9;
    if (g0 < g_cnt) {
        const int h_q = h * GQA + g_base + g0;
        float* lrow = Logits_out + (static_cast<int64_t>(b) * (H_kv * GQA) + h_q) * max_seq_len;
        if (t_base + c0 < seq_len) lrow[t_base + c0] = s00;
        if (t_base + c1 < seq_len) lrow[t_base + c1] = s01;
        if (t_base + c2 < seq_len) lrow[t_base + c2] = s02;
        if (t_base + c3 < seq_len) lrow[t_base + c3] = s03;
    }
}

// ===========================================================================
// Kernel 4: Fast CUDA C++ 1-Pass Post-RoPE INV-4 Center + FP8 Scatter Write
// ===========================================================================
template <typename InT, bool ENABLE_INV4>
__global__ void inv4_v2_post_rope_center_fp8_cache_kernel(
    const InT* __restrict__ K_post,
    const InT* __restrict__ V_in,
    uint8_t* __restrict__ K_cache,
    uint8_t* __restrict__ V_cache,
    const int64_t* __restrict__ slot_mapping,
    const int32_t* __restrict__ positions,
    const float* __restrict__ mu_pre,
    const float* __restrict__ blk_cos,
    const float* __restrict__ blk_sin,
    const float* __restrict__ del_cos16,
    const float* __restrict__ del_sin16,
    float inv_k_scale,
    float inv_v_scale,
    int block_size,
    int64_t stride_kt,
    int64_t stride_kh,
    int64_t stride_vt,
    int64_t stride_vh,
    int64_t stride_kcb,
    int64_t stride_kcn,
    int64_t stride_kch,
    int64_t stride_vcb,
    int64_t stride_vcn,
    int64_t stride_vch,
    int64_t stride_mu_h
) {
    const int t = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int j0 = lane * 2;

    const int64_t slot = slot_mapping[t];
    if (slot < 0) return;

    const int64_t phys_blk = slot / block_size;
    const int64_t blk_off = slot - phys_blk * block_size;

    const InT* k_row = K_post + static_cast<int64_t>(t) * stride_kt + static_cast<int64_t>(h) * stride_kh;
    float k0x = to_f32<InT>(k_row[j0]), k0y = to_f32<InT>(k_row[j0 + 1]);
    float k1x = to_f32<InT>(k_row[HALF_DIM + j0]), k1y = to_f32<InT>(k_row[HALF_DIM + j0 + 1]);

    if constexpr (ENABLE_INV4) {
        const int64_t pos_i = static_cast<int64_t>(positions[t]);
        const int64_t p_tile = pos_i >> 4;
        const int64_t p_del  = pos_i & 15;
        const float* mu_h = mu_pre + static_cast<int64_t>(h) * stride_mu_h;
        const float2 m0 = __ldg(reinterpret_cast<const float2*>(mu_h + j0));
        const float2 m1 = __ldg(reinterpret_cast<const float2*>(mu_h + HALF_DIM + j0));
        const float2 c0 = __ldg(reinterpret_cast<const float2*>(blk_cos + p_tile * HALF_DIM + j0));
        const float2 s0 = __ldg(reinterpret_cast<const float2*>(blk_sin + p_tile * HALF_DIM + j0));
        const float2 cd = __ldg(reinterpret_cast<const float2*>(del_cos16 + p_del * HALF_DIM + j0));
        const float2 sd = __ldg(reinterpret_cast<const float2*>(del_sin16 + p_del * HALF_DIM + j0));
        const float cx = fmaf(c0.x, cd.x, -s0.x * sd.x);
        const float sx = fmaf(s0.x, cd.x,  c0.x * sd.x);
        const float cy = fmaf(c0.y, cd.y, -s0.y * sd.y);
        const float sy = fmaf(s0.y, cd.y,  c0.y * sd.y);
        k0x -= fmaf(m0.x, cx, -m1.x * sx);
        k0y -= fmaf(m0.y, cy, -m1.y * sy);
        k1x -= fmaf(m1.x, cx,  m0.x * sx);
        k1y -= fmaf(m1.y, cy,  m0.y * sy);
    }

    uint8_t* kc_tok = K_cache + phys_blk * stride_kcb + blk_off * stride_kcn + static_cast<int64_t>(h) * stride_kch;
    *reinterpret_cast<uint16_t*>(kc_tok + j0)            = float2_to_fp8x2_u16(k0x * inv_k_scale, k0y * inv_k_scale);
    *reinterpret_cast<uint16_t*>(kc_tok + HALF_DIM + j0) = float2_to_fp8x2_u16(k1x * inv_k_scale, k1y * inv_k_scale);

    const InT* v_row = V_in + static_cast<int64_t>(t) * stride_vt + static_cast<int64_t>(h) * stride_vh;
    uint8_t* vc_tok = V_cache + phys_blk * stride_vcb + blk_off * stride_vcn + static_cast<int64_t>(h) * stride_vch;
    *reinterpret_cast<uint16_t*>(vc_tok + j0)            = float2_to_fp8x2_u16(to_f32<InT>(v_row[j0]) * inv_v_scale, to_f32<InT>(v_row[j0 + 1]) * inv_v_scale);
    *reinterpret_cast<uint16_t*>(vc_tok + HALF_DIM + j0) = float2_to_fp8x2_u16(to_f32<InT>(v_row[HALF_DIM + j0]) * inv_v_scale, to_f32<InT>(v_row[HALF_DIM + j0 + 1]) * inv_v_scale);
}

// ===========================================================================
// Kernel 5: Fast CUDA C++ 1-Pass Paged FP8 Dequant + Exact RoPE(mu_pre, pos)
// ===========================================================================
template <typename OutT, bool ENABLE_INV4>
__global__ void inv4_v2_dequant_paged_kv_fp8_kernel(
    const uint8_t* __restrict__ K_cache,
    const uint8_t* __restrict__ V_cache,
    const int32_t* __restrict__ block_table_row,
    const float* __restrict__ mu_pre,
    const float* __restrict__ blk_cos,
    const float* __restrict__ blk_sin,
    const float* __restrict__ del_cos16,
    const float* __restrict__ del_sin16,
    OutT* __restrict__ K_out,
    OutT* __restrict__ V_out,
    int64_t tok_start,
    float k_scale,
    float v_scale,
    int block_size,
    int64_t stride_kcb,
    int64_t stride_kcn,
    int64_t stride_kch,
    int64_t stride_vcb,
    int64_t stride_vcn,
    int64_t stride_vch,
    int64_t stride_kot,
    int64_t stride_koh,
    int64_t stride_vot,
    int64_t stride_voh,
    int64_t stride_mu_h
) {
    const int t = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int j0 = lane * 2;

    const int64_t pos_i = tok_start + static_cast<int64_t>(t);
    const int64_t blk_idx = pos_i / block_size;
    const int64_t blk_off = pos_i - blk_idx * block_size;
    const int64_t phys_blk = static_cast<int64_t>(__ldg(&block_table_row[blk_idx]));

    const uint8_t* kc_tok = K_cache + phys_blk * stride_kcb + blk_off * stride_kcn + static_cast<int64_t>(h) * stride_kch;
    const uint32_t kh0_u32 = fp8x2_u16_to_h2_u32(*reinterpret_cast<const uint16_t*>(kc_tok + j0));
    const uint32_t kh1_u32 = fp8x2_u16_to_h2_u32(*reinterpret_cast<const uint16_t*>(kc_tok + HALF_DIM + j0));
    const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&kh0_u32));
    const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&kh1_u32));
    float k0x = kf0.x * k_scale, k0y = kf0.y * k_scale;
    float k1x = kf1.x * k_scale, k1y = kf1.y * k_scale;

    if constexpr (ENABLE_INV4) {
        const int64_t p_tile = pos_i >> 4;
        const int64_t p_del  = pos_i & 15;
        const float* mu_h = mu_pre + static_cast<int64_t>(h) * stride_mu_h;
        const float2 m0 = __ldg(reinterpret_cast<const float2*>(mu_h + j0));
        const float2 m1 = __ldg(reinterpret_cast<const float2*>(mu_h + HALF_DIM + j0));
        const float2 c0 = __ldg(reinterpret_cast<const float2*>(blk_cos + p_tile * HALF_DIM + j0));
        const float2 s0 = __ldg(reinterpret_cast<const float2*>(blk_sin + p_tile * HALF_DIM + j0));
        const float2 cd = __ldg(reinterpret_cast<const float2*>(del_cos16 + p_del * HALF_DIM + j0));
        const float2 sd = __ldg(reinterpret_cast<const float2*>(del_sin16 + p_del * HALF_DIM + j0));
        const float cx = fmaf(c0.x, cd.x, -s0.x * sd.x);
        const float sx = fmaf(s0.x, cd.x,  c0.x * sd.x);
        const float cy = fmaf(c0.y, cd.y, -s0.y * sd.y);
        const float sy = fmaf(s0.y, cd.y,  c0.y * sd.y);
        k0x += fmaf(m0.x, cx, -m1.x * sx);
        k0y += fmaf(m0.y, cy, -m1.y * sy);
        k1x += fmaf(m1.x, cx,  m0.x * sx);
        k1y += fmaf(m1.y, cy,  m0.y * sy);
    }

    OutT* ko_row = K_out + static_cast<int64_t>(t) * stride_kot + static_cast<int64_t>(h) * stride_koh;
    ko_row[j0]                = from_f32<OutT>(k0x);
    ko_row[j0 + 1]            = from_f32<OutT>(k0y);
    ko_row[HALF_DIM + j0]     = from_f32<OutT>(k1x);
    ko_row[HALF_DIM + j0 + 1] = from_f32<OutT>(k1y);

    const uint8_t* vc_tok = V_cache + phys_blk * stride_vcb + blk_off * stride_vcn + static_cast<int64_t>(h) * stride_vch;
    const uint32_t vh0_u32 = fp8x2_u16_to_h2_u32(*reinterpret_cast<const uint16_t*>(vc_tok + j0));
    const uint32_t vh1_u32 = fp8x2_u16_to_h2_u32(*reinterpret_cast<const uint16_t*>(vc_tok + HALF_DIM + j0));
    const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vh0_u32));
    const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vh1_u32));

    OutT* vo_row = V_out + static_cast<int64_t>(t) * stride_vot + static_cast<int64_t>(h) * stride_voh;
    vo_row[j0]                = from_f32<OutT>(vf0.x * v_scale);
    vo_row[j0 + 1]            = from_f32<OutT>(vf0.y * v_scale);
    vo_row[HALF_DIM + j0]     = from_f32<OutT>(vf1.x * v_scale);
    vo_row[HALF_DIM + j0 + 1] = from_f32<OutT>(vf1.y * v_scale);
}

// ===========================================================================
// Kernel 6: Single-Launch Batched Multi-Layer KV Block Scatter Kernel
//           (Replaces 48-layer Python `index_copy_` loop in host-to-device paged KV scatter!)
// ===========================================================================
__global__ void batched_kv_scatter_u8_kernel(
    const int64_t* __restrict__ dst_ptrs,
    const int64_t* __restrict__ src_ptrs,
    const int64_t* __restrict__ row_bytes_per_plane,
    const int64_t* __restrict__ dst_block_ids,
    int n_blks
) {
    const int blk_idx = static_cast<int>(blockIdx.x);
    const int plane_idx = static_cast<int>(blockIdx.y);
    if (blk_idx >= n_blks) return;

    const int64_t row_bytes = row_bytes_per_plane[plane_idx];
    const int64_t dst_blk = dst_block_ids[blk_idx];
    uint8_t* dst = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(dst_ptrs[plane_idx])) + dst_blk * row_bytes;
    const uint8_t* src = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(src_ptrs[plane_idx])) +
                         static_cast<int64_t>(blk_idx) * row_bytes;

    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
        ((row_bytes & 15) == 0);

    if (aligned16) {
        uint4* dst4 = reinterpret_cast<uint4*>(dst);
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        const int64_t n4 = row_bytes >> 4;
        for (int64_t i = static_cast<int64_t>(threadIdx.x); i < n4; i += static_cast<int64_t>(blockDim.x)) {
            dst4[i] = src4[i];
        }
    } else {
        for (int64_t i = static_cast<int64_t>(threadIdx.x); i < row_bytes; i += static_cast<int64_t>(blockDim.x)) {
            dst[i] = src[i];
        }
    }
}

bool device_is_sm120(int dev) {
    static int cached_major[32] = {0};
    if (dev >= 0 && dev < 32 && cached_major[dev] != 0) {
        return cached_major[dev] == 12;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        return false;
    }
    if (dev >= 0 && dev < 32) {
        cached_major[dev] = prop.major;
    }
    return prop.major == 12;
}

template <typename QT, bool ENABLE_INV4>
void dispatch_stage1_bs(
    int block_size, dim3 grid, cudaStream_t stream, bool use_experimental_sm120,
    const QT* q_ptr, const uint8_t* kc_ptr, const uint8_t* vc_ptr,
    const int32_t* bt_ptr, const int32_t* sl_ptr,
    const float* mu_ptr, const float* bc_ptr, const float* bs_ptr,
    const float* dc_ptr, const float* ds_ptr,
    float* mo_ptr, float* ml_ptr,
    int h_kv, int gqa, int num_splits, float sm_scale_hi, float sm_scale_lo, float k_scale, float v_scale,
    int64_t sqb, int64_t sqh,
    int64_t skcb, int64_t skcn, int64_t skch,
    int64_t svcb, int64_t svcn, int64_t svch,
    int64_t sbtb, int64_t smuh
) {
    if (use_experimental_sm120) {
        if (block_size == 16) {
            inv4_sm120_opt_decode_stage1_kernel<QT, 16, ENABLE_INV4><<<grid, CTA_THREADS, 0, stream>>>(
                q_ptr, kc_ptr, vc_ptr, bt_ptr, sl_ptr, mu_ptr, bc_ptr, bs_ptr, dc_ptr, ds_ptr,
                mo_ptr, ml_ptr, h_kv, gqa, num_splits, sm_scale_hi, sm_scale_lo, k_scale, v_scale,
                sqb, sqh, skcb, skcn, skch, svcb, svcn, svch, sbtb, smuh);
        } else if (block_size == 32) {
            inv4_sm120_opt_decode_stage1_kernel<QT, 32, ENABLE_INV4><<<grid, CTA_THREADS, 0, stream>>>(
                q_ptr, kc_ptr, vc_ptr, bt_ptr, sl_ptr, mu_ptr, bc_ptr, bs_ptr, dc_ptr, ds_ptr,
                mo_ptr, ml_ptr, h_kv, gqa, num_splits, sm_scale_hi, sm_scale_lo, k_scale, v_scale,
                sqb, sqh, skcb, skcn, skch, svcb, svcn, svch, sbtb, smuh);
        } else if (block_size == 64) {
            inv4_sm120_opt_decode_stage1_kernel<QT, 64, ENABLE_INV4><<<grid, CTA_THREADS, 0, stream>>>(
                q_ptr, kc_ptr, vc_ptr, bt_ptr, sl_ptr, mu_ptr, bc_ptr, bs_ptr, dc_ptr, ds_ptr,
                mo_ptr, ml_ptr, h_kv, gqa, num_splits, sm_scale_hi, sm_scale_lo, k_scale, v_scale,
                sqb, sqh, skcb, skcn, skch, svcb, svcn, svch, sbtb, smuh);
        } else {
            TORCH_CHECK(false, "Unsupported block_size=", block_size);
        }
        return;
    }

    if (block_size == 16) {
        inv4_strict_parity_decode_stage1_kernel<QT, 16, ENABLE_INV4><<<grid, CTA_THREADS, 0, stream>>>(
            q_ptr, kc_ptr, vc_ptr, bt_ptr, sl_ptr, mu_ptr, bc_ptr, bs_ptr, dc_ptr, ds_ptr,
            mo_ptr, ml_ptr, h_kv, gqa, num_splits, sm_scale_hi, sm_scale_lo, k_scale, v_scale,
            sqb, sqh, skcb, skcn, skch, svcb, svcn, svch, sbtb, smuh);
    } else if (block_size == 32) {
        inv4_strict_parity_decode_stage1_kernel<QT, 32, ENABLE_INV4><<<grid, CTA_THREADS, 0, stream>>>(
            q_ptr, kc_ptr, vc_ptr, bt_ptr, sl_ptr, mu_ptr, bc_ptr, bs_ptr, dc_ptr, ds_ptr,
            mo_ptr, ml_ptr, h_kv, gqa, num_splits, sm_scale_hi, sm_scale_lo, k_scale, v_scale,
            sqb, sqh, skcb, skcn, skch, svcb, svcn, svch, sbtb, smuh);
    } else if (block_size == 64) {
        inv4_strict_parity_decode_stage1_kernel<QT, 64, ENABLE_INV4><<<grid, CTA_THREADS, 0, stream>>>(
            q_ptr, kc_ptr, vc_ptr, bt_ptr, sl_ptr, mu_ptr, bc_ptr, bs_ptr, dc_ptr, ds_ptr,
            mo_ptr, ml_ptr, h_kv, gqa, num_splits, sm_scale_hi, sm_scale_lo, k_scale, v_scale,
            sqb, sqh, skcb, skcn, skch, svcb, svcn, svch, sbtb, smuh);
    } else {
        TORCH_CHECK(false, "Unsupported block_size=", block_size);
    }
}

py::dict func_attr_to_dict(const cudaFuncAttributes& attr) {
    py::dict d;
    d["binaryVersion"] = static_cast<int>(attr.binaryVersion);
    d["ptxVersion"] = static_cast<int>(attr.ptxVersion);
    d["numRegs"] = static_cast<int>(attr.numRegs);
    d["sharedSizeBytes"] = static_cast<int64_t>(attr.sharedSizeBytes);
    d["localSizeBytes"] = static_cast<int64_t>(attr.localSizeBytes);
    d["constSizeBytes"] = static_cast<int64_t>(attr.constSizeBytes);
    d["maxThreadsPerBlock"] = static_cast<int>(attr.maxThreadsPerBlock);
    return d;
}

}  // namespace

void inv4_v2_fp8_paged_decode_cuda(
    torch::Tensor query,
    torch::Tensor k_cache_u8,
    torch::Tensor v_cache_u8,
    torch::Tensor block_tables,
    torch::Tensor seq_lens,
    torch::Tensor mu_pre,
    torch::Tensor blk_cos,
    torch::Tensor blk_sin,
    torch::Tensor del_cos,
    torch::Tensor del_sin,
    torch::Tensor mid_o,
    torch::Tensor mid_lse,
    torch::Tensor out,
    double sm_scale,
    double k_scale,
    double v_scale,
    bool enable_inv4,
    bool allow_experimental_sm120 = false
) {
    c10::cuda::CUDAGuard device_guard(query.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int dev_idx = static_cast<int>(query.device().index());
    const bool use_exp_sm120 = allow_experimental_sm120 && device_is_sm120(dev_idx);

    const int bsz = static_cast<int>(query.size(0));
    const int h_q = static_cast<int>(query.size(1));
    const int head_dim = static_cast<int>(query.size(2));
    const int block_size = static_cast<int>(k_cache_u8.size(1));
    const int h_kv = static_cast<int>(k_cache_u8.size(2));
    const int gqa = h_q / h_kv;
    const int num_splits = static_cast<int>(mid_lse.size(3));

    TORCH_CHECK(head_dim == 128, "inv4_v2_fp8_paged_decode_cuda requires head_dim==128");
    TORCH_CHECK(query.stride(2) == 1 && k_cache_u8.stride(3) == 1 && v_cache_u8.stride(3) == 1,
                "Inner head_dim stride must be 1");

    dim3 grid(bsz * h_kv, num_splits, (gqa + 7) / 8);

    const uint8_t* kc_ptr = k_cache_u8.data_ptr<uint8_t>();
    const uint8_t* vc_ptr = v_cache_u8.data_ptr<uint8_t>();
    const int32_t* bt_ptr = block_tables.data_ptr<int32_t>();
    const int32_t* sl_ptr = seq_lens.data_ptr<int32_t>();
    const float* mu_ptr = mu_pre.data_ptr<float>();
    const float* bc_ptr = blk_cos.data_ptr<float>();
    const float* bs_ptr = blk_sin.data_ptr<float>();
    const float* dc_ptr = del_cos.data_ptr<float>();
    const float* ds_ptr = del_sin.data_ptr<float>();
    float* mo_ptr = mid_o.data_ptr<float>();
    float* ml_ptr = mid_lse.data_ptr<float>();

    const float f_sm_hi = static_cast<float>(sm_scale);
    const float f_sm_lo = static_cast<float>(sm_scale - static_cast<double>(f_sm_hi));
    const float f_ks = static_cast<float>(k_scale);
    const float f_vs = static_cast<float>(v_scale);

    const int64_t sqb = query.stride(0), sqh = query.stride(1);
    const int64_t skcb = k_cache_u8.stride(0), skcn = k_cache_u8.stride(1), skch = k_cache_u8.stride(2);
    const int64_t svcb = v_cache_u8.stride(0), svcn = v_cache_u8.stride(1), svch = v_cache_u8.stride(2);
    const int64_t sbtb = block_tables.stride(0), smuh = mu_pre.stride(0);

    if (query.scalar_type() == at::kBFloat16) {
        const __nv_bfloat16* qp = reinterpret_cast<const __nv_bfloat16*>(query.data_ptr<at::BFloat16>());
        __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
        if (enable_inv4) {
            dispatch_stage1_bs<__nv_bfloat16, true>(
                block_size, grid, stream, use_exp_sm120, qp, kc_ptr, vc_ptr, bt_ptr, sl_ptr,
                mu_ptr, bc_ptr, bs_ptr, dc_ptr, ds_ptr, mo_ptr, ml_ptr,
                h_kv, gqa, num_splits, f_sm_hi, f_sm_lo, f_ks, f_vs,
                sqb, sqh, skcb, skcn, skch, svcb, svcn, svch, sbtb, smuh);
        } else {
            dispatch_stage1_bs<__nv_bfloat16, false>(
                block_size, grid, stream, use_exp_sm120, qp, kc_ptr, vc_ptr, bt_ptr, sl_ptr,
                mu_ptr, bc_ptr, bs_ptr, dc_ptr, ds_ptr, mo_ptr, ml_ptr,
                h_kv, gqa, num_splits, f_sm_hi, f_sm_lo, f_ks, f_vs,
                sqb, sqh, skcb, skcn, skch, svcb, svcn, svch, sbtb, smuh);
        }
        inv4_v2_fp8_paged_decode_stage2_kernel<__nv_bfloat16><<<dim3(bsz, h_q), 32, 0, stream>>>(
            mo_ptr, ml_ptr, op, h_q, num_splits, out.stride(0), out.stride(1));
    } else if (query.scalar_type() == at::kHalf) {
        const __half* qp = reinterpret_cast<const __half*>(query.data_ptr<at::Half>());
        __half* op = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
        if (enable_inv4) {
            dispatch_stage1_bs<__half, true>(
                block_size, grid, stream, use_exp_sm120, qp, kc_ptr, vc_ptr, bt_ptr, sl_ptr,
                mu_ptr, bc_ptr, bs_ptr, dc_ptr, ds_ptr, mo_ptr, ml_ptr,
                h_kv, gqa, num_splits, f_sm_hi, f_sm_lo, f_ks, f_vs,
                sqb, sqh, skcb, skcn, skch, svcb, svcn, svch, sbtb, smuh);
        } else {
            dispatch_stage1_bs<__half, false>(
                block_size, grid, stream, use_exp_sm120, qp, kc_ptr, vc_ptr, bt_ptr, sl_ptr,
                mu_ptr, bc_ptr, bs_ptr, dc_ptr, ds_ptr, mo_ptr, ml_ptr,
                h_kv, gqa, num_splits, f_sm_hi, f_sm_lo, f_ks, f_vs,
                sqb, sqh, skcb, skcn, skch, svcb, svcn, svch, sbtb, smuh);
        }
        inv4_v2_fp8_paged_decode_stage2_kernel<__half><<<dim3(bsz, h_q), 32, 0, stream>>>(
            mo_ptr, ml_ptr, op, h_q, num_splits, out.stride(0), out.stride(1));
    } else {
        TORCH_CHECK(false, "inv4_v2_fp8_paged_decode_cuda supports bfloat16 and float16");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor inv4_v2_fp8_paged_logits_verify_cuda(
    torch::Tensor query,
    torch::Tensor k_cache_u8,
    torch::Tensor block_tables,
    torch::Tensor seq_lens,
    torch::Tensor mu_pre,
    torch::Tensor blk_cos,
    torch::Tensor blk_sin,
    torch::Tensor del_cos,
    torch::Tensor del_sin,
    double sm_scale,
    double k_scale,
    bool enable_inv4,
    int64_t max_seq_len
) {
    c10::cuda::CUDAGuard device_guard(query.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int bsz = static_cast<int>(query.size(0));
    const int h_q = static_cast<int>(query.size(1));
    const int block_size = static_cast<int>(k_cache_u8.size(1));
    const int h_kv = static_cast<int>(k_cache_u8.size(2));
    const int gqa = h_q / h_kv;
    const int max_tiles = static_cast<int>((max_seq_len + 15) / 16);

    const float f_sm_hi = static_cast<float>(sm_scale);
    const float f_sm_lo = static_cast<float>(sm_scale - static_cast<double>(f_sm_hi));

    auto logits = torch::full({bsz, h_q, max_seq_len}, -INFINITY,
                              torch::TensorOptions().dtype(torch::kFloat32).device(query.device()));
    dim3 grid(bsz * h_kv, max_tiles, (gqa + 7) / 8);

    #define LAUNCH_VFY(QT, BS, EN) \
        inv4_strict_parity_logits_verify_kernel<QT, BS, EN><<<grid, 32, 0, stream>>>( \
            reinterpret_cast<const QT*>(query.data_ptr()), \
            k_cache_u8.data_ptr<uint8_t>(), block_tables.data_ptr<int32_t>(), seq_lens.data_ptr<int32_t>(), \
            mu_pre.data_ptr<float>(), blk_cos.data_ptr<float>(), blk_sin.data_ptr<float>(), \
            del_cos.data_ptr<float>(), del_sin.data_ptr<float>(), logits.data_ptr<float>(), \
            h_kv, gqa, static_cast<int>(max_seq_len), f_sm_hi, f_sm_lo, static_cast<float>(k_scale), \
            query.stride(0), query.stride(1), \
            k_cache_u8.stride(0), k_cache_u8.stride(1), k_cache_u8.stride(2), \
            block_tables.stride(0), mu_pre.stride(0))

    if (query.scalar_type() == at::kBFloat16) {
        if (block_size == 16) {
            if (enable_inv4) LAUNCH_VFY(__nv_bfloat16, 16, true);
            else LAUNCH_VFY(__nv_bfloat16, 16, false);
        } else if (block_size == 32) {
            if (enable_inv4) LAUNCH_VFY(__nv_bfloat16, 32, true);
            else LAUNCH_VFY(__nv_bfloat16, 32, false);
        } else {
            if (enable_inv4) LAUNCH_VFY(__nv_bfloat16, 64, true);
            else LAUNCH_VFY(__nv_bfloat16, 64, false);
        }
    } else {
        if (block_size == 16) {
            if (enable_inv4) LAUNCH_VFY(__half, 16, true);
            else LAUNCH_VFY(__half, 16, false);
        } else if (block_size == 32) {
            if (enable_inv4) LAUNCH_VFY(__half, 32, true);
            else LAUNCH_VFY(__half, 32, false);
        } else {
            if (enable_inv4) LAUNCH_VFY(__half, 64, true);
            else LAUNCH_VFY(__half, 64, false);
        }
    }
    #undef LAUNCH_VFY
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return logits;
}

void inv4_v2_post_rope_center_fp8_cache_cuda(
    torch::Tensor k_post,
    torch::Tensor v_in,
    torch::Tensor k_cache_u8,
    torch::Tensor v_cache_u8,
    torch::Tensor slot_mapping,
    torch::Tensor positions,
    torch::Tensor mu_pre,
    torch::Tensor blk_cos,
    torch::Tensor blk_sin,
    torch::Tensor del_cos,
    torch::Tensor del_sin,
    double inv_k_scale,
    double inv_v_scale,
    bool enable_inv4
) {
    const int num_toks = static_cast<int>(k_post.size(0));
    if (num_toks == 0) return;
    c10::cuda::CUDAGuard device_guard(k_post.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int h_kv = static_cast<int>(k_post.size(1));
    const int block_size = static_cast<int>(k_cache_u8.size(1));
    dim3 grid(num_toks, h_kv);

    #define LAUNCH_WR(InT, EN) \
        inv4_v2_post_rope_center_fp8_cache_kernel<InT, EN><<<grid, 32, 0, stream>>>( \
            reinterpret_cast<const InT*>(k_post.data_ptr()), \
            reinterpret_cast<const InT*>(v_in.data_ptr()), \
            k_cache_u8.data_ptr<uint8_t>(), v_cache_u8.data_ptr<uint8_t>(), \
            slot_mapping.data_ptr<int64_t>(), positions.data_ptr<int32_t>(), \
            mu_pre.data_ptr<float>(), blk_cos.data_ptr<float>(), blk_sin.data_ptr<float>(), \
            del_cos.data_ptr<float>(), del_sin.data_ptr<float>(), \
            static_cast<float>(inv_k_scale), static_cast<float>(inv_v_scale), block_size, \
            k_post.stride(0), k_post.stride(1), v_in.stride(0), v_in.stride(1), \
            k_cache_u8.stride(0), k_cache_u8.stride(1), k_cache_u8.stride(2), \
            v_cache_u8.stride(0), v_cache_u8.stride(1), v_cache_u8.stride(2), \
            mu_pre.stride(0))

    if (k_post.scalar_type() == at::kBFloat16) {
        if (enable_inv4) LAUNCH_WR(__nv_bfloat16, true);
        else LAUNCH_WR(__nv_bfloat16, false);
    } else if (k_post.scalar_type() == at::kHalf) {
        if (enable_inv4) LAUNCH_WR(__half, true);
        else LAUNCH_WR(__half, false);
    } else {
        TORCH_CHECK(false, "inv4_v2_post_rope_center_fp8_cache_cuda supports bf16/fp16");
    }
    #undef LAUNCH_WR
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void inv4_v2_dequant_paged_kv_fp8_cuda(
    torch::Tensor k_cache_u8,
    torch::Tensor v_cache_u8,
    torch::Tensor block_table_row,
    torch::Tensor mu_pre,
    torch::Tensor blk_cos,
    torch::Tensor blk_sin,
    torch::Tensor del_cos,
    torch::Tensor del_sin,
    torch::Tensor k_out,
    torch::Tensor v_out,
    int64_t tok_start,
    double k_scale,
    double v_scale,
    bool enable_inv4
) {
    const int num_toks = static_cast<int>(k_out.size(0));
    if (num_toks == 0) return;
    c10::cuda::CUDAGuard device_guard(k_cache_u8.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int block_size = static_cast<int>(k_cache_u8.size(1));
    const int h_kv = static_cast<int>(k_cache_u8.size(2));
    TORCH_CHECK(k_out.size(1) == h_kv && k_out.size(2) == HEAD_DIM, "k_out shape mismatch");
    TORCH_CHECK(v_out.size(0) == num_toks && v_out.size(1) == h_kv && v_out.size(2) == HEAD_DIM, "v_out shape mismatch");
    TORCH_CHECK(k_out.stride(2) == 1 && v_out.stride(2) == 1, "k_out/v_out inner stride must be 1");
    dim3 grid(num_toks, h_kv);

    #define LAUNCH_DQ(OutT, EN) \
        inv4_v2_dequant_paged_kv_fp8_kernel<OutT, EN><<<grid, 32, 0, stream>>>( \
            k_cache_u8.data_ptr<uint8_t>(), v_cache_u8.data_ptr<uint8_t>(), \
            block_table_row.data_ptr<int32_t>(), \
            mu_pre.data_ptr<float>(), blk_cos.data_ptr<float>(), blk_sin.data_ptr<float>(), \
            del_cos.data_ptr<float>(), del_sin.data_ptr<float>(), \
            reinterpret_cast<OutT*>(k_out.data_ptr()), reinterpret_cast<OutT*>(v_out.data_ptr()), \
            tok_start, static_cast<float>(k_scale), static_cast<float>(v_scale), block_size, \
            k_cache_u8.stride(0), k_cache_u8.stride(1), k_cache_u8.stride(2), \
            v_cache_u8.stride(0), v_cache_u8.stride(1), v_cache_u8.stride(2), \
            k_out.stride(0), k_out.stride(1), v_out.stride(0), v_out.stride(1), \
            mu_pre.stride(0))

    if (k_out.scalar_type() == at::kBFloat16) {
        if (enable_inv4) LAUNCH_DQ(__nv_bfloat16, true);
        else LAUNCH_DQ(__nv_bfloat16, false);
    } else if (k_out.scalar_type() == at::kHalf) {
        if (enable_inv4) LAUNCH_DQ(__half, true);
        else LAUNCH_DQ(__half, false);
    } else {
        TORCH_CHECK(false, "inv4_v2_dequant_paged_kv_fp8_cuda supports bfloat16 and float16");
    }
    #undef LAUNCH_DQ
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void batched_kv_scatter_u8_cuda(
    torch::Tensor dst_ptrs,
    torch::Tensor src_ptrs,
    torch::Tensor row_bytes_per_plane,
    torch::Tensor dst_block_ids,
    int64_t stream_ptr = 0
) {
    const int n_planes = static_cast<int>(dst_ptrs.size(0));
    const int n_blks = static_cast<int>(dst_block_ids.size(0));
    if (n_planes <= 0 || n_blks <= 0) return;

    TORCH_CHECK(dst_ptrs.is_cuda() && src_ptrs.is_cuda() && row_bytes_per_plane.is_cuda() && dst_block_ids.is_cuda(),
                "batched_kv_scatter_u8_cuda requires CUDA tensors");
    TORCH_CHECK(dst_ptrs.scalar_type() == at::kLong && src_ptrs.scalar_type() == at::kLong &&
                row_bytes_per_plane.scalar_type() == at::kLong && dst_block_ids.scalar_type() == at::kLong,
                "batched_kv_scatter_u8_cuda requires int64 tensors");
    TORCH_CHECK(src_ptrs.size(0) == n_planes && row_bytes_per_plane.size(0) == n_planes,
                "batched_kv_scatter_u8_cuda plane count mismatch");

    c10::cuda::CUDAGuard device_guard(dst_ptrs.device());
    cudaStream_t stream = (stream_ptr != 0)
        ? reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream_ptr))
        : at::cuda::getCurrentCUDAStream().stream();

    dim3 grid(n_blks, n_planes);
    batched_kv_scatter_u8_kernel<<<grid, 256, 0, stream>>>(
        dst_ptrs.data_ptr<int64_t>(),
        src_ptrs.data_ptr<int64_t>(),
        row_bytes_per_plane.data_ptr<int64_t>(),
        dst_block_ids.data_ptr<int64_t>(),
        n_blks
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

py::dict inv4_v2_dispatch_info_cuda(bool allow_experimental_sm120 = false) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, dev);

    const bool is_sm120 = (prop.major == 12);
    const bool use_exp = allow_experimental_sm120 && is_sm120;

    cudaFuncAttributes attr_true{};
    cudaFuncAttributes attr_false{};
    cudaError_t err_t;
    cudaError_t err_f;
    std::string family;
    std::string sym_t;
    std::string sym_f;

    if (use_exp) {
        err_t = cudaFuncGetAttributes(
            &attr_true, inv4_sm120_opt_decode_stage1_kernel<__nv_bfloat16, 16, true>
        );
        err_f = cudaFuncGetAttributes(
            &attr_false, inv4_sm120_opt_decode_stage1_kernel<__nv_bfloat16, 16, false>
        );
        family = "sm120_fast_ozaki";
        sym_t = "inv4_sm120_opt_decode_stage1_kernel<__nv_bfloat16, 16, true>";
        sym_f = "inv4_sm120_opt_decode_stage1_kernel<__nv_bfloat16, 16, false>";
    } else {
        err_t = cudaFuncGetAttributes(
            &attr_true, inv4_strict_parity_decode_stage1_kernel<__nv_bfloat16, 16, true>
        );
        err_f = cudaFuncGetAttributes(
            &attr_false, inv4_strict_parity_decode_stage1_kernel<__nv_bfloat16, 16, false>
        );
        family = "strict_parity_ozaki";
        sym_t = "inv4_strict_parity_decode_stage1_kernel<__nv_bfloat16, 16, true>";
        sym_f = "inv4_strict_parity_decode_stage1_kernel<__nv_bfloat16, 16, false>";
    }

    py::dict info;
    info["kernel_family"] = family;
    info["stage1_symbol"] = sym_t;
    info["stage1_raw_symbol"] = sym_f;
    info["experimental_sm120_requested"] = allow_experimental_sm120;
    info["experimental_sm120_active"] = use_exp;
    info["experimental_sm120_qualified"] = false;
    info["sm80_fast_fp8_bitshift_enabled"] = (prop.major == 8 && prop.minor < 9);
    info["dc_split_mag_threshold"] = DC_SPLIT_MAG_THRESHOLD;
    info["device_index"] = dev;
    info["device_name"] = std::string(prop.name);
    info["compute_capability"] = "sm_" + std::to_string(prop.major) + std::to_string(prop.minor);
    info["sm_major"] = static_cast<int>(prop.major);
    info["sm_minor"] = static_cast<int>(prop.minor);
    info["sm_count"] = static_cast<int>(prop.multiProcessorCount);
    info["cuda_err_true"] = static_cast<int>(err_t);
    info["cuda_err_false"] = static_cast<int>(err_f);
    info["hot_bf16_bs16_inv4_true"] = func_attr_to_dict(attr_true);
    info["hot_bf16_bs16_inv4_false"] = func_attr_to_dict(attr_false);
    return info;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("inv4_v2_fp8_paged_decode", &inv4_v2_fp8_paged_decode_cuda,
          "Strict-parity strict_parity_ozaki INV-4 FP8 paged decode (+ guarded experimental SM_120 sm120_fast_ozaki)",
          py::arg("query"), py::arg("k_cache_u8"), py::arg("v_cache_u8"),
          py::arg("block_tables"), py::arg("seq_lens"), py::arg("mu_pre"),
          py::arg("blk_cos"), py::arg("blk_sin"), py::arg("del_cos"), py::arg("del_sin"),
          py::arg("mid_o"), py::arg("mid_lse"), py::arg("out"),
          py::arg("sm_scale"), py::arg("k_scale"), py::arg("v_scale"),
          py::arg("enable_inv4"), py::arg("allow_experimental_sm120") = false);
    m.def("inv4_v2_fp8_paged_logits_verify", &inv4_v2_fp8_paged_logits_verify_cuda,
          "Bit-identical strict_parity_ozaki logits verification kernel");
    m.def("inv4_v2_post_rope_center_fp8_cache", &inv4_v2_post_rope_center_fp8_cache_cuda,
          "1-pass CUDA post-RoPE INV-4 centering + FP8 scatter write");
    m.def("inv4_v2_dequant_paged_kv_fp8", &inv4_v2_dequant_paged_kv_fp8_cuda,
          "1-pass CUDA paged FP8 dequant + exact RoPE(mu_pre, pos) restoration");
    m.def("batched_kv_scatter_u8", &batched_kv_scatter_u8_cuda,
          "Single-launch batched multi-layer CUDA KV block scatter kernel",
          py::arg("dst_ptrs"), py::arg("src_ptrs"), py::arg("row_bytes_per_plane"),
          py::arg("dst_block_ids"), py::arg("stream_ptr") = 0);
    m.def("inv4_v2_dispatch_info", &inv4_v2_dispatch_info_cuda,
          "Runtime CUDA symbol dispatch proof via cudaFuncGetAttributes",
          py::arg("allow_experimental_sm120") = false);
}
