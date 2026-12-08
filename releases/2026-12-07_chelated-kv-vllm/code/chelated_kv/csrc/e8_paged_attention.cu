// USA Nexus Super Intelligence (XSI) vLLM V1 PagedAttention CUDA Kernels (v4 — Paged MMA v6 + 2KB SMEM D4 + Fused FWHT128 + CUDA APC Dequant):
//   1. mma_v6_paged_stage1_kernel + e8_paged_attention_stage2_kernel:
//        - Tensor-Core mma.sync.aligned.m16n8k16 PagedAttention for HEAD_DIM=128 (0 B spills!).
//        - Supports BOTH Voronoi-E8 (1.0 MiB L2 LUT + 4 KB SMEM Q2) AND Voronoi-D4 (2.0 KB SMEM + 128 B Q2, ZERO L2 gathers!).
//        - Exact FP32 per-page deterministic James-Stein `page_mu_k_rot` via dual-half-warp parallel dot product
//          (handles Qwen2.5 +/-414 DC outliers with zero FP16 overflow and zero register spills!).
//        - Fused 128-point CTA Butterfly FWHT Q-rotation (Stage 1) & Out un-rotation (Stage 2) via `sign_vec`
//          (eliminates per-layer Python `q @ R` and `o @ R.T` GEMMs!).
//        - Strict int64_t paged block_tables addressing up to 1M+ tokens, CUDAGraph-safe, per-seq `start_offsets`,
//          `logits_soft_cap`, and `sliding_window`.
//   2. e8_paged_attention_stage1_kernel (Upgraded FP32-dot SIMT fallback):
//        - HEAD_DIM in {64, 128, 256}, FP32 dot8 accumulation (<= 1e-6 parity vs FP32 reference).
//   3. dequant_paged_kv_flat_slab_cuda:
//        - Zero-Python-loop fused CUDA paged dequantization (E8 & D4) -> BF16/FP16/FP32 with fused inverse FWHT128,
//          `page_mu_k_rot` / global `mu_k`, and zero-sync BF16 BOS sink overlay for ultra-fast multi-turn APC prefix hits!
//   4. reshape_and_cache_e8_flat_slab_cuda (v4):
//        - E8 T2-S2 pure-FP16 half2 SMEM-broadcast Stage-2 encoder (4.5 KB SMEM, 0 B spills).
//        - D4 fused 16-entry SMEM Stage-2 encoder (2 KB / 128 B SMEM, joint MMSE s*).
//        - Optional fused FWHT128 + decode/prefill `page_mu_k_rot` handling in ONE kernel launch!

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <math_constants.h>
#include <cstdint>
#include <cmath>

namespace {

constexpr int THREADS_PER_CTA = 256;

// ---------------------------------------------------------------------------
// Warp Reduction & PTX Helpers
// ---------------------------------------------------------------------------
template <int WIDTH>
__device__ __forceinline__ float warp_reduce_sum_w(float v, unsigned mask) {
    if constexpr (WIDTH >= 32) v += __shfl_xor_sync(mask, v, 16, 32);
    if constexpr (WIDTH >= 16) v += __shfl_xor_sync(mask, v, 8, WIDTH);
    if constexpr (WIDTH >= 8)  v += __shfl_xor_sync(mask, v, 4, WIDTH);
    if constexpr (WIDTH >= 4)  v += __shfl_xor_sync(mask, v, 2, WIDTH);
    if constexpr (WIDTH >= 2)  v += __shfl_xor_sync(mask, v, 1, WIDTH);
    return v;
}

template <int WIDTH>
__device__ __forceinline__ float warp_reduce_max_w(float v, unsigned mask) {
    if constexpr (WIDTH >= 32) v = fmaxf(v, __shfl_xor_sync(mask, v, 16, 32));
    if constexpr (WIDTH >= 16) v = fmaxf(v, __shfl_xor_sync(mask, v, 8, WIDTH));
    if constexpr (WIDTH >= 8)  v = fmaxf(v, __shfl_xor_sync(mask, v, 4, WIDTH));
    if constexpr (WIDTH >= 4)  v = fmaxf(v, __shfl_xor_sync(mask, v, 2, WIDTH));
    if constexpr (WIDTH >= 2)  v = fmaxf(v, __shfl_xor_sync(mask, v, 1, WIDTH));
    return v;
}

template <int WIDTH>
__device__ __forceinline__ unsigned lane_group_mask(int lane_in_warp) {
    if constexpr (WIDTH == 32) {
        return 0xffffffffu;
    } else if constexpr (WIDTH == 16) {
        return (lane_in_warp & 16) ? 0xffff0000u : 0x0000ffffu;
    } else {
        const int shift = lane_in_warp & ~7;
        return 0xffu << shift;
    }
}

__device__ __forceinline__ float dot8_f32(const float* __restrict__ qf, const __half2 kh[4]) {
    const float2 k0 = __half22float2(kh[0]);
    const float2 k1 = __half22float2(kh[1]);
    const float2 k2 = __half22float2(kh[2]);
    const float2 k3 = __half22float2(kh[3]);
    float d = qf[0] * k0.x;
    d = fmaf(qf[1], k0.y, d);
    d = fmaf(qf[2], k1.x, d);
    d = fmaf(qf[3], k1.y, d);
    d = fmaf(qf[4], k2.x, d);
    d = fmaf(qf[5], k2.y, d);
    d = fmaf(qf[6], k3.x, d);
    d = fmaf(qf[7], k3.y, d);
    return d;
}

__device__ __forceinline__ void atomic_max_pos_float(float* addr, float val) {
    if (val <= 0.0f) return;
    unsigned int* uaddr = reinterpret_cast<unsigned int*>(addr);
    unsigned int uval = __float_as_uint(val);
    atomicMax(uaddr, uval);
}

template <typename T>
__device__ __forceinline__ float to_float(T v);

template <>
__device__ __forceinline__ float to_float<float>(float v) { return v; }

template <>
__device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }

template <>
__device__ __forceinline__ float to_float<__half>(__half v) { return __half2float(v); }

template <typename T>
__device__ __forceinline__ T from_float(float v);

template <>
__device__ __forceinline__ float from_float<float>(float v) { return v; }

template <>
__device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

template <>
__device__ __forceinline__ __half from_float<__half>(float v) { return __float2half_rn(v); }

// PTX SM_80+ Tensor-Core MMA helpers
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
#if __CUDA_ARCH__ >= 750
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
#if __CUDA_ARCH__ >= 750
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
#if __CUDA_ARCH__ >= 750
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
#if __CUDA_ARCH__ >= 800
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

// Unconditional-barrier 128-point normalized FWHT safe for BOTH 128-thread (4W) and 256-thread (8W) CTAs
__device__ __forceinline__ float fwht128_cta_safe(float v, int tid, float* s_buf) {
    if (tid < 128) {
        #pragma unroll
        for (int stride = 1; stride < 32; stride <<= 1) {
            float other = __shfl_xor_sync(0xffffffffu, v, stride);
            v = (tid & stride) ? (other - v) : (v + other);
        }
        s_buf[tid] = v;
    }
    __syncthreads();
    if (tid < 128) {
        float other = s_buf[tid ^ 32];
        v = (tid & 32) ? (other - v) : (v + other);
    }
    __syncthreads();
    if (tid < 128) {
        s_buf[tid] = v;
    }
    __syncthreads();
    if (tid < 128) {
        float other = s_buf[tid ^ 64];
        v = (tid & 64) ? (other - v) : (v + other);
        v *= 0.08838834764831845f; // 1 / sqrt(128)
    }
    return v;
}

inline int block_size_to_shift(int block_size) {
    if (block_size == 16) return 4;
    if (block_size == 32) return 5;
    if (block_size == 64) return 6;
    TORCH_CHECK(false, "Unsupported block_size=", block_size, " (supported: 16, 32, 64)");
    return 4;
}

inline bool is_block_strided_contiguous(const torch::Tensor& t) {
    if (t.is_contiguous()) return true;
    const int nd = t.dim();
    if (nd <= 1) return false;
    int64_t expected_stride = 1;
    for (int d = nd - 1; d >= 1; --d) {
        if (t.size(d) > 1 && t.stride(d) != expected_stride) {
            return false;
        }
        expected_stride *= t.size(d);
    }
    return t.stride(0) >= expected_stride;
}

inline bool is_packed_scale_rmask_pair(
    const torch::Tensor& scale,
    const c10::optional<torch::Tensor>& rmask_opt
) {
    if (!rmask_opt.has_value() || !rmask_opt->defined()) return false;
    const torch::Tensor& rmask = *rmask_opt;
    if (!scale.is_cuda() || !rmask.is_cuda()) return false;
    if (scale.dim() != 3 || rmask.dim() != 3) return false;
    if (scale.scalar_type() != torch::kFloat16 || rmask.element_size() != 2) return false;
    if (scale.sizes() != rmask.sizes()) return false;
    const int64_t h_kv = scale.size(2);
    if (scale.stride(2) != 2 || rmask.stride(2) != 2) return false;
    if (scale.size(1) > 1 && (scale.stride(1) != 2 * h_kv || rmask.stride(1) != 2 * h_kv)) return false;
    if (scale.stride(0) != rmask.stride(0)) return false;
    return reinterpret_cast<const uint8_t*>(rmask.data_ptr()) ==
           reinterpret_cast<const uint8_t*>(scale.data_ptr()) + 2;
}

inline void maybe_pin_lut_in_l2(const torch::Tensor& LUT_Q4_H2, int device_idx, cudaStream_t cur_stream) {
#if CUDART_VERSION >= 11000
    static thread_local const void* last_pinned_lut = nullptr;
    static thread_local cudaStream_t last_pinned_stream = nullptr;
    static thread_local int last_pinned_dev = -1;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    bool is_capturing = (cudaStreamIsCapturing(cur_stream, &cap_status) == cudaSuccess &&
                         cap_status != cudaStreamCaptureStatusNone);
    const void* lut_ptr = LUT_Q4_H2.data_ptr();
    if (!is_capturing && (lut_ptr != last_pinned_lut || cur_stream != last_pinned_stream || device_idx != last_pinned_dev)) {
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, device_idx) == cudaSuccess &&
            prop.persistingL2CacheMaxSize >= (2 * 1024 * 1024)) {
            cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 2 * 1024 * 1024);
            cudaStreamAttrValue attr{};
            attr.accessPolicyWindow.base_ptr  = const_cast<void*>(lut_ptr);
            attr.accessPolicyWindow.num_bytes = 1024 * 1024;
            attr.accessPolicyWindow.hitRatio  = 1.0f;
            attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
            attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
            cudaStreamSetAttribute(cur_stream, cudaStreamAttributeAccessPolicyWindow, &attr);
            last_pinned_lut = lut_ptr;
            last_pinned_stream = cur_stream;
            last_pinned_dev = device_idx;
        }
    }
#endif
}

// ===========================================================================
// Kernel 1: Paged MMA v6 Tensor-Core Stage 1 (HEAD_DIM=128, E8 & 2KB SMEM D4)
//   - 8W (256 threads) for G_ACT <= 8, 4W (128 threads) for G_ACT in 9..16
//   - Zero __syncthreads() in main L loop, XOR-swizzled SMEM, 0 B spills
//   - Exact FP32 dual-half-warp page_mu_k_rot dot product (0 FP16 overflow!)
//   - Optional fused FWHT128 Q-rotation via sign_vec
// ===========================================================================
template <
    int NUM_WARPS,
    bool ROW1_ACTIVE,
    bool IS_D4,
    bool HAS_K_RAD,
    bool HAS_V_RAD,
    bool HAS_K_RES,
    bool HAS_V_RES
>
__global__ void
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__launch_bounds__(NUM_WARPS * 32, (NUM_WARPS <= 4 ? 2 : 1))
#else
__launch_bounds__(NUM_WARPS * 32, 2)
#endif
mma_v6_paged_stage1_kernel(
    const float* __restrict__ Q,                // [B, H_kv, G_ACT, 128]
    const float* __restrict__ Q_bias,           // [B, H_kv, G_ACT]
    const uint8_t* __restrict__ K_code_bytes,
    const uint8_t* __restrict__ K_scale_bytes,  // fp16 scale if !HAS_K_RAD, packed uint32 (fp16|uint16) if HAS_K_RAD
    const uint8_t* __restrict__ K_res2_bytes,
    const uint8_t* __restrict__ V_code_bytes,
    const uint8_t* __restrict__ V_scale_bytes,  // fp16 scale if !HAS_V_RAD, packed uint32 (fp16|uint16) if HAS_V_RAD
    const uint8_t* __restrict__ V_res2_bytes,
    const uint8_t* __restrict__ Page_mu_k_bytes,// optional [num_blocks, H_kv, 128] fp16
    const float* __restrict__ static_pre_rope_mu_k, // optional [H_kv, 128] fp32 (0-byte per-page mode)
    const float* __restrict__ rope_inv_freq,    // optional [64] fp32 RoPE inv_freq
    int64_t blk_stride,
    const int32_t* __restrict__ block_tables,   // [B, max_num_blocks_per_seq]
    const int32_t* __restrict__ context_lens,   // [B]
    const int32_t* __restrict__ start_offsets,  // optional [B]
    const int32_t* __restrict__ block_sink_slot,// optional [num_blocks] for fused BOS-sink skip
    const int32_t* __restrict__ block_sink_len, // optional [num_blocks] for fused BOS-sink skip
    int n_sinks,
    int num_blocks_cap,
    const void* __restrict__ LUT_BASE,          // uint4[65536] for E8, uint2[256] for D4
    const void* __restrict__ LUT_Q2_BASE,       // uint4[256] for E8, uint2[16] for D4
    const float* __restrict__ sign_vec,         // optional [128] +/-1 for fused FWHT128
    float* __restrict__ Mid_O,                  // [B, H_kv, num_splits, G_ACT, 128]
    float* __restrict__ Mid_LSE,                // [B, H_kv, num_splits, G_ACT]
    int G_ACT,
    int H_kv,
    int max_num_blocks_per_seq,
    int block_size_shift,
    int64_t block_size_mask,
    int num_splits,
    float sm_scale,
    float r_lo_k,
    float r_ratio_k,
    float r_lo_v,
    float r_ratio_v,
    float res_scale_k,
    float res_scale_v,
    float logits_soft_cap,
    int64_t sliding_window,
    int64_t scalar_start_offset
) {
    constexpr int CTA_THREADS = NUM_WARPS * 32;
    constexpr int BLOCKS_PER_TOK = 16;
    constexpr bool ANY_E8_RES = (!IS_D4) && (HAS_K_RES || HAS_V_RES);
    constexpr bool ANY_D4_RES = IS_D4 && (HAS_K_RES || HAS_V_RES);

    const int64_t bh = static_cast<int64_t>(blockIdx.x);
    const int64_t split_id = static_cast<int64_t>(blockIdx.y);
    const int64_t h_kv_64 = static_cast<int64_t>(H_kv);
    const int64_t b = bh / h_kv_64;
    const int64_t h = bh % h_kv_64;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int64_t seq_len = static_cast<int64_t>(context_lens[b]);
    const int64_t num_splits_64 = static_cast<int64_t>(num_splits);
    const int64_t mid_split_base = (bh * num_splits_64 + split_id) * static_cast<int64_t>(G_ACT);

    int64_t seq_start_off = (start_offsets != nullptr)
        ? static_cast<int64_t>(start_offsets[b])
        : scalar_start_offset;
    if (block_sink_slot != nullptr && block_sink_len != nullptr && n_sinks > 0 && seq_len > 0) {
        const int32_t* bt_b = block_tables + b * static_cast<int64_t>(max_num_blocks_per_seq);
        int64_t pblk0 = static_cast<int64_t>(__ldg(&bt_b[0]));
        if (pblk0 < 0) pblk0 = 0;
        if (pblk0 >= num_blocks_cap) pblk0 = num_blocks_cap - 1;
        const int32_t s_slot = __ldg(&block_sink_slot[pblk0]);
        const int32_t s_len  = __ldg(&block_sink_len[pblk0]);
        const int64_t needed = (seq_len < n_sinks) ? seq_len : static_cast<int64_t>(n_sinks);
        seq_start_off = (s_slot >= 0 && static_cast<int64_t>(s_len) >= needed) ? needed : 0;
    }
    int64_t seq_begin = (seq_start_off > 0) ? seq_start_off : 0;
    if (sliding_window > 0 && seq_len > sliding_window) {
        const int64_t win_begin = seq_len - sliding_window;
        if (win_begin > seq_begin) seq_begin = win_begin;
    }
    const int64_t active_len = (seq_len > seq_begin) ? (seq_len - seq_begin) : 0;
    const int64_t toks_per_split = (active_len + num_splits_64 - 1) / num_splits_64;
    const int64_t t_start = seq_begin + split_id * toks_per_split;
    const int64_t t_end = (t_start + toks_per_split < seq_len) ? (t_start + toks_per_split) : seq_len;

    if (active_len <= 0 || t_start >= t_end) {
        if (tid < G_ACT) {
            Mid_LSE[mid_split_base + tid] = -CUDART_INF_F;
        }
        for (int g = 0; g < G_ACT; ++g) {
            if (tid < 128) {
                Mid_O[(mid_split_base + g) * 128LL + tid] = 0.0f;
            }
        }
        return;
    }

    // Shared memory layout (all <= 43 KB static SMEM -> 2 CTAs/SM on L4 SM_89!)
    __shared__ __align__(16) uint4 smem_q_u4[16][16];           // 4 KB
    __shared__ __align__(16) uint4 smem_kv_u4[NUM_WARPS][16][16]; // 16 KB (4W) or 32 KB (8W)
    __shared__ float smem_qbias[16];                            // 64 B
    __shared__ float smem_ks[NUM_WARPS][16];                    // 256/512 B
    __shared__ float smem_vs[NUM_WARPS][16];                    // 256/512 B
    __shared__ float smem_pmu[NUM_WARPS][2][16];                // 512/1024 B
    __shared__ __align__(16) uint2 smem_d4[IS_D4 ? 256 : 1];    // 2 KB (IS_D4)
    __shared__ __align__(16) uint2 smem_d4_q2[ANY_D4_RES ? 16 : 1]; // 128 B
    __shared__ __align__(16) uint4 smem_q2[ANY_E8_RES ? 256 : 1];   // 4 KB

    // 1. Load Q into XOR-swizzled FP16 SMEM (aliasing smem_kv_u4 as scratch for FWHT128!)
    const int64_t q_base = bh * static_cast<int64_t>(G_ACT) * 128LL;
    if (sign_vec != nullptr) {
        float* s_fwht = reinterpret_cast<float*>(smem_kv_u4);
        __half* s_qrow_h = reinterpret_cast<__half*>(s_fwht + 128);
        for (int g = 0; g < 16; ++g) {
            if (g < G_ACT) {
                float qv = (tid < 128) ? (Q[q_base + static_cast<int64_t>(g) * 128LL + tid] * sign_vec[tid]) : 0.0f;
                float qr = fwht128_cta_safe(qv, tid, s_fwht);
                if (tid < 128) s_qrow_h[tid] = __float2half_rn(qr);
                __syncthreads();
                if (tid < 16) {
                    smem_q_u4[g][tid ^ g] = reinterpret_cast<const uint4*>(s_qrow_h)[tid];
                }
            } else {
                if (tid < 16) {
                    smem_q_u4[g][tid ^ g] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();
        }
    } else {
        for (int idx = tid; idx < 16 * 16; idx += CTA_THREADS) {
            const int g = idx >> 4;
            const int m = idx & 15;
            uint4 u = make_uint4(0u, 0u, 0u, 0u);
            if (g < G_ACT) {
                const float* qp = Q + q_base + static_cast<int64_t>(g) * 128LL + m * 8;
                __half2* h2 = reinterpret_cast<__half2*>(&u);
                h2[0] = __floats2half2_rn(qp[0], qp[1]);
                h2[1] = __floats2half2_rn(qp[2], qp[3]);
                h2[2] = __floats2half2_rn(qp[4], qp[5]);
                h2[3] = __floats2half2_rn(qp[6], qp[7]);
            }
            smem_q_u4[g][m ^ g] = u;
        }
    }

    if (tid < 16) {
        smem_qbias[tid] = (Q_bias != nullptr && tid < G_ACT)
            ? (Q_bias[bh * static_cast<int64_t>(G_ACT) + tid] * sm_scale)
            : 0.0f;
    }
    if constexpr (IS_D4) {
        const uint2* d4_glb = reinterpret_cast<const uint2*>(LUT_BASE);
        for (int i = tid; i < 256; i += CTA_THREADS) {
            smem_d4[i] = d4_glb[i];
        }
    }
    if constexpr (ANY_D4_RES) {
        if (tid < 16) {
            smem_d4_q2[tid] = reinterpret_cast<const uint2*>(LUT_Q2_BASE)[tid];
        }
    }
    if constexpr (ANY_E8_RES) {
        const uint4* q2_glb = reinterpret_cast<const uint4*>(LUT_Q2_BASE);
        for (int i = tid; i < 256; i += CTA_THREADS) {
            smem_q2[i] = q2_glb[i];
        }
    }
    __syncthreads();

    // Per-lane MMA indices
    const int g0 = lane >> 2;
    const int g1 = g0 + 8;
    const int t2 = (lane & 3) * 2;
    const float qb0 = smem_qbias[g0];
    const float qb1 = ROW1_ACTIVE ? smem_qbias[g1] : 0.0f;

    float m0 = -CUDART_INF_F, l0 = 0.0f;
    float o0[16][2];
    #pragma unroll
    for (int n = 0; n < 16; ++n) { o0[n][0] = 0.0f; o0[n][1] = 0.0f; }

    float m1 = -CUDART_INF_F, l1 = 0.0f;
    float o1[ROW1_ACTIVE ? 16 : 1][2];
    if constexpr (ROW1_ACTIVE) {
        #pragma unroll
        for (int n = 0; n < 16; ++n) { o1[n][0] = 0.0f; o1[n][1] = 0.0f; }
    }

    const int32_t* bt_row = block_tables + b * static_cast<int64_t>(max_num_blocks_per_seq);
    const uint4* lut_e8_base = IS_D4 ? nullptr : reinterpret_cast<const uint4*>(LUT_BASE);
    const bool has_page_mu_k = (Page_mu_k_bytes != nullptr);
    const float inv_soft_cap = (logits_soft_cap > 0.0f) ? (1.0f / logits_soft_cap) : 0.0f;
    const float k_scale_mult = HAS_K_RAD ? (sm_scale * r_lo_k) : sm_scale;
    const float v_scale_mult = HAS_V_RAD ? r_lo_v : 1.0f;
    const __half2 h2_rr_k  = __float2half2_rn(r_ratio_k);
    const __half2 h2_rr_v  = __float2half2_rn(r_ratio_v);
    const __half2 h2_res_k = __float2half2_rn(res_scale_k);
    const __half2 h2_res_v = __float2half2_rn(res_scale_v);

    const int lane_tok_bit = lane >> 4;
    const int blk_m        = lane & 15;
    const int q_ld_row = ((lane >> 3) & 1) * 8 + (lane & 7);
    const int q_ld_sub = (lane >> 4);
    const int k_ld_r0  = (lane & 7);
    const int k_ld_sub = ((lane >> 3) & 1);
    const int v_ld_row = ((lane >> 3) & 1) * 8 + (lane & 7);

    // Main Warp-Independent Tile-16 Loop (ZERO __syncthreads()!)
    for (int64_t t_base = t_start + static_cast<int64_t>(warp_id) * 16LL;
         t_base < t_end;
         t_base += static_cast<int64_t>(NUM_WARPS) * 16LL) {

        const int64_t lblk_a = t_base >> block_size_shift;
        const int64_t t_last = (t_base + 15LL < t_end) ? (t_base + 15LL) : (t_end - 1LL);
        const int64_t lblk_b = t_last >> block_size_shift;
        const int64_t pblk_a = static_cast<int64_t>(__ldg(&bt_row[lblk_a]));
        const int64_t pblk_b = (lblk_b != lblk_a) ? static_cast<int64_t>(__ldg(&bt_row[lblk_b])) : pblk_a;

        // ---------------------------------------------------------------
        // Phase 0: Exact FP32 page_mu_k_rot dot products (at most 2 blocks per 16-tok tile!)
        // ---------------------------------------------------------------
        if (has_page_mu_k) {
            const bool is_hi = (lane_tok_bit != 0);
            const bool active_half = (!is_hi) || (pblk_b != pblk_a);
            const int64_t my_pblk = is_hi ? pblk_b : pblk_a;
            uint4 mu_raw = make_uint4(0u, 0u, 0u, 0u);
            if (active_half) {
                const uint4* mu_blk = reinterpret_cast<const uint4*>(
                    Page_mu_k_bytes + my_pblk * blk_stride
                );
                mu_raw = __ldg(&mu_blk[h * 16LL + static_cast<int64_t>(blk_m)]);
            }
            const __half2* muh = reinterpret_cast<const __half2*>(&mu_raw);
            const float2 mf0 = __half22float2(muh[0]);
            const float2 mf1 = __half22float2(muh[1]);
            const float2 mf2 = __half22float2(muh[2]);
            const float2 mf3 = __half22float2(muh[3]);
            const unsigned hmask = is_hi ? 0xffff0000u : 0x0000ffffu;
            for (int g = 0; g < G_ACT; ++g) {
                float acc_m = 0.0f;
                if (active_half) {
                    const uint4 q_u4 = smem_q_u4[g][blk_m ^ g];
                    const __half2* qh = reinterpret_cast<const __half2*>(&q_u4);
                    const float2 qf0 = __half22float2(qh[0]);
                    const float2 qf1 = __half22float2(qh[1]);
                    const float2 qf2 = __half22float2(qh[2]);
                    const float2 qf3 = __half22float2(qh[3]);
                    acc_m = fmaf(qf0.x, mf0.x, fmaf(qf0.y, mf0.y,
                            fmaf(qf1.x, mf1.x, fmaf(qf1.y, mf1.y,
                            fmaf(qf2.x, mf2.x, fmaf(qf2.y, mf2.y,
                            fmaf(qf3.x, mf3.x, qf3.y * mf3.y)))))));
                }
                acc_m += __shfl_xor_sync(hmask, acc_m, 8, 16);
                acc_m += __shfl_xor_sync(hmask, acc_m, 4, 16);
                acc_m += __shfl_xor_sync(hmask, acc_m, 2, 16);
                acc_m += __shfl_xor_sync(hmask, acc_m, 1, 16);
                if (blk_m == 0) {
                    smem_pmu[warp_id][lane_tok_bit][g] = acc_m * sm_scale;
                }
            }
            __syncwarp();
        }

        // ---------------------------------------------------------------
        // Phase 1: Dequantize 16 paged tokens of K -> smem_kv_u4[warp_id][16][16]
        // ---------------------------------------------------------------
        #pragma unroll 2
        for (int it = 0; it < 8; ++it) {
            const int r = it * 2 + lane_tok_bit;
            const int64_t t = t_base + static_cast<int64_t>(r);
            uint4 k_raw = make_uint4(0u, 0u, 0u, 0u);
            if (t < t_end) {
                const int64_t lblk = t >> block_size_shift;
                const int64_t phys_blk = (lblk == lblk_a) ? pblk_a : pblk_b;
                const int64_t blk_off = t & block_size_mask;
                const int64_t in_blk_slot_h = blk_off * h_kv_64 + h;
                const int64_t in_blk_code_idx = in_blk_slot_h * BLOCKS_PER_TOK + static_cast<int64_t>(blk_m);

                const uint16_t* k_code_blk = reinterpret_cast<const uint16_t*>(K_code_bytes + phys_blk * blk_stride);
                const uint16_t kc = __ldg(&k_code_blk[in_blk_code_idx]);

                uint32_t sr = 0u;
                if constexpr (HAS_K_RAD) {
                    const uint32_t* k_sr_blk = reinterpret_cast<const uint32_t*>(K_scale_bytes + phys_blk * blk_stride);
                    sr = __ldg(&k_sr_blk[in_blk_slot_h]);
                    if (blk_m == 0) {
                        const __half hs = __ushort_as_half(static_cast<uint16_t>(sr & 0xffffu));
                        smem_ks[warp_id][r] = __half2float(hs) * k_scale_mult;
                    }
                } else {
                    if (blk_m == 0) {
                        const __half* k_s_blk = reinterpret_cast<const __half*>(K_scale_bytes + phys_blk * blk_stride);
                        smem_ks[warp_id][r] = __half2float(__ldg(&k_s_blk[in_blk_slot_h])) * k_scale_mult;
                    }
                }

                if constexpr (IS_D4) {
                    const uint2 d0 = smem_d4[kc & 0xffu];
                    const uint2 d1 = smem_d4[kc >> 8];
                    k_raw = make_uint4(d0.x, d0.y, d1.x, d1.y);
                    if constexpr (HAS_K_RES) {
                        const uint8_t* k_r2_blk = K_res2_bytes + phys_blk * blk_stride;
                        const uint8_t rc = __ldg(&k_r2_blk[in_blk_code_idx]);
                        const uint2 r0 = smem_d4_q2[rc & 0x0fu];
                        const uint2 r1 = smem_d4_q2[rc >> 4];
                        const uint4 r_raw = make_uint4(r0.x, r0.y, r1.x, r1.y);
                        __half2* kh = reinterpret_cast<__half2*>(&k_raw);
                        const __half2* rh = reinterpret_cast<const __half2*>(&r_raw);
                        kh[0] = __hfma2(rh[0], h2_res_k, kh[0]);
                        kh[1] = __hfma2(rh[1], h2_res_k, kh[1]);
                        kh[2] = __hfma2(rh[2], h2_res_k, kh[2]);
                        kh[3] = __hfma2(rh[3], h2_res_k, kh[3]);
                    }
                } else {
                    k_raw = __ldg(&lut_e8_base[kc]);
                    if constexpr (HAS_K_RES) {
                        const uint8_t* k_r2_blk = K_res2_bytes + phys_blk * blk_stride;
                        const uint8_t rc = __ldg(&k_r2_blk[in_blk_code_idx]);
                        const uint4 r_raw = smem_q2[rc];
                        __half2* kh = reinterpret_cast<__half2*>(&k_raw);
                        const __half2* rh = reinterpret_cast<const __half2*>(&r_raw);
                        kh[0] = __hfma2(rh[0], h2_res_k, kh[0]);
                        kh[1] = __hfma2(rh[1], h2_res_k, kh[1]);
                        kh[2] = __hfma2(rh[2], h2_res_k, kh[2]);
                        kh[3] = __hfma2(rh[3], h2_res_k, kh[3]);
                    }
                }
                if constexpr (HAS_K_RAD) {
                    if ((sr >> (16 + blk_m)) & 1u) {
                        __half2* kh = reinterpret_cast<__half2*>(&k_raw);
                        kh[0] = __hmul2(kh[0], h2_rr_k);
                        kh[1] = __hmul2(kh[1], h2_rr_k);
                        kh[2] = __hmul2(kh[2], h2_rr_k);
                        kh[3] = __hmul2(kh[3], h2_rr_k);
                    }
                }
            } else if (blk_m == 0) {
                smem_ks[warp_id][r] = 0.0f;
            }
            smem_kv_u4[warp_id][r][blk_m ^ r] = k_raw;
        }
        __syncwarp();

        // ---------------------------------------------------------------
        // Phase 2: Tensor-Core QK^T ([16, 128] x [128, 16] -> [16, 16] FP32)
        // ---------------------------------------------------------------
        float s00 = 0.f, s01 = 0.f, s10 = 0.f, s11 = 0.f;
        float s02 = 0.f, s03 = 0.f, s12 = 0.f, s13 = 0.f;

        #pragma unroll 2
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t qa0, qa1, qa2, qa3;
            const int q_u4_col = (ks * 2) + q_ld_sub;
            ldmatrix_x4(qa0, qa1, qa2, qa3, smem_u32addr(&smem_q_u4[q_ld_row][q_u4_col ^ q_ld_row]));

            uint32_t kb0, kb1;
            const int k_u4_col = (ks * 2) + k_ld_sub;
            ldmatrix_x2(kb0, kb1, smem_u32addr(&smem_kv_u4[warp_id][k_ld_r0][k_u4_col ^ k_ld_r0]));
            mma_m16n8k16(s00, s01, s10, s11, qa0, qa1, qa2, qa3, kb0, kb1, s00, s01, s10, s11);

            const int k_ld_r1 = k_ld_r0 + 8;
            ldmatrix_x2(kb0, kb1, smem_u32addr(&smem_kv_u4[warp_id][k_ld_r1][k_u4_col ^ k_ld_r1]));
            mma_m16n8k16(s02, s03, s12, s13, qa0, qa1, qa2, qa3, kb0, kb1, s02, s03, s12, s13);
        }

        const int c0 = t2;
        const int c1 = t2 + 1;
        const int c2 = t2 + 8;
        const int c3 = t2 + 9;
        const float ks0 = smem_ks[warp_id][c0];
        const float ks1 = smem_ks[warp_id][c1];
        const float ks2 = smem_ks[warp_id][c2];
        const float ks3 = smem_ks[warp_id][c3];
        const bool v0 = (t_base + c0) < t_end;
        const bool v1 = (t_base + c1) < t_end;
        const bool v2 = (t_base + c2) < t_end;
        const bool v3 = (t_base + c3) < t_end;

        const int bs0 = (((t_base + c0) >> block_size_shift) != lblk_a) ? 1 : 0;
        const int bs1 = (((t_base + c1) >> block_size_shift) != lblk_a) ? 1 : 0;
        const int bs2 = (((t_base + c2) >> block_size_shift) != lblk_a) ? 1 : 0;
        const int bs3 = (((t_base + c3) >> block_size_shift) != lblk_a) ? 1 : 0;

        float b00 = has_page_mu_k ? (qb0 + smem_pmu[warp_id][bs0][g0]) : qb0;
        float b01 = has_page_mu_k ? (qb0 + smem_pmu[warp_id][bs1][g0]) : qb0;
        float b02 = has_page_mu_k ? (qb0 + smem_pmu[warp_id][bs2][g0]) : qb0;
        float b03 = has_page_mu_k ? (qb0 + smem_pmu[warp_id][bs3][g0]) : qb0;

        s00 = v0 ? fmaf(s00, ks0, b00) : -CUDART_INF_F;
        s01 = v1 ? fmaf(s01, ks1, b01) : -CUDART_INF_F;
        s02 = v2 ? fmaf(s02, ks2, b02) : -CUDART_INF_F;
        s03 = v3 ? fmaf(s03, ks3, b03) : -CUDART_INF_F;

        if constexpr (ROW1_ACTIVE) {
            const float b10 = has_page_mu_k ? (qb1 + smem_pmu[warp_id][bs0][g1]) : qb1;
            const float b11 = has_page_mu_k ? (qb1 + smem_pmu[warp_id][bs1][g1]) : qb1;
            const float b12 = has_page_mu_k ? (qb1 + smem_pmu[warp_id][bs2][g1]) : qb1;
            const float b13 = has_page_mu_k ? (qb1 + smem_pmu[warp_id][bs3][g1]) : qb1;
            s10 = v0 ? fmaf(s10, ks0, b10) : -CUDART_INF_F;
            s11 = v1 ? fmaf(s11, ks1, b11) : -CUDART_INF_F;
            s12 = v2 ? fmaf(s12, ks2, b12) : -CUDART_INF_F;
            s13 = v3 ? fmaf(s13, ks3, b13) : -CUDART_INF_F;
        }

        // Single non-unrolled cold path for static_pre_rope_mu_k (no pointer-to-register, eliminates 4x blowup!)
        if (!has_page_mu_k && static_pre_rope_mu_k != nullptr) {
            const float* mh = static_pre_rope_mu_k + h * 128LL;
            const float* qg0 = (g0 < G_ACT) ? (Q + q_base + static_cast<int64_t>(g0) * 128LL) : nullptr;
            const float* qg1 = (ROW1_ACTIVE && g1 < G_ACT) ? (Q + q_base + static_cast<int64_t>(g1) * 128LL) : nullptr;
            #pragma unroll 1
            for (int k = 0; k < 4; ++k) {
                const int ck = (k == 0) ? c0 : ((k == 1) ? c1 : ((k == 2) ? c2 : c3));
                const int64_t pos_i = t_base + ck;
                if (pos_i < t_end) {
                    const float pf = static_cast<float>(pos_i);
                    float acc0 = 0.0f;
                    float acc1 = 0.0f;
                    #pragma unroll 1
                    for (int c = 0; c < 64; ++c) {
                        float sa, ca;
                        __sincosf(pf * __ldg(&rope_inv_freq[c]), &sa, &ca);
                        const float m0_v = __ldg(&mh[c]);
                        const float m1_v = __ldg(&mh[c + 64]);
                        const float r0 = fmaf(m0_v, ca, -m1_v * sa);
                        const float r1 = fmaf(m0_v, sa,  m1_v * ca);
                        if (qg0 != nullptr) {
                            acc0 = fmaf(__ldg(&qg0[c]), r0, fmaf(__ldg(&qg0[c + 64]), r1, acc0));
                        }
                        if constexpr (ROW1_ACTIVE) {
                            if (qg1 != nullptr) {
                                acc1 = fmaf(__ldg(&qg1[c]), r0, fmaf(__ldg(&qg1[c + 64]), r1, acc1));
                            }
                        }
                    }
                    const float d0 = (qg0 != nullptr) ? (acc0 * sm_scale) : 0.0f;
                    if (k == 0) s00 += d0;
                    else if (k == 1) s01 += d0;
                    else if (k == 2) s02 += d0;
                    else s03 += d0;
                    if constexpr (ROW1_ACTIVE) {
                        const float d1 = (qg1 != nullptr) ? (acc1 * sm_scale) : 0.0f;
                        if (k == 0) s10 += d1;
                        else if (k == 1) s11 += d1;
                        else if (k == 2) s12 += d1;
                        else s13 += d1;
                    }
                }
            }
        }

        if (logits_soft_cap > 0.0f) {
            if (v0) s00 = logits_soft_cap * tanhf(s00 * inv_soft_cap);
            if (v1) s01 = logits_soft_cap * tanhf(s01 * inv_soft_cap);
            if (v2) s02 = logits_soft_cap * tanhf(s02 * inv_soft_cap);
            if (v3) s03 = logits_soft_cap * tanhf(s03 * inv_soft_cap);
            if constexpr (ROW1_ACTIVE) {
                if (v0) s10 = logits_soft_cap * tanhf(s10 * inv_soft_cap);
                if (v1) s11 = logits_soft_cap * tanhf(s11 * inv_soft_cap);
                if (v2) s12 = logits_soft_cap * tanhf(s12 * inv_soft_cap);
                if (v3) s13 = logits_soft_cap * tanhf(s13 * inv_soft_cap);
            }
        }

        // ---------------------------------------------------------------
        // Phase 3: Warp Online Softmax (4-lane reduction across 16 tokens)
        // ---------------------------------------------------------------
        float m_t0 = fmaxf(fmaxf(s00, s01), fmaxf(s02, s03));
        m_t0 = fmaxf(m_t0, __shfl_xor_sync(0xffffffffu, m_t0, 1));
        m_t0 = fmaxf(m_t0, __shfl_xor_sync(0xffffffffu, m_t0, 2));
        const float m_new0 = fmaxf(m0, m_t0);
        const float alpha0 = (m0 > -CUDART_INF_F) ? __expf(m0 - m_new0) : 0.0f;
        const float p00 = v0 ? __expf(s00 - m_new0) : 0.0f;
        const float p01 = v1 ? __expf(s01 - m_new0) : 0.0f;
        const float p02 = v2 ? __expf(s02 - m_new0) : 0.0f;
        const float p03 = v3 ? __expf(s03 - m_new0) : 0.0f;
        float l_t0 = p00 + p01 + p02 + p03;
        l_t0 += __shfl_xor_sync(0xffffffffu, l_t0, 1);
        l_t0 += __shfl_xor_sync(0xffffffffu, l_t0, 2);
        l0 = l0 * alpha0 + l_t0;
        m0 = m_new0;

        float alpha1 = 0.0f;
        float p10 = 0.0f, p11 = 0.0f, p12 = 0.0f, p13 = 0.0f;
        if constexpr (ROW1_ACTIVE) {
            float m_t1 = fmaxf(fmaxf(s10, s11), fmaxf(s12, s13));
            m_t1 = fmaxf(m_t1, __shfl_xor_sync(0xffffffffu, m_t1, 1));
            m_t1 = fmaxf(m_t1, __shfl_xor_sync(0xffffffffu, m_t1, 2));
            const float m_new1 = fmaxf(m1, m_t1);
            alpha1 = (m1 > -CUDART_INF_F) ? __expf(m1 - m_new1) : 0.0f;
            p10 = v0 ? __expf(s10 - m_new1) : 0.0f;
            p11 = v1 ? __expf(s11 - m_new1) : 0.0f;
            p12 = v2 ? __expf(s12 - m_new1) : 0.0f;
            p13 = v3 ? __expf(s13 - m_new1) : 0.0f;
            float l_t1 = p10 + p11 + p12 + p13;
            l_t1 += __shfl_xor_sync(0xffffffffu, l_t1, 1);
            l_t1 += __shfl_xor_sync(0xffffffffu, l_t1, 2);
            l1 = l1 * alpha1 + l_t1;
            m1 = m_new1;
        }

        // ---------------------------------------------------------------
        // Phase 4: Dequantize 16 paged tokens of V -> reuse smem_kv_u4[warp_id][16][16]
        // ---------------------------------------------------------------
        __syncwarp();
        #pragma unroll 2
        for (int it = 0; it < 8; ++it) {
            const int r = it * 2 + lane_tok_bit;
            const int64_t t = t_base + static_cast<int64_t>(r);
            uint4 v_raw = make_uint4(0u, 0u, 0u, 0u);
            if (t < t_end) {
                const int64_t lblk = t >> block_size_shift;
                const int64_t phys_blk = (lblk == lblk_a) ? pblk_a : pblk_b;
                const int64_t blk_off = t & block_size_mask;
                const int64_t in_blk_slot_h = blk_off * h_kv_64 + h;
                const int64_t in_blk_code_idx = in_blk_slot_h * BLOCKS_PER_TOK + static_cast<int64_t>(blk_m);

                const uint16_t* v_code_blk = reinterpret_cast<const uint16_t*>(V_code_bytes + phys_blk * blk_stride);
                const uint16_t vc = __ldg(&v_code_blk[in_blk_code_idx]);

                uint32_t sr = 0u;
                if constexpr (HAS_V_RAD) {
                    const uint32_t* v_sr_blk = reinterpret_cast<const uint32_t*>(V_scale_bytes + phys_blk * blk_stride);
                    sr = __ldg(&v_sr_blk[in_blk_slot_h]);
                    if (blk_m == 0) {
                        const __half hs = __ushort_as_half(static_cast<uint16_t>(sr & 0xffffu));
                        smem_vs[warp_id][r] = __half2float(hs) * v_scale_mult;
                    }
                } else {
                    if (blk_m == 0) {
                        const __half* v_s_blk = reinterpret_cast<const __half*>(V_scale_bytes + phys_blk * blk_stride);
                        smem_vs[warp_id][r] = __half2float(__ldg(&v_s_blk[in_blk_slot_h])) * v_scale_mult;
                    }
                }

                if constexpr (IS_D4) {
                    const uint2 d0 = smem_d4[vc & 0xffu];
                    const uint2 d1 = smem_d4[vc >> 8];
                    v_raw = make_uint4(d0.x, d0.y, d1.x, d1.y);
                    if constexpr (HAS_V_RES) {
                        const uint8_t* v_r2_blk = V_res2_bytes + phys_blk * blk_stride;
                        const uint8_t rc = __ldg(&v_r2_blk[in_blk_code_idx]);
                        const uint2 r0 = smem_d4_q2[rc & 0x0fu];
                        const uint2 r1 = smem_d4_q2[rc >> 4];
                        const uint4 r_raw = make_uint4(r0.x, r0.y, r1.x, r1.y);
                        __half2* vh = reinterpret_cast<__half2*>(&v_raw);
                        const __half2* rh = reinterpret_cast<const __half2*>(&r_raw);
                        vh[0] = __hfma2(rh[0], h2_res_v, vh[0]);
                        vh[1] = __hfma2(rh[1], h2_res_v, vh[1]);
                        vh[2] = __hfma2(rh[2], h2_res_v, vh[2]);
                        vh[3] = __hfma2(rh[3], h2_res_v, vh[3]);
                    }
                } else {
                    v_raw = __ldg(&lut_e8_base[vc]);
                    if constexpr (HAS_V_RES) {
                        const uint8_t* v_r2_blk = V_res2_bytes + phys_blk * blk_stride;
                        const uint8_t rc = __ldg(&v_r2_blk[in_blk_code_idx]);
                        const uint4 r_raw = smem_q2[rc];
                        __half2* vh = reinterpret_cast<__half2*>(&v_raw);
                        const __half2* rh = reinterpret_cast<const __half2*>(&r_raw);
                        vh[0] = __hfma2(rh[0], h2_res_v, vh[0]);
                        vh[1] = __hfma2(rh[1], h2_res_v, vh[1]);
                        vh[2] = __hfma2(rh[2], h2_res_v, vh[2]);
                        vh[3] = __hfma2(rh[3], h2_res_v, vh[3]);
                    }
                }
                if constexpr (HAS_V_RAD) {
                    if ((sr >> (16 + blk_m)) & 1u) {
                        __half2* vh = reinterpret_cast<__half2*>(&v_raw);
                        vh[0] = __hmul2(vh[0], h2_rr_v);
                        vh[1] = __hmul2(vh[1], h2_rr_v);
                        vh[2] = __hmul2(vh[2], h2_rr_v);
                        vh[3] = __hmul2(vh[3], h2_rr_v);
                    }
                }
            } else if (blk_m == 0) {
                smem_vs[warp_id][r] = 0.0f;
            }
            smem_kv_u4[warp_id][r][blk_m ^ r] = v_raw;
        }
        __syncwarp();

        const float vs0 = smem_vs[warp_id][c0];
        const float vs1 = smem_vs[warp_id][c1];
        const float vs2 = smem_vs[warp_id][c2];
        const float vs3 = smem_vs[warp_id][c3];
        float vs_max = fmaxf(fmaxf(fabsf(vs0), fabsf(vs1)), fmaxf(fabsf(vs2), fabsf(vs3)));
        vs_max = fmaxf(vs_max, __shfl_xor_sync(0xffffffffu, vs_max, 1));
        vs_max = fmaxf(vs_max, __shfl_xor_sync(0xffffffffu, vs_max, 2));
        const float inv_vs_max = (vs_max > 1e-12f) ? (1.0f / vs_max) : 0.0f;

        const float ns0 = vs0 * inv_vs_max;
        const float ns1 = vs1 * inv_vs_max;
        const float ns2 = vs2 * inv_vs_max;
        const float ns3 = vs3 * inv_vs_max;

        const uint32_t pa0 = pack_f2_h2(p00 * ns0, p01 * ns1);
        const uint32_t pa1 = ROW1_ACTIVE ? pack_f2_h2(p10 * ns0, p11 * ns1) : 0u;
        const uint32_t pa2 = pack_f2_h2(p02 * ns2, p03 * ns3);
        const uint32_t pa3 = ROW1_ACTIVE ? pack_f2_h2(p12 * ns2, p13 * ns3) : 0u;

        // ---------------------------------------------------------------
        // Phase 5: Tensor-Core PV ([16, 16] x [16, 128] -> [16, 128] FP32)
        // ---------------------------------------------------------------
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            uint32_t vb0, vb1;
            ldmatrix_x2_trans(vb0, vb1, smem_u32addr(&smem_kv_u4[warp_id][v_ld_row][n ^ v_ld_row]));
            float pv0, pv1, pv2, pv3;
            mma_m16n8k16(pv0, pv1, pv2, pv3, pa0, pa1, pa2, pa3, vb0, vb1, 0.f, 0.f, 0.f, 0.f);
            o0[n][0] = fmaf(vs_max, pv0, o0[n][0] * alpha0);
            o0[n][1] = fmaf(vs_max, pv1, o0[n][1] * alpha0);
            if constexpr (ROW1_ACTIVE) {
                o1[n][0] = fmaf(vs_max, pv2, o1[n][0] * alpha1);
                o1[n][1] = fmaf(vs_max, pv3, o1[n][1] * alpha1);
            }
        }
        __syncwarp();
    }

    // -------------------------------------------------------------------
    // Final CTA-level Reduction across NUM_WARPS warps -> Mid_O & Mid_LSE
    // Reuse smem_kv_u4 (>= 16 KB) for smem_wo[NUM_WARPS][128] (2/4 KB) + reduction metadata!
    // -------------------------------------------------------------------
    __syncthreads();
    float (*smem_wo)[128] = reinterpret_cast<float (*)[128]>(smem_kv_u4);
    float* red_meta = reinterpret_cast<float*>(smem_wo + NUM_WARPS);
    float (*smem_wm)[16] = reinterpret_cast<float (*)[16]>(red_meta);
    float (*smem_wl)[16] = reinterpret_cast<float (*)[16]>(red_meta + NUM_WARPS * 16);
    float (*smem_ww)[16] = reinterpret_cast<float (*)[16]>(red_meta + 2 * NUM_WARPS * 16);
    float* smem_inv_gl = red_meta + 3 * NUM_WARPS * 16;

    if ((lane & 3) == 0) {
        smem_wm[warp_id][g0] = m0;
        smem_wl[warp_id][g0] = l0;
        if constexpr (ROW1_ACTIVE) {
            smem_wm[warp_id][g1] = m1;
            smem_wl[warp_id][g1] = l1;
        }
    }
    __syncthreads();

    if (tid < G_ACT) {
        const int g = tid;
        float gm = -CUDART_INF_F;
        for (int w = 0; w < NUM_WARPS; ++w) gm = fmaxf(gm, smem_wm[w][g]);
        float gl = 0.0f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            const float wt = (smem_wl[w][g] > 0.0f) ? __expf(smem_wm[w][g] - gm) : 0.0f;
            smem_ww[w][g] = wt;
            gl += smem_wl[w][g] * wt;
        }
        smem_inv_gl[g] = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        Mid_LSE[mid_split_base + g] = (gl > 0.0f) ? (gm + logf(gl)) : -CUDART_INF_F;
    }
    __syncthreads();

    for (int g = 0; g < G_ACT; ++g) {
        const float wt = smem_ww[warp_id][g];
        if (g < 8) {
            if (g0 == g) {
                #pragma unroll
                for (int n = 0; n < 16; ++n) {
                    smem_wo[warp_id][n * 8 + t2]     = o0[n][0] * wt;
                    smem_wo[warp_id][n * 8 + t2 + 1] = o0[n][1] * wt;
                }
            }
        } else if constexpr (ROW1_ACTIVE) {
            if (g1 == g) {
                #pragma unroll
                for (int n = 0; n < 16; ++n) {
                    smem_wo[warp_id][n * 8 + t2]     = o1[n][0] * wt;
                    smem_wo[warp_id][n * 8 + t2 + 1] = o1[n][1] * wt;
                }
            }
        }
        __syncthreads();
        if (tid < 128) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) sum += smem_wo[w][tid];
            Mid_O[(mid_split_base + g) * 128LL + tid] = sum * smem_inv_gl[g];
        }
        __syncthreads();
    }
}

// ===========================================================================
// Kernel 2: Upgraded FP32-Dot SIMT PagedAttention Stage 1 (HEAD_DIM in {64, 128, 256})
//   - Achieves <= 1e-6 parity vs FP32 reference!
//   - Supports optional fused FWHT128 when HEAD_DIM == 128.
// ===========================================================================
template <int HEAD_DIM, int G_ACT, bool HAS_RAD1B, bool HAS_RES_Q2>
__global__ void
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__launch_bounds__(THREADS_PER_CTA, (G_ACT <= 6 ? 2 : 1))
#else
__launch_bounds__(THREADS_PER_CTA, (G_ACT <= 8 ? 2 : 1))
#endif
e8_paged_attention_stage1_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ Q_bias,
    const uint8_t* __restrict__ K_code_bytes,
    int64_t k_code_blk_byte_stride,
    const uint8_t* __restrict__ K_scale_bytes,
    int64_t k_scale_blk_byte_stride,
    int k_meta_elem_bytes,
    const uint8_t* __restrict__ K_rmask_bytes,
    int64_t k_rmask_blk_byte_stride,
    int k_rmask_elem_bytes,
    int k_packed_scale_rmask,
    const uint8_t* __restrict__ K_res2_bytes,
    int64_t k_res2_blk_byte_stride,
    const uint8_t* __restrict__ V_code_bytes,
    int64_t v_code_blk_byte_stride,
    const uint8_t* __restrict__ V_scale_bytes,
    int64_t v_scale_blk_byte_stride,
    int v_meta_elem_bytes,
    const uint8_t* __restrict__ V_rmask_bytes,
    int64_t v_rmask_blk_byte_stride,
    int v_rmask_elem_bytes,
    int v_packed_scale_rmask,
    const uint8_t* __restrict__ V_res2_bytes,
    int64_t v_res2_blk_byte_stride,
    const uint8_t* __restrict__ Page_mu_k_bytes,
    int64_t page_mu_k_blk_byte_stride,
    const float* __restrict__ static_pre_rope_mu_k,
    const float* __restrict__ rope_inv_freq,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ context_lens,
    const int32_t* __restrict__ start_offsets,
    const uint4* __restrict__ LUT_Q4_H2,
    const uint4* __restrict__ LUT_Q2_H2,
    const float* __restrict__ sign_vec,
    float* __restrict__ Mid_O,
    float* __restrict__ Mid_LSE,
    int H_kv,
    int max_num_blocks_per_seq,
    int block_size_shift,
    int64_t block_size_mask,
    int num_splits,
    float sm_scale,
    float r_lo_k,
    float r_hi_k,
    float r_lo_v,
    float r_hi_v,
    float res_scale_k,
    float res_scale_v,
    float logits_soft_cap,
    int64_t sliding_window,
    int64_t scalar_start_offset
) {
    constexpr int BLOCKS_PER_TOK = HEAD_DIM / 8;
    constexpr int TOKS_PER_STEP = THREADS_PER_CTA / BLOCKS_PER_TOK;

    const int64_t bh = static_cast<int64_t>(blockIdx.x);
    const int64_t split_id = static_cast<int64_t>(blockIdx.y);
    const int64_t h_kv_64 = static_cast<int64_t>(H_kv);
    const int64_t b = bh / h_kv_64;
    const int64_t h = bh % h_kv_64;

    const int tid = threadIdx.x;
    const int sub_tok = tid / BLOCKS_PER_TOK;
    const int blk_m   = tid & (BLOCKS_PER_TOK - 1);
    const int lane_in_warp = tid & 31;
    const unsigned group_mask = lane_group_mask<BLOCKS_PER_TOK>(lane_in_warp);

    const int64_t seq_len = static_cast<int64_t>(context_lens[b]);
    const int64_t num_splits_64 = static_cast<int64_t>(num_splits);
    const int64_t mid_split_base = (bh * num_splits_64 + split_id) * static_cast<int64_t>(G_ACT);

    const int64_t seq_start_off = (start_offsets != nullptr)
        ? static_cast<int64_t>(start_offsets[b])
        : scalar_start_offset;
    int64_t seq_begin = (seq_start_off > 0) ? seq_start_off : 0;
    if (sliding_window > 0 && seq_len > sliding_window) {
        const int64_t win_begin = seq_len - sliding_window;
        if (win_begin > seq_begin) seq_begin = win_begin;
    }
    const int64_t active_len = (seq_len > seq_begin) ? (seq_len - seq_begin) : 0;

    const int64_t toks_per_split = (active_len + num_splits_64 - 1) / num_splits_64;
    const int64_t t_start = seq_begin + split_id * toks_per_split;
    const int64_t t_end = (t_start + toks_per_split < seq_len) ? (t_start + toks_per_split) : seq_len;

    if (active_len <= 0 || t_start >= t_end) {
        if (tid < G_ACT) {
            Mid_LSE[mid_split_base + tid] = -CUDART_INF_F;
        }
        for (int g = 0; g < G_ACT; ++g) {
            if (tid < HEAD_DIM) {
                Mid_O[(mid_split_base + g) * static_cast<int64_t>(HEAD_DIM) + tid] = 0.0f;
            }
        }
        return;
    }

    __shared__ __align__(16) float smem_q_f32[G_ACT][HEAD_DIM];
    __shared__ float smem_qbias[G_ACT];
    __shared__ __align__(16) uint4 smem_q2[HAS_RES_Q2 ? 256 : 1];
    __shared__ float smem_acc[TOKS_PER_STEP][HEAD_DIM];

    const int64_t q_base = bh * static_cast<int64_t>(G_ACT) * static_cast<int64_t>(HEAD_DIM);
    if constexpr (HEAD_DIM == 128) {
        if (sign_vec != nullptr) {
            __shared__ float s_fwht[128];
            for (int g = 0; g < G_ACT; ++g) {
                float qv = (tid < 128) ? (Q[q_base + static_cast<int64_t>(g) * 128LL + tid] * sign_vec[tid]) : 0.0f;
                float qr = fwht128_cta_safe(qv, tid, s_fwht);
                if (tid < 128) smem_q_f32[g][tid] = qr;
                __syncthreads();
            }
        } else {
            for (int i = tid; i < G_ACT * HEAD_DIM; i += THREADS_PER_CTA) {
                const int g = i / HEAD_DIM;
                const int c = i % HEAD_DIM;
                smem_q_f32[g][c] = Q[q_base + static_cast<int64_t>(g) * HEAD_DIM + c];
            }
        }
    } else {
        for (int i = tid; i < G_ACT * HEAD_DIM; i += THREADS_PER_CTA) {
            const int g = i / HEAD_DIM;
            const int c = i % HEAD_DIM;
            smem_q_f32[g][c] = Q[q_base + static_cast<int64_t>(g) * HEAD_DIM + c];
        }
    }
    if (tid < G_ACT) {
        smem_qbias[tid] = (Q_bias != nullptr)
            ? (Q_bias[bh * static_cast<int64_t>(G_ACT) + tid] * sm_scale)
            : 0.0f;
    }
    if constexpr (HAS_RES_Q2) {
        smem_q2[tid] = LUT_Q2_H2[tid];
    }
    __syncthreads();

    float m_i[G_ACT];
    float l_i[G_ACT];
    float acc[G_ACT][8];
    #pragma unroll
    for (int g = 0; g < G_ACT; ++g) {
        m_i[g] = -CUDART_INF_F;
        l_i[g] = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[g][j] = 0.0f;
    }

    const int q_f32_col = blk_m * 8;
    const int32_t* bt_row = block_tables + b * static_cast<int64_t>(max_num_blocks_per_seq);
    const float inv_soft_cap = (logits_soft_cap > 0.0f) ? (1.0f / logits_soft_cap) : 0.0f;
    const bool has_page_mu_k = (Page_mu_k_bytes != nullptr);

    for (int64_t t = t_start + static_cast<int64_t>(sub_tok); t < t_end; t += static_cast<int64_t>(TOKS_PER_STEP)) {
        const int64_t logical_blk = t >> block_size_shift;
        const int64_t blk_off = t & block_size_mask;
        const int64_t phys_blk = static_cast<int64_t>(__ldg(&bt_row[logical_blk]));
        const int64_t in_blk_slot_h = blk_off * h_kv_64 + h;
        const int64_t in_blk_code_idx = in_blk_slot_h * static_cast<int64_t>(BLOCKS_PER_TOK) + static_cast<int64_t>(blk_m);

        const uint16_t* k_code_blk = reinterpret_cast<const uint16_t*>(K_code_bytes + phys_blk * k_code_blk_byte_stride);
        const uint16_t kc = __ldg(&k_code_blk[in_blk_code_idx]);
        float ks = 0.0f;
        if (k_packed_scale_rmask) {
            const uint32_t* k_sr_blk = reinterpret_cast<const uint32_t*>(K_scale_bytes + phys_blk * k_scale_blk_byte_stride);
            const uint32_t packed = __ldg(&k_sr_blk[in_blk_slot_h]);
            const __half hs = __ushort_as_half(static_cast<uint16_t>(packed & 0xffffu));
            ks = __half2float(hs) * sm_scale;
            if constexpr (HAS_RAD1B) {
                const uint32_t rm = packed >> 16;
                ks *= ((rm >> blk_m) & 1u) ? r_hi_k : r_lo_k;
            }
        } else {
            const __half* k_s_blk = reinterpret_cast<const __half*>(K_scale_bytes + phys_blk * k_scale_blk_byte_stride);
            ks = __half2float(__ldg(&k_s_blk[in_blk_slot_h])) * sm_scale;
            if constexpr (HAS_RAD1B) {
                if (K_rmask_bytes != nullptr) {
                    uint32_t rm = 0u;
                    if (k_rmask_elem_bytes == 4) {
                        const uint32_t* k_rm_blk = reinterpret_cast<const uint32_t*>(K_rmask_bytes + phys_blk * k_rmask_blk_byte_stride);
                        rm = __ldg(&k_rm_blk[in_blk_slot_h]);
                    } else {
                        const uint16_t* k_rm_blk = reinterpret_cast<const uint16_t*>(K_rmask_bytes + phys_blk * k_rmask_blk_byte_stride);
                        rm = static_cast<uint32_t>(__ldg(&k_rm_blk[in_blk_slot_h]));
                    }
                    ks *= ((rm >> blk_m) & 1u) ? r_hi_k : r_lo_k;
                }
            }
        }
        uint4 k_raw = __ldg(&LUT_Q4_H2[kc]);
        const __half2* kh = reinterpret_cast<const __half2*>(&k_raw);
        float kf[8];
        {
            const float2 f0 = __half22float2(kh[0]);
            const float2 f1 = __half22float2(kh[1]);
            const float2 f2 = __half22float2(kh[2]);
            const float2 f3 = __half22float2(kh[3]);
            kf[0] = f0.x; kf[1] = f0.y; kf[2] = f1.x; kf[3] = f1.y;
            kf[4] = f2.x; kf[5] = f2.y; kf[6] = f3.x; kf[7] = f3.y;
        }
        if constexpr (HAS_RES_Q2) {
            if (K_res2_bytes != nullptr) {
                const uint8_t* k_r2_blk = K_res2_bytes + phys_blk * k_res2_blk_byte_stride;
                const uint8_t rc = __ldg(&k_r2_blk[in_blk_code_idx]);
                const uint4 r_raw = smem_q2[rc];
                const __half2* rh = reinterpret_cast<const __half2*>(&r_raw);
                const float2 r0 = __half22float2(rh[0]);
                const float2 r1 = __half22float2(rh[1]);
                const float2 r2 = __half22float2(rh[2]);
                const float2 r3 = __half22float2(rh[3]);
                kf[0] = fmaf(r0.x, res_scale_k, kf[0]); kf[1] = fmaf(r0.y, res_scale_k, kf[1]);
                kf[2] = fmaf(r1.x, res_scale_k, kf[2]); kf[3] = fmaf(r1.y, res_scale_k, kf[3]);
                kf[4] = fmaf(r2.x, res_scale_k, kf[4]); kf[5] = fmaf(r2.y, res_scale_k, kf[5]);
                kf[6] = fmaf(r3.x, res_scale_k, kf[6]); kf[7] = fmaf(r3.y, res_scale_k, kf[7]);
            }
        }

        uint4 mu_raw = make_uint4(0u, 0u, 0u, 0u);
        if (has_page_mu_k) {
            const uint4* mu_blk = reinterpret_cast<const uint4*>(
                Page_mu_k_bytes + phys_blk * page_mu_k_blk_byte_stride
            );
            mu_raw = __ldg(&mu_blk[h * static_cast<int64_t>(BLOCKS_PER_TOK) + static_cast<int64_t>(blk_m)]);
        } else if constexpr (HEAD_DIM == 128) {
            if (static_pre_rope_mu_k != nullptr && rope_inv_freq != nullptr && sign_vec != nullptr) {
                const float pos_f = static_cast<float>(t);
                const bool is_hi_half = (blk_m >= 8);
                const int base_c = (blk_m & 7) * 8;
                const float* mh = static_pre_rope_mu_k + h * 128LL;
                #pragma unroll 1
                for (int j = 0; j < 8; ++j) {
                    const int c = base_c + j;
                    float sa, ca;
                    __sincosf(pos_f * __ldg(&rope_inv_freq[c]), &sa, &ca);
                    const float m0 = __ldg(&mh[c]);
                    const float m1 = __ldg(&mh[c + 64]);
                    smem_acc[sub_tok][q_f32_col + j] = is_hi_half ? (m0 * sa + m1 * ca) : (m0 * ca - m1 * sa);
                }
            }
        }
        const __half2* muh = reinterpret_cast<const __half2*>(&mu_raw);

        const uint16_t* v_code_blk = reinterpret_cast<const uint16_t*>(V_code_bytes + phys_blk * v_code_blk_byte_stride);
        const uint16_t vc = __ldg(&v_code_blk[in_blk_code_idx]);
        float vs = 0.0f;
        if (v_packed_scale_rmask) {
            const uint32_t* v_sr_blk = reinterpret_cast<const uint32_t*>(V_scale_bytes + phys_blk * v_scale_blk_byte_stride);
            const uint32_t packed = __ldg(&v_sr_blk[in_blk_slot_h]);
            const __half hs = __ushort_as_half(static_cast<uint16_t>(packed & 0xffffu));
            vs = __half2float(hs);
            if constexpr (HAS_RAD1B) {
                const uint32_t rm = packed >> 16;
                vs *= ((rm >> blk_m) & 1u) ? r_hi_v : r_lo_v;
            }
        } else {
            const __half* v_s_blk = reinterpret_cast<const __half*>(V_scale_bytes + phys_blk * v_scale_blk_byte_stride);
            vs = __half2float(__ldg(&v_s_blk[in_blk_slot_h]));
            if constexpr (HAS_RAD1B) {
                if (V_rmask_bytes != nullptr) {
                    uint32_t rm = 0u;
                    if (v_rmask_elem_bytes == 4) {
                        const uint32_t* v_rm_blk = reinterpret_cast<const uint32_t*>(V_rmask_bytes + phys_blk * v_rmask_blk_byte_stride);
                        rm = __ldg(&v_rm_blk[in_blk_slot_h]);
                    } else {
                        const uint16_t* v_rm_blk = reinterpret_cast<const uint16_t*>(V_rmask_bytes + phys_blk * v_rmask_blk_byte_stride);
                        rm = static_cast<uint32_t>(__ldg(&v_rm_blk[in_blk_slot_h]));
                    }
                    vs *= ((rm >> blk_m) & 1u) ? r_hi_v : r_lo_v;
                }
            }
        }
        uint4 v_raw = __ldg(&LUT_Q4_H2[vc]);
        const __half2* vh = reinterpret_cast<const __half2*>(&v_raw);
        float vf[8];
        {
            const float2 f0 = __half22float2(vh[0]);
            const float2 f1 = __half22float2(vh[1]);
            const float2 f2 = __half22float2(vh[2]);
            const float2 f3 = __half22float2(vh[3]);
            vf[0] = f0.x; vf[1] = f0.y; vf[2] = f1.x; vf[3] = f1.y;
            vf[4] = f2.x; vf[5] = f2.y; vf[6] = f3.x; vf[7] = f3.y;
        }
        if constexpr (HAS_RES_Q2) {
            if (V_res2_bytes != nullptr) {
                const uint8_t* v_r2_blk = V_res2_bytes + phys_blk * v_res2_blk_byte_stride;
                const uint8_t rc = __ldg(&v_r2_blk[in_blk_code_idx]);
                const uint4 r_raw = smem_q2[rc];
                const __half2* rh = reinterpret_cast<const __half2*>(&r_raw);
                const float2 r0 = __half22float2(rh[0]);
                const float2 r1 = __half22float2(rh[1]);
                const float2 r2 = __half22float2(rh[2]);
                const float2 r3 = __half22float2(rh[3]);
                vf[0] = fmaf(r0.x, res_scale_v, vf[0]); vf[1] = fmaf(r0.y, res_scale_v, vf[1]);
                vf[2] = fmaf(r1.x, res_scale_v, vf[2]); vf[3] = fmaf(r1.y, res_scale_v, vf[3]);
                vf[4] = fmaf(r2.x, res_scale_v, vf[4]); vf[5] = fmaf(r2.y, res_scale_v, vf[5]);
                vf[6] = fmaf(r3.x, res_scale_v, vf[6]); vf[7] = fmaf(r3.y, res_scale_v, vf[7]);
            }
        }

        #pragma unroll
        for (int g = 0; g < G_ACT; ++g) {
            const float* qf = &smem_q_f32[g][q_f32_col];
            float dot = qf[0] * kf[0];
            dot = fmaf(qf[1], kf[1], dot);
            dot = fmaf(qf[2], kf[2], dot);
            dot = fmaf(qf[3], kf[3], dot);
            dot = fmaf(qf[4], kf[4], dot);
            dot = fmaf(qf[5], kf[5], dot);
            dot = fmaf(qf[6], kf[6], dot);
            dot = fmaf(qf[7], kf[7], dot);
            dot *= ks;
            if (has_page_mu_k) {
                dot = fmaf(dot8_f32(qf, muh), sm_scale, dot);
            } else if constexpr (HEAD_DIM == 128) {
                if (static_pre_rope_mu_k != nullptr && rope_inv_freq != nullptr && sign_vec != nullptr) {
                    const float* q_unrot_g = Q + q_base + static_cast<int64_t>(g) * 128LL + q_f32_col;
                    const float* pm = &smem_acc[sub_tok][q_f32_col];
                    float d_pre = q_unrot_g[0] * pm[0];
                    d_pre = fmaf(q_unrot_g[1], pm[1], d_pre);
                    d_pre = fmaf(q_unrot_g[2], pm[2], d_pre);
                    d_pre = fmaf(q_unrot_g[3], pm[3], d_pre);
                    d_pre = fmaf(q_unrot_g[4], pm[4], d_pre);
                    d_pre = fmaf(q_unrot_g[5], pm[5], d_pre);
                    d_pre = fmaf(q_unrot_g[6], pm[6], d_pre);
                    d_pre = fmaf(q_unrot_g[7], pm[7], d_pre);
                    dot = fmaf(d_pre, sm_scale, dot);
                }
            }
            float score = warp_reduce_sum_w<BLOCKS_PER_TOK>(dot, group_mask) + smem_qbias[g];

            float alpha = 1.0f;
            float p_w = 0.0f;
            if (blk_m == 0) {
                if (logits_soft_cap > 0.0f) {
                    score = logits_soft_cap * tanhf(score * inv_soft_cap);
                }
                if (score > m_i[g]) {
                    alpha = __expf(m_i[g] - score);
                    p_w = 1.0f;
                    l_i[g] = l_i[g] * alpha + 1.0f;
                    m_i[g] = score;
                } else {
                    p_w = __expf(score - m_i[g]);
                    l_i[g] += p_w;
                }
            }
            alpha = __shfl_sync(group_mask, alpha, 0, BLOCKS_PER_TOK);
            p_w   = __shfl_sync(group_mask, p_w,   0, BLOCKS_PER_TOK);

            const float pv = p_w * vs;
            if (alpha != 1.0f) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) acc[g][j] = fmaf(pv, vf[j], acc[g][j] * alpha);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) acc[g][j] = fmaf(pv, vf[j], acc[g][j]);
            }
        }
    }

    __shared__ float smem_m[TOKS_PER_STEP][G_ACT];
    __shared__ float smem_l[TOKS_PER_STEP][G_ACT];
    __shared__ float cta_inv_l[G_ACT];
    __shared__ float sub_w[TOKS_PER_STEP][G_ACT];

    if (blk_m == 0) {
        #pragma unroll
        for (int g = 0; g < G_ACT; ++g) {
            smem_m[sub_tok][g] = m_i[g];
            smem_l[sub_tok][g] = l_i[g];
        }
    }
    __syncthreads();

    if (tid < G_ACT) {
        const int g = tid;
        float gm = -CUDART_INF_F;
        for (int s = 0; s < TOKS_PER_STEP; ++s) gm = fmaxf(gm, smem_m[s][g]);
        float gl = 0.0f;
        for (int s = 0; s < TOKS_PER_STEP; ++s) {
            const float w = (smem_l[s][g] > 0.0f) ? __expf(smem_m[s][g] - gm) : 0.0f;
            sub_w[s][g] = w;
            gl += smem_l[s][g] * w;
        }
        cta_inv_l[g] = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        Mid_LSE[mid_split_base + g] = (gl > 0.0f) ? (gm + logf(gl)) : -CUDART_INF_F;
    }
    __syncthreads();

    for (int g = 0; g < G_ACT; ++g) {
        const float w = sub_w[sub_tok][g];
        #pragma unroll
        for (int j = 0; j < 8; ++j) smem_acc[sub_tok][blk_m * 8 + j] = acc[g][j] * w;
        __syncthreads();
        if (tid < HEAD_DIM) {
            float sum = 0.0f;
            #pragma unroll
            for (int s = 0; s < TOKS_PER_STEP; ++s) sum += smem_acc[s][tid];
            Mid_O[(mid_split_base + g) * static_cast<int64_t>(HEAD_DIM) + tid] = sum * cta_inv_l[g];
        }
        __syncthreads();
    }
}

// ===========================================================================
// Stage 2: Exact Split-K LSE Reduction (+ Fused Inverse FWHT128 + Fused BF16 BOS Sinks!)
// ===========================================================================
__global__ void e8_paged_attention_stage2_kernel(
    const float* __restrict__ Mid_O,
    const float* __restrict__ Mid_LSE,
    const float* __restrict__ sign_vec,   // optional [128] +/-1 for fused inverse FWHT128
    const float* __restrict__ Q_unrot,    // optional [B, H_kv, G_ACT, 128] unrotated Q for BOS sinks
    const __nv_bfloat16* __restrict__ sink_k_pool,
    const __nv_bfloat16* __restrict__ sink_v_pool,
    const int32_t* __restrict__ block_sink_slot,
    const int32_t* __restrict__ block_sink_len,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ context_lens,
    float* __restrict__ Out,
    float* __restrict__ Out_LSE,
    int H_kv,
    int G_ACT,
    int HEAD_DIM,
    int num_splits,
    int max_num_blocks_per_seq,
    int n_sinks,
    int num_blocks_cap,
    float sm_scale,
    float logits_soft_cap,
    int64_t sliding_window
) {
    const int64_t bh = static_cast<int64_t>(blockIdx.x);
    const int64_t g  = static_cast<int64_t>(blockIdx.y);
    const int64_t d  = static_cast<int64_t>(threadIdx.x);
    const int64_t g_act_64 = static_cast<int64_t>(G_ACT);
    const int64_t d_64 = static_cast<int64_t>(HEAD_DIM);
    const int64_t splits_64 = static_cast<int64_t>(num_splits);

    float gm = -CUDART_INF_F;
    for (int64_t s = 0; s < splits_64; ++s) {
        const float lse = Mid_LSE[(bh * splits_64 + s) * g_act_64 + g];
        gm = fmaxf(gm, lse);
    }
    float acc = 0.0f;
    float denom = 0.0f;
    for (int64_t s = 0; s < splits_64; ++s) {
        const int64_t idx = (bh * splits_64 + s) * g_act_64 + g;
        const float lse = Mid_LSE[idx];
        if (isfinite(lse)) {
            const float w = __expf(lse - gm);
            denom += w;
            acc = fmaf(w, Mid_O[idx * d_64 + d], acc);
        }
    }
    float out_val = (denom > 0.0f) ? (acc / denom) : 0.0f;
    float lse_e8 = (denom > 0.0f) ? (gm + logf(denom)) : -CUDART_INF_F;

    if (sign_vec != nullptr && HEAD_DIM == 128) {
        __shared__ float s_fwht[128];
        out_val = fwht128_cta_safe(out_val, static_cast<int>(d), s_fwht) * sign_vec[d];
    }

    // Fused exact BF16 BOS sink attention & online-softmax LSE merge (works for BOTH E8 & D4!)
    if (sink_k_pool != nullptr && sink_v_pool != nullptr &&
        block_sink_slot != nullptr && block_sink_len != nullptr &&
        Q_unrot != nullptr && block_tables != nullptr && context_lens != nullptr &&
        n_sinks > 0 && HEAD_DIM == 128) {
        const int64_t h_kv_64 = static_cast<int64_t>(H_kv);
        const int64_t b = bh / h_kv_64;
        const int64_t h = bh % h_kv_64;
        const int64_t seq_len = static_cast<int64_t>(context_lens[b]);
        int64_t pblk0 = static_cast<int64_t>(block_tables[b * static_cast<int64_t>(max_num_blocks_per_seq)]);
        if (pblk0 < 0) pblk0 = 0;
        if (pblk0 >= num_blocks_cap) pblk0 = num_blocks_cap - 1;
        const int32_t s_slot = block_sink_slot[pblk0];
        const int32_t s_len  = block_sink_len[pblk0];
        const int64_t needed = (seq_len < n_sinks) ? seq_len : static_cast<int64_t>(n_sinks);
        const int64_t win_lo = (sliding_window > 0 && seq_len > sliding_window) ? (seq_len - sliding_window) : 0;

        if (s_slot >= 0 && static_cast<int64_t>(s_len) >= needed && seq_len > 0 && needed > win_lo) {
            __shared__ float s_wred[4];
            const float q_d = Q_unrot[(bh * g_act_64 + g) * 128LL + d];
            const float inv_soft_cap = (logits_soft_cap > 0.0f) ? (1.0f / logits_soft_cap) : 0.0f;
            float m_s = -CUDART_INF_F;
            float l_s = 0.0f;
            float o_s = 0.0f;
            for (int64_t si = win_lo; si < needed; ++si) {
                const int64_t sk_off = ((static_cast<int64_t>(s_slot) * static_cast<int64_t>(n_sinks) + si) * h_kv_64 + h) * 128LL + d;
                const float ks = __bfloat162float(sink_k_pool[sk_off]);
                const float vs = __bfloat162float(sink_v_pool[sk_off]);
                float prod = q_d * ks;
                prod += __shfl_xor_sync(0xffffffffu, prod, 16);
                prod += __shfl_xor_sync(0xffffffffu, prod, 8);
                prod += __shfl_xor_sync(0xffffffffu, prod, 4);
                prod += __shfl_xor_sync(0xffffffffu, prod, 2);
                prod += __shfl_xor_sync(0xffffffffu, prod, 1);
                if ((d & 31) == 0) s_wred[d >> 5] = prod;
                __syncthreads();
                const float dot = s_wred[0] + s_wred[1] + s_wred[2] + s_wred[3];
                __syncthreads();
                float lg = dot * sm_scale;
                if (logits_soft_cap > 0.0f) lg = logits_soft_cap * tanhf(lg * inv_soft_cap);
                if (lg > m_s) {
                    const float a = (m_s > -CUDART_INF_F) ? __expf(m_s - lg) : 0.0f;
                    l_s = l_s * a + 1.0f;
                    o_s = o_s * a + vs;
                    m_s = lg;
                } else {
                    const float pw = __expf(lg - m_s);
                    l_s += pw;
                    o_s = fmaf(pw, vs, o_s);
                }
            }
            const float lse_sink = (l_s > 0.0f) ? (m_s + logf(l_s)) : -CUDART_INF_F;
            const float o_sink   = (l_s > 0.0f) ? (o_s / l_s) : 0.0f;
            const bool v1 = isfinite(lse_e8);
            const bool v2 = isfinite(lse_sink);
            if (v1 || v2) {
                const float mm = fmaxf(lse_e8, lse_sink);
                const float w1 = v1 ? __expf(lse_e8 - mm) : 0.0f;
                const float w2 = v2 ? __expf(lse_sink - mm) : 0.0f;
                const float dn = fmaxf(w1 + w2, 1e-12f);
                out_val = (w1 * out_val + w2 * o_sink) / dn;
                lse_e8 = mm + logf(dn);
            }
        }
    }

    const int64_t out_base = (bh * g_act_64 + g) * d_64 + d;
    Out[out_base] = out_val;
    if (d == 0) {
        Out_LSE[bh * g_act_64 + g] = lse_e8;
    }
}

// ===========================================================================
// Fused Decode KV Prep Kernel (BOS Sink Capture + 128-pt FWHT + Slot-0 page_mu_k_rot Init)
// Codec-agnostic (works for BOTH E8 & D4!): replaces ~30 PyTorch ops/layer with 1 kernel!
// ===========================================================================
template <typename InT>
__global__ void e8_decode_prep_kv_fused_kernel(
    const InT* __restrict__ k_dec,             // [B, H_kv, 128]
    const InT* __restrict__ v_dec,             // [B, H_kv, 128]
    const int64_t* __restrict__ slot_mapping,  // [B]
    const int32_t* __restrict__ block_tables,  // [B, max_blks]
    const int32_t* __restrict__ context_lens,  // [B]
    const float* __restrict__ sign_vec,        // [128]
    uint8_t* __restrict__ kv_slab,             // [num_blocks, blk_stride]
    __nv_bfloat16* __restrict__ sink_k_pool,   // optional [max_sink_slots+1, n_sinks, H_kv, 128]
    __nv_bfloat16* __restrict__ sink_v_pool,
    int32_t* __restrict__ block_sink_slot,     // optional [num_blocks]
    int32_t* __restrict__ block_sink_len,      // optional [num_blocks]
    float* __restrict__ k_rot_out,             // [B, H_kv, 128]
    float* __restrict__ v_rot_out,             // [B, H_kv, 128]
    int H_kv,
    int max_blks,
    int64_t num_blocks,
    int block_size,
    int block_size_shift,
    int64_t block_size_mask,
    int64_t blk_stride,
    int64_t page_mu_k_off,
    int64_t page_k_absmax_off,
    int use_page_mu_k,
    int sinks_active,
    int n_sinks,
    int max_sink_slots
) {
    const int64_t bh = static_cast<int64_t>(blockIdx.x);
    const int d = threadIdx.x; // 0..127
    const int64_t h_kv_64 = static_cast<int64_t>(H_kv);
    const int64_t b = bh / h_kv_64;
    const int64_t h = bh % h_kv_64;

    const int64_t total_slots = num_blocks * static_cast<int64_t>(block_size);
    const int64_t slot = slot_mapping[b];
    const bool valid = (slot >= 0 && slot < total_slots);
    const int64_t in_off = bh * 128LL + d;

    if (!valid) {
        k_rot_out[in_off] = 0.0f;
        v_rot_out[in_off] = 0.0f;
        return;
    }

    const float kf = to_float<InT>(k_dec[in_off]);
    const float vf = to_float<InT>(v_dec[in_off]);
    const int64_t pblk = slot >> block_size_shift;
    const int64_t blk_off = slot & block_size_mask;
    const int64_t pos = static_cast<int64_t>(context_lens[b]) - 1;

    // 1. CUDAGraph-safe BOS sink eviction / capture
    if (block_sink_slot != nullptr && block_sink_len != nullptr) {
        if (!sinks_active || pos >= block_size) {
            if (h == 0 && d == 0) {
                block_sink_slot[pblk] = -1;
                block_sink_len[pblk] = 0;
            }
        } else if (pos >= 0 && pos < n_sinks && max_sink_slots > 0 && sink_k_pool != nullptr) {
            int64_t pblk0 = static_cast<int64_t>(block_tables[b * static_cast<int64_t>(max_blks)]);
            if (pblk0 < 0) pblk0 = 0;
            if (pblk0 >= num_blocks) pblk0 = num_blocks - 1;
            const int32_t existing = block_sink_slot[pblk0];
            const int32_t slot_id = (pos == 0 && existing < 0)
                ? static_cast<int32_t>(pblk0 % static_cast<int64_t>(max_sink_slots))
                : existing;
            if (h == 0 && d == 0 && pos == 0 && existing < 0) {
                block_sink_slot[pblk0] = slot_id;
            }
            if (slot_id >= 0) {
                const int64_t sk_off = ((static_cast<int64_t>(slot_id) * static_cast<int64_t>(n_sinks) + pos) * h_kv_64 + h) * 128LL + d;
                sink_k_pool[sk_off] = __float2bfloat16(kf);
                sink_v_pool[sk_off] = __float2bfloat16(vf);
                if (h == 0 && d == 0) {
                    const int32_t old_len = block_sink_len[pblk0];
                    const int32_t new_len = (pos == 0) ? 1 : ((pos <= old_len) ? static_cast<int32_t>(pos + 1) : old_len);
                    block_sink_len[pblk0] = new_len;
                }
            }
        }
    }

    // 2. Fused 128-pt FWHT on K and V
    __shared__ float s_fwht[128];
    const float sgn = sign_vec[d];
    float kr = fwht128_cta_safe(kf * sgn, d, s_fwht);
    __syncthreads();
    const float vr = fwht128_cta_safe(vf * sgn, d, s_fwht);

    // 3. Fused Slot-0 page_mu_k_rot init & subtraction
    if (use_page_mu_k && page_mu_k_off >= 0) {
        __half* pmu_ptr = reinterpret_cast<__half*>(kv_slab + pblk * blk_stride + page_mu_k_off) + h * 128LL;
        if (blk_off == 0) {
            const __half kr_h = __float2half_rn(kr);
            pmu_ptr[d] = kr_h;
            kr -= __half2float(kr_h);
            if (d == 0 && page_k_absmax_off >= 0) {
                reinterpret_cast<float*>(kv_slab + pblk * blk_stride + page_k_absmax_off)[h] = 0.0f;
            }
        } else {
            kr -= __half2float(pmu_ptr[d]);
        }
    }

    k_rot_out[in_off] = kr;
    v_rot_out[in_off] = vr;
}

// ===========================================================================
// Kernel 3: Fast CUDA Paged-Dequant for APC Prefix Continuation (HEAD_DIM=128)
//   - Zero Python loops, zero decode_e8_q4_ref, zero .item() syncs!
//   - Supports E8 & 2KB SMEM D4, page_mu_k_rot / global mu_k, fused inverse FWHT128,
//     AND zero-sync GPU BF16 BOS sink overlay!
// ===========================================================================
template <typename OutT, bool IS_D4, bool HAS_K_RAD, bool HAS_V_RAD, bool HAS_K_RES, bool HAS_V_RES>
__global__ void dequant_paged_kv_flat_slab_kernel(
    const uint8_t* __restrict__ K_code_bytes,
    const uint8_t* __restrict__ K_scale_bytes,
    const uint8_t* __restrict__ K_res2_bytes,
    const uint8_t* __restrict__ V_code_bytes,
    const uint8_t* __restrict__ V_scale_bytes,
    const uint8_t* __restrict__ V_res2_bytes,
    const uint8_t* __restrict__ Page_mu_k_bytes,
    int64_t blk_stride,
    const int32_t* __restrict__ block_table_row,
    const void* __restrict__ LUT_BASE,
    const void* __restrict__ LUT_Q2_BASE,
    const float* __restrict__ sign_vec,         // optional [128] +/-1 for fused inverse FWHT128
    const float* __restrict__ global_mu_k,      // optional [H_kv, 128] float32 (used when Page_mu_k_bytes == nullptr)
    const float* __restrict__ static_pre_rope_mu_k, // optional [H_kv, 128] float32 (0-byte per-page mode)
    const float* __restrict__ rope_inv_freq,    // optional [64] float32 RoPE inv_freq
    const __nv_bfloat16* __restrict__ sink_k_pool, // optional [max_sink_slots+1, n_sinks, H_kv, 128]
    const __nv_bfloat16* __restrict__ sink_v_pool,
    const int32_t* __restrict__ block_sink_slot,
    const int32_t* __restrict__ block_sink_len,
    int n_sinks,
    OutT* __restrict__ K_out,                   // [L_slice, H_kv, 128]
    OutT* __restrict__ V_out,                   // [L_slice, H_kv, 128]
    int64_t tok_start,
    int64_t L_slice,
    int H_kv,
    int block_size_shift,
    int64_t block_size_mask,
    float r_lo_k,
    float r_hi_k,
    float r_lo_v,
    float r_hi_v,
    float res_scale_k,
    float res_scale_v
) {
    constexpr int T_PER_CTA = 8;
    constexpr bool ANY_E8_RES = (!IS_D4) && (HAS_K_RES || HAS_V_RES);
    constexpr bool ANY_D4_RES = IS_D4 && (HAS_K_RES || HAS_V_RES);

    const int tid = threadIdx.x; // 0..127
    const int sub_t = tid >> 4;  // 0..7
    const int blk_m = tid & 15;  // 0..15
    const int64_t local_t_base = static_cast<int64_t>(blockIdx.x) * T_PER_CTA;
    const int64_t h = static_cast<int64_t>(blockIdx.y);
    const int64_t h_kv_64 = static_cast<int64_t>(H_kv);

    __shared__ __align__(16) float smem_k[T_PER_CTA][128]; // 4 KB
    __shared__ __align__(16) float smem_v[T_PER_CTA][128]; // 4 KB
    __shared__ float s_fwht[128];                          // 512 B
    __shared__ __align__(16) uint2 smem_d4[IS_D4 ? 256 : 1];
    __shared__ __align__(16) uint2 smem_d4_q2[ANY_D4_RES ? 16 : 1];
    __shared__ __align__(16) uint4 smem_q2[ANY_E8_RES ? 256 : 1];
    __shared__ int s_sink_slot;
    __shared__ int s_sink_len;

    if constexpr (IS_D4) {
        const uint2* d4_glb = reinterpret_cast<const uint2*>(LUT_BASE);
        smem_d4[tid] = d4_glb[tid];
        smem_d4[tid + 128] = d4_glb[tid + 128];
    }
    if constexpr (ANY_D4_RES) {
        if (tid < 16) smem_d4_q2[tid] = reinterpret_cast<const uint2*>(LUT_Q2_BASE)[tid];
    }
    if constexpr (ANY_E8_RES) {
        const uint4* q2_glb = reinterpret_cast<const uint4*>(LUT_Q2_BASE);
        smem_q2[tid] = q2_glb[tid];
        smem_q2[tid + 128] = q2_glb[tid + 128];
    }
    if (tid == 0) {
        if (sink_k_pool != nullptr && n_sinks > 0 && (tok_start + local_t_base) < static_cast<int64_t>(n_sinks)) {
            const int32_t pblk0 = __ldg(&block_table_row[0]);
            s_sink_slot = (pblk0 >= 0) ? __ldg(&block_sink_slot[pblk0]) : -1;
            s_sink_len  = (pblk0 >= 0) ? __ldg(&block_sink_len[pblk0]) : 0;
        } else {
            s_sink_slot = -1;
            s_sink_len  = 0;
        }
    }
    __syncthreads();

    // 1. All 128 threads decode 8 tokens in parallel (16 threads/token x 8 dims/thread)
    const int64_t local_t = local_t_base + sub_t;
    if (local_t < L_slice) {
        const int64_t t = tok_start + local_t;
        const bool is_sink_tok = (s_sink_slot >= 0) && (t < static_cast<int64_t>(s_sink_len)) && (t < static_cast<int64_t>(n_sinks));
        if (!is_sink_tok) {
            const int64_t logical_blk = t >> block_size_shift;
            const int64_t blk_off = t & block_size_mask;
            const int64_t phys_blk = static_cast<int64_t>(__ldg(&block_table_row[logical_blk]));
            const int64_t in_blk_slot_h = blk_off * h_kv_64 + h;
            const int64_t in_blk_code_idx = in_blk_slot_h * 16LL + static_cast<int64_t>(blk_m);
            const uint4* lut_e8_base = IS_D4 ? nullptr : reinterpret_cast<const uint4*>(LUT_BASE);

            // Decode K
            const uint16_t kc = __ldg(&reinterpret_cast<const uint16_t*>(K_code_bytes + phys_blk * blk_stride)[in_blk_code_idx]);
            float ks = 0.0f;
            if constexpr (HAS_K_RAD) {
                const uint32_t packed = __ldg(&reinterpret_cast<const uint32_t*>(K_scale_bytes + phys_blk * blk_stride)[in_blk_slot_h]);
                ks = __half2float(__ushort_as_half(static_cast<uint16_t>(packed & 0xffffu)));
                ks *= ((packed >> (16 + blk_m)) & 1u) ? r_hi_k : r_lo_k;
            } else {
                ks = __half2float(__ldg(&reinterpret_cast<const __half*>(K_scale_bytes + phys_blk * blk_stride)[in_blk_slot_h]));
            }
            uint4 k_raw;
            if constexpr (IS_D4) {
                const uint2 d0 = smem_d4[kc & 0xffu];
                const uint2 d1 = smem_d4[kc >> 8];
                k_raw = make_uint4(d0.x, d0.y, d1.x, d1.y);
            } else {
                k_raw = __ldg(&lut_e8_base[kc]);
            }
            const __half2* kh = reinterpret_cast<const __half2*>(&k_raw);
            float kf[8];
            {
                const float2 f0 = __half22float2(kh[0]);
                const float2 f1 = __half22float2(kh[1]);
                const float2 f2 = __half22float2(kh[2]);
                const float2 f3 = __half22float2(kh[3]);
                kf[0] = f0.x; kf[1] = f0.y; kf[2] = f1.x; kf[3] = f1.y;
                kf[4] = f2.x; kf[5] = f2.y; kf[6] = f3.x; kf[7] = f3.y;
            }
            if constexpr (HAS_K_RES) {
                const uint8_t rc = __ldg(&(K_res2_bytes + phys_blk * blk_stride)[in_blk_code_idx]);
                uint4 r_raw;
                if constexpr (IS_D4) {
                    const uint2 r0 = smem_d4_q2[rc & 0x0fu];
                    const uint2 r1 = smem_d4_q2[rc >> 4];
                    r_raw = make_uint4(r0.x, r0.y, r1.x, r1.y);
                } else {
                    r_raw = smem_q2[rc];
                }
                const __half2* rh = reinterpret_cast<const __half2*>(&r_raw);
                const float2 r0 = __half22float2(rh[0]);
                const float2 r1 = __half22float2(rh[1]);
                const float2 r2 = __half22float2(rh[2]);
                const float2 r3 = __half22float2(rh[3]);
                kf[0] = fmaf(r0.x, res_scale_k, kf[0]); kf[1] = fmaf(r0.y, res_scale_k, kf[1]);
                kf[2] = fmaf(r1.x, res_scale_k, kf[2]); kf[3] = fmaf(r1.y, res_scale_k, kf[3]);
                kf[4] = fmaf(r2.x, res_scale_k, kf[4]); kf[5] = fmaf(r2.y, res_scale_k, kf[5]);
                kf[6] = fmaf(r3.x, res_scale_k, kf[6]); kf[7] = fmaf(r3.y, res_scale_k, kf[7]);
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) kf[j] *= ks;

            if (Page_mu_k_bytes != nullptr) {
                const uint4* mu_blk = reinterpret_cast<const uint4*>(Page_mu_k_bytes + phys_blk * blk_stride);
                const uint4 mu_raw = __ldg(&mu_blk[h * 16LL + static_cast<int64_t>(blk_m)]);
                const __half2* muh = reinterpret_cast<const __half2*>(&mu_raw);
                const float2 m0 = __half22float2(muh[0]);
                const float2 m1 = __half22float2(muh[1]);
                const float2 m2 = __half22float2(muh[2]);
                const float2 m3 = __half22float2(muh[3]);
                kf[0] += m0.x; kf[1] += m0.y; kf[2] += m1.x; kf[3] += m1.y;
                kf[4] += m2.x; kf[5] += m2.y; kf[6] += m3.x; kf[7] += m3.y;
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) smem_k[sub_t][blk_m * 8 + j] = kf[j];

            // Decode V
            const uint16_t vc = __ldg(&reinterpret_cast<const uint16_t*>(V_code_bytes + phys_blk * blk_stride)[in_blk_code_idx]);
            float vs = 0.0f;
            if constexpr (HAS_V_RAD) {
                const uint32_t packed = __ldg(&reinterpret_cast<const uint32_t*>(V_scale_bytes + phys_blk * blk_stride)[in_blk_slot_h]);
                vs = __half2float(__ushort_as_half(static_cast<uint16_t>(packed & 0xffffu)));
                vs *= ((packed >> (16 + blk_m)) & 1u) ? r_hi_v : r_lo_v;
            } else {
                vs = __half2float(__ldg(&reinterpret_cast<const __half*>(V_scale_bytes + phys_blk * blk_stride)[in_blk_slot_h]));
            }
            uint4 v_raw;
            if constexpr (IS_D4) {
                const uint2 d0 = smem_d4[vc & 0xffu];
                const uint2 d1 = smem_d4[vc >> 8];
                v_raw = make_uint4(d0.x, d0.y, d1.x, d1.y);
            } else {
                v_raw = __ldg(&lut_e8_base[vc]);
            }
            const __half2* vh = reinterpret_cast<const __half2*>(&v_raw);
            float vf[8];
            {
                const float2 f0 = __half22float2(vh[0]);
                const float2 f1 = __half22float2(vh[1]);
                const float2 f2 = __half22float2(vh[2]);
                const float2 f3 = __half22float2(vh[3]);
                vf[0] = f0.x; vf[1] = f0.y; vf[2] = f1.x; vf[3] = f1.y;
                vf[4] = f2.x; vf[5] = f2.y; vf[6] = f3.x; vf[7] = f3.y;
            }
            if constexpr (HAS_V_RES) {
                const uint8_t rc = __ldg(&(V_res2_bytes + phys_blk * blk_stride)[in_blk_code_idx]);
                uint4 r_raw;
                if constexpr (IS_D4) {
                    const uint2 r0 = smem_d4_q2[rc & 0x0fu];
                    const uint2 r1 = smem_d4_q2[rc >> 4];
                    r_raw = make_uint4(r0.x, r0.y, r1.x, r1.y);
                } else {
                    r_raw = smem_q2[rc];
                }
                const __half2* rh = reinterpret_cast<const __half2*>(&r_raw);
                const float2 r0 = __half22float2(rh[0]);
                const float2 r1 = __half22float2(rh[1]);
                const float2 r2 = __half22float2(rh[2]);
                const float2 r3 = __half22float2(rh[3]);
                vf[0] = fmaf(r0.x, res_scale_v, vf[0]); vf[1] = fmaf(r0.y, res_scale_v, vf[1]);
                vf[2] = fmaf(r1.x, res_scale_v, vf[2]); vf[3] = fmaf(r1.y, res_scale_v, vf[3]);
                vf[4] = fmaf(r2.x, res_scale_v, vf[4]); vf[5] = fmaf(r2.y, res_scale_v, vf[5]);
                vf[6] = fmaf(r3.x, res_scale_v, vf[6]); vf[7] = fmaf(r3.y, res_scale_v, vf[7]);
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) smem_v[sub_t][blk_m * 8 + j] = vf[j] * vs;
        }
    }
    __syncthreads();

    // 2. Optional fused inverse FWHT128 (x_rot @ R.T = FWHT(x_rot) * sign_vec) + sink overlay + coalesced write
    const float sgn = (sign_vec != nullptr) ? sign_vec[tid] : 1.0f;
    const float gmu = (Page_mu_k_bytes == nullptr && global_mu_k != nullptr) ? global_mu_k[h * 128LL + tid] : 0.0f;

    for (int r = 0; r < T_PER_CTA; ++r) {
        const int64_t lt = local_t_base + r;
        if (lt >= L_slice) break;
        const int64_t t = tok_start + lt;
        const int64_t out_idx = (lt * h_kv_64 + h) * 128LL + tid;
        const bool is_sink_tok = (s_sink_slot >= 0) && (t < static_cast<int64_t>(s_sink_len)) && (t < static_cast<int64_t>(n_sinks));

        if (is_sink_tok) {
            const int64_t s_idx = ((static_cast<int64_t>(s_sink_slot) * static_cast<int64_t>(n_sinks) + t) * h_kv_64 + h) * 128LL + tid;
            K_out[out_idx] = from_float<OutT>(__bfloat162float(sink_k_pool[s_idx]));
            V_out[out_idx] = from_float<OutT>(__bfloat162float(sink_v_pool[s_idx]));
            continue;
        }

        float kv = smem_k[r][tid];
        float vv = smem_v[r][tid];
        if (sign_vec != nullptr) {
            kv = fwht128_cta_safe(kv, tid, s_fwht) * sgn;
            __syncthreads();
            vv = fwht128_cta_safe(vv, tid, s_fwht) * sgn;
            __syncthreads();
        }
        if (Page_mu_k_bytes == nullptr && static_pre_rope_mu_k != nullptr && rope_inv_freq != nullptr) {
            const int pair_c = tid & 63;
            const float pos_f = static_cast<float>(t);
            float sa, ca;
            __sincosf(pos_f * rope_inv_freq[pair_c], &sa, &ca);
            const float* mu_h = static_pre_rope_mu_k + h * 128LL;
            const float m0 = mu_h[pair_c];
            const float m1 = mu_h[pair_c + 64];
            kv += (tid < 64) ? (m0 * ca - m1 * sa) : (m0 * sa + m1 * ca);
        } else if (Page_mu_k_bytes == nullptr && global_mu_k != nullptr) {
            kv += gmu;
        }
        K_out[out_idx] = from_float<OutT>(kv);
        V_out[out_idx] = from_float<OutT>(vv);
    }
}

// ===========================================================================
// Lattice Quantizers & Fused Paged Encoders (E8 T2-S2 FP16 + D4 16-entry SMEM + Fused FWHT128)
// ===========================================================================
__device__ __forceinline__ void nearest_e8_dev(const float u[8], float out[8]) {
    float z0[8], z1[8];
    int sum0 = 0, worst0 = 0;
    float best_delta0 = 1e30f, sse0 = 0.0f, step0_w = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float r = rintf(u[j]);
        z0[j] = r;
        sum0 += static_cast<int>(r);
        float diff = u[j] - r;
        float step = (diff >= 0.0f) ? 1.0f : -1.0f;
        float d_alt = (r + step - u[j]);
        float delta = d_alt * d_alt - diff * diff;
        sse0 = fmaf(diff, diff, sse0);
        if (delta < best_delta0) {
            best_delta0 = delta;
            worst0 = j;
            step0_w = step;
        }
    }
    if (sum0 & 1) {
        sse0 += best_delta0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j == worst0) z0[j] += step0_w;
        }
    }

    int sum1 = 0, worst1 = 0;
    float best_delta1 = 1e30f, sse1 = 0.0f, step1_w = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float uh = u[j] - 0.5f;
        float r = rintf(uh);
        z1[j] = r + 0.5f;
        sum1 += static_cast<int>(r);
        float diff = uh - r;
        float step = (diff >= 0.0f) ? 1.0f : -1.0f;
        float d_alt = (r + step - uh);
        float delta = d_alt * d_alt - diff * diff;
        sse1 = fmaf(diff, diff, sse1);
        if (delta < best_delta1) {
            best_delta1 = delta;
            worst1 = j;
            step1_w = step;
        }
    }
    if (sum1 & 1) {
        sse1 += best_delta1;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j == worst1) z1[j] += step1_w;
        }
    }
    const bool pick1 = (sse1 < sse0);
    #pragma unroll
    for (int j = 0; j < 8; ++j) out[j] = pick1 ? z1[j] : z0[j];
}

__device__ __forceinline__ void nearest_d4_dev(const float u[4], float out[4]) {
    int sum = 0, worst = 0;
    float best_delta = 1e30f, step_w = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float r = rintf(u[j]);
        out[j] = r;
        sum += static_cast<int>(r);
        float diff = u[j] - r;
        float step = (diff >= 0.0f) ? 1.0f : -1.0f;
        float d_alt = (r + step - u[j]);
        float delta = d_alt * d_alt - diff * diff;
        if (delta < best_delta) {
            best_delta = delta;
            worst = j;
            step_w = step;
        }
    }
    if (sum & 1) out[worst] += step_w;
}

__device__ __forceinline__ uint8_t encode_d4_block_with_y(
    const float u[4], const float s_g4inv[16], const float s_a4[4], float y_out[4]
) {
    float shifted[4], q4[4];
    nearest_d4_dev(u, y_out);
    #pragma unroll
    for (int j = 0; j < 4; ++j) shifted[j] = (y_out[j] - s_a4[j]) * 0.25f;
    nearest_d4_dev(shifted, q4);
    float q4_sq = q4[0]*q4[0] + q4[1]*q4[1] + q4[2]*q4[2] + q4[3]*q4[3];
    if (q4_sq > 0.01f) {
        float lo = 0.0f, hi = 1.0f;
        float best_y[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int it = 0; it < 6; ++it) {
            float mid = 0.5f * (lo + hi);
            float um[4], ym[4], sm[4], qm[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) um[j] = u[j] * mid;
            nearest_d4_dev(um, ym);
            #pragma unroll
            for (int j = 0; j < 4; ++j) sm[j] = (ym[j] - s_a4[j]) * 0.25f;
            nearest_d4_dev(sm, qm);
            float qm_sq = qm[0]*qm[0] + qm[1]*qm[1] + qm[2]*qm[2] + qm[3]*qm[3];
            if (qm_sq < 0.01f) {
                lo = mid;
                #pragma unroll
                for (int j = 0; j < 4; ++j) best_y[j] = ym[j];
            } else {
                hi = mid;
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) y_out[j] = best_y[j];
    }
    uint32_t code = 0u;
    #pragma unroll
    for (int col = 0; col < 4; ++col) {
        float val = 0.0f;
        #pragma unroll
        for (int row = 0; row < 4; ++row) val = fmaf(y_out[row], s_g4inv[row * 4 + col], val);
        const int bi = static_cast<int>(lrintf(val)) & 3;
        code |= (static_cast<uint32_t>(bi) << (2 * col));
    }
    return static_cast<uint8_t>(code);
}

// Fast E8 Vector Encoder (with T2-S2 pure-FP16 half2 SMEM-broadcast Stage-2!)
template <int HEAD_DIM, typename InT, bool ENABLE_RES_Q2>
__device__ __forceinline__ void encode_and_store_vector_e8_v4(
    const InT* __restrict__ vec_ptr,
    const float s_ginv[64],
    const float s_a[8],
    const uint4* __restrict__ s_lut_q2,
    const __half* __restrict__ s_lut_q2_halfnorm,
    uint16_t* __restrict__ code_blk,
    uint8_t* __restrict__ scale_blk_bytes,
    int packed_scale_rmask,
    uint8_t* __restrict__ rmask_blk_bytes,
    int rmask_elem_bytes,
    uint8_t* __restrict__ res2_blk,
    float* __restrict__ page_absmax_ptr,
    int64_t in_blk_slot_h,
    int m,
    int lane_in_warp,
    unsigned group_mask,
    float opt_s,
    int use_rad1b,
    int use_res2,
    float res_scale,
    float r_thr,
    float r_lo,
    float r_hi
) {
    constexpr int BLOCKS_PER_TOK = HEAD_DIM / 8;

    float x[8];
    float blk_sq = 0.0f;
    float blk_absmax = 0.0f;
    const InT* xptr = vec_ptr + m * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float fv = to_float<InT>(xptr[j]);
        x[j] = fv;
        blk_sq += fv * fv;
        blk_absmax = fmaxf(blk_absmax, fabsf(fv));
    }

    if (page_absmax_ptr != nullptr) {
        const float tok_absmax = warp_reduce_max_w<BLOCKS_PER_TOK>(blk_absmax, group_mask);
        if (m == 0) {
            atomic_max_pos_float(page_absmax_ptr, tok_absmax);
        }
    }

    const float tok_sq = warp_reduce_sum_w<BLOCKS_PER_TOK>(blk_sq, group_mask);
    const float tok_rms = sqrtf(fmaxf(tok_sq * (1.0f / static_cast<float>(HEAD_DIM)), 1e-16f));

    int rbit = 0;
    float r_mult = 1.0f;
    float s_eff = tok_rms * opt_s;
    if (use_rad1b) {
        const float blk_norm = sqrtf(blk_sq) / tok_rms;
        rbit = (blk_norm > r_thr) ? 1 : 0;
        r_mult = rbit ? r_hi : r_lo;
        s_eff *= r_mult;
    }

    uint32_t rm = 0u;
    if (use_rad1b) {
        const unsigned ballot = __ballot_sync(group_mask, rbit);
        if constexpr (BLOCKS_PER_TOK == 32) {
            rm = static_cast<uint32_t>(ballot);
        } else if constexpr (BLOCKS_PER_TOK == 16) {
            rm = static_cast<uint32_t>((lane_in_warp & 16) ? (ballot >> 16) : (ballot & 0xffffu));
        } else {
            const int shift = lane_in_warp & ~7;
            rm = static_cast<uint32_t>((ballot >> shift) & 0xffu);
        }
    }

    const float inv_s = 1.0f / fmaxf(s_eff, 1e-12f);
    float u[8], y[8], q4[8], shifted[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) u[j] = x[j] * inv_s;

    nearest_e8_dev(u, y);
    #pragma unroll
    for (int j = 0; j < 8; ++j) shifted[j] = (y[j] - s_a[j]) * 0.25f;
    nearest_e8_dev(shifted, q4);
    float q4_sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) q4_sq += q4[j] * q4[j];

    if (q4_sq > 0.01f) {
        float lo = 0.0f, hi = 1.0f;
        float best_y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int it = 0; it < 6; ++it) {
            const float mid = 0.5f * (lo + hi);
            float um[8], ym[8], qm[8], sm[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) um[j] = u[j] * mid;
            nearest_e8_dev(um, ym);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sm[j] = (ym[j] - s_a[j]) * 0.25f;
            nearest_e8_dev(sm, qm);
            float qm_sq = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) qm_sq += qm[j] * qm[j];
            if (qm_sq < 0.01f) {
                lo = mid;
                #pragma unroll
                for (int j = 0; j < 8; ++j) best_y[j] = ym[j];
            } else {
                hi = mid;
            }
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) y[j] = best_y[j];
    }

    uint32_t code = 0u;
    #pragma unroll
    for (int col = 0; col < 8; ++col) {
        float val = 0.0f;
        #pragma unroll
        for (int row = 0; row < 8; ++row) val = fmaf(y[row], s_ginv[row * 8 + col], val);
        const int bi = static_cast<int>(lrintf(val)) & 3;
        code |= (static_cast<uint32_t>(bi) << (2 * col));
    }
    const int64_t in_blk_code_idx = in_blk_slot_h * static_cast<int64_t>(BLOCKS_PER_TOK) + static_cast<int64_t>(m);
    code_blk[in_blk_code_idx] = static_cast<uint16_t>(code);

    float num_acc = 0.0f, den_acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float yt = y[j] * r_mult;
        num_acc = fmaf(x[j], yt, num_acc);
        den_acc = fmaf(yt, yt, den_acc);
    }
    const float num1 = warp_reduce_sum_w<BLOCKS_PER_TOK>(num_acc, group_mask);
    const float den1 = warp_reduce_sum_w<BLOCKS_PER_TOK>(den_acc, group_mask);
    float s_star = fmaxf(num1 / fmaxf(den1, 1e-12f), 1e-6f);

    if constexpr (ENABLE_RES_Q2) {
        if (use_res2 && res2_blk != nullptr && s_lut_q2 != nullptr) {
            // T2-S2 Variant B: Pure-FP16 half2 SMEM-broadcast Stage-2 (4.5 KB SMEM, 0 B spills!)
            // Supports BOTH non-radial (r_mult == 1.0) AND radial-V q4+q2+rad1b (r_mult in {r_lo, r_hi})!
            const float s_rm = s_star * r_mult;
            const float inv_res = 1.0f / fmaxf(s_rm * res_scale, 1e-12f);
            float r_u[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                r_u[j] = fminf(fmaxf((x[j] - s_rm * y[j]) * inv_res, -16.0f), 16.0f);
            }
            const __half2 rh0 = __floats2half2_rn(r_u[0], r_u[1]);
            const __half2 rh1 = __floats2half2_rn(r_u[2], r_u[3]);
            const __half2 rh2 = __floats2half2_rn(r_u[4], r_u[5]);
            const __half2 rh3 = __floats2half2_rn(r_u[6], r_u[7]);

            __half best_sc = __float2half_rn(-65000.0f);
            int best_k = 0;
            #pragma unroll 8
            for (int k = 0; k < 256; ++k) {
                const uint4 cu = s_lut_q2[k];
                const __half2* ch = reinterpret_cast<const __half2*>(&cu);
                __half2 acc_h = __hmul2(rh0, ch[0]);
                acc_h = __hfma2(rh1, ch[1], acc_h);
                acc_h = __hfma2(rh2, ch[2], acc_h);
                acc_h = __hfma2(rh3, ch[3], acc_h);
                const __half sc = __hadd(__hadd(__low2half(acc_h), __high2half(acc_h)), s_lut_q2_halfnorm[k]);
                if (__hgt(sc, best_sc)) {
                    best_sc = sc;
                    best_k = k;
                }
            }
            res2_blk[in_blk_code_idx] = static_cast<uint8_t>(best_k);

            const uint4 best_u = s_lut_q2[best_k];
            const __half2* bh = reinterpret_cast<const __half2*>(&best_u);
            const float2 b0 = __half22float2(bh[0]);
            const float2 b1 = __half22float2(bh[1]);
            const float2 b2 = __half22float2(bh[2]);
            const float2 b3 = __half22float2(bh[3]);
            const float y2[8] = {b0.x, b0.y, b1.x, b1.y, b2.x, b2.y, b3.x, b3.y};
            float num2_acc = 0.0f, den2_acc = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float c_tot = fmaf(res_scale, y2[j], y[j]) * r_mult;
                num2_acc = fmaf(x[j], c_tot, num2_acc);
                den2_acc = fmaf(c_tot, c_tot, den2_acc);
            }
            const float num2 = warp_reduce_sum_w<BLOCKS_PER_TOK>(num2_acc, group_mask);
            const float den2 = warp_reduce_sum_w<BLOCKS_PER_TOK>(den2_acc, group_mask);
            s_star = fmaxf(num2 / fmaxf(den2, 1e-12f), 1e-6f);
        }
    }

    if (m == 0) {
        const __half hs = __float2half(s_star);
        if (packed_scale_rmask) {
            uint32_t* sr_blk = reinterpret_cast<uint32_t*>(scale_blk_bytes);
            sr_blk[in_blk_slot_h] = static_cast<uint32_t>(__half_as_ushort(hs)) | ((rm & 0xffffu) << 16);
        } else {
            __half* s_blk = reinterpret_cast<__half*>(scale_blk_bytes);
            s_blk[in_blk_slot_h] = hs;
            if (use_rad1b && rmask_blk_bytes != nullptr) {
                if (rmask_elem_bytes == 4) {
                    reinterpret_cast<uint32_t*>(rmask_blk_bytes)[in_blk_slot_h] = rm;
                } else if (rmask_elem_bytes == 2) {
                    reinterpret_cast<uint16_t*>(rmask_blk_bytes)[in_blk_slot_h] = static_cast<uint16_t>(rm & 0xffffu);
                }
            }
        }
    }
}

// Fast D4 Vector Encoder (HEAD_DIM=128, 2 x 4D blocks per lane + tiny 16-entry SMEM Stage-2!)
template <typename InT, bool ENABLE_RES_Q2>
__device__ __forceinline__ void encode_and_store_vector_d4_v4(
    const InT* __restrict__ vec_ptr,
    const float s_g4inv[16],
    const float s_a4[4],
    const float4* __restrict__ s_d4_c2,
    const float* __restrict__ s_d4_hn,
    uint16_t* __restrict__ code_blk,
    uint8_t* __restrict__ scale_blk_bytes,
    int packed_scale_rmask,
    uint8_t* __restrict__ res2_blk,
    float* __restrict__ page_absmax_ptr,
    int64_t in_blk_slot_h,
    int m,
    int lane_in_warp,
    unsigned group_mask,
    float opt_s,
    int use_rad1b,
    int use_res2,
    float res_scale,
    float r_thr,
    float r_lo,
    float r_hi
) {
    float x[8];
    float blk_sq = 0.0f;
    float blk_absmax = 0.0f;
    const InT* xptr = vec_ptr + m * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float fv = to_float<InT>(xptr[j]);
        x[j] = fv;
        blk_sq += fv * fv;
        blk_absmax = fmaxf(blk_absmax, fabsf(fv));
    }

    if (page_absmax_ptr != nullptr) {
        const float tok_absmax = warp_reduce_max_w<16>(blk_absmax, group_mask);
        if (m == 0) atomic_max_pos_float(page_absmax_ptr, tok_absmax);
    }

    const float tok_sq = warp_reduce_sum_w<16>(blk_sq, group_mask);
    const float tok_rms = sqrtf(fmaxf(tok_sq * (1.0f / 128.0f), 1e-16f));

    int rbit = 0;
    float r_mult = 1.0f;
    float s_eff = tok_rms * opt_s;
    if (use_rad1b) {
        const float blk_norm = sqrtf(blk_sq) / tok_rms;
        rbit = (blk_norm > r_thr) ? 1 : 0;
        r_mult = rbit ? r_hi : r_lo;
        s_eff *= r_mult;
    }

    uint32_t rm = 0u;
    if (use_rad1b) {
        const unsigned ballot = __ballot_sync(group_mask, rbit);
        rm = static_cast<uint32_t>((lane_in_warp & 16) ? (ballot >> 16) : (ballot & 0xffffu));
    }

    const float inv_s = 1.0f / fmaxf(s_eff, 1e-12f);
    const float u0[4] = {x[0]*inv_s, x[1]*inv_s, x[2]*inv_s, x[3]*inv_s};
    const float u1[4] = {x[4]*inv_s, x[5]*inv_s, x[6]*inv_s, x[7]*inv_s};
    float y0[4], y1[4];
    const uint8_t c0 = encode_d4_block_with_y(u0, s_g4inv, s_a4, y0);
    const uint8_t c1 = encode_d4_block_with_y(u1, s_g4inv, s_a4, y1);
    const int64_t in_blk_code_idx = in_blk_slot_h * 16LL + static_cast<int64_t>(m);
    code_blk[in_blk_code_idx] = static_cast<uint16_t>(c0) | (static_cast<uint16_t>(c1) << 8);

    float y[8] = {y0[0], y0[1], y0[2], y0[3], y1[0], y1[1], y1[2], y1[3]};
    float num_acc = 0.0f, den_acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float yt = y[j] * r_mult;
        num_acc = fmaf(x[j], yt, num_acc);
        den_acc = fmaf(yt, yt, den_acc);
    }
    const float num1 = warp_reduce_sum_w<16>(num_acc, group_mask);
    const float den1 = warp_reduce_sum_w<16>(den_acc, group_mask);
    float s_star = fmaxf(num1 / fmaxf(den1, 1e-12f), 1e-6f);

    if constexpr (ENABLE_RES_Q2) {
        if (use_res2 && res2_blk != nullptr && s_d4_c2 != nullptr) {
            const float s_rm = s_star * r_mult;
            const float inv_res = 1.0f / fmaxf(s_rm * res_scale, 1e-12f);
            const float r00 = (x[0] - s_rm * y[0]) * inv_res;
            const float r01 = (x[1] - s_rm * y[1]) * inv_res;
            const float r02 = (x[2] - s_rm * y[2]) * inv_res;
            const float r03 = (x[3] - s_rm * y[3]) * inv_res;
            const float r10 = (x[4] - s_rm * y[4]) * inv_res;
            const float r11 = (x[5] - s_rm * y[5]) * inv_res;
            const float r12 = (x[6] - s_rm * y[6]) * inv_res;
            const float r13 = (x[7] - s_rm * y[7]) * inv_res;

            float best0 = 1e30f, best1 = 1e30f;
            int k0 = 0, k1 = 0;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                const float4 cv = s_d4_c2[k];
                const float hn = s_d4_hn[k];
                float sc0 = fmaf(-cv.x, r00, fmaf(-cv.y, r01, fmaf(-cv.z, r02, fmaf(-cv.w, r03, hn))));
                if (sc0 < best0) { best0 = sc0; k0 = k; }
                float sc1 = fmaf(-cv.x, r10, fmaf(-cv.y, r11, fmaf(-cv.z, r12, fmaf(-cv.w, r13, hn))));
                if (sc1 < best1) { best1 = sc1; k1 = k; }
            }
            res2_blk[in_blk_code_idx] = static_cast<uint8_t>((k0 & 0x0f) | ((k1 & 0x0f) << 4));

            const float4 bc0 = s_d4_c2[k0];
            const float4 bc1 = s_d4_c2[k1];
            const float y2[8] = {bc0.x, bc0.y, bc0.z, bc0.w, bc1.x, bc1.y, bc1.z, bc1.w};
            float num2_acc = 0.0f, den2_acc = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float c_tot = fmaf(res_scale, y2[j], y[j]) * r_mult;
                num2_acc = fmaf(x[j], c_tot, num2_acc);
                den2_acc = fmaf(c_tot, c_tot, den2_acc);
            }
            const float num2 = warp_reduce_sum_w<16>(num2_acc, group_mask);
            const float den2 = warp_reduce_sum_w<16>(den2_acc, group_mask);
            s_star = fmaxf(num2 / fmaxf(den2, 1e-12f), 1e-6f);
        }
    }

    if (m == 0) {
        const __half hs = __float2half(s_star);
        if (packed_scale_rmask) {
            uint32_t* sr_blk = reinterpret_cast<uint32_t*>(scale_blk_bytes);
            sr_blk[in_blk_slot_h] = static_cast<uint32_t>(__half_as_ushort(hs)) | ((rm & 0xffffu) << 16);
        } else {
            __half* s_blk = reinterpret_cast<__half*>(scale_blk_bytes);
            s_blk[in_blk_slot_h] = hs;
        }
    }
}

template <int HEAD_DIM, typename InT, bool ENABLE_RES_Q2>
__global__ void reshape_and_cache_e8_v3_kernel(
    const InT* __restrict__ key_rot,
    const InT* __restrict__ value_rot,
    uint8_t* __restrict__ k_code_bytes,
    int64_t k_code_blk_byte_stride,
    uint8_t* __restrict__ k_scale_bytes,
    int64_t k_scale_blk_byte_stride,
    int k_packed_scale_rmask,
    uint8_t* __restrict__ k_rmask_bytes,
    int64_t k_rmask_blk_byte_stride,
    int k_rmask_elem_bytes,
    uint8_t* __restrict__ k_res2_bytes,
    int64_t k_res2_blk_byte_stride,
    uint8_t* __restrict__ v_code_bytes,
    int64_t v_code_blk_byte_stride,
    uint8_t* __restrict__ v_scale_bytes,
    int64_t v_scale_blk_byte_stride,
    int v_packed_scale_rmask,
    uint8_t* __restrict__ v_rmask_bytes,
    int64_t v_rmask_blk_byte_stride,
    int v_rmask_elem_bytes,
    uint8_t* __restrict__ v_res2_bytes,
    int64_t v_res2_blk_byte_stride,
    uint8_t* __restrict__ page_k_absmax_bytes,
    int64_t page_k_absmax_blk_byte_stride,
    const int64_t* __restrict__ slot_mapping,
    const float* __restrict__ G_inv,
    const float* __restrict__ a_vec,
    const uint4* __restrict__ LUT_Q2_H2,
    int64_t num_tokens,
    int64_t total_slots_cap,
    int H_kv,
    int block_size_shift,
    int64_t block_size_mask,
    float opt_s_k,
    float opt_s_v,
    int k_use_rad1b,
    int v_use_rad1b,
    int k_use_res2,
    int v_use_res2,
    float res_scale_k,
    float res_scale_v,
    float r_thr,
    float r_lo,
    float r_hi
) {
    constexpr int BLOCKS_PER_TOK = HEAD_DIM / 8;

    __shared__ float s_ginv[64];
    __shared__ float s_a[8];
    __shared__ __align__(16) uint4 s_lut_q2[ENABLE_RES_Q2 ? 256 : 1];
    __shared__ __half s_lut_q2_hn[ENABLE_RES_Q2 ? 256 : 1];
    if (threadIdx.x < 64) s_ginv[threadIdx.x] = G_inv[threadIdx.x];
    if (threadIdx.x < 8)  s_a[threadIdx.x]    = a_vec[threadIdx.x];
    if constexpr (ENABLE_RES_Q2) {
        const uint4 c_raw = LUT_Q2_H2[threadIdx.x];
        s_lut_q2[threadIdx.x] = c_raw;
        const __half2* ch = reinterpret_cast<const __half2*>(&c_raw);
        __half2 sq = __hmul2(ch[0], ch[0]);
        sq = __hfma2(ch[1], ch[1], sq);
        sq = __hfma2(ch[2], ch[2], sq);
        sq = __hfma2(ch[3], ch[3], sq);
        const float n2 = __half2float(__low2half(sq)) + __half2float(__high2half(sq));
        s_lut_q2_hn[threadIdx.x] = __float2half_rn(-0.5f * n2);
    }
    __syncthreads();

    const int64_t gid = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x)
                      + static_cast<int64_t>(threadIdx.x);
    const int64_t pair_idx = gid / static_cast<int64_t>(BLOCKS_PER_TOK);
    const int m = static_cast<int>(gid & (BLOCKS_PER_TOK - 1));
    const int64_t h_kv_64 = static_cast<int64_t>(H_kv);
    const int64_t total_pairs = num_tokens * h_kv_64;
    if (pair_idx >= total_pairs) return;

    const int64_t tok = pair_idx / h_kv_64;
    const int64_t h   = pair_idx % h_kv_64;

    const int64_t slot = slot_mapping[tok];
    if (slot < 0 || slot >= total_slots_cap) return;

    const int64_t phys_blk = slot >> block_size_shift;
    const int64_t blk_off  = slot & block_size_mask;
    const int64_t in_blk_slot_h = blk_off * h_kv_64 + h;

    const int lane_in_warp = threadIdx.x & 31;
    const unsigned group_mask = lane_group_mask<BLOCKS_PER_TOK>(lane_in_warp);
    const int64_t in_off = pair_idx * static_cast<int64_t>(HEAD_DIM);

    float* k_absmax_ptr = (page_k_absmax_bytes != nullptr)
        ? (reinterpret_cast<float*>(page_k_absmax_bytes + phys_blk * page_k_absmax_blk_byte_stride) + h)
        : nullptr;

    encode_and_store_vector_e8_v4<HEAD_DIM, InT, ENABLE_RES_Q2>(
        key_rot + in_off, s_ginv, s_a,
        ENABLE_RES_Q2 ? s_lut_q2 : nullptr,
        ENABLE_RES_Q2 ? s_lut_q2_hn : nullptr,
        reinterpret_cast<uint16_t*>(k_code_bytes + phys_blk * k_code_blk_byte_stride),
        k_scale_bytes + phys_blk * k_scale_blk_byte_stride,
        k_packed_scale_rmask,
        (k_rmask_bytes != nullptr) ? (k_rmask_bytes + phys_blk * k_rmask_blk_byte_stride) : nullptr,
        k_rmask_elem_bytes,
        (k_res2_bytes != nullptr) ? (k_res2_bytes + phys_blk * k_res2_blk_byte_stride) : nullptr,
        k_absmax_ptr,
        in_blk_slot_h, m, lane_in_warp, group_mask,
        opt_s_k, k_use_rad1b, k_use_res2, res_scale_k, r_thr, r_lo, r_hi
    );
    encode_and_store_vector_e8_v4<HEAD_DIM, InT, ENABLE_RES_Q2>(
        value_rot + in_off, s_ginv, s_a,
        ENABLE_RES_Q2 ? s_lut_q2 : nullptr,
        ENABLE_RES_Q2 ? s_lut_q2_hn : nullptr,
        reinterpret_cast<uint16_t*>(v_code_bytes + phys_blk * v_code_blk_byte_stride),
        v_scale_bytes + phys_blk * v_scale_blk_byte_stride,
        v_packed_scale_rmask,
        (v_rmask_bytes != nullptr) ? (v_rmask_bytes + phys_blk * v_rmask_blk_byte_stride) : nullptr,
        v_rmask_elem_bytes,
        (v_res2_bytes != nullptr) ? (v_res2_bytes + phys_blk * v_res2_blk_byte_stride) : nullptr,
        nullptr,
        in_blk_slot_h, m, lane_in_warp, group_mask,
        opt_s_v, v_use_rad1b, v_use_res2, res_scale_v, r_thr, r_lo, r_hi
    );
}

template <typename InT, bool ENABLE_RES_Q2>
__global__ void reshape_and_cache_d4_v4_kernel(
    const InT* __restrict__ key_rot,
    const InT* __restrict__ value_rot,
    uint8_t* __restrict__ k_code_bytes,
    uint8_t* __restrict__ k_scale_bytes,
    int k_packed_scale_rmask,
    uint8_t* __restrict__ k_res2_bytes,
    uint8_t* __restrict__ v_code_bytes,
    uint8_t* __restrict__ v_scale_bytes,
    int v_packed_scale_rmask,
    uint8_t* __restrict__ v_res2_bytes,
    uint8_t* __restrict__ page_k_absmax_bytes,
    int64_t blk_stride,
    const int64_t* __restrict__ slot_mapping,
    const float* __restrict__ G4_inv,
    const float* __restrict__ a4_vec,
    const uint2* __restrict__ LUT_D4_Q2,
    int64_t num_tokens,
    int64_t total_slots_cap,
    int H_kv,
    int block_size_shift,
    int64_t block_size_mask,
    float opt_s_k,
    float opt_s_v,
    int k_use_rad1b,
    int v_use_rad1b,
    int k_use_res2,
    int v_use_res2,
    float res_scale_k,
    float res_scale_v,
    float r_thr,
    float r_lo,
    float r_hi
) {
    __shared__ float s_g4inv[16];
    __shared__ float s_a4[4];
    __shared__ __align__(16) float4 s_d4_c2[ENABLE_RES_Q2 ? 16 : 1];
    __shared__ float s_d4_hn[ENABLE_RES_Q2 ? 16 : 1];
    if (threadIdx.x < 16) s_g4inv[threadIdx.x] = G4_inv[threadIdx.x];
    if (threadIdx.x < 4)  s_a4[threadIdx.x]    = a4_vec[threadIdx.x];
    if constexpr (ENABLE_RES_Q2) {
        if (threadIdx.x < 16) {
            const uint2 u = LUT_D4_Q2[threadIdx.x];
            const __half2* h2 = reinterpret_cast<const __half2*>(&u);
            const float2 f0 = __half22float2(h2[0]);
            const float2 f1 = __half22float2(h2[1]);
            s_d4_c2[threadIdx.x] = make_float4(f0.x, f0.y, f1.x, f1.y);
            s_d4_hn[threadIdx.x] = 0.5f * (f0.x*f0.x + f0.y*f0.y + f1.x*f1.x + f1.y*f1.y);
        }
    }
    __syncthreads();

    const int64_t gid = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x)
                      + static_cast<int64_t>(threadIdx.x);
    const int64_t pair_idx = gid >> 4;
    const int m = static_cast<int>(gid & 15);
    const int64_t h_kv_64 = static_cast<int64_t>(H_kv);
    if (pair_idx >= num_tokens * h_kv_64) return;

    const int64_t tok = pair_idx / h_kv_64;
    const int64_t h   = pair_idx % h_kv_64;
    const int64_t slot = slot_mapping[tok];
    if (slot < 0 || slot >= total_slots_cap) return;

    const int64_t phys_blk = slot >> block_size_shift;
    const int64_t blk_off  = slot & block_size_mask;
    const int64_t in_blk_slot_h = blk_off * h_kv_64 + h;
    const int lane_in_warp = threadIdx.x & 31;
    const unsigned group_mask = lane_group_mask<16>(lane_in_warp);
    const int64_t in_off = pair_idx * 128LL;

    float* k_absmax_ptr = (page_k_absmax_bytes != nullptr)
        ? (reinterpret_cast<float*>(page_k_absmax_bytes + phys_blk * blk_stride) + h)
        : nullptr;

    encode_and_store_vector_d4_v4<InT, ENABLE_RES_Q2>(
        key_rot + in_off, s_g4inv, s_a4,
        ENABLE_RES_Q2 ? s_d4_c2 : nullptr, ENABLE_RES_Q2 ? s_d4_hn : nullptr,
        reinterpret_cast<uint16_t*>(k_code_bytes + phys_blk * blk_stride),
        k_scale_bytes + phys_blk * blk_stride, k_packed_scale_rmask,
        (k_res2_bytes != nullptr) ? (k_res2_bytes + phys_blk * blk_stride) : nullptr,
        k_absmax_ptr, in_blk_slot_h, m, lane_in_warp, group_mask,
        opt_s_k, k_use_rad1b, k_use_res2, res_scale_k, r_thr, r_lo, r_hi
    );
    encode_and_store_vector_d4_v4<InT, ENABLE_RES_Q2>(
        value_rot + in_off, s_g4inv, s_a4,
        ENABLE_RES_Q2 ? s_d4_c2 : nullptr, ENABLE_RES_Q2 ? s_d4_hn : nullptr,
        reinterpret_cast<uint16_t*>(v_code_bytes + phys_blk * blk_stride),
        v_scale_bytes + phys_blk * blk_stride, v_packed_scale_rmask,
        (v_res2_bytes != nullptr) ? (v_res2_bytes + phys_blk * blk_stride) : nullptr,
        nullptr, in_blk_slot_h, m, lane_in_warp, group_mask,
        opt_s_v, v_use_rad1b, v_use_res2, res_scale_v, r_thr, r_lo, r_hi
    );
}

// ---------------------------------------------------------------------------
// Kernel 4: Fused FWHT128 + page_mu_k + E8/D4 Flat-Slab Encoder (1 launch per layer!)
//   128 threads/CTA handling 8 (tok, h) pairs at 100% warp occupancy!
//   page_mu_mode:
//     0 = no page_mu_k handling
//     1 = decode mode: blk_off==0 initializes page_mu_k_rot & zeros page_k_absmax, encodes 0;
//                      blk_off>0 subtracts page_mu_k_rot!
//     2 = prefill mode: subtracts already-frozen page_mu_k_rot!
//     3 = 0-byte static_pre_rope_mean mode: subtracts RoPE(static_pre_rope_mu_k, pos) analytically!
// ---------------------------------------------------------------------------
template <typename InT, bool IS_D4, bool ENABLE_RES_Q2>
__global__ void fwht128_reshape_and_cache_flat_slab_kernel(
    const InT* __restrict__ key_raw,
    const InT* __restrict__ value_raw,
    const float* __restrict__ sign_vec,
    uint8_t* __restrict__ k_code_bytes,
    uint8_t* __restrict__ k_scale_bytes,
    int k_packed_scale_rmask,
    uint8_t* __restrict__ k_res2_bytes,
    uint8_t* __restrict__ v_code_bytes,
    uint8_t* __restrict__ v_scale_bytes,
    int v_packed_scale_rmask,
    uint8_t* __restrict__ v_res2_bytes,
    uint8_t* __restrict__ page_mu_k_bytes,
    uint8_t* __restrict__ page_k_absmax_bytes,
    int64_t blk_stride,
    const int64_t* __restrict__ slot_mapping,
    const float* __restrict__ G_inv,
    const float* __restrict__ a_vec,
    const void* __restrict__ LUT_Q2_BASE,
    const float* __restrict__ static_pre_rope_mu_k,
    const float* __restrict__ rope_inv_freq,
    const int32_t* __restrict__ token_positions,
    int64_t num_tokens,
    int64_t total_slots_cap,
    int H_kv,
    int block_size_shift,
    int64_t block_size_mask,
    int page_mu_mode,
    float opt_s_k,
    float opt_s_v,
    int k_use_rad1b,
    int v_use_rad1b,
    int k_use_res2,
    int v_use_res2,
    float res_scale_k,
    float res_scale_v,
    float r_thr,
    float r_lo,
    float r_hi
) {
    constexpr int P_PER_CTA = 8;
    const int tid = threadIdx.x; // 0..127
    const int64_t h_kv_64 = static_cast<int64_t>(H_kv);
    const int64_t total_pairs = num_tokens * h_kv_64;
    const int64_t pair_base = static_cast<int64_t>(blockIdx.x) * P_PER_CTA;

    __shared__ __align__(16) float smem_k[P_PER_CTA][128]; // 4 KB
    __shared__ __align__(16) float smem_v[P_PER_CTA][128]; // 4 KB
    __shared__ float s_fwht[128];                          // 512 B
    __shared__ float s_ginv[IS_D4 ? 16 : 64];
    __shared__ float s_a[IS_D4 ? 4 : 8];
    __shared__ __align__(16) uint4 s_lut_q2[(!IS_D4 && ENABLE_RES_Q2) ? 256 : 1];
    __shared__ __half s_lut_q2_hn[(!IS_D4 && ENABLE_RES_Q2) ? 256 : 1];
    __shared__ __align__(16) float4 s_d4_c2[(IS_D4 && ENABLE_RES_Q2) ? 16 : 1];
    __shared__ float s_d4_hn[(IS_D4 && ENABLE_RES_Q2) ? 16 : 1];

    if constexpr (IS_D4) {
        if (tid < 16) s_ginv[tid] = G_inv[tid];
        if (tid < 4)  s_a[tid]    = a_vec[tid];
        if constexpr (ENABLE_RES_Q2) {
            if (tid < 16) {
                const uint2 u = reinterpret_cast<const uint2*>(LUT_Q2_BASE)[tid];
                const __half2* h2 = reinterpret_cast<const __half2*>(&u);
                const float2 f0 = __half22float2(h2[0]);
                const float2 f1 = __half22float2(h2[1]);
                s_d4_c2[tid] = make_float4(f0.x, f0.y, f1.x, f1.y);
                s_d4_hn[tid] = 0.5f * (f0.x*f0.x + f0.y*f0.y + f1.x*f1.x + f1.y*f1.y);
            }
        }
    } else {
        if (tid < 64) s_ginv[tid] = G_inv[tid];
        if (tid < 8)  s_a[tid]    = a_vec[tid];
        if constexpr (ENABLE_RES_Q2) {
            const uint4* q2_glb = reinterpret_cast<const uint4*>(LUT_Q2_BASE);
            for (int i = tid; i < 256; i += 128) {
                const uint4 c_raw = q2_glb[i];
                s_lut_q2[i] = c_raw;
                const __half2* ch = reinterpret_cast<const __half2*>(&c_raw);
                __half2 sq = __hmul2(ch[0], ch[0]);
                sq = __hfma2(ch[1], ch[1], sq);
                sq = __hfma2(ch[2], ch[2], sq);
                sq = __hfma2(ch[3], ch[3], sq);
                const float n2 = __half2float(__low2half(sq)) + __half2float(__high2half(sq));
                s_lut_q2_hn[i] = __float2half_rn(-0.5f * n2);
            }
        }
    }
    const float sgn = sign_vec[tid];
    __syncthreads();

    // 1. Rotate K & V via FWHT128 and apply page_mu_mode
    for (int r = 0; r < P_PER_CTA; ++r) {
        const int64_t p = pair_base + r;
        if (p >= total_pairs) break;
        const int64_t tok = p / h_kv_64;
        const int64_t h   = p % h_kv_64;
        const int64_t slot = slot_mapping[tok];
        if (slot < 0 || slot >= total_slots_cap) continue;

        const int64_t phys_blk = slot >> block_size_shift;
        const int64_t blk_off  = slot & block_size_mask;
        const int64_t in_off   = p * 128LL + tid;

        float kf_raw = to_float<InT>(key_raw[in_off]);
        if (page_mu_mode == 3 && static_pre_rope_mu_k != nullptr && rope_inv_freq != nullptr && token_positions != nullptr) {
            const int pair_c = tid & 63;
            const float pos_f = static_cast<float>(token_positions[tok]);
            float sa, ca;
            __sincosf(pos_f * rope_inv_freq[pair_c], &sa, &ca);
            const float* mu_h = static_pre_rope_mu_k + h * 128LL;
            const float m0 = mu_h[pair_c];
            const float m1 = mu_h[pair_c + 64];
            kf_raw -= (tid < 64) ? (m0 * ca - m1 * sa) : (m0 * sa + m1 * ca);
        }
        float kr = fwht128_cta_safe(kf_raw * sgn, tid, s_fwht);
        __syncthreads();
        if (page_mu_mode == 1 && page_mu_k_bytes != nullptr) {
            __half* pmu_ptr = reinterpret_cast<__half*>(page_mu_k_bytes + phys_blk * blk_stride) + h * 128LL;
            if (blk_off == 0) {
                const __half hkr = __float2half_rn(kr);
                pmu_ptr[tid] = hkr;
                if (tid == 0 && page_k_absmax_bytes != nullptr) {
                    reinterpret_cast<float*>(page_k_absmax_bytes + phys_blk * blk_stride)[h] = 0.0f;
                }
                kr -= __half2float(hkr);
            } else {
                kr -= __half2float(pmu_ptr[tid]);
            }
        } else if (page_mu_mode == 2 && page_mu_k_bytes != nullptr) {
            const __half* pmu_ptr = reinterpret_cast<const __half*>(page_mu_k_bytes + phys_blk * blk_stride) + h * 128LL;
            kr -= __half2float(pmu_ptr[tid]);
        }
        smem_k[r][tid] = kr;

        float vr = fwht128_cta_safe(to_float<InT>(value_raw[in_off]) * sgn, tid, s_fwht);
        __syncthreads();
        smem_v[r][tid] = vr;
    }
    __syncthreads();

    // 2. Encode all 8 pairs simultaneously at 100% warp occupancy (16 threads/pair)
    const int sub_p = tid >> 4;
    const int m     = tid & 15;
    const int64_t pair_idx = pair_base + sub_p;
    if (pair_idx >= total_pairs) return;

    const int64_t tok = pair_idx / h_kv_64;
    const int64_t h   = pair_idx % h_kv_64;
    const int64_t slot = slot_mapping[tok];
    if (slot < 0 || slot >= total_slots_cap) return;

    const int64_t phys_blk = slot >> block_size_shift;
    const int64_t blk_off  = slot & block_size_mask;
    const int64_t in_blk_slot_h = blk_off * h_kv_64 + h;
    const int lane_in_warp = tid & 31;
    const unsigned group_mask = lane_group_mask<16>(lane_in_warp);

    float* k_absmax_ptr = (page_k_absmax_bytes != nullptr)
        ? (reinterpret_cast<float*>(page_k_absmax_bytes + phys_blk * blk_stride) + h)
        : nullptr;

    if constexpr (IS_D4) {
        encode_and_store_vector_d4_v4<float, ENABLE_RES_Q2>(
            smem_k[sub_p], s_ginv, s_a,
            ENABLE_RES_Q2 ? s_d4_c2 : nullptr, ENABLE_RES_Q2 ? s_d4_hn : nullptr,
            reinterpret_cast<uint16_t*>(k_code_bytes + phys_blk * blk_stride),
            k_scale_bytes + phys_blk * blk_stride, k_packed_scale_rmask,
            (k_res2_bytes != nullptr) ? (k_res2_bytes + phys_blk * blk_stride) : nullptr,
            k_absmax_ptr, in_blk_slot_h, m, lane_in_warp, group_mask,
            opt_s_k, k_use_rad1b, k_use_res2, res_scale_k, r_thr, r_lo, r_hi
        );
        encode_and_store_vector_d4_v4<float, ENABLE_RES_Q2>(
            smem_v[sub_p], s_ginv, s_a,
            ENABLE_RES_Q2 ? s_d4_c2 : nullptr, ENABLE_RES_Q2 ? s_d4_hn : nullptr,
            reinterpret_cast<uint16_t*>(v_code_bytes + phys_blk * blk_stride),
            v_scale_bytes + phys_blk * blk_stride, v_packed_scale_rmask,
            (v_res2_bytes != nullptr) ? (v_res2_bytes + phys_blk * blk_stride) : nullptr,
            nullptr, in_blk_slot_h, m, lane_in_warp, group_mask,
            opt_s_v, v_use_rad1b, v_use_res2, res_scale_v, r_thr, r_lo, r_hi
        );
    } else {
        encode_and_store_vector_e8_v4<128, float, ENABLE_RES_Q2>(
            smem_k[sub_p], s_ginv, s_a,
            ENABLE_RES_Q2 ? s_lut_q2 : nullptr, ENABLE_RES_Q2 ? s_lut_q2_hn : nullptr,
            reinterpret_cast<uint16_t*>(k_code_bytes + phys_blk * blk_stride),
            k_scale_bytes + phys_blk * blk_stride, k_packed_scale_rmask,
            nullptr, 0,
            (k_res2_bytes != nullptr) ? (k_res2_bytes + phys_blk * blk_stride) : nullptr,
            k_absmax_ptr, in_blk_slot_h, m, lane_in_warp, group_mask,
            opt_s_k, k_use_rad1b, k_use_res2, res_scale_k, r_thr, r_lo, r_hi
        );
        encode_and_store_vector_e8_v4<128, float, ENABLE_RES_Q2>(
            smem_v[sub_p], s_ginv, s_a,
            ENABLE_RES_Q2 ? s_lut_q2 : nullptr, ENABLE_RES_Q2 ? s_lut_q2_hn : nullptr,
            reinterpret_cast<uint16_t*>(v_code_bytes + phys_blk * blk_stride),
            v_scale_bytes + phys_blk * blk_stride, v_packed_scale_rmask,
            nullptr, 0,
            (v_res2_bytes != nullptr) ? (v_res2_bytes + phys_blk * blk_stride) : nullptr,
            nullptr, in_blk_slot_h, m, lane_in_warp, group_mask,
            opt_s_v, v_use_rad1b, v_use_res2, res_scale_v, r_thr, r_lo, r_hi
        );
    }
}

// ---------------------------------------------------------------------------
// Kernel 5: Fused Batched Prefill Page-Local James-Stein mu_k + FWHT128 (0 B spills!)
//   Computes exact 2-pass James-Stein shrunk mu_k + FWHT128 rotation for ALL new
//   prefill pages across ALL sequences in ONE single CUDA launch!
// ---------------------------------------------------------------------------
template <typename InT>
__global__ void compute_page_js_mu_k_flat_slab_kernel(
    const InT* __restrict__ key_raw,           // [N_pre, H_kv, 128]
    const int64_t* __restrict__ slot_mapping,  // [N_pre]
    const float* __restrict__ sign_vec,        // [128]
    const int32_t* __restrict__ page_starts,   // [num_pages] slot-0 token index in key_raw
    const int32_t* __restrict__ page_js_starts,// [num_pages] JS mean start index (skips BOS sinks on page 0)
    const int32_t* __restrict__ page_ends,     // [num_pages] exclusive end index in key_raw
    uint8_t* __restrict__ kv_slab,             // [num_blocks, blk_stride]
    int64_t page_mu_k_off,
    int64_t page_k_absmax_off,
    int64_t blk_stride,
    int64_t total_slots_cap,
    int H_kv,
    int block_size_shift,
    float snr_sq_gate
) {
    const int p = static_cast<int>(blockIdx.x);
    const int64_t h = static_cast<int64_t>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x); // 0..127

    const int t_slot0 = page_starts[p];
    const int64_t slot0 = slot_mapping[t_slot0];
    if (slot0 < 0 || slot0 >= total_slots_cap) return;
    const int64_t pblk = slot0 >> block_size_shift;

    const int t0 = page_js_starts[p];
    const int t1 = page_ends[p];
    const int cnt = t1 - t0;
    if (cnt <= 0) return;

    const int64_t h_kv_64 = static_cast<int64_t>(H_kv);
    const float inv_n = 1.0f / static_cast<float>(cnt);

    // Pass 1: exact mean
    float sum = 0.0f;
    for (int t = t0; t < t1; ++t) {
        const int64_t idx = (static_cast<int64_t>(t) * h_kv_64 + h) * 128LL + d;
        sum += to_float<InT>(key_raw[idx]);
    }
    const float mu = sum * inv_n;

    // Pass 2: exact unbiased=False variance (cancellation-safe on Qwen2.5 +/-414 DC outliers!)
    float var_sum = 0.0f;
    for (int t = t0; t < t1; ++t) {
        const int64_t idx = (static_cast<int64_t>(t) * h_kv_64 + h) * 128LL + d;
        const float diff = to_float<InT>(key_raw[idx]) - mu;
        var_sum = fmaf(diff, diff, var_sum);
    }
    const float var = var_sum * inv_n;
    const float mu2 = mu * mu;
    const float snr_sq = mu2 / (var + 1e-8f);
    float js_w = 1.0f - var / (static_cast<float>(cnt) * mu2 + 1e-8f);
    js_w = fminf(fmaxf(js_w, 0.0f), 1.0f);
    const float mu_js = (snr_sq > snr_sq_gate) ? (mu * js_w) : 0.0f;

    __shared__ float s_fwht[128];
    const float mu_rot = fwht128_cta_safe(mu_js * sign_vec[d], d, s_fwht);

    if (page_mu_k_off >= 0) {
        __half* pmu_ptr = reinterpret_cast<__half*>(kv_slab + pblk * blk_stride + page_mu_k_off) + h * 128LL;
        pmu_ptr[d] = __float2half_rn(mu_rot);
    }
    if (d == 0 && page_k_absmax_off >= 0) {
        reinterpret_cast<float*>(kv_slab + pblk * blk_stride + page_k_absmax_off)[h] = 0.0f;
    }
}

// ===========================================================================
// Dispatch Helpers
// ===========================================================================
template <int NUM_WARPS, bool ROW1_ACTIVE, bool IS_D4>
void launch_mma_v6_paged_modes(
    dim3 grid, cudaStream_t stream,
    bool has_k_rad, bool has_v_rad, bool has_k_res, bool has_v_res,
    const float* Q, const float* Q_bias,
    const uint8_t* K_code_b, const uint8_t* K_scale_b, const uint8_t* K_res2_b,
    const uint8_t* V_code_b, const uint8_t* V_scale_b, const uint8_t* V_res2_b,
    const uint8_t* Page_mu_b,
    const float* static_pre_rope_mu_k, const float* rope_inv_freq,
    int64_t blk_stride,
    const int32_t* block_tables, const int32_t* context_lens, const int32_t* start_offsets,
    const int32_t* block_sink_slot, const int32_t* block_sink_len, int n_sinks, int num_blocks_cap,
    const void* LUT_BASE, const void* LUT_Q2_BASE, const float* sign_vec,
    float* Mid_O, float* Mid_LSE,
    int G_ACT, int H_kv, int max_num_blocks_per_seq,
    int block_size_shift, int64_t block_size_mask, int num_splits,
    float sm_scale, float r_lo_k, float r_ratio_k, float r_lo_v, float r_ratio_v,
    float res_scale_k, float res_scale_v, float logits_soft_cap,
    int64_t sliding_window, int64_t scalar_start_offset
) {
    constexpr int BLOCK = NUM_WARPS * 32;
    #define LAUNCH_PM(KR, VR, K2, V2) \
        mma_v6_paged_stage1_kernel<NUM_WARPS, ROW1_ACTIVE, IS_D4, KR, VR, K2, V2><<<grid, BLOCK, 0, stream>>>( \
            Q, Q_bias, K_code_b, K_scale_b, K_res2_b, V_code_b, V_scale_b, V_res2_b, \
            Page_mu_b, static_pre_rope_mu_k, rope_inv_freq, blk_stride, block_tables, context_lens, start_offsets, \
            block_sink_slot, block_sink_len, n_sinks, num_blocks_cap, \
            LUT_BASE, LUT_Q2_BASE, sign_vec, Mid_O, Mid_LSE, \
            G_ACT, H_kv, max_num_blocks_per_seq, block_size_shift, block_size_mask, num_splits, \
            sm_scale, r_lo_k, r_ratio_k, r_lo_v, r_ratio_v, res_scale_k, res_scale_v, \
            logits_soft_cap, sliding_window, scalar_start_offset)

    if (!has_k_rad && !has_v_rad && !has_k_res && !has_v_res) {
        LAUNCH_PM(false, false, false, false);
    } else if (has_k_rad && has_v_rad && !has_k_res && !has_v_res) {
        LAUNCH_PM(true, true, false, false);
    } else if (!has_k_rad && has_v_rad && has_k_res && !has_v_res) {
        LAUNCH_PM(false, true, true, false);
    } else if (!has_k_rad && !has_v_rad && has_k_res && has_v_res) {
        LAUNCH_PM(false, false, true, true);
    } else if (!has_k_rad && has_v_rad && has_k_res && has_v_res) {
        LAUNCH_PM(false, true, true, true);
    } else {
        TORCH_CHECK(false, "Unsupported Paged MMA v6 flag combo: k_rad=", has_k_rad,
                    " v_rad=", has_v_rad, " k_res=", has_k_res, " v_res=", has_v_res);
    }
    #undef LAUNCH_PM
}

template <typename OutT, bool IS_D4>
void launch_dequant_paged_modes(
    dim3 grid, cudaStream_t stream,
    bool has_k_rad, bool has_v_rad, bool has_k_res, bool has_v_res,
    const uint8_t* K_code_b, const uint8_t* K_scale_b, const uint8_t* K_res2_b,
    const uint8_t* V_code_b, const uint8_t* V_scale_b, const uint8_t* V_res2_b,
    const uint8_t* Page_mu_b, int64_t blk_stride,
    const int32_t* block_table_row,
    const void* LUT_BASE, const void* LUT_Q2_BASE,
    const float* sign_vec, const float* global_mu_k,
    const float* static_pre_rope_mu_k, const float* rope_inv_freq,
    const __nv_bfloat16* sink_k_pool, const __nv_bfloat16* sink_v_pool,
    const int32_t* block_sink_slot, const int32_t* block_sink_len, int n_sinks,
    OutT* K_out, OutT* V_out,
    int64_t tok_start, int64_t L_slice, int H_kv,
    int block_size_shift, int64_t block_size_mask,
    float r_lo_k, float r_hi_k, float r_lo_v, float r_hi_v,
    float res_scale_k, float res_scale_v
) {
    #define LAUNCH_DQ(KR, VR, K2, V2) \
        dequant_paged_kv_flat_slab_kernel<OutT, IS_D4, KR, VR, K2, V2><<<grid, 128, 0, stream>>>( \
            K_code_b, K_scale_b, K_res2_b, V_code_b, V_scale_b, V_res2_b, Page_mu_b, blk_stride, \
            block_table_row, LUT_BASE, LUT_Q2_BASE, sign_vec, global_mu_k, \
            static_pre_rope_mu_k, rope_inv_freq, \
            sink_k_pool, sink_v_pool, block_sink_slot, block_sink_len, n_sinks, \
            K_out, V_out, tok_start, L_slice, H_kv, block_size_shift, block_size_mask, \
            r_lo_k, r_hi_k, r_lo_v, r_hi_v, res_scale_k, res_scale_v)

    if (!has_k_rad && !has_v_rad && !has_k_res && !has_v_res) {
        LAUNCH_DQ(false, false, false, false);
    } else if (has_k_rad && has_v_rad && !has_k_res && !has_v_res) {
        LAUNCH_DQ(true, true, false, false);
    } else if (!has_k_rad && has_v_rad && has_k_res && !has_v_res) {
        LAUNCH_DQ(false, true, true, false);
    } else if (!has_k_rad && !has_v_rad && has_k_res && has_v_res) {
        LAUNCH_DQ(false, false, true, true);
    } else if (!has_k_rad && has_v_rad && has_k_res && has_v_res) {
        LAUNCH_DQ(false, true, true, true);
    } else {
        TORCH_CHECK(false, "Unsupported dequant_paged_kv flag combo: k_rad=", has_k_rad,
                    " v_rad=", has_v_rad, " k_res=", has_k_res, " v_res=", has_v_res);
    }
    #undef LAUNCH_DQ
}

template <int HEAD_DIM, bool HAS_RAD1B, bool HAS_RES_Q2>
void dispatch_paged_gact(
    int G_ACT, dim3 grid, cudaStream_t stream,
    const float* Q, const float* Q_bias,
    const uint8_t* K_code_b, int64_t kc_st,
    const uint8_t* K_scale_b, int64_t ks_st, int km_eb,
    const uint8_t* K_rmask_b, int64_t krm_st, int krm_eb, int k_pack,
    const uint8_t* K_res2_b, int64_t kr2_st,
    const uint8_t* V_code_b, int64_t vc_st,
    const uint8_t* V_scale_b, int64_t vs_st, int vm_eb,
    const uint8_t* V_rmask_b, int64_t vrm_st, int vrm_eb, int v_pack,
    const uint8_t* V_res2_b, int64_t vr2_st,
    const uint8_t* Page_mu_b, int64_t pmu_st,
    const float* static_pre_rope_mu_k, const float* rope_inv_freq,
    const int32_t* block_tables, const int32_t* context_lens, const int32_t* start_offsets,
    const uint4* LUT_Q4_H2, const uint4* LUT_Q2_H2, const float* sign_vec,
    float* Mid_O, float* Mid_LSE,
    int H_kv, int max_num_blocks_per_seq, int block_size_shift, int64_t block_size_mask,
    int num_splits, float sm_scale,
    float r_lo_k, float r_hi_k, float r_lo_v, float r_hi_v,
    float res_scale_k, float res_scale_v,
    float logits_soft_cap, int64_t sliding_window, int64_t scalar_start_offset
) {
    #define LAUNCH_PG(GVAL) \
        e8_paged_attention_stage1_kernel<HEAD_DIM, GVAL, HAS_RAD1B, HAS_RES_Q2><<<grid, THREADS_PER_CTA, 0, stream>>>( \
            Q, Q_bias, \
            K_code_b, kc_st, K_scale_b, ks_st, km_eb, K_rmask_b, krm_st, krm_eb, k_pack, K_res2_b, kr2_st, \
            V_code_b, vc_st, V_scale_b, vs_st, vm_eb, V_rmask_b, vrm_st, vrm_eb, v_pack, V_res2_b, vr2_st, \
            Page_mu_b, pmu_st, static_pre_rope_mu_k, rope_inv_freq, block_tables, context_lens, start_offsets, LUT_Q4_H2, LUT_Q2_H2, sign_vec, Mid_O, Mid_LSE, \
            H_kv, max_num_blocks_per_seq, block_size_shift, block_size_mask, num_splits, sm_scale, \
            r_lo_k, r_hi_k, r_lo_v, r_hi_v, res_scale_k, res_scale_v, logits_soft_cap, sliding_window, scalar_start_offset)
    switch (G_ACT) {
        case 1:  LAUNCH_PG(1);  break;
        case 2:  LAUNCH_PG(2);  break;
        case 4:  LAUNCH_PG(4);  break;
        case 5:  LAUNCH_PG(5);  break;
        case 6:  LAUNCH_PG(6);  break;
        case 7:  LAUNCH_PG(7);  break;
        case 8:  LAUNCH_PG(8);  break;
        case 16: LAUNCH_PG(16); break;
        default: TORCH_CHECK(false, "Unsupported G_ACT=", G_ACT, " (supported: 1, 2, 4, 5, 6, 7, 8, 16)");
    }
    #undef LAUNCH_PG
}

template <bool HAS_RAD1B, bool HAS_RES_Q2>
void dispatch_paged_head_dim(
    int HEAD_DIM, int G_ACT, dim3 grid, cudaStream_t stream,
    const float* Q, const float* Q_bias,
    const uint8_t* K_code_b, int64_t kc_st,
    const uint8_t* K_scale_b, int64_t ks_st, int km_eb,
    const uint8_t* K_rmask_b, int64_t krm_st, int krm_eb, int k_pack,
    const uint8_t* K_res2_b, int64_t kr2_st,
    const uint8_t* V_code_b, int64_t vc_st,
    const uint8_t* V_scale_b, int64_t vs_st, int vm_eb,
    const uint8_t* V_rmask_b, int64_t vrm_st, int vrm_eb, int v_pack,
    const uint8_t* V_res2_b, int64_t vr2_st,
    const uint8_t* Page_mu_b, int64_t pmu_st,
    const float* static_pre_rope_mu_k, const float* rope_inv_freq,
    const int32_t* block_tables, const int32_t* context_lens, const int32_t* start_offsets,
    const uint4* LUT_Q4_H2, const uint4* LUT_Q2_H2, const float* sign_vec,
    float* Mid_O, float* Mid_LSE,
    int H_kv, int max_num_blocks_per_seq, int block_size_shift, int64_t block_size_mask,
    int num_splits, float sm_scale,
    float r_lo_k, float r_hi_k, float r_lo_v, float r_hi_v,
    float res_scale_k, float res_scale_v,
    float logits_soft_cap, int64_t sliding_window, int64_t scalar_start_offset
) {
    switch (HEAD_DIM) {
        case 64:
            dispatch_paged_gact<64, HAS_RAD1B, HAS_RES_Q2>(
                G_ACT, grid, stream, Q, Q_bias,
                K_code_b, kc_st, K_scale_b, ks_st, km_eb, K_rmask_b, krm_st, krm_eb, k_pack, K_res2_b, kr2_st,
                V_code_b, vc_st, V_scale_b, vs_st, vm_eb, V_rmask_b, vrm_st, vrm_eb, v_pack, V_res2_b, vr2_st,
                Page_mu_b, pmu_st, static_pre_rope_mu_k, rope_inv_freq, block_tables, context_lens, start_offsets, LUT_Q4_H2, LUT_Q2_H2, sign_vec, Mid_O, Mid_LSE,
                H_kv, max_num_blocks_per_seq, block_size_shift, block_size_mask, num_splits, sm_scale,
                r_lo_k, r_hi_k, r_lo_v, r_hi_v, res_scale_k, res_scale_v, logits_soft_cap, sliding_window, scalar_start_offset);
            break;
        case 128:
            dispatch_paged_gact<128, HAS_RAD1B, HAS_RES_Q2>(
                G_ACT, grid, stream, Q, Q_bias,
                K_code_b, kc_st, K_scale_b, ks_st, km_eb, K_rmask_b, krm_st, krm_eb, k_pack, K_res2_b, kr2_st,
                V_code_b, vc_st, V_scale_b, vs_st, vm_eb, V_rmask_b, vrm_st, vrm_eb, v_pack, V_res2_b, vr2_st,
                Page_mu_b, pmu_st, static_pre_rope_mu_k, rope_inv_freq, block_tables, context_lens, start_offsets, LUT_Q4_H2, LUT_Q2_H2, sign_vec, Mid_O, Mid_LSE,
                H_kv, max_num_blocks_per_seq, block_size_shift, block_size_mask, num_splits, sm_scale,
                r_lo_k, r_hi_k, r_lo_v, r_hi_v, res_scale_k, res_scale_v, logits_soft_cap, sliding_window, scalar_start_offset);
            break;
        case 256:
            dispatch_paged_gact<256, HAS_RAD1B, HAS_RES_Q2>(
                G_ACT, grid, stream, Q, Q_bias,
                K_code_b, kc_st, K_scale_b, ks_st, km_eb, K_rmask_b, krm_st, krm_eb, k_pack, K_res2_b, kr2_st,
                V_code_b, vc_st, V_scale_b, vs_st, vm_eb, V_rmask_b, vrm_st, vrm_eb, v_pack, V_res2_b, vr2_st,
                Page_mu_b, pmu_st, static_pre_rope_mu_k, rope_inv_freq, block_tables, context_lens, start_offsets, LUT_Q4_H2, LUT_Q2_H2, sign_vec, Mid_O, Mid_LSE,
                H_kv, max_num_blocks_per_seq, block_size_shift, block_size_mask, num_splits, sm_scale,
                r_lo_k, r_hi_k, r_lo_v, r_hi_v, res_scale_k, res_scale_v, logits_soft_cap, sliding_window, scalar_start_offset);
            break;
        default:
            TORCH_CHECK(false, "Unsupported HEAD_DIM=", HEAD_DIM, " (supported: 64, 128, 256)");
    }
}

void launch_paged_stage1_dispatch(
    bool has_rad, bool has_res, int HEAD_DIM, int G_ACT, dim3 grid, cudaStream_t stream,
    const float* Q, const float* Q_bias,
    const uint8_t* K_code_b, int64_t kc_st,
    const uint8_t* K_scale_b, int64_t ks_st, int km_eb,
    const uint8_t* K_rmask_b, int64_t krm_st, int krm_eb, int k_pack,
    const uint8_t* K_res2_b, int64_t kr2_st,
    const uint8_t* V_code_b, int64_t vc_st,
    const uint8_t* V_scale_b, int64_t vs_st, int vm_eb,
    const uint8_t* V_rmask_b, int64_t vrm_st, int vrm_eb, int v_pack,
    const uint8_t* V_res2_b, int64_t vr2_st,
    const uint8_t* Page_mu_b, int64_t pmu_st,
    const float* static_pre_rope_mu_k, const float* rope_inv_freq,
    const int32_t* block_tables, const int32_t* context_lens, const int32_t* start_offsets,
    const uint4* LUT_Q4_H2, const uint4* LUT_Q2_H2, const float* sign_vec,
    float* Mid_O, float* Mid_LSE,
    int H_kv, int max_num_blocks_per_seq, int block_size_shift, int64_t block_size_mask,
    int num_splits, float sm_scale,
    float r_lo_k, float r_hi_k, float r_lo_v, float r_hi_v,
    float res_scale_k, float res_scale_v,
    float logits_soft_cap, int64_t sliding_window, int64_t scalar_start_offset
) {
    if (!has_rad && !has_res) {
        dispatch_paged_head_dim<false, false>(
            HEAD_DIM, G_ACT, grid, stream, Q, Q_bias,
            K_code_b, kc_st, K_scale_b, ks_st, km_eb, K_rmask_b, krm_st, krm_eb, k_pack, K_res2_b, kr2_st,
            V_code_b, vc_st, V_scale_b, vs_st, vm_eb, V_rmask_b, vrm_st, vrm_eb, v_pack, V_res2_b, vr2_st,
            Page_mu_b, pmu_st, static_pre_rope_mu_k, rope_inv_freq, block_tables, context_lens, start_offsets, LUT_Q4_H2, LUT_Q2_H2, sign_vec, Mid_O, Mid_LSE,
            H_kv, max_num_blocks_per_seq, block_size_shift, block_size_mask, num_splits, sm_scale,
            r_lo_k, r_hi_k, r_lo_v, r_hi_v, res_scale_k, res_scale_v, logits_soft_cap, sliding_window, scalar_start_offset);
    } else if (has_rad && !has_res) {
        dispatch_paged_head_dim<true, false>(
            HEAD_DIM, G_ACT, grid, stream, Q, Q_bias,
            K_code_b, kc_st, K_scale_b, ks_st, km_eb, K_rmask_b, krm_st, krm_eb, k_pack, K_res2_b, kr2_st,
            V_code_b, vc_st, V_scale_b, vs_st, vm_eb, V_rmask_b, vrm_st, vrm_eb, v_pack, V_res2_b, vr2_st,
            Page_mu_b, pmu_st, static_pre_rope_mu_k, rope_inv_freq, block_tables, context_lens, start_offsets, LUT_Q4_H2, LUT_Q2_H2, sign_vec, Mid_O, Mid_LSE,
            H_kv, max_num_blocks_per_seq, block_size_shift, block_size_mask, num_splits, sm_scale,
            r_lo_k, r_hi_k, r_lo_v, r_hi_v, res_scale_k, res_scale_v, logits_soft_cap, sliding_window, scalar_start_offset);
    } else if (!has_rad && has_res) {
        dispatch_paged_head_dim<false, true>(
            HEAD_DIM, G_ACT, grid, stream, Q, Q_bias,
            K_code_b, kc_st, K_scale_b, ks_st, km_eb, K_rmask_b, krm_st, krm_eb, k_pack, K_res2_b, kr2_st,
            V_code_b, vc_st, V_scale_b, vs_st, vm_eb, V_rmask_b, vrm_st, vrm_eb, v_pack, V_res2_b, vr2_st,
            Page_mu_b, pmu_st, static_pre_rope_mu_k, rope_inv_freq, block_tables, context_lens, start_offsets, LUT_Q4_H2, LUT_Q2_H2, sign_vec, Mid_O, Mid_LSE,
            H_kv, max_num_blocks_per_seq, block_size_shift, block_size_mask, num_splits, sm_scale,
            r_lo_k, r_hi_k, r_lo_v, r_hi_v, res_scale_k, res_scale_v, logits_soft_cap, sliding_window, scalar_start_offset);
    } else {
        dispatch_paged_head_dim<true, true>(
            HEAD_DIM, G_ACT, grid, stream, Q, Q_bias,
            K_code_b, kc_st, K_scale_b, ks_st, km_eb, K_rmask_b, krm_st, krm_eb, k_pack, K_res2_b, kr2_st,
            V_code_b, vc_st, V_scale_b, vs_st, vm_eb, V_rmask_b, vrm_st, vrm_eb, v_pack, V_res2_b, vr2_st,
            Page_mu_b, pmu_st, static_pre_rope_mu_k, rope_inv_freq, block_tables, context_lens, start_offsets, LUT_Q4_H2, LUT_Q2_H2, sign_vec, Mid_O, Mid_LSE,
            H_kv, max_num_blocks_per_seq, block_size_shift, block_size_mask, num_splits, sm_scale,
            r_lo_k, r_hi_k, r_lo_v, r_hi_v, res_scale_k, res_scale_v, logits_soft_cap, sliding_window, scalar_start_offset);
    }
}

template <typename InT, bool ENABLE_RES_Q2>
void dispatch_reshape_head_dim_v3(
    int HEAD_DIM, cudaStream_t stream,
    const InT* key_rot, const InT* value_rot,
    uint8_t* k_code_b, int64_t kc_st,
    uint8_t* k_scale_b, int64_t ks_st, int k_pack,
    uint8_t* k_rmask_b, int64_t krm_st, int krm_eb,
    uint8_t* k_res2_b, int64_t kr2_st,
    uint8_t* v_code_b, int64_t vc_st,
    uint8_t* v_scale_b, int64_t vs_st, int v_pack,
    uint8_t* v_rmask_b, int64_t vrm_st, int vrm_eb,
    uint8_t* v_res2_b, int64_t vr2_st,
    uint8_t* page_k_absmax_b, int64_t pka_st,
    const int64_t* slot_mapping,
    const float* G_inv, const float* a_vec, const uint4* LUT_Q2_H2,
    int64_t num_tokens, int64_t total_slots_cap, int H_kv, int block_size_shift, int64_t block_size_mask,
    float opt_s_k, float opt_s_v,
    int k_use_rad1b, int v_use_rad1b, int k_use_res2, int v_use_res2,
    float res_scale_k, float res_scale_v, float r_thr, float r_lo, float r_hi
) {
    const int64_t blocks_per_tok = static_cast<int64_t>(HEAD_DIM / 8);
    const int64_t total_threads = num_tokens * static_cast<int64_t>(H_kv) * blocks_per_tok;
    if (total_threads == 0) return;
    const int64_t grid_blocks = (total_threads + THREADS_PER_CTA - 1) / THREADS_PER_CTA;
    TORCH_CHECK(grid_blocks <= 2147483647LL, "Grid blocks exceed CUDA 1D grid limit");
    dim3 grid(static_cast<unsigned int>(grid_blocks));

    #define LAUNCH_RS(HD) \
        reshape_and_cache_e8_v3_kernel<HD, InT, ENABLE_RES_Q2><<<grid, THREADS_PER_CTA, 0, stream>>>( \
            key_rot, value_rot, \
            k_code_b, kc_st, k_scale_b, ks_st, k_pack, k_rmask_b, krm_st, krm_eb, k_res2_b, kr2_st, \
            v_code_b, vc_st, v_scale_b, vs_st, v_pack, v_rmask_b, vrm_st, vrm_eb, v_res2_b, vr2_st, \
            page_k_absmax_b, pka_st, slot_mapping, G_inv, a_vec, LUT_Q2_H2, \
            num_tokens, total_slots_cap, H_kv, block_size_shift, block_size_mask, \
            opt_s_k, opt_s_v, k_use_rad1b, v_use_rad1b, k_use_res2, v_use_res2, \
            res_scale_k, res_scale_v, r_thr, r_lo, r_hi)

    switch (HEAD_DIM) {
        case 64:  LAUNCH_RS(64);  break;
        case 128: LAUNCH_RS(128); break;
        case 256: LAUNCH_RS(256); break;
        default:  TORCH_CHECK(false, "Unsupported HEAD_DIM=", HEAD_DIM, " (supported: 64, 128, 256)");
    }
    #undef LAUNCH_RS
}

template <bool ENABLE_RES_Q2>
void dispatch_reshape_dtype_v3(
    const torch::Tensor& key_rot, const torch::Tensor& value_rot,
    int HEAD_DIM, cudaStream_t stream,
    uint8_t* k_code_b, int64_t kc_st,
    uint8_t* k_scale_b, int64_t ks_st, int k_pack,
    uint8_t* k_rmask_b, int64_t krm_st, int krm_eb,
    uint8_t* k_res2_b, int64_t kr2_st,
    uint8_t* v_code_b, int64_t vc_st,
    uint8_t* v_scale_b, int64_t vs_st, int v_pack,
    uint8_t* v_rmask_b, int64_t vrm_st, int vrm_eb,
    uint8_t* v_res2_b, int64_t vr2_st,
    uint8_t* page_k_absmax_b, int64_t pka_st,
    const int64_t* slot_mapping,
    const float* G_inv, const float* a_vec, const uint4* LUT_Q2_H2,
    int64_t num_tokens, int64_t total_slots_cap, int H_kv, int block_size_shift, int64_t block_size_mask,
    float opt_s_k, float opt_s_v,
    int k_use_rad1b, int v_use_rad1b, int k_use_res2, int v_use_res2,
    float res_scale_k, float res_scale_v, float r_thr, float r_lo, float r_hi
) {
    if (key_rot.scalar_type() == torch::kFloat32) {
        dispatch_reshape_head_dim_v3<float, ENABLE_RES_Q2>(
            HEAD_DIM, stream, key_rot.data_ptr<float>(), value_rot.data_ptr<float>(),
            k_code_b, kc_st, k_scale_b, ks_st, k_pack, k_rmask_b, krm_st, krm_eb, k_res2_b, kr2_st,
            v_code_b, vc_st, v_scale_b, vs_st, v_pack, v_rmask_b, vrm_st, vrm_eb, v_res2_b, vr2_st,
            page_k_absmax_b, pka_st, slot_mapping, G_inv, a_vec, LUT_Q2_H2,
            num_tokens, total_slots_cap, H_kv, block_size_shift, block_size_mask,
            opt_s_k, opt_s_v, k_use_rad1b, v_use_rad1b, k_use_res2, v_use_res2,
            res_scale_k, res_scale_v, r_thr, r_lo, r_hi);
    } else if (key_rot.scalar_type() == torch::kBFloat16) {
        dispatch_reshape_head_dim_v3<__nv_bfloat16, ENABLE_RES_Q2>(
            HEAD_DIM, stream,
            reinterpret_cast<const __nv_bfloat16*>(key_rot.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(value_rot.data_ptr()),
            k_code_b, kc_st, k_scale_b, ks_st, k_pack, k_rmask_b, krm_st, krm_eb, k_res2_b, kr2_st,
            v_code_b, vc_st, v_scale_b, vs_st, v_pack, v_rmask_b, vrm_st, vrm_eb, v_res2_b, vr2_st,
            page_k_absmax_b, pka_st, slot_mapping, G_inv, a_vec, LUT_Q2_H2,
            num_tokens, total_slots_cap, H_kv, block_size_shift, block_size_mask,
            opt_s_k, opt_s_v, k_use_rad1b, v_use_rad1b, k_use_res2, v_use_res2,
            res_scale_k, res_scale_v, r_thr, r_lo, r_hi);
    } else if (key_rot.scalar_type() == torch::kFloat16) {
        dispatch_reshape_head_dim_v3<__half, ENABLE_RES_Q2>(
            HEAD_DIM, stream,
            reinterpret_cast<const __half*>(key_rot.data_ptr()),
            reinterpret_cast<const __half*>(value_rot.data_ptr()),
            k_code_b, kc_st, k_scale_b, ks_st, k_pack, k_rmask_b, krm_st, krm_eb, k_res2_b, kr2_st,
            v_code_b, vc_st, v_scale_b, vs_st, v_pack, v_rmask_b, vrm_st, vrm_eb, v_res2_b, vr2_st,
            page_k_absmax_b, pka_st, slot_mapping, G_inv, a_vec, LUT_Q2_H2,
            num_tokens, total_slots_cap, H_kv, block_size_shift, block_size_mask,
            opt_s_k, opt_s_v, k_use_rad1b, v_use_rad1b, k_use_res2, v_use_res2,
            res_scale_k, res_scale_v, r_thr, r_lo, r_hi);
    } else {
        TORCH_CHECK(false, "Unsupported key_rot dtype; expected float32, bfloat16, or float16");
    }
}

template <bool ENABLE_RES_Q2>
void dispatch_reshape_d4_dtype(
    const torch::Tensor& key_rot, const torch::Tensor& value_rot, cudaStream_t stream,
    uint8_t* k_code_b, uint8_t* k_scale_b, int k_pack, uint8_t* k_res2_b,
    uint8_t* v_code_b, uint8_t* v_scale_b, int v_pack, uint8_t* v_res2_b,
    uint8_t* page_k_absmax_b, int64_t blk_stride,
    const int64_t* slot_mapping, const float* G4_inv, const float* a4_vec, const uint2* LUT_D4_Q2,
    int64_t num_tokens, int64_t total_slots_cap, int H_kv, int block_size_shift, int64_t block_size_mask,
    float opt_s_k, float opt_s_v, int k_use_rad1b, int v_use_rad1b, int k_use_res2, int v_use_res2,
    float res_scale_k, float res_scale_v, float r_thr, float r_lo, float r_hi
) {
    const int64_t total_threads = num_tokens * static_cast<int64_t>(H_kv) * 16LL;
    if (total_threads == 0) return;
    const int64_t grid_blocks = (total_threads + THREADS_PER_CTA - 1) / THREADS_PER_CTA;
    dim3 grid(static_cast<unsigned int>(grid_blocks));

    #define LAUNCH_D4RS(InT, KP, VP) \
        reshape_and_cache_d4_v4_kernel<InT, ENABLE_RES_Q2><<<grid, THREADS_PER_CTA, 0, stream>>>( \
            KP, VP, k_code_b, k_scale_b, k_pack, k_res2_b, v_code_b, v_scale_b, v_pack, v_res2_b, \
            page_k_absmax_b, blk_stride, slot_mapping, G4_inv, a4_vec, LUT_D4_Q2, \
            num_tokens, total_slots_cap, H_kv, block_size_shift, block_size_mask, \
            opt_s_k, opt_s_v, k_use_rad1b, v_use_rad1b, k_use_res2, v_use_res2, \
            res_scale_k, res_scale_v, r_thr, r_lo, r_hi)

    if (key_rot.scalar_type() == torch::kFloat32) {
        LAUNCH_D4RS(float, key_rot.data_ptr<float>(), value_rot.data_ptr<float>());
    } else if (key_rot.scalar_type() == torch::kBFloat16) {
        LAUNCH_D4RS(__nv_bfloat16, reinterpret_cast<const __nv_bfloat16*>(key_rot.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(value_rot.data_ptr()));
    } else if (key_rot.scalar_type() == torch::kFloat16) {
        LAUNCH_D4RS(__half, reinterpret_cast<const __half*>(key_rot.data_ptr()),
                    reinterpret_cast<const __half*>(value_rot.data_ptr()));
    } else {
        TORCH_CHECK(false, "Unsupported D4 key_rot dtype");
    }
    #undef LAUNCH_D4RS
}

template <bool IS_D4, bool ENABLE_RES_Q2>
void dispatch_fwht128_reshape_dtype(
    const torch::Tensor& key_raw, const torch::Tensor& value_raw, const float* sign_vec, cudaStream_t stream,
    uint8_t* k_code_b, uint8_t* k_scale_b, int k_pack, uint8_t* k_res2_b,
    uint8_t* v_code_b, uint8_t* v_scale_b, int v_pack, uint8_t* v_res2_b,
    uint8_t* page_mu_b, uint8_t* page_k_absmax_b, int64_t blk_stride,
    const int64_t* slot_mapping, const float* G_inv, const float* a_vec, const void* LUT_Q2_BASE,
    const float* static_pre_rope_mu_k, const float* rope_inv_freq, const int32_t* token_positions,
    int64_t num_tokens, int64_t total_slots_cap, int H_kv, int block_size_shift, int64_t block_size_mask,
    int page_mu_mode, float opt_s_k, float opt_s_v,
    int k_use_rad1b, int v_use_rad1b, int k_use_res2, int v_use_res2,
    float res_scale_k, float res_scale_v, float r_thr, float r_lo, float r_hi
) {
    const int64_t total_pairs = num_tokens * static_cast<int64_t>(H_kv);
    if (total_pairs == 0) return;
    const int64_t grid_blocks = (total_pairs + 7LL) / 8LL;
    dim3 grid(static_cast<unsigned int>(grid_blocks));

    #define LAUNCH_FWR(InT, KP, VP) \
        fwht128_reshape_and_cache_flat_slab_kernel<InT, IS_D4, ENABLE_RES_Q2><<<grid, 128, 0, stream>>>( \
            KP, VP, sign_vec, k_code_b, k_scale_b, k_pack, k_res2_b, v_code_b, v_scale_b, v_pack, v_res2_b, \
            page_mu_b, page_k_absmax_b, blk_stride, slot_mapping, G_inv, a_vec, LUT_Q2_BASE, \
            static_pre_rope_mu_k, rope_inv_freq, token_positions, \
            num_tokens, total_slots_cap, H_kv, block_size_shift, block_size_mask, page_mu_mode, \
            opt_s_k, opt_s_v, k_use_rad1b, v_use_rad1b, k_use_res2, v_use_res2, \
            res_scale_k, res_scale_v, r_thr, r_lo, r_hi)

    if (key_raw.scalar_type() == torch::kFloat32) {
        LAUNCH_FWR(float, key_raw.data_ptr<float>(), value_raw.data_ptr<float>());
    } else if (key_raw.scalar_type() == torch::kBFloat16) {
        LAUNCH_FWR(__nv_bfloat16, reinterpret_cast<const __nv_bfloat16*>(key_raw.data_ptr()),
                   reinterpret_cast<const __nv_bfloat16*>(value_raw.data_ptr()));
    } else if (key_raw.scalar_type() == torch::kFloat16) {
        LAUNCH_FWR(__half, reinterpret_cast<const __half*>(key_raw.data_ptr()),
                   reinterpret_cast<const __half*>(value_raw.data_ptr()));
    } else {
        TORCH_CHECK(false, "Unsupported key_raw dtype for fused FWHT128 reshape");
    }
    #undef LAUNCH_FWR
}

} // namespace

// ===========================================================================
// Entry Point 1: Flat uint8 Slab PagedAttention (Paged MMA v6 E8/D4 + SIMT Fallback + Fused FWHT128)
// ===========================================================================
std::vector<torch::Tensor> e8_paged_attention_flat_slab_cuda(
    torch::Tensor Q,
    c10::optional<torch::Tensor> Q_bias_opt,
    torch::Tensor kv_slab,
    int block_size,
    int64_t k_code_off,
    int64_t k_scale_off,
    int k_packed_scale_rmask,
    int64_t k_rmask_off,
    int k_rmask_elem_bytes,
    int64_t k_res2_off,
    int64_t v_code_off,
    int64_t v_scale_off,
    int v_packed_scale_rmask,
    int64_t v_rmask_off,
    int v_rmask_elem_bytes,
    int64_t v_res2_off,
    int64_t page_mu_k_off,
    torch::Tensor block_tables,
    torch::Tensor context_lens,
    torch::Tensor LUT_Q4_H2,
    c10::optional<torch::Tensor> LUT_Q2_H2_opt,
    int num_splits,
    double sm_scale,
    double r_lo_k, double r_hi_k, double r_lo_v, double r_hi_v,
    double res_scale_k, double res_scale_v,
    double logits_soft_cap,
    int64_t sliding_window,
    int64_t scalar_start_offset,
    c10::optional<torch::Tensor> start_offsets_opt,
    c10::optional<torch::Tensor> Mid_O_opt,
    c10::optional<torch::Tensor> Mid_LSE_opt,
    bool is_d4,
    c10::optional<torch::Tensor> sign_vec_opt,
    bool use_mma_v6,
    c10::optional<torch::Tensor> sink_k_pool_opt,
    c10::optional<torch::Tensor> sink_v_pool_opt,
    c10::optional<torch::Tensor> block_sink_slot_opt,
    c10::optional<torch::Tensor> block_sink_len_opt,
    int n_sinks,
    c10::optional<torch::Tensor> static_pre_rope_mu_k_opt,
    c10::optional<torch::Tensor> rope_inv_freq_opt
) {
    TORCH_CHECK(Q.is_cuda() && Q.is_contiguous() && Q.scalar_type() == torch::kFloat32, "Q must be contiguous CUDA float32");
    const float* q_bias_ptr = nullptr;
    if (Q_bias_opt.has_value() && Q_bias_opt->defined()) {
        TORCH_CHECK(Q_bias_opt->is_cuda() && Q_bias_opt->is_contiguous() && Q_bias_opt->scalar_type() == torch::kFloat32,
                    "Q_bias must be contiguous CUDA float32");
        q_bias_ptr = Q_bias_opt->data_ptr<float>();
    }
    TORCH_CHECK(kv_slab.is_cuda() && kv_slab.scalar_type() == torch::kUInt8 && kv_slab.dim() == 2 && kv_slab.stride(1) == 1,
                "kv_slab must be 2D CUDA uint8 [num_blocks, bytes_per_block] with unit inner stride");
    TORCH_CHECK(block_tables.is_cuda() && block_tables.is_contiguous() && block_tables.scalar_type() == torch::kInt32);
    TORCH_CHECK(context_lens.is_cuda() && context_lens.is_contiguous() && context_lens.scalar_type() == torch::kInt32);
    TORCH_CHECK(LUT_Q4_H2.is_cuda() && LUT_Q4_H2.is_contiguous() && LUT_Q4_H2.scalar_type() == torch::kFloat16);
    TORCH_CHECK(num_splits >= 1, "num_splits must be >= 1");

    const at::cuda::CUDAGuard device_guard(Q.device());
    const int B = static_cast<int>(Q.size(0));
    const int H_kv = static_cast<int>(Q.size(1));
    const int G_ACT = static_cast<int>(Q.size(2));
    const int HEAD_DIM = static_cast<int>(Q.size(3));
    const int max_num_blocks_per_seq = static_cast<int>(block_tables.size(1));
    const int block_size_shift = block_size_to_shift(block_size);
    const int64_t block_size_mask = static_cast<int64_t>(block_size - 1);
    const int64_t blk_stride = kv_slab.stride(0);
    const int num_blocks_cap = static_cast<int>(kv_slab.size(0));

    auto opts_f32 = Q.options();
    auto Out     = torch::empty({B, H_kv, G_ACT, HEAD_DIM}, opts_f32);
    auto Out_LSE = torch::empty({B, H_kv, G_ACT}, opts_f32);
    if (B == 0 || H_kv == 0 || G_ACT == 0) return {Out, Out_LSE};

    torch::Tensor Mid_O = (Mid_O_opt.has_value() && Mid_O_opt->defined())
        ? *Mid_O_opt : torch::empty({B, H_kv, num_splits, G_ACT, HEAD_DIM}, opts_f32);
    torch::Tensor Mid_LSE = (Mid_LSE_opt.has_value() && Mid_LSE_opt->defined())
        ? *Mid_LSE_opt : torch::empty({B, H_kv, num_splits, G_ACT}, opts_f32);

    const uint8_t* base = kv_slab.data_ptr<uint8_t>();
    const bool has_k_rad = (k_packed_scale_rmask != 0) || (k_rmask_off >= 0);
    const bool has_v_rad = (v_packed_scale_rmask != 0) || (v_rmask_off >= 0);
    const bool has_rad = has_k_rad || has_v_rad;
    const bool has_k_res = (k_res2_off >= 0);
    const bool has_v_res = (v_res2_off >= 0);
    const bool has_res = has_k_res || has_v_res;
    TORCH_CHECK(!has_res || (LUT_Q2_H2_opt.has_value() && LUT_Q2_H2_opt->is_cuda() && LUT_Q2_H2_opt->is_contiguous()),
                "LUT_Q2_H2 / LUT_D4_Q2 must be provided on CUDA when k_res2 or v_res2 is enabled");

    const void* lq2_ptr = has_res ? LUT_Q2_H2_opt->data_ptr() : nullptr;
    const int32_t* start_off_ptr = nullptr;
    if (start_offsets_opt.has_value() && start_offsets_opt->defined()) {
        TORCH_CHECK(start_offsets_opt->is_cuda() && start_offsets_opt->is_contiguous() && start_offsets_opt->scalar_type() == torch::kInt32);
        start_off_ptr = start_offsets_opt->data_ptr<int32_t>();
    }
    const float* sign_ptr = nullptr;
    if (sign_vec_opt.has_value() && sign_vec_opt->defined()) {
        TORCH_CHECK(HEAD_DIM == 128, "Fused FWHT128 sign_vec requires HEAD_DIM=128");
        TORCH_CHECK(sign_vec_opt->is_cuda() && sign_vec_opt->is_contiguous() && sign_vec_opt->scalar_type() == torch::kFloat32);
        sign_ptr = sign_vec_opt->data_ptr<float>();
    }
    const __nv_bfloat16* sk_ptr = nullptr;
    const __nv_bfloat16* sv_ptr = nullptr;
    const int32_t* bss_ptr = nullptr;
    const int32_t* bsl_ptr = nullptr;
    if (n_sinks > 0 &&
        sink_k_pool_opt.has_value() && sink_k_pool_opt->defined() &&
        sink_v_pool_opt.has_value() && sink_v_pool_opt->defined() &&
        block_sink_slot_opt.has_value() && block_sink_slot_opt->defined() &&
        block_sink_len_opt.has_value() && block_sink_len_opt->defined()) {
        TORCH_CHECK(sign_ptr != nullptr && HEAD_DIM == 128, "Fused BOS sinks require sign_vec fused FWHT (HEAD_DIM=128)");
        TORCH_CHECK(sink_k_pool_opt->is_cuda() && sink_k_pool_opt->is_contiguous() && sink_k_pool_opt->scalar_type() == torch::kBFloat16);
        TORCH_CHECK(sink_v_pool_opt->is_cuda() && sink_v_pool_opt->is_contiguous() && sink_v_pool_opt->scalar_type() == torch::kBFloat16);
        TORCH_CHECK(block_sink_slot_opt->is_cuda() && block_sink_slot_opt->is_contiguous() && block_sink_slot_opt->scalar_type() == torch::kInt32);
        TORCH_CHECK(block_sink_len_opt->is_cuda() && block_sink_len_opt->is_contiguous() && block_sink_len_opt->scalar_type() == torch::kInt32);
        sk_ptr = reinterpret_cast<const __nv_bfloat16*>(sink_k_pool_opt->data_ptr());
        sv_ptr = reinterpret_cast<const __nv_bfloat16*>(sink_v_pool_opt->data_ptr());
        bss_ptr = block_sink_slot_opt->data_ptr<int32_t>();
        bsl_ptr = block_sink_len_opt->data_ptr<int32_t>();
    }

    const float* pre_rope_mu_ptr = nullptr;
    const float* rope_inv_ptr = nullptr;
    if (static_pre_rope_mu_k_opt.has_value() && static_pre_rope_mu_k_opt->defined() &&
        rope_inv_freq_opt.has_value() && rope_inv_freq_opt->defined()) {
        TORCH_CHECK(HEAD_DIM == 128 && sign_ptr != nullptr,
                    "static_pre_rope_mu_k requires HEAD_DIM=128 and fused FWHT sign_vec");
        TORCH_CHECK(static_pre_rope_mu_k_opt->is_cuda() && static_pre_rope_mu_k_opt->is_contiguous() &&
                    static_pre_rope_mu_k_opt->scalar_type() == torch::kFloat32);
        TORCH_CHECK(rope_inv_freq_opt->is_cuda() && rope_inv_freq_opt->is_contiguous() &&
                    rope_inv_freq_opt->scalar_type() == torch::kFloat32 && rope_inv_freq_opt->numel() == 64);
        pre_rope_mu_ptr = static_pre_rope_mu_k_opt->data_ptr<float>();
        rope_inv_ptr = rope_inv_freq_opt->data_ptr<float>();
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(Q.device().index()).stream();
    dim3 grid1(static_cast<unsigned int>(B * H_kv), static_cast<unsigned int>(num_splits));

    const bool mma_mode_supported =
        (!has_k_rad && !has_v_rad && !has_k_res && !has_v_res) ||
        (has_k_rad && has_v_rad && !has_k_res && !has_v_res) ||
        (!has_k_rad && has_v_rad && has_k_res && !has_v_res) ||
        (!has_k_rad && !has_v_rad && has_k_res && has_v_res) ||
        (!has_k_rad && has_v_rad && has_k_res && has_v_res);

    const bool can_mma_v6 = (use_mma_v6 || is_d4) && (HEAD_DIM == 128) && (G_ACT >= 1 && G_ACT <= 16)
        && (!has_k_rad || k_packed_scale_rmask != 0)
        && (!has_v_rad || v_packed_scale_rmask != 0)
        && mma_mode_supported;

    if (is_d4) {
        TORCH_CHECK(can_mma_v6, "D4 paged attention requires HEAD_DIM=128, 1<=G_ACT<=16, packed uint32 radial, and canonical codec mode");
        TORCH_CHECK(LUT_Q4_H2.numel() == 256 * 4, "D4 requires 2 KB LUT_D4_H2 [256, 4] fp16");
    }
    if (sk_ptr != nullptr) {
        TORCH_CHECK(can_mma_v6, "Fused BOS sinks require Paged MMA v6 (HEAD_DIM=128, 1<=G_ACT<=16)");
    }

    const int eff_n_sinks = (sk_ptr != nullptr) ? n_sinks : 0;

    if (can_mma_v6) {
        if (!is_d4) {
            maybe_pin_lut_in_l2(LUT_Q4_H2, Q.device().index(), stream);
        }
        const float r_ratio_k = has_k_rad ? static_cast<float>(r_hi_k / r_lo_k) : 1.0f;
        const float r_ratio_v = has_v_rad ? static_cast<float>(r_hi_v / r_lo_v) : 1.0f;
        const uint8_t* kr2_ptr = has_k_res ? (base + k_res2_off) : nullptr;
        const uint8_t* vr2_ptr = has_v_res ? (base + v_res2_off) : nullptr;
        const uint8_t* pmu_ptr = (page_mu_k_off >= 0) ? (base + page_mu_k_off) : nullptr;

        if (is_d4) {
            if (G_ACT <= 8) {
                launch_mma_v6_paged_modes<8, false, true>(
                    grid1, stream, has_k_rad, has_v_rad, has_k_res, has_v_res,
                    Q.data_ptr<float>(), q_bias_ptr,
                    base + k_code_off, base + k_scale_off, kr2_ptr,
                    base + v_code_off, base + v_scale_off, vr2_ptr,
                    pmu_ptr, pre_rope_mu_ptr, rope_inv_ptr, blk_stride, block_tables.data_ptr<int32_t>(), context_lens.data_ptr<int32_t>(),
                    start_off_ptr, bss_ptr, bsl_ptr, eff_n_sinks, num_blocks_cap,
                    LUT_Q4_H2.data_ptr(), lq2_ptr, sign_ptr,
                    Mid_O.data_ptr<float>(), Mid_LSE.data_ptr<float>(),
                    G_ACT, H_kv, max_num_blocks_per_seq, block_size_shift, block_size_mask, num_splits,
                    static_cast<float>(sm_scale), static_cast<float>(r_lo_k), r_ratio_k,
                    static_cast<float>(r_lo_v), r_ratio_v,
                    static_cast<float>(res_scale_k), static_cast<float>(res_scale_v),
                    static_cast<float>(logits_soft_cap), sliding_window, scalar_start_offset);
            } else {
                launch_mma_v6_paged_modes<4, true, true>(
                    grid1, stream, has_k_rad, has_v_rad, has_k_res, has_v_res,
                    Q.data_ptr<float>(), q_bias_ptr,
                    base + k_code_off, base + k_scale_off, kr2_ptr,
                    base + v_code_off, base + v_scale_off, vr2_ptr,
                    pmu_ptr, pre_rope_mu_ptr, rope_inv_ptr, blk_stride, block_tables.data_ptr<int32_t>(), context_lens.data_ptr<int32_t>(),
                    start_off_ptr, bss_ptr, bsl_ptr, eff_n_sinks, num_blocks_cap,
                    LUT_Q4_H2.data_ptr(), lq2_ptr, sign_ptr,
                    Mid_O.data_ptr<float>(), Mid_LSE.data_ptr<float>(),
                    G_ACT, H_kv, max_num_blocks_per_seq, block_size_shift, block_size_mask, num_splits,
                    static_cast<float>(sm_scale), static_cast<float>(r_lo_k), r_ratio_k,
                    static_cast<float>(r_lo_v), r_ratio_v,
                    static_cast<float>(res_scale_k), static_cast<float>(res_scale_v),
                    static_cast<float>(logits_soft_cap), sliding_window, scalar_start_offset);
            }
        } else {
            if (G_ACT <= 8) {
                launch_mma_v6_paged_modes<8, false, false>(
                    grid1, stream, has_k_rad, has_v_rad, has_k_res, has_v_res,
                    Q.data_ptr<float>(), q_bias_ptr,
                    base + k_code_off, base + k_scale_off, kr2_ptr,
                    base + v_code_off, base + v_scale_off, vr2_ptr,
                    pmu_ptr, pre_rope_mu_ptr, rope_inv_ptr, blk_stride, block_tables.data_ptr<int32_t>(), context_lens.data_ptr<int32_t>(),
                    start_off_ptr, bss_ptr, bsl_ptr, eff_n_sinks, num_blocks_cap,
                    LUT_Q4_H2.data_ptr(), lq2_ptr, sign_ptr,
                    Mid_O.data_ptr<float>(), Mid_LSE.data_ptr<float>(),
                    G_ACT, H_kv, max_num_blocks_per_seq, block_size_shift, block_size_mask, num_splits,
                    static_cast<float>(sm_scale), static_cast<float>(r_lo_k), r_ratio_k,
                    static_cast<float>(r_lo_v), r_ratio_v,
                    static_cast<float>(res_scale_k), static_cast<float>(res_scale_v),
                    static_cast<float>(logits_soft_cap), sliding_window, scalar_start_offset);
            } else {
                launch_mma_v6_paged_modes<4, true, false>(
                    grid1, stream, has_k_rad, has_v_rad, has_k_res, has_v_res,
                    Q.data_ptr<float>(), q_bias_ptr,
                    base + k_code_off, base + k_scale_off, kr2_ptr,
                    base + v_code_off, base + v_scale_off, vr2_ptr,
                    pmu_ptr, pre_rope_mu_ptr, rope_inv_ptr, blk_stride, block_tables.data_ptr<int32_t>(), context_lens.data_ptr<int32_t>(),
                    start_off_ptr, bss_ptr, bsl_ptr, eff_n_sinks, num_blocks_cap,
                    LUT_Q4_H2.data_ptr(), lq2_ptr, sign_ptr,
                    Mid_O.data_ptr<float>(), Mid_LSE.data_ptr<float>(),
                    G_ACT, H_kv, max_num_blocks_per_seq, block_size_shift, block_size_mask, num_splits,
                    static_cast<float>(sm_scale), static_cast<float>(r_lo_k), r_ratio_k,
                    static_cast<float>(r_lo_v), r_ratio_v,
                    static_cast<float>(res_scale_k), static_cast<float>(res_scale_v),
                    static_cast<float>(logits_soft_cap), sliding_window, scalar_start_offset);
            }
        }
    } else {
        maybe_pin_lut_in_l2(LUT_Q4_H2, Q.device().index(), stream);
        launch_paged_stage1_dispatch(
            has_rad, has_res, HEAD_DIM, G_ACT, grid1, stream,
            Q.data_ptr<float>(), q_bias_ptr,
            base + k_code_off, blk_stride,
            base + k_scale_off, blk_stride, k_packed_scale_rmask ? 4 : 2,
            (k_rmask_off >= 0) ? (base + k_rmask_off) : nullptr, blk_stride, k_rmask_elem_bytes, k_packed_scale_rmask,
            has_k_res ? (base + k_res2_off) : nullptr, blk_stride,
            base + v_code_off, blk_stride,
            base + v_scale_off, blk_stride, v_packed_scale_rmask ? 4 : 2,
            (v_rmask_off >= 0) ? (base + v_rmask_off) : nullptr, blk_stride, v_rmask_elem_bytes, v_packed_scale_rmask,
            has_v_res ? (base + v_res2_off) : nullptr, blk_stride,
            (page_mu_k_off >= 0) ? (base + page_mu_k_off) : nullptr, blk_stride,
            pre_rope_mu_ptr, rope_inv_ptr,
            block_tables.data_ptr<int32_t>(), context_lens.data_ptr<int32_t>(), start_off_ptr,
            reinterpret_cast<const uint4*>(LUT_Q4_H2.data_ptr()),
            reinterpret_cast<const uint4*>(lq2_ptr), sign_ptr,
            Mid_O.data_ptr<float>(), Mid_LSE.data_ptr<float>(),
            H_kv, max_num_blocks_per_seq, block_size_shift, block_size_mask,
            num_splits, static_cast<float>(sm_scale),
            static_cast<float>(r_lo_k), static_cast<float>(r_hi_k),
            static_cast<float>(r_lo_v), static_cast<float>(r_hi_v),
            static_cast<float>(res_scale_k), static_cast<float>(res_scale_v),
            static_cast<float>(logits_soft_cap), sliding_window, scalar_start_offset);
    }

    dim3 grid2(static_cast<unsigned int>(B * H_kv), static_cast<unsigned int>(G_ACT));
    e8_paged_attention_stage2_kernel<<<grid2, HEAD_DIM, 0, stream>>>(
        Mid_O.data_ptr<float>(), Mid_LSE.data_ptr<float>(), sign_ptr,
        Q.data_ptr<float>(),
        sk_ptr, sv_ptr, bss_ptr, bsl_ptr,
        block_tables.data_ptr<int32_t>(), context_lens.data_ptr<int32_t>(),
        Out.data_ptr<float>(), Out_LSE.data_ptr<float>(),
        H_kv, G_ACT, HEAD_DIM, num_splits, max_num_blocks_per_seq,
        eff_n_sinks, num_blocks_cap,
        static_cast<float>(sm_scale), static_cast<float>(logits_soft_cap), sliding_window);

    AT_CUDA_CHECK(cudaGetLastError());
    return {Out, Out_LSE};
}

// ===========================================================================
// Entry Point 1b: Fused Decode KV Prep (BOS Sink + 128-pt FWHT + Slot-0 page_mu_k_rot)
// ===========================================================================
std::vector<torch::Tensor> e8_decode_prep_kv_fused_cuda(
    torch::Tensor k_dec,               // [B, H_kv, 128] bf16/fp16/fp32
    torch::Tensor v_dec,               // [B, H_kv, 128]
    torch::Tensor slot_mapping,        // [B] int64
    torch::Tensor block_tables,        // [B, max_blks] int32
    torch::Tensor context_lens,        // [B] int32
    torch::Tensor sign_vec,            // [128] float32
    torch::Tensor kv_slab,             // [num_blocks, bytes_per_block] uint8
    int block_size,
    int64_t page_mu_k_off,
    int64_t page_k_absmax_off,
    bool use_page_mu_k,
    bool sinks_active,
    int n_sinks,
    int max_sink_slots,
    c10::optional<torch::Tensor> sink_k_pool_opt,
    c10::optional<torch::Tensor> sink_v_pool_opt,
    c10::optional<torch::Tensor> block_sink_slot_opt,
    c10::optional<torch::Tensor> block_sink_len_opt
) {
    TORCH_CHECK(k_dec.is_cuda() && k_dec.is_contiguous() && k_dec.dim() == 3 && k_dec.size(2) == 128);
    TORCH_CHECK(v_dec.is_cuda() && v_dec.is_contiguous() && v_dec.sizes() == k_dec.sizes() && v_dec.scalar_type() == k_dec.scalar_type());
    TORCH_CHECK(slot_mapping.is_cuda() && slot_mapping.is_contiguous() && slot_mapping.scalar_type() == torch::kInt64);
    TORCH_CHECK(block_tables.is_cuda() && block_tables.is_contiguous() && block_tables.scalar_type() == torch::kInt32);
    TORCH_CHECK(context_lens.is_cuda() && context_lens.is_contiguous() && context_lens.scalar_type() == torch::kInt32);
    TORCH_CHECK(sign_vec.is_cuda() && sign_vec.is_contiguous() && sign_vec.scalar_type() == torch::kFloat32 && sign_vec.numel() == 128);
    TORCH_CHECK(kv_slab.is_cuda() && kv_slab.scalar_type() == torch::kUInt8 && kv_slab.dim() == 2 && kv_slab.stride(1) == 1);

    const at::cuda::CUDAGuard device_guard(k_dec.device());
    const int B = static_cast<int>(k_dec.size(0));
    const int H_kv = static_cast<int>(k_dec.size(1));
    const int max_blks = static_cast<int>(block_tables.size(1));
    const int64_t num_blocks = kv_slab.size(0);
    const int block_size_shift = block_size_to_shift(block_size);
    const int64_t block_size_mask = static_cast<int64_t>(block_size - 1);
    const int64_t blk_stride = kv_slab.stride(0);

    auto opts_f32 = k_dec.options().dtype(torch::kFloat32);
    auto k_rot_out = torch::empty({B, H_kv, 128}, opts_f32);
    auto v_rot_out = torch::empty({B, H_kv, 128}, opts_f32);
    if (B == 0 || H_kv == 0) return {k_rot_out, v_rot_out};

    __nv_bfloat16* sk_ptr = (sink_k_pool_opt.has_value() && sink_k_pool_opt->defined())
        ? reinterpret_cast<__nv_bfloat16*>(sink_k_pool_opt->data_ptr()) : nullptr;
    __nv_bfloat16* sv_ptr = (sink_v_pool_opt.has_value() && sink_v_pool_opt->defined())
        ? reinterpret_cast<__nv_bfloat16*>(sink_v_pool_opt->data_ptr()) : nullptr;
    int32_t* bss_ptr = (block_sink_slot_opt.has_value() && block_sink_slot_opt->defined())
        ? block_sink_slot_opt->data_ptr<int32_t>() : nullptr;
    int32_t* bsl_ptr = (block_sink_len_opt.has_value() && block_sink_len_opt->defined())
        ? block_sink_len_opt->data_ptr<int32_t>() : nullptr;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(k_dec.device().index()).stream();
    dim3 grid(static_cast<unsigned int>(B * H_kv));
    if (k_dec.scalar_type() == torch::kBFloat16) {
        e8_decode_prep_kv_fused_kernel<__nv_bfloat16><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(k_dec.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(v_dec.data_ptr()),
            slot_mapping.data_ptr<int64_t>(), block_tables.data_ptr<int32_t>(), context_lens.data_ptr<int32_t>(),
            sign_vec.data_ptr<float>(), kv_slab.data_ptr<uint8_t>(),
            sk_ptr, sv_ptr, bss_ptr, bsl_ptr,
            k_rot_out.data_ptr<float>(), v_rot_out.data_ptr<float>(),
            H_kv, max_blks, num_blocks, block_size, block_size_shift, block_size_mask,
            blk_stride, page_mu_k_off, page_k_absmax_off,
            use_page_mu_k ? 1 : 0, sinks_active ? 1 : 0, n_sinks, max_sink_slots);
    } else if (k_dec.scalar_type() == torch::kFloat16) {
        e8_decode_prep_kv_fused_kernel<__half><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __half*>(k_dec.data_ptr()),
            reinterpret_cast<const __half*>(v_dec.data_ptr()),
            slot_mapping.data_ptr<int64_t>(), block_tables.data_ptr<int32_t>(), context_lens.data_ptr<int32_t>(),
            sign_vec.data_ptr<float>(), kv_slab.data_ptr<uint8_t>(),
            sk_ptr, sv_ptr, bss_ptr, bsl_ptr,
            k_rot_out.data_ptr<float>(), v_rot_out.data_ptr<float>(),
            H_kv, max_blks, num_blocks, block_size, block_size_shift, block_size_mask,
            blk_stride, page_mu_k_off, page_k_absmax_off,
            use_page_mu_k ? 1 : 0, sinks_active ? 1 : 0, n_sinks, max_sink_slots);
    } else if (k_dec.scalar_type() == torch::kFloat32) {
        e8_decode_prep_kv_fused_kernel<float><<<grid, 128, 0, stream>>>(
            k_dec.data_ptr<float>(), v_dec.data_ptr<float>(),
            slot_mapping.data_ptr<int64_t>(), block_tables.data_ptr<int32_t>(), context_lens.data_ptr<int32_t>(),
            sign_vec.data_ptr<float>(), kv_slab.data_ptr<uint8_t>(),
            sk_ptr, sv_ptr, bss_ptr, bsl_ptr,
            k_rot_out.data_ptr<float>(), v_rot_out.data_ptr<float>(),
            H_kv, max_blks, num_blocks, block_size, block_size_shift, block_size_mask,
            blk_stride, page_mu_k_off, page_k_absmax_off,
            use_page_mu_k ? 1 : 0, sinks_active ? 1 : 0, n_sinks, max_sink_slots);
    } else {
        TORCH_CHECK(false, "Unsupported k_dec dtype; expected bfloat16, float16, or float32");
    }
    AT_CUDA_CHECK(cudaGetLastError());
    return {k_rot_out, v_rot_out};
}

// ===========================================================================
// Kernel 6: Fused Zero-Sync Prefill BF16 BOS Sink Clear + Capture (1 Launch!)
// ===========================================================================
// Replaces ~35 small PyTorch ops + 3 pageable H2D copies per layer (26ms/28L)
// with a single deterministic 1-CTA CUDA launch (<0.2ms/28L, 0 B spills!).
template <typename InT>
__device__ __forceinline__ __nv_bfloat16 to_bf16_sink(InT x);

template <>
__device__ __forceinline__ __nv_bfloat16 to_bf16_sink<__nv_bfloat16>(__nv_bfloat16 x) {
    return x;
}
template <>
__device__ __forceinline__ __nv_bfloat16 to_bf16_sink<__half>(__half x) {
    return __float2bfloat16(__half2float(x));
}
template <>
__device__ __forceinline__ __nv_bfloat16 to_bf16_sink<float>(float x) {
    return __float2bfloat16(x);
}

template <typename InT>
__global__ void prefill_capture_bf16_sinks_flat_slab_kernel(
    const InT* __restrict__ k_pre,              // [N_pre, H_kv, D]
    const InT* __restrict__ v_pre,              // [N_pre, H_kv, D]
    const int64_t* __restrict__ slot_mapping,   // [N_pre]
    const int32_t* __restrict__ clear_tok_idx,  // [n_clear] or nullptr
    const int32_t* __restrict__ fresh_offs,     // [n_fresh] or nullptr
    const int32_t* __restrict__ fresh_takes,    // [n_fresh] or nullptr
    __nv_bfloat16* __restrict__ sink_k_pool,    // [max_sink_slots + 1, n_sinks, H_kv, D]
    __nv_bfloat16* __restrict__ sink_v_pool,    // [max_sink_slots + 1, n_sinks, H_kv, D]
    int32_t* __restrict__ block_sink_slot,      // [num_blocks]
    int32_t* __restrict__ block_sink_len,       // [num_blocks]
    int32_t* __restrict__ sink_slot_owner,      // [max_sink_slots] or nullptr
    int n_clear,
    int n_fresh,
    int base_sink_slot,
    int max_sink_slots,
    int n_sinks,
    int num_blocks,
    int64_t total_slots,
    int block_size_shift,
    int vec_elems
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int nthreads = static_cast<int>(blockDim.x);

    // 1. Clear stale sink mappings on all non-block-0 physical blocks
    if (clear_tok_idx != nullptr) {
        for (int i = tid; i < n_clear; i += nthreads) {
            const int32_t tok = clear_tok_idx[i];
            const int64_t sl = slot_mapping[tok];
            if (sl >= 0 && sl < total_slots) {
                const int64_t blk = sl >> block_size_shift;
                block_sink_slot[blk] = -1;
                block_sink_len[blk] = 0;
            }
        }
    }
    __syncthreads();

    if (n_fresh <= 0 || fresh_offs == nullptr || fresh_takes == nullptr) {
        return;
    }

    // 2. Evict any stale prior owner still pointing to any newly assigned sink slot
    if (sink_slot_owner != nullptr) {
        for (int i = tid; i < n_fresh; i += nthreads) {
            const int32_t tok0 = fresh_offs[i];
            const int64_t sl0 = slot_mapping[tok0];
            if (sl0 >= 0 && sl0 < total_slots) {
                const int sid = (base_sink_slot + i) % max_sink_slots;
                const int32_t old_owner = sink_slot_owner[sid];
                const int32_t pblk0 = static_cast<int32_t>(sl0 >> block_size_shift);
                if (old_owner >= 0 && old_owner < num_blocks && old_owner != pblk0) {
                    if (block_sink_slot[old_owner] == sid) {
                        block_sink_slot[old_owner] = -1;
                        block_sink_len[old_owner] = 0;
                    }
                }
            }
        }
    }
    __syncthreads();

    // 3. Register new block -> sink_slot mappings and owner table entries
    for (int i = tid; i < n_fresh; i += nthreads) {
        const int32_t tok0 = fresh_offs[i];
        const int64_t sl0 = slot_mapping[tok0];
        if (sl0 >= 0 && sl0 < total_slots) {
            const int sid = (base_sink_slot + i) % max_sink_slots;
            const int32_t pblk0 = static_cast<int32_t>(sl0 >> block_size_shift);
            if (sink_slot_owner != nullptr) {
                sink_slot_owner[sid] = pblk0;
            }
            block_sink_slot[pblk0] = sid;
            block_sink_len[pblk0] = fresh_takes[i];
        }
    }

    // 4. Coalesced BF16 copy of K/V BOS sinks into static sink pool
    const int total_elems = n_fresh * n_sinks * vec_elems;
    for (int idx = tid; idx < total_elems; idx += nthreads) {
        const int rem_seq = idx / vec_elems;
        const int elem = idx - rem_seq * vec_elems;
        const int f_i = rem_seq / n_sinks;
        const int s_pos = rem_seq - f_i * n_sinks;
        if (s_pos < fresh_takes[f_i]) {
            const int32_t tok0 = fresh_offs[f_i];
            const int64_t sl0 = slot_mapping[tok0];
            if (sl0 >= 0 && sl0 < total_slots) {
                const int sid = (base_sink_slot + f_i) % max_sink_slots;
                const int64_t src_off = static_cast<int64_t>(tok0 + s_pos) * static_cast<int64_t>(vec_elems) + elem;
                const int64_t dst_off = (static_cast<int64_t>(sid) * static_cast<int64_t>(n_sinks) + s_pos) * static_cast<int64_t>(vec_elems) + elem;
                sink_k_pool[dst_off] = to_bf16_sink(k_pre[src_off]);
                sink_v_pool[dst_off] = to_bf16_sink(v_pre[src_off]);
            }
        }
    }
}

void prefill_capture_bf16_sinks_flat_slab_cuda(
    torch::Tensor k_pre,
    torch::Tensor v_pre,
    torch::Tensor slot_mapping,
    c10::optional<torch::Tensor> clear_tok_idx_opt,
    c10::optional<torch::Tensor> fresh_offs_opt,
    c10::optional<torch::Tensor> fresh_takes_opt,
    torch::Tensor sink_k_pool,
    torch::Tensor sink_v_pool,
    torch::Tensor block_sink_slot,
    torch::Tensor block_sink_len,
    c10::optional<torch::Tensor> sink_slot_owner_opt,
    int base_sink_slot,
    int max_sink_slots,
    int n_sinks,
    int block_size
) {
    const int n_clear = (clear_tok_idx_opt.has_value() && clear_tok_idx_opt->defined())
        ? static_cast<int>(clear_tok_idx_opt->numel()) : 0;
    const int n_fresh = (fresh_offs_opt.has_value() && fresh_offs_opt->defined())
        ? static_cast<int>(fresh_offs_opt->numel()) : 0;
    if (n_clear == 0 && n_fresh == 0) return;

    TORCH_CHECK(k_pre.is_cuda() && k_pre.is_contiguous() && v_pre.is_cuda() && v_pre.is_contiguous());
    TORCH_CHECK(k_pre.sizes() == v_pre.sizes() && k_pre.scalar_type() == v_pre.scalar_type());
    TORCH_CHECK(slot_mapping.is_cuda() && slot_mapping.is_contiguous() && slot_mapping.scalar_type() == torch::kInt64);
    TORCH_CHECK(sink_k_pool.is_cuda() && sink_k_pool.is_contiguous() && sink_k_pool.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(sink_v_pool.is_cuda() && sink_v_pool.is_contiguous() && sink_v_pool.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(block_sink_slot.is_cuda() && block_sink_slot.is_contiguous() && block_sink_slot.scalar_type() == torch::kInt32);
    TORCH_CHECK(block_sink_len.is_cuda() && block_sink_len.is_contiguous() && block_sink_len.scalar_type() == torch::kInt32);
    if (n_fresh > 0) {
        TORCH_CHECK(fresh_takes_opt.has_value() && fresh_takes_opt->defined() && fresh_takes_opt->numel() == n_fresh);
        TORCH_CHECK(max_sink_slots > 0 && n_fresh <= max_sink_slots,
                    "n_fresh must be <= max_sink_slots for single-launch sink capture");
    }

    const at::cuda::CUDAGuard device_guard(k_pre.device());
    const int num_blocks = static_cast<int>(block_sink_slot.numel());
    const int64_t total_slots = static_cast<int64_t>(num_blocks) * static_cast<int64_t>(block_size);
    const int block_size_shift = block_size_to_shift(block_size);
    const int vec_elems = static_cast<int>(k_pre.size(1) * k_pre.size(2));

    const int32_t* clear_ptr = (n_clear > 0) ? clear_tok_idx_opt->data_ptr<int32_t>() : nullptr;
    const int32_t* offs_ptr = (n_fresh > 0) ? fresh_offs_opt->data_ptr<int32_t>() : nullptr;
    const int32_t* takes_ptr = (n_fresh > 0) ? fresh_takes_opt->data_ptr<int32_t>() : nullptr;
    int32_t* owner_ptr = (sink_slot_owner_opt.has_value() && sink_slot_owner_opt->defined())
        ? sink_slot_owner_opt->data_ptr<int32_t>() : nullptr;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(k_pre.device().index()).stream();
    if (k_pre.scalar_type() == torch::kBFloat16) {
        prefill_capture_bf16_sinks_flat_slab_kernel<__nv_bfloat16><<<1, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(k_pre.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(v_pre.data_ptr()),
            slot_mapping.data_ptr<int64_t>(), clear_ptr, offs_ptr, takes_ptr,
            reinterpret_cast<__nv_bfloat16*>(sink_k_pool.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(sink_v_pool.data_ptr()),
            block_sink_slot.data_ptr<int32_t>(), block_sink_len.data_ptr<int32_t>(), owner_ptr,
            n_clear, n_fresh, base_sink_slot, max_sink_slots, n_sinks,
            num_blocks, total_slots, block_size_shift, vec_elems);
    } else if (k_pre.scalar_type() == torch::kFloat16) {
        prefill_capture_bf16_sinks_flat_slab_kernel<__half><<<1, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(k_pre.data_ptr()),
            reinterpret_cast<const __half*>(v_pre.data_ptr()),
            slot_mapping.data_ptr<int64_t>(), clear_ptr, offs_ptr, takes_ptr,
            reinterpret_cast<__nv_bfloat16*>(sink_k_pool.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(sink_v_pool.data_ptr()),
            block_sink_slot.data_ptr<int32_t>(), block_sink_len.data_ptr<int32_t>(), owner_ptr,
            n_clear, n_fresh, base_sink_slot, max_sink_slots, n_sinks,
            num_blocks, total_slots, block_size_shift, vec_elems);
    } else if (k_pre.scalar_type() == torch::kFloat32) {
        prefill_capture_bf16_sinks_flat_slab_kernel<float><<<1, 256, 0, stream>>>(
            k_pre.data_ptr<float>(), v_pre.data_ptr<float>(),
            slot_mapping.data_ptr<int64_t>(), clear_ptr, offs_ptr, takes_ptr,
            reinterpret_cast<__nv_bfloat16*>(sink_k_pool.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(sink_v_pool.data_ptr()),
            block_sink_slot.data_ptr<int32_t>(), block_sink_len.data_ptr<int32_t>(), owner_ptr,
            n_clear, n_fresh, base_sink_slot, max_sink_slots, n_sinks,
            num_blocks, total_slots, block_size_shift, vec_elems);
    } else {
        TORCH_CHECK(false, "Unsupported k_pre dtype for prefill_capture_bf16_sinks_flat_slab");
    }
    AT_CUDA_CHECK(cudaGetLastError());
}

// ===========================================================================
// Entry Point 2: Flat uint8 Slab Encoder / Writer (E8 T2-S2 + D4 + Optional Fused FWHT128)
// ===========================================================================
void reshape_and_cache_e8_flat_slab_cuda(
    torch::Tensor key_rot,
    torch::Tensor value_rot,
    torch::Tensor kv_slab,
    int block_size,
    int64_t k_code_off,
    int64_t k_scale_off,
    int k_packed_scale_rmask,
    int64_t k_rmask_off,
    int k_rmask_elem_bytes,
    int64_t k_res2_off,
    int64_t v_code_off,
    int64_t v_scale_off,
    int v_packed_scale_rmask,
    int64_t v_rmask_off,
    int v_rmask_elem_bytes,
    int64_t v_res2_off,
    int64_t page_k_absmax_off,
    torch::Tensor slot_mapping,
    torch::Tensor G_inv,
    torch::Tensor a_vec,
    c10::optional<torch::Tensor> LUT_Q2_H2_opt,
    double opt_s_k,
    double opt_s_v,
    bool k_use_rad1b,
    bool v_use_rad1b,
    bool k_use_res2,
    bool v_use_res2,
    double res_scale_k,
    double res_scale_v,
    double r_thr,
    double r_lo,
    double r_hi,
    bool is_d4,
    c10::optional<torch::Tensor> sign_vec_opt,
    int64_t page_mu_k_off,
    int page_mu_mode,
    c10::optional<torch::Tensor> static_pre_rope_mu_k_opt,
    c10::optional<torch::Tensor> rope_inv_freq_opt,
    c10::optional<torch::Tensor> token_positions_opt
) {
    TORCH_CHECK(key_rot.is_cuda() && key_rot.is_contiguous(), "key_rot must be contiguous CUDA tensor");
    TORCH_CHECK(value_rot.is_cuda() && value_rot.is_contiguous(), "value_rot must be contiguous CUDA tensor");
    TORCH_CHECK(key_rot.sizes() == value_rot.sizes() && key_rot.scalar_type() == value_rot.scalar_type());
    TORCH_CHECK(kv_slab.is_cuda() && kv_slab.scalar_type() == torch::kUInt8 && kv_slab.dim() == 2 && kv_slab.stride(1) == 1);
    TORCH_CHECK(slot_mapping.is_cuda() && slot_mapping.is_contiguous() && slot_mapping.scalar_type() == torch::kInt64);

    const at::cuda::CUDAGuard device_guard(key_rot.device());
    const int64_t num_tokens = key_rot.size(0);
    if (num_tokens == 0) return;
    const int H_kv = static_cast<int>(key_rot.size(1));
    const int HEAD_DIM = static_cast<int>(key_rot.size(2));
    const int64_t num_blocks = kv_slab.size(0);
    const int64_t total_slots_cap = num_blocks * static_cast<int64_t>(block_size);
    const int block_size_shift = block_size_to_shift(block_size);
    const int64_t block_size_mask = static_cast<int64_t>(block_size - 1);
    const int64_t blk_stride = kv_slab.stride(0);

    uint8_t* base = kv_slab.data_ptr<uint8_t>();
    const bool any_res = k_use_res2 || v_use_res2;
    TORCH_CHECK(!any_res || (LUT_Q2_H2_opt.has_value() && LUT_Q2_H2_opt->is_cuda() && LUT_Q2_H2_opt->is_contiguous()),
                "LUT_Q2_H2 / LUT_D4_Q2 required when k_use_res2 or v_use_res2 is enabled");
    const void* lq2_ptr = any_res ? LUT_Q2_H2_opt->data_ptr() : nullptr;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(key_rot.device().index()).stream();

    // Fused FWHT128 + page_mu_k + E8/D4 encode fast path (HEAD_DIM=128)
    if (sign_vec_opt.has_value() && sign_vec_opt->defined()) {
        TORCH_CHECK(HEAD_DIM == 128, "Fused FWHT128 reshape requires HEAD_DIM=128");
        TORCH_CHECK(sign_vec_opt->is_cuda() && sign_vec_opt->is_contiguous() && sign_vec_opt->scalar_type() == torch::kFloat32);
        const float* sign_ptr = sign_vec_opt->data_ptr<float>();
        uint8_t* pmu_ptr = (page_mu_k_off >= 0) ? (base + page_mu_k_off) : nullptr;
        uint8_t* pka_ptr = (page_k_absmax_off >= 0) ? (base + page_k_absmax_off) : nullptr;
        uint8_t* kr2_ptr = (k_res2_off >= 0) ? (base + k_res2_off) : nullptr;
        uint8_t* vr2_ptr = (v_res2_off >= 0) ? (base + v_res2_off) : nullptr;
        const float* pre_mu_ptr = (static_pre_rope_mu_k_opt.has_value() && static_pre_rope_mu_k_opt->defined())
            ? static_pre_rope_mu_k_opt->data_ptr<float>() : nullptr;
        const float* inv_freq_ptr = (rope_inv_freq_opt.has_value() && rope_inv_freq_opt->defined())
            ? rope_inv_freq_opt->data_ptr<float>() : nullptr;
        const int32_t* pos_ptr = (token_positions_opt.has_value() && token_positions_opt->defined())
            ? token_positions_opt->data_ptr<int32_t>() : nullptr;
        if (page_mu_mode == 3 && pre_mu_ptr != nullptr) {
            TORCH_CHECK(inv_freq_ptr != nullptr && pos_ptr != nullptr,
                        "page_mu_mode=3 (static_pre_rope) requires rope_inv_freq and token_positions");
        }

        if (is_d4) {
            if (any_res) {
                dispatch_fwht128_reshape_dtype<true, true>(
                    key_rot, value_rot, sign_ptr, stream,
                    base + k_code_off, base + k_scale_off, k_packed_scale_rmask, kr2_ptr,
                    base + v_code_off, base + v_scale_off, v_packed_scale_rmask, vr2_ptr,
                    pmu_ptr, pka_ptr, blk_stride, slot_mapping.data_ptr<int64_t>(),
                    G_inv.data_ptr<float>(), a_vec.data_ptr<float>(), lq2_ptr,
                    pre_mu_ptr, inv_freq_ptr, pos_ptr,
                    num_tokens, total_slots_cap, H_kv, block_size_shift, block_size_mask, page_mu_mode,
                    static_cast<float>(opt_s_k), static_cast<float>(opt_s_v),
                    k_use_rad1b ? 1 : 0, v_use_rad1b ? 1 : 0, k_use_res2 ? 1 : 0, v_use_res2 ? 1 : 0,
                    static_cast<float>(res_scale_k), static_cast<float>(res_scale_v),
                    static_cast<float>(r_thr), static_cast<float>(r_lo), static_cast<float>(r_hi));
            } else {
                dispatch_fwht128_reshape_dtype<true, false>(
                    key_rot, value_rot, sign_ptr, stream,
                    base + k_code_off, base + k_scale_off, k_packed_scale_rmask, kr2_ptr,
                    base + v_code_off, base + v_scale_off, v_packed_scale_rmask, vr2_ptr,
                    pmu_ptr, pka_ptr, blk_stride, slot_mapping.data_ptr<int64_t>(),
                    G_inv.data_ptr<float>(), a_vec.data_ptr<float>(), lq2_ptr,
                    pre_mu_ptr, inv_freq_ptr, pos_ptr,
                    num_tokens, total_slots_cap, H_kv, block_size_shift, block_size_mask, page_mu_mode,
                    static_cast<float>(opt_s_k), static_cast<float>(opt_s_v),
                    k_use_rad1b ? 1 : 0, v_use_rad1b ? 1 : 0, 0, 0,
                    static_cast<float>(res_scale_k), static_cast<float>(res_scale_v),
                    static_cast<float>(r_thr), static_cast<float>(r_lo), static_cast<float>(r_hi));
            }
        } else {
            if (any_res) {
                dispatch_fwht128_reshape_dtype<false, true>(
                    key_rot, value_rot, sign_ptr, stream,
                    base + k_code_off, base + k_scale_off, k_packed_scale_rmask, kr2_ptr,
                    base + v_code_off, base + v_scale_off, v_packed_scale_rmask, vr2_ptr,
                    pmu_ptr, pka_ptr, blk_stride, slot_mapping.data_ptr<int64_t>(),
                    G_inv.data_ptr<float>(), a_vec.data_ptr<float>(), lq2_ptr,
                    pre_mu_ptr, inv_freq_ptr, pos_ptr,
                    num_tokens, total_slots_cap, H_kv, block_size_shift, block_size_mask, page_mu_mode,
                    static_cast<float>(opt_s_k), static_cast<float>(opt_s_v),
                    k_use_rad1b ? 1 : 0, v_use_rad1b ? 1 : 0, k_use_res2 ? 1 : 0, v_use_res2 ? 1 : 0,
                    static_cast<float>(res_scale_k), static_cast<float>(res_scale_v),
                    static_cast<float>(r_thr), static_cast<float>(r_lo), static_cast<float>(r_hi));
            } else {
                dispatch_fwht128_reshape_dtype<false, false>(
                    key_rot, value_rot, sign_ptr, stream,
                    base + k_code_off, base + k_scale_off, k_packed_scale_rmask, kr2_ptr,
                    base + v_code_off, base + v_scale_off, v_packed_scale_rmask, vr2_ptr,
                    pmu_ptr, pka_ptr, blk_stride, slot_mapping.data_ptr<int64_t>(),
                    G_inv.data_ptr<float>(), a_vec.data_ptr<float>(), lq2_ptr,
                    pre_mu_ptr, inv_freq_ptr, pos_ptr,
                    num_tokens, total_slots_cap, H_kv, block_size_shift, block_size_mask, page_mu_mode,
                    static_cast<float>(opt_s_k), static_cast<float>(opt_s_v),
                    k_use_rad1b ? 1 : 0, v_use_rad1b ? 1 : 0, 0, 0,
                    static_cast<float>(res_scale_k), static_cast<float>(res_scale_v),
                    static_cast<float>(r_thr), static_cast<float>(r_lo), static_cast<float>(r_hi));
            }
        }
        AT_CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (is_d4) {
        TORCH_CHECK(HEAD_DIM == 128, "D4 flat-slab encoder requires HEAD_DIM=128");
        const uint2* ld2 = reinterpret_cast<const uint2*>(lq2_ptr);
        if (any_res) {
            dispatch_reshape_d4_dtype<true>(
                key_rot, value_rot, stream,
                base + k_code_off, base + k_scale_off, k_packed_scale_rmask, (k_res2_off >= 0) ? (base + k_res2_off) : nullptr,
                base + v_code_off, base + v_scale_off, v_packed_scale_rmask, (v_res2_off >= 0) ? (base + v_res2_off) : nullptr,
                (page_k_absmax_off >= 0) ? (base + page_k_absmax_off) : nullptr, blk_stride,
                slot_mapping.data_ptr<int64_t>(), G_inv.data_ptr<float>(), a_vec.data_ptr<float>(), ld2,
                num_tokens, total_slots_cap, H_kv, block_size_shift, block_size_mask,
                static_cast<float>(opt_s_k), static_cast<float>(opt_s_v),
                k_use_rad1b ? 1 : 0, v_use_rad1b ? 1 : 0, k_use_res2 ? 1 : 0, v_use_res2 ? 1 : 0,
                static_cast<float>(res_scale_k), static_cast<float>(res_scale_v),
                static_cast<float>(r_thr), static_cast<float>(r_lo), static_cast<float>(r_hi));
        } else {
            dispatch_reshape_d4_dtype<false>(
                key_rot, value_rot, stream,
                base + k_code_off, base + k_scale_off, k_packed_scale_rmask, (k_res2_off >= 0) ? (base + k_res2_off) : nullptr,
                base + v_code_off, base + v_scale_off, v_packed_scale_rmask, (v_res2_off >= 0) ? (base + v_res2_off) : nullptr,
                (page_k_absmax_off >= 0) ? (base + page_k_absmax_off) : nullptr, blk_stride,
                slot_mapping.data_ptr<int64_t>(), G_inv.data_ptr<float>(), a_vec.data_ptr<float>(), ld2,
                num_tokens, total_slots_cap, H_kv, block_size_shift, block_size_mask,
                static_cast<float>(opt_s_k), static_cast<float>(opt_s_v),
                k_use_rad1b ? 1 : 0, v_use_rad1b ? 1 : 0, 0, 0,
                static_cast<float>(res_scale_k), static_cast<float>(res_scale_v),
                static_cast<float>(r_thr), static_cast<float>(r_lo), static_cast<float>(r_hi));
        }
        AT_CUDA_CHECK(cudaGetLastError());
        return;
    }

    const uint4* lq2 = reinterpret_cast<const uint4*>(lq2_ptr);
    if (any_res) {
        dispatch_reshape_dtype_v3<true>(
            key_rot, value_rot, HEAD_DIM, stream,
            base + k_code_off, blk_stride,
            base + k_scale_off, blk_stride, k_packed_scale_rmask,
            (k_rmask_off >= 0) ? (base + k_rmask_off) : nullptr, blk_stride, k_rmask_elem_bytes,
            (k_res2_off >= 0) ? (base + k_res2_off) : nullptr, blk_stride,
            base + v_code_off, blk_stride,
            base + v_scale_off, blk_stride, v_packed_scale_rmask,
            (v_rmask_off >= 0) ? (base + v_rmask_off) : nullptr, blk_stride, v_rmask_elem_bytes,
            (v_res2_off >= 0) ? (base + v_res2_off) : nullptr, blk_stride,
            (page_k_absmax_off >= 0) ? (base + page_k_absmax_off) : nullptr, blk_stride,
            slot_mapping.data_ptr<int64_t>(), G_inv.data_ptr<float>(), a_vec.data_ptr<float>(), lq2,
            num_tokens, total_slots_cap, H_kv, block_size_shift, block_size_mask,
            static_cast<float>(opt_s_k), static_cast<float>(opt_s_v),
            k_use_rad1b ? 1 : 0, v_use_rad1b ? 1 : 0, k_use_res2 ? 1 : 0, v_use_res2 ? 1 : 0,
            static_cast<float>(res_scale_k), static_cast<float>(res_scale_v),
            static_cast<float>(r_thr), static_cast<float>(r_lo), static_cast<float>(r_hi));
    } else {
        dispatch_reshape_dtype_v3<false>(
            key_rot, value_rot, HEAD_DIM, stream,
            base + k_code_off, blk_stride,
            base + k_scale_off, blk_stride, k_packed_scale_rmask,
            (k_rmask_off >= 0) ? (base + k_rmask_off) : nullptr, blk_stride, k_rmask_elem_bytes,
            (k_res2_off >= 0) ? (base + k_res2_off) : nullptr, blk_stride,
            base + v_code_off, blk_stride,
            base + v_scale_off, blk_stride, v_packed_scale_rmask,
            (v_rmask_off >= 0) ? (base + v_rmask_off) : nullptr, blk_stride, v_rmask_elem_bytes,
            (v_res2_off >= 0) ? (base + v_res2_off) : nullptr, blk_stride,
            (page_k_absmax_off >= 0) ? (base + page_k_absmax_off) : nullptr, blk_stride,
            slot_mapping.data_ptr<int64_t>(), G_inv.data_ptr<float>(), a_vec.data_ptr<float>(), lq2,
            num_tokens, total_slots_cap, H_kv, block_size_shift, block_size_mask,
            static_cast<float>(opt_s_k), static_cast<float>(opt_s_v),
            k_use_rad1b ? 1 : 0, v_use_rad1b ? 1 : 0, 0, 0,
            static_cast<float>(res_scale_k), static_cast<float>(res_scale_v),
            static_cast<float>(r_thr), static_cast<float>(r_lo), static_cast<float>(r_hi));
    }
    AT_CUDA_CHECK(cudaGetLastError());
}

// ===========================================================================
// Entry Point 2b: Fused Batched Prefill Page-Local JS mu_k + FWHT128
// ===========================================================================
void compute_page_js_mu_k_flat_slab_cuda(
    torch::Tensor key_raw,
    torch::Tensor slot_mapping,
    torch::Tensor sign_vec,
    torch::Tensor page_starts,
    torch::Tensor page_js_starts,
    torch::Tensor page_ends,
    torch::Tensor kv_slab,
    int block_size,
    int64_t page_mu_k_off,
    int64_t page_k_absmax_off,
    double snr_sq_gate
) {
    TORCH_CHECK(key_raw.is_cuda() && key_raw.is_contiguous() && key_raw.dim() == 3 && key_raw.size(2) == 128);
    TORCH_CHECK(slot_mapping.is_cuda() && slot_mapping.is_contiguous() && slot_mapping.scalar_type() == torch::kInt64);
    TORCH_CHECK(sign_vec.is_cuda() && sign_vec.is_contiguous() && sign_vec.scalar_type() == torch::kFloat32 && sign_vec.numel() == 128);
    TORCH_CHECK(page_starts.is_cuda() && page_starts.is_contiguous() && page_starts.scalar_type() == torch::kInt32);
    TORCH_CHECK(page_js_starts.is_cuda() && page_js_starts.is_contiguous() && page_js_starts.scalar_type() == torch::kInt32);
    TORCH_CHECK(page_ends.is_cuda() && page_ends.is_contiguous() && page_ends.scalar_type() == torch::kInt32);
    TORCH_CHECK(kv_slab.is_cuda() && kv_slab.scalar_type() == torch::kUInt8 && kv_slab.dim() == 2 && kv_slab.stride(1) == 1);

    const int64_t num_pages = page_starts.numel();
    if (num_pages == 0) return;
    const at::cuda::CUDAGuard device_guard(key_raw.device());
    const int H_kv = static_cast<int>(key_raw.size(1));
    const int64_t total_slots_cap = kv_slab.size(0) * static_cast<int64_t>(block_size);
    const int block_size_shift = block_size_to_shift(block_size);
    const int64_t blk_stride = kv_slab.stride(0);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(key_raw.device().index()).stream();
    dim3 grid(static_cast<unsigned int>(num_pages), static_cast<unsigned int>(H_kv));
    if (key_raw.scalar_type() == torch::kBFloat16) {
        compute_page_js_mu_k_flat_slab_kernel<__nv_bfloat16><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(key_raw.data_ptr()),
            slot_mapping.data_ptr<int64_t>(), sign_vec.data_ptr<float>(),
            page_starts.data_ptr<int32_t>(), page_js_starts.data_ptr<int32_t>(), page_ends.data_ptr<int32_t>(),
            kv_slab.data_ptr<uint8_t>(), page_mu_k_off, page_k_absmax_off, blk_stride,
            total_slots_cap, H_kv, block_size_shift, static_cast<float>(snr_sq_gate));
    } else if (key_raw.scalar_type() == torch::kFloat16) {
        compute_page_js_mu_k_flat_slab_kernel<__half><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __half*>(key_raw.data_ptr()),
            slot_mapping.data_ptr<int64_t>(), sign_vec.data_ptr<float>(),
            page_starts.data_ptr<int32_t>(), page_js_starts.data_ptr<int32_t>(), page_ends.data_ptr<int32_t>(),
            kv_slab.data_ptr<uint8_t>(), page_mu_k_off, page_k_absmax_off, blk_stride,
            total_slots_cap, H_kv, block_size_shift, static_cast<float>(snr_sq_gate));
    } else if (key_raw.scalar_type() == torch::kFloat32) {
        compute_page_js_mu_k_flat_slab_kernel<float><<<grid, 128, 0, stream>>>(
            key_raw.data_ptr<float>(),
            slot_mapping.data_ptr<int64_t>(), sign_vec.data_ptr<float>(),
            page_starts.data_ptr<int32_t>(), page_js_starts.data_ptr<int32_t>(), page_ends.data_ptr<int32_t>(),
            kv_slab.data_ptr<uint8_t>(), page_mu_k_off, page_k_absmax_off, blk_stride,
            total_slots_cap, H_kv, block_size_shift, static_cast<float>(snr_sq_gate));
    } else {
        TORCH_CHECK(false, "Unsupported key_raw dtype for compute_page_js_mu_k_flat_slab");
    }
    AT_CUDA_CHECK(cudaGetLastError());
}

// ===========================================================================
// Entry Point 3 (NEW): Fast CUDA Paged-Dequant for Multi-Turn APC Prefix Hits
// ===========================================================================
std::vector<torch::Tensor> dequant_paged_kv_flat_slab_cuda(
    torch::Tensor kv_slab,
    int block_size,
    int H_kv,
    int64_t k_code_off,
    int64_t k_scale_off,
    int k_packed_scale_rmask,
    int64_t k_res2_off,
    int64_t v_code_off,
    int64_t v_scale_off,
    int v_packed_scale_rmask,
    int64_t v_res2_off,
    int64_t page_mu_k_off,
    torch::Tensor block_table_row,
    int64_t tok_start,
    int64_t tok_end,
    torch::Tensor LUT_BASE,
    c10::optional<torch::Tensor> LUT_Q2_opt,
    bool is_d4,
    double r_lo_k, double r_hi_k, double r_lo_v, double r_hi_v,
    double res_scale_k, double res_scale_v,
    c10::optional<torch::Tensor> sign_vec_opt,
    c10::optional<torch::Tensor> global_mu_k_opt,
    c10::optional<torch::Tensor> sink_k_pool_opt,
    c10::optional<torch::Tensor> sink_v_pool_opt,
    c10::optional<torch::Tensor> block_sink_slot_opt,
    c10::optional<torch::Tensor> block_sink_len_opt,
    int n_sinks,
    int out_dtype_code, // 0 = bfloat16, 1 = float16, 2 = float32
    c10::optional<torch::Tensor> static_pre_rope_mu_k_opt,
    c10::optional<torch::Tensor> rope_inv_freq_opt
) {
    TORCH_CHECK(kv_slab.is_cuda() && kv_slab.scalar_type() == torch::kUInt8 && kv_slab.dim() == 2 && kv_slab.stride(1) == 1);
    TORCH_CHECK(block_table_row.is_cuda() && block_table_row.is_contiguous() && block_table_row.scalar_type() == torch::kInt32);
    TORCH_CHECK(LUT_BASE.is_cuda() && LUT_BASE.is_contiguous() && LUT_BASE.scalar_type() == torch::kFloat16);
    TORCH_CHECK(tok_end >= tok_start && tok_start >= 0);

    const at::cuda::CUDAGuard device_guard(kv_slab.device());
    const int64_t L_slice = tok_end - tok_start;
    auto out_dt = (out_dtype_code == 0) ? torch::kBFloat16 : ((out_dtype_code == 1) ? torch::kFloat16 : torch::kFloat32);
    auto opts = kv_slab.options().dtype(out_dt);
    auto K_out = torch::empty({L_slice, H_kv, 128}, opts);
    auto V_out = torch::empty({L_slice, H_kv, 128}, opts);
    if (L_slice == 0 || H_kv == 0) return {K_out, V_out};

    const int block_size_shift = block_size_to_shift(block_size);
    const int64_t block_size_mask = static_cast<int64_t>(block_size - 1);
    const int64_t blk_stride = kv_slab.stride(0);
    const uint8_t* base = kv_slab.data_ptr<uint8_t>();

    const bool has_k_rad = (k_packed_scale_rmask != 0);
    const bool has_v_rad = (v_packed_scale_rmask != 0);
    const bool has_k_res = (k_res2_off >= 0);
    const bool has_v_res = (v_res2_off >= 0);
    const bool has_res = has_k_res || has_v_res;
    TORCH_CHECK(!has_res || (LUT_Q2_opt.has_value() && LUT_Q2_opt->is_cuda() && LUT_Q2_opt->is_contiguous()));

    const void* lq2_ptr = has_res ? LUT_Q2_opt->data_ptr() : nullptr;
    const float* sign_ptr = (sign_vec_opt.has_value() && sign_vec_opt->defined()) ? sign_vec_opt->data_ptr<float>() : nullptr;
    const float* gmu_ptr = (global_mu_k_opt.has_value() && global_mu_k_opt->defined()) ? global_mu_k_opt->data_ptr<float>() : nullptr;
    const float* pre_mu_ptr = (static_pre_rope_mu_k_opt.has_value() && static_pre_rope_mu_k_opt->defined())
        ? static_pre_rope_mu_k_opt->data_ptr<float>() : nullptr;
    const float* inv_freq_ptr = (rope_inv_freq_opt.has_value() && rope_inv_freq_opt->defined())
        ? rope_inv_freq_opt->data_ptr<float>() : nullptr;

    const __nv_bfloat16* sk_ptr = nullptr;
    const __nv_bfloat16* sv_ptr = nullptr;
    const int32_t* sslot_ptr = nullptr;
    const int32_t* slen_ptr = nullptr;
    if (n_sinks > 0 && sink_k_pool_opt.has_value() && sink_k_pool_opt->defined() &&
        sink_v_pool_opt.has_value() && sink_v_pool_opt->defined() &&
        block_sink_slot_opt.has_value() && block_sink_slot_opt->defined() &&
        block_sink_len_opt.has_value() && block_sink_len_opt->defined()) {
        sk_ptr = reinterpret_cast<const __nv_bfloat16*>(sink_k_pool_opt->data_ptr());
        sv_ptr = reinterpret_cast<const __nv_bfloat16*>(sink_v_pool_opt->data_ptr());
        sslot_ptr = block_sink_slot_opt->data_ptr<int32_t>();
        slen_ptr = block_sink_len_opt->data_ptr<int32_t>();
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(kv_slab.device().index()).stream();
    if (!is_d4) {
        maybe_pin_lut_in_l2(LUT_BASE, kv_slab.device().index(), stream);
    }

    dim3 grid(static_cast<unsigned int>((L_slice + 7LL) / 8LL), static_cast<unsigned int>(H_kv));
    const uint8_t* kr2_ptr = has_k_res ? (base + k_res2_off) : nullptr;
    const uint8_t* vr2_ptr = has_v_res ? (base + v_res2_off) : nullptr;
    const uint8_t* pmu_ptr = (page_mu_k_off >= 0) ? (base + page_mu_k_off) : nullptr;

    #define LAUNCH_DQ_TYPED(OutT, D4B, KP, VP) \
        launch_dequant_paged_modes<OutT, D4B>( \
            grid, stream, has_k_rad, has_v_rad, has_k_res, has_v_res, \
            base + k_code_off, base + k_scale_off, kr2_ptr, \
            base + v_code_off, base + v_scale_off, vr2_ptr, \
            pmu_ptr, blk_stride, block_table_row.data_ptr<int32_t>(), \
            LUT_BASE.data_ptr(), lq2_ptr, sign_ptr, gmu_ptr, pre_mu_ptr, inv_freq_ptr, \
            sk_ptr, sv_ptr, sslot_ptr, slen_ptr, n_sinks, \
            KP, VP, tok_start, L_slice, H_kv, block_size_shift, block_size_mask, \
            static_cast<float>(r_lo_k), static_cast<float>(r_hi_k), \
            static_cast<float>(r_lo_v), static_cast<float>(r_hi_v), \
            static_cast<float>(res_scale_k), static_cast<float>(res_scale_v))

    if (out_dtype_code == 0) {
        auto* kp = reinterpret_cast<__nv_bfloat16*>(K_out.data_ptr());
        auto* vp = reinterpret_cast<__nv_bfloat16*>(V_out.data_ptr());
        if (is_d4) { LAUNCH_DQ_TYPED(__nv_bfloat16, true, kp, vp); }
        else       { LAUNCH_DQ_TYPED(__nv_bfloat16, false, kp, vp); }
    } else if (out_dtype_code == 1) {
        auto* kp = reinterpret_cast<__half*>(K_out.data_ptr());
        auto* vp = reinterpret_cast<__half*>(V_out.data_ptr());
        if (is_d4) { LAUNCH_DQ_TYPED(__half, true, kp, vp); }
        else       { LAUNCH_DQ_TYPED(__half, false, kp, vp); }
    } else {
        auto* kp = K_out.data_ptr<float>();
        auto* vp = V_out.data_ptr<float>();
        if (is_d4) { LAUNCH_DQ_TYPED(float, true, kp, vp); }
        else       { LAUNCH_DQ_TYPED(float, false, kp, vp); }
    }
    #undef LAUNCH_DQ_TYPED

    AT_CUDA_CHECK(cudaGetLastError());
    return {K_out, V_out};
}

// ===========================================================================
// Entry Point 4: Backward-Compatible Block-Strided Tensor View PagedAttention
// ===========================================================================
std::vector<torch::Tensor> e8_paged_attention_cuda(
    torch::Tensor Q,
    torch::Tensor Q_bias,
    torch::Tensor K_code,
    torch::Tensor K_scale,
    torch::Tensor V_code,
    torch::Tensor V_scale,
    torch::Tensor block_tables,
    torch::Tensor context_lens,
    torch::Tensor LUT_Q4_H2,
    int num_splits,
    double sm_scale,
    c10::optional<torch::Tensor> K_rmask_opt,
    c10::optional<torch::Tensor> V_rmask_opt,
    double r_lo_k, double r_hi_k, double r_lo_v, double r_hi_v,
    double logits_soft_cap,
    int64_t sliding_window,
    int64_t start_offset,
    c10::optional<torch::Tensor> Mid_O_opt,
    c10::optional<torch::Tensor> Mid_LSE_opt,
    c10::optional<torch::Tensor> K_res2_opt,
    c10::optional<torch::Tensor> V_res2_opt,
    c10::optional<torch::Tensor> LUT_Q2_H2_opt,
    double res_scale_k,
    double res_scale_v,
    c10::optional<torch::Tensor> page_mu_k_opt,
    c10::optional<torch::Tensor> start_offsets_opt
) {
    const bool k_packed = is_packed_scale_rmask_pair(K_scale, K_rmask_opt);
    const bool v_packed = is_packed_scale_rmask_pair(V_scale, V_rmask_opt);
    TORCH_CHECK(Q.is_cuda() && Q.is_contiguous() && Q.scalar_type() == torch::kFloat32);
    TORCH_CHECK(Q_bias.is_cuda() && Q_bias.is_contiguous() && Q_bias.scalar_type() == torch::kFloat32);
    TORCH_CHECK(K_code.is_cuda() && is_block_strided_contiguous(K_code) && K_code.scalar_type() == torch::kInt16);
    TORCH_CHECK(V_code.is_cuda() && is_block_strided_contiguous(V_code) && V_code.scalar_type() == torch::kInt16);
    TORCH_CHECK(K_scale.is_cuda() && (k_packed || is_block_strided_contiguous(K_scale)) && K_scale.scalar_type() == torch::kFloat16);
    TORCH_CHECK(V_scale.is_cuda() && (v_packed || is_block_strided_contiguous(V_scale)) && V_scale.scalar_type() == torch::kFloat16);
    TORCH_CHECK(block_tables.is_cuda() && block_tables.is_contiguous() && block_tables.scalar_type() == torch::kInt32);
    TORCH_CHECK(context_lens.is_cuda() && context_lens.is_contiguous() && context_lens.scalar_type() == torch::kInt32);
    TORCH_CHECK(LUT_Q4_H2.is_cuda() && LUT_Q4_H2.is_contiguous() && LUT_Q4_H2.scalar_type() == torch::kFloat16);

    const at::cuda::CUDAGuard device_guard(Q.device());
    const int B = static_cast<int>(Q.size(0));
    const int H_kv = static_cast<int>(Q.size(1));
    const int G_ACT = static_cast<int>(Q.size(2));
    const int HEAD_DIM = static_cast<int>(Q.size(3));
    const int block_size = static_cast<int>(K_code.size(1));
    const int max_num_blocks_per_seq = static_cast<int>(block_tables.size(1));
    const int block_size_shift = block_size_to_shift(block_size);
    const int64_t block_size_mask = static_cast<int64_t>(block_size - 1);

    auto opts_f32 = Q.options();
    auto Out     = torch::empty({B, H_kv, G_ACT, HEAD_DIM}, opts_f32);
    auto Out_LSE = torch::empty({B, H_kv, G_ACT}, opts_f32);
    if (B == 0 || H_kv == 0 || G_ACT == 0) return {Out, Out_LSE};

    torch::Tensor Mid_O = (Mid_O_opt.has_value() && Mid_O_opt->defined())
        ? *Mid_O_opt : torch::empty({B, H_kv, num_splits, G_ACT, HEAD_DIM}, opts_f32);
    torch::Tensor Mid_LSE = (Mid_LSE_opt.has_value() && Mid_LSE_opt->defined())
        ? *Mid_LSE_opt : torch::empty({B, H_kv, num_splits, G_ACT}, opts_f32);

    const bool has_k_rad = K_rmask_opt.has_value() && K_rmask_opt->defined();
    const bool has_v_rad = V_rmask_opt.has_value() && V_rmask_opt->defined();
    const bool has_rad = has_k_rad || has_v_rad;
    const bool has_k_res = K_res2_opt.has_value() && K_res2_opt->defined();
    const bool has_v_res = V_res2_opt.has_value() && V_res2_opt->defined();
    const bool has_res = (has_k_res || has_v_res) && LUT_Q2_H2_opt.has_value() && LUT_Q2_H2_opt->defined();
    TORCH_CHECK(!(has_k_res || has_v_res) || has_res, "LUT_Q2_H2 required when K_res2 or V_res2 is provided");

    const uint8_t* krm_b = nullptr; int64_t krm_st = 0; int krm_eb = 0;
    if (has_k_rad && !k_packed) {
        TORCH_CHECK(K_rmask_opt->is_cuda() && is_block_strided_contiguous(*K_rmask_opt));
        krm_eb = static_cast<int>(K_rmask_opt->element_size());
        TORCH_CHECK(krm_eb == 2 || krm_eb == 4, "K_rmask must be int16/uint16 or int32");
        krm_b = reinterpret_cast<const uint8_t*>(K_rmask_opt->data_ptr());
        krm_st = K_rmask_opt->stride(0) * krm_eb;
    }
    const uint8_t* vrm_b = nullptr; int64_t vrm_st = 0; int vrm_eb = 0;
    if (has_v_rad && !v_packed) {
        TORCH_CHECK(V_rmask_opt->is_cuda() && is_block_strided_contiguous(*V_rmask_opt));
        vrm_eb = static_cast<int>(V_rmask_opt->element_size());
        TORCH_CHECK(vrm_eb == 2 || vrm_eb == 4, "V_rmask must be int16/uint16 or int32");
        vrm_b = reinterpret_cast<const uint8_t*>(V_rmask_opt->data_ptr());
        vrm_st = V_rmask_opt->stride(0) * vrm_eb;
    }

    const uint8_t* kr2_b = has_k_res ? reinterpret_cast<const uint8_t*>(K_res2_opt->data_ptr()) : nullptr;
    const int64_t  kr2_st = has_k_res ? (K_res2_opt->stride(0) * K_res2_opt->element_size()) : 0;
    const uint8_t* vr2_b = has_v_res ? reinterpret_cast<const uint8_t*>(V_res2_opt->data_ptr()) : nullptr;
    const int64_t  vr2_st = has_v_res ? (V_res2_opt->stride(0) * V_res2_opt->element_size()) : 0;
    const uint4*   lq2 = has_res ? reinterpret_cast<const uint4*>(LUT_Q2_H2_opt->data_ptr()) : nullptr;

    const uint8_t* pmu_b = nullptr; int64_t pmu_st = 0;
    if (page_mu_k_opt.has_value() && page_mu_k_opt->defined()) {
        TORCH_CHECK(page_mu_k_opt->is_cuda() && is_block_strided_contiguous(*page_mu_k_opt) && page_mu_k_opt->scalar_type() == torch::kFloat16);
        pmu_b = reinterpret_cast<const uint8_t*>(page_mu_k_opt->data_ptr());
        pmu_st = page_mu_k_opt->stride(0) * 2;
    }
    const int32_t* start_off_ptr = nullptr;
    if (start_offsets_opt.has_value() && start_offsets_opt->defined()) {
        TORCH_CHECK(start_offsets_opt->is_cuda() && start_offsets_opt->is_contiguous() && start_offsets_opt->scalar_type() == torch::kInt32);
        start_off_ptr = start_offsets_opt->data_ptr<int32_t>();
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(Q.device().index()).stream();
    maybe_pin_lut_in_l2(LUT_Q4_H2, Q.device().index(), stream);

    dim3 grid1(static_cast<unsigned int>(B * H_kv), static_cast<unsigned int>(num_splits));
    launch_paged_stage1_dispatch(
        has_rad, has_res, HEAD_DIM, G_ACT, grid1, stream,
        Q.data_ptr<float>(), Q_bias.data_ptr<float>(),
        reinterpret_cast<const uint8_t*>(K_code.data_ptr()), K_code.stride(0) * 2,
        reinterpret_cast<const uint8_t*>(K_scale.data_ptr()), K_scale.stride(0) * 2, k_packed ? 4 : 2,
        krm_b, krm_st, krm_eb, k_packed ? 1 : 0,
        kr2_b, kr2_st,
        reinterpret_cast<const uint8_t*>(V_code.data_ptr()), V_code.stride(0) * 2,
        reinterpret_cast<const uint8_t*>(V_scale.data_ptr()), V_scale.stride(0) * 2, v_packed ? 4 : 2,
        vrm_b, vrm_st, vrm_eb, v_packed ? 1 : 0,
        vr2_b, vr2_st,
        pmu_b, pmu_st,
        nullptr, nullptr,
        block_tables.data_ptr<int32_t>(), context_lens.data_ptr<int32_t>(), start_off_ptr,
        reinterpret_cast<const uint4*>(LUT_Q4_H2.data_ptr()), lq2, nullptr,
        Mid_O.data_ptr<float>(), Mid_LSE.data_ptr<float>(),
        H_kv, max_num_blocks_per_seq, block_size_shift, block_size_mask,
        num_splits, static_cast<float>(sm_scale),
        static_cast<float>(r_lo_k), static_cast<float>(r_hi_k),
        static_cast<float>(r_lo_v), static_cast<float>(r_hi_v),
        static_cast<float>(res_scale_k), static_cast<float>(res_scale_v),
        static_cast<float>(logits_soft_cap), sliding_window, start_offset);

    dim3 grid2(static_cast<unsigned int>(B * H_kv), static_cast<unsigned int>(G_ACT));
    e8_paged_attention_stage2_kernel<<<grid2, HEAD_DIM, 0, stream>>>(
        Mid_O.data_ptr<float>(), Mid_LSE.data_ptr<float>(), nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        Out.data_ptr<float>(), Out_LSE.data_ptr<float>(),
        H_kv, G_ACT, HEAD_DIM, num_splits, 0, 0, 0, 0.0f, 0.0f, 0);

    AT_CUDA_CHECK(cudaGetLastError());
    return {Out, Out_LSE};
}

// ===========================================================================
// Entry Point 5: Backward-Compatible Block-Strided Tensor View Encoder/Writer
// ===========================================================================
void reshape_and_cache_e8_cuda(
    torch::Tensor key_rot,
    torch::Tensor value_rot,
    torch::Tensor k_code_cache,
    torch::Tensor k_scale_cache,
    torch::Tensor v_code_cache,
    torch::Tensor v_scale_cache,
    torch::Tensor slot_mapping,
    torch::Tensor G_inv,
    torch::Tensor a_vec,
    double opt_s,
    bool use_rad1b,
    double r_thr,
    double r_lo,
    double r_hi,
    c10::optional<torch::Tensor> k_rmask_cache_opt,
    c10::optional<torch::Tensor> v_rmask_cache_opt,
    c10::optional<torch::Tensor> k_res2_cache_opt,
    c10::optional<torch::Tensor> v_res2_cache_opt,
    c10::optional<torch::Tensor> LUT_Q2_H2_opt,
    double res_scale_k,
    double res_scale_v,
    c10::optional<torch::Tensor> page_k_absmax_opt
) {
    const bool k_packed = use_rad1b && is_packed_scale_rmask_pair(k_scale_cache, k_rmask_cache_opt);
    const bool v_packed = use_rad1b && is_packed_scale_rmask_pair(v_scale_cache, v_rmask_cache_opt);
    TORCH_CHECK(key_rot.is_cuda() && key_rot.is_contiguous());
    TORCH_CHECK(value_rot.is_cuda() && value_rot.is_contiguous());
    TORCH_CHECK(slot_mapping.is_cuda() && slot_mapping.is_contiguous() && slot_mapping.scalar_type() == torch::kInt64);
    TORCH_CHECK(k_code_cache.is_cuda() && is_block_strided_contiguous(k_code_cache) && k_code_cache.scalar_type() == torch::kInt16);
    TORCH_CHECK(v_code_cache.is_cuda() && is_block_strided_contiguous(v_code_cache) && v_code_cache.scalar_type() == torch::kInt16);
    TORCH_CHECK(k_scale_cache.is_cuda() && (k_packed || is_block_strided_contiguous(k_scale_cache)) && k_scale_cache.scalar_type() == torch::kFloat16);
    TORCH_CHECK(v_scale_cache.is_cuda() && (v_packed || is_block_strided_contiguous(v_scale_cache)) && v_scale_cache.scalar_type() == torch::kFloat16);

    const at::cuda::CUDAGuard device_guard(key_rot.device());
    const int64_t num_tokens = key_rot.size(0);
    if (num_tokens == 0) return;
    const int H_kv = static_cast<int>(key_rot.size(1));
    const int HEAD_DIM = static_cast<int>(key_rot.size(2));
    const int64_t num_blocks = k_code_cache.size(0);
    const int block_size = static_cast<int>(k_code_cache.size(1));
    const int64_t total_slots_cap = num_blocks * static_cast<int64_t>(block_size);
    const int block_size_shift = block_size_to_shift(block_size);
    const int64_t block_size_mask = static_cast<int64_t>(block_size - 1);

    const bool k_has_rad = use_rad1b && k_rmask_cache_opt.has_value() && k_rmask_cache_opt->defined();
    const bool v_has_rad = use_rad1b && v_rmask_cache_opt.has_value() && v_rmask_cache_opt->defined();
    const bool k_has_res = k_res2_cache_opt.has_value() && k_res2_cache_opt->defined();
    const bool v_has_res = v_res2_cache_opt.has_value() && v_res2_cache_opt->defined();
    const bool any_res = k_has_res || v_has_res;
    TORCH_CHECK(!any_res || (LUT_Q2_H2_opt.has_value() && LUT_Q2_H2_opt->is_cuda() && LUT_Q2_H2_opt->is_contiguous()));

    uint8_t* krm_b = (k_has_rad && !k_packed) ? reinterpret_cast<uint8_t*>(k_rmask_cache_opt->data_ptr()) : nullptr;
    int64_t  krm_st = (k_has_rad && !k_packed) ? (k_rmask_cache_opt->stride(0) * k_rmask_cache_opt->element_size()) : 0;
    int      krm_eb = (k_has_rad && !k_packed) ? static_cast<int>(k_rmask_cache_opt->element_size()) : 0;
    uint8_t* vrm_b = (v_has_rad && !v_packed) ? reinterpret_cast<uint8_t*>(v_rmask_cache_opt->data_ptr()) : nullptr;
    int64_t  vrm_st = (v_has_rad && !v_packed) ? (v_rmask_cache_opt->stride(0) * v_rmask_cache_opt->element_size()) : 0;
    int      vrm_eb = (v_has_rad && !v_packed) ? static_cast<int>(v_rmask_cache_opt->element_size()) : 0;

    uint8_t* kr2_b = k_has_res ? reinterpret_cast<uint8_t*>(k_res2_cache_opt->data_ptr()) : nullptr;
    int64_t  kr2_st = k_has_res ? (k_res2_cache_opt->stride(0) * k_res2_cache_opt->element_size()) : 0;
    uint8_t* vr2_b = v_has_res ? reinterpret_cast<uint8_t*>(v_res2_cache_opt->data_ptr()) : nullptr;
    int64_t  vr2_st = v_has_res ? (v_res2_cache_opt->stride(0) * v_res2_cache_opt->element_size()) : 0;
    const uint4* lq2 = any_res ? reinterpret_cast<const uint4*>(LUT_Q2_H2_opt->data_ptr()) : nullptr;

    uint8_t* pka_b = (page_k_absmax_opt.has_value() && page_k_absmax_opt->defined())
        ? reinterpret_cast<uint8_t*>(page_k_absmax_opt->data_ptr()) : nullptr;
    int64_t pka_st = (pka_b != nullptr) ? (page_k_absmax_opt->stride(0) * 4) : 0;

    const float opt_s_k = k_has_res ? 1.06f : static_cast<float>(opt_s);
    const float opt_s_v = v_has_res ? 1.06f : static_cast<float>(opt_s);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(key_rot.device().index()).stream();
    if (any_res) {
        dispatch_reshape_dtype_v3<true>(
            key_rot, value_rot, HEAD_DIM, stream,
            reinterpret_cast<uint8_t*>(k_code_cache.data_ptr()), k_code_cache.stride(0) * 2,
            reinterpret_cast<uint8_t*>(k_scale_cache.data_ptr()), k_scale_cache.stride(0) * 2, k_packed ? 1 : 0,
            krm_b, krm_st, krm_eb, kr2_b, kr2_st,
            reinterpret_cast<uint8_t*>(v_code_cache.data_ptr()), v_code_cache.stride(0) * 2,
            reinterpret_cast<uint8_t*>(v_scale_cache.data_ptr()), v_scale_cache.stride(0) * 2, v_packed ? 1 : 0,
            vrm_b, vrm_st, vrm_eb, vr2_b, vr2_st,
            pka_b, pka_st, slot_mapping.data_ptr<int64_t>(), G_inv.data_ptr<float>(), a_vec.data_ptr<float>(), lq2,
            num_tokens, total_slots_cap, H_kv, block_size_shift, block_size_mask,
            opt_s_k, opt_s_v, k_has_rad ? 1 : 0, v_has_rad ? 1 : 0, k_has_res ? 1 : 0, v_has_res ? 1 : 0,
            static_cast<float>(res_scale_k), static_cast<float>(res_scale_v),
            static_cast<float>(r_thr), static_cast<float>(r_lo), static_cast<float>(r_hi));
    } else {
        dispatch_reshape_dtype_v3<false>(
            key_rot, value_rot, HEAD_DIM, stream,
            reinterpret_cast<uint8_t*>(k_code_cache.data_ptr()), k_code_cache.stride(0) * 2,
            reinterpret_cast<uint8_t*>(k_scale_cache.data_ptr()), k_scale_cache.stride(0) * 2, k_packed ? 1 : 0,
            krm_b, krm_st, krm_eb, kr2_b, kr2_st,
            reinterpret_cast<uint8_t*>(v_code_cache.data_ptr()), v_code_cache.stride(0) * 2,
            reinterpret_cast<uint8_t*>(v_scale_cache.data_ptr()), v_scale_cache.stride(0) * 2, v_packed ? 1 : 0,
            vrm_b, vrm_st, vrm_eb, vr2_b, vr2_st,
            pka_b, pka_st, slot_mapping.data_ptr<int64_t>(), G_inv.data_ptr<float>(), a_vec.data_ptr<float>(), lq2,
            num_tokens, total_slots_cap, H_kv, block_size_shift, block_size_mask,
            opt_s_k, opt_s_v, k_has_rad ? 1 : 0, v_has_rad ? 1 : 0, 0, 0,
            static_cast<float>(res_scale_k), static_cast<float>(res_scale_v),
            static_cast<float>(r_thr), static_cast<float>(r_lo), static_cast<float>(r_hi));
    }
    AT_CUDA_CHECK(cudaGetLastError());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("e8_paged_attention_flat_slab", &e8_paged_attention_flat_slab_cuda,
          "vLLM V1 Flat uint8 Slab PagedAttention (Paged MMA v6 E8 & 2KB SMEM D4 + Fused FWHT128 + Fused BOS Sinks + SIMT fallback)",
          py::arg("Q"), py::arg("Q_bias_opt"), py::arg("kv_slab"), py::arg("block_size"),
          py::arg("k_code_off"), py::arg("k_scale_off"), py::arg("k_packed_scale_rmask"),
          py::arg("k_rmask_off"), py::arg("k_rmask_elem_bytes"), py::arg("k_res2_off"),
          py::arg("v_code_off"), py::arg("v_scale_off"), py::arg("v_packed_scale_rmask"),
          py::arg("v_rmask_off"), py::arg("v_rmask_elem_bytes"), py::arg("v_res2_off"),
          py::arg("page_mu_k_off"), py::arg("block_tables"), py::arg("context_lens"),
          py::arg("LUT_Q4_H2"), py::arg("LUT_Q2_H2_opt"), py::arg("num_splits"), py::arg("sm_scale"),
          py::arg("r_lo_k"), py::arg("r_hi_k"), py::arg("r_lo_v"), py::arg("r_hi_v"),
          py::arg("res_scale_k"), py::arg("res_scale_v"), py::arg("logits_soft_cap"),
          py::arg("sliding_window"), py::arg("scalar_start_offset"),
          py::arg("start_offsets_opt") = c10::nullopt,
          py::arg("Mid_O_opt") = c10::nullopt,
          py::arg("Mid_LSE_opt") = c10::nullopt,
          py::arg("is_d4") = false,
          py::arg("sign_vec_opt") = c10::nullopt,
          py::arg("use_mma_v6") = true,
          py::arg("sink_k_pool_opt") = c10::nullopt,
          py::arg("sink_v_pool_opt") = c10::nullopt,
          py::arg("block_sink_slot_opt") = c10::nullopt,
          py::arg("block_sink_len_opt") = c10::nullopt,
          py::arg("n_sinks") = 0,
          py::arg("static_pre_rope_mu_k_opt") = c10::nullopt,
          py::arg("rope_inv_freq_opt") = c10::nullopt);
    m.def("e8_decode_prep_kv_fused", &e8_decode_prep_kv_fused_cuda,
          "Fused CUDAGraph-safe decode BOS sink capture + 128-pt FWHT + slot-0 page_mu_k_rot init (E8 & D4)");
    m.def("prefill_capture_bf16_sinks_flat_slab", &prefill_capture_bf16_sinks_flat_slab_cuda,
          "Fused single-launch prefill stale-sink clear + BF16 BOS sink capture (0 host syncs, 0 B spills)",
          py::arg("k_pre"), py::arg("v_pre"), py::arg("slot_mapping"),
          py::arg("clear_tok_idx_opt"), py::arg("fresh_offs_opt"), py::arg("fresh_takes_opt"),
          py::arg("sink_k_pool"), py::arg("sink_v_pool"),
          py::arg("block_sink_slot"), py::arg("block_sink_len"),
          py::arg("sink_slot_owner_opt"),
          py::arg("base_sink_slot"), py::arg("max_sink_slots"),
          py::arg("n_sinks"), py::arg("block_size"));
    m.def("compute_page_js_mu_k_flat_slab", &compute_page_js_mu_k_flat_slab_cuda,
          "Fused batched prefill 2-pass James-Stein page_mu_k_rot + FWHT128 directly into flat slab",
          py::arg("key_raw"), py::arg("slot_mapping"), py::arg("sign_vec"),
          py::arg("page_starts"), py::arg("page_js_starts"), py::arg("page_ends"),
          py::arg("kv_slab"), py::arg("block_size"),
          py::arg("page_mu_k_off"), py::arg("page_k_absmax_off"),
          py::arg("snr_sq_gate") = 0.12);
    m.def("reshape_and_cache_e8_flat_slab", &reshape_and_cache_e8_flat_slab_cuda,
          "vLLM V1 Flat uint8 Slab Fused Voronoi-E8/D4 Encoder (T2-S2 FP16 + 16-entry D4 + Optional Fused FWHT128)",
          py::arg("key_rot"), py::arg("value_rot"), py::arg("kv_slab"), py::arg("block_size"),
          py::arg("k_code_off"), py::arg("k_scale_off"), py::arg("k_packed_scale_rmask"),
          py::arg("k_rmask_off"), py::arg("k_rmask_elem_bytes"), py::arg("k_res2_off"),
          py::arg("v_code_off"), py::arg("v_scale_off"), py::arg("v_packed_scale_rmask"),
          py::arg("v_rmask_off"), py::arg("v_rmask_elem_bytes"), py::arg("v_res2_off"),
          py::arg("page_k_absmax_off"), py::arg("slot_mapping"), py::arg("G_inv"), py::arg("a_vec"),
          py::arg("LUT_Q2_H2_opt"), py::arg("opt_s_k"), py::arg("opt_s_v"),
          py::arg("k_use_rad1b"), py::arg("v_use_rad1b"), py::arg("k_use_res2"), py::arg("v_use_res2"),
          py::arg("res_scale_k"), py::arg("res_scale_v"), py::arg("r_thr"), py::arg("r_lo"), py::arg("r_hi"),
          py::arg("is_d4") = false,
          py::arg("sign_vec_opt") = c10::nullopt,
          py::arg("page_mu_k_off") = -1,
          py::arg("page_mu_mode") = 0,
          py::arg("static_pre_rope_mu_k_opt") = c10::nullopt,
          py::arg("rope_inv_freq_opt") = c10::nullopt,
          py::arg("token_positions_opt") = c10::nullopt);
    m.def("dequant_paged_kv_flat_slab", &dequant_paged_kv_flat_slab_cuda,
          "Fast CUDA Paged-Dequant for Multi-Turn APC Prefix Continuation (E8 & 2KB SMEM D4 + Fused Inverse FWHT128 + BF16 Sinks)",
          py::arg("kv_slab"), py::arg("block_size"), py::arg("H_kv"),
          py::arg("k_code_off"), py::arg("k_scale_off"), py::arg("k_packed_scale_rmask"), py::arg("k_res2_off"),
          py::arg("v_code_off"), py::arg("v_scale_off"), py::arg("v_packed_scale_rmask"), py::arg("v_res2_off"),
          py::arg("page_mu_k_off"), py::arg("block_table_row"), py::arg("tok_start"), py::arg("tok_end"),
          py::arg("LUT_BASE"), py::arg("LUT_Q2_opt"), py::arg("is_d4"),
          py::arg("r_lo_k"), py::arg("r_hi_k"), py::arg("r_lo_v"), py::arg("r_hi_v"),
          py::arg("res_scale_k"), py::arg("res_scale_v"),
          py::arg("sign_vec_opt") = c10::nullopt,
          py::arg("global_mu_k_opt") = c10::nullopt,
          py::arg("sink_k_pool_opt") = c10::nullopt,
          py::arg("sink_v_pool_opt") = c10::nullopt,
          py::arg("block_sink_slot_opt") = c10::nullopt,
          py::arg("block_sink_len_opt") = c10::nullopt,
          py::arg("n_sinks") = 0,
          py::arg("out_dtype_code") = 0,
          py::arg("static_pre_rope_mu_k_opt") = c10::nullopt,
          py::arg("rope_inv_freq_opt") = c10::nullopt);
    m.def("e8_paged_attention", &e8_paged_attention_cuda,
          "Block-strided & contiguous PagedAttention Voronoi-E8 Split-K Decode (FP32 dot8 <= 1e-6 parity)",
          py::arg("Q"), py::arg("Q_bias"),
          py::arg("K_code"), py::arg("K_scale"), py::arg("V_code"), py::arg("V_scale"),
          py::arg("block_tables"), py::arg("context_lens"), py::arg("LUT_Q4_H2"),
          py::arg("num_splits"), py::arg("sm_scale"),
          py::arg("K_rmask_opt") = c10::nullopt, py::arg("V_rmask_opt") = c10::nullopt,
          py::arg("r_lo_k") = 0.8308504678941933, py::arg("r_hi_k") = 1.1879393923933997,
          py::arg("r_lo_v") = 0.8308504678941933, py::arg("r_hi_v") = 1.1879393923933997,
          py::arg("logits_soft_cap") = 0.0, py::arg("sliding_window") = 0, py::arg("start_offset") = 0,
          py::arg("Mid_O_opt") = c10::nullopt, py::arg("Mid_LSE_opt") = c10::nullopt,
          py::arg("K_res2_opt") = c10::nullopt, py::arg("V_res2_opt") = c10::nullopt,
          py::arg("LUT_Q2_H2_opt") = c10::nullopt,
          py::arg("res_scale_k") = 0.45, py::arg("res_scale_v") = 0.45,
          py::arg("page_mu_k_opt") = c10::nullopt, py::arg("start_offsets_opt") = c10::nullopt);
    m.def("reshape_and_cache_e8", &reshape_and_cache_e8_cuda,
          "Block-strided & contiguous Fused Voronoi-E8 Paged Writer (0-bit MMSE s*, T2-S2 FP16, k_absmax)",
          py::arg("key_rot"), py::arg("value_rot"),
          py::arg("k_code_cache"), py::arg("k_scale_cache"), py::arg("v_code_cache"), py::arg("v_scale_cache"),
          py::arg("slot_mapping"), py::arg("G_inv"), py::arg("a_vec"),
          py::arg("opt_s"), py::arg("use_rad1b"), py::arg("r_thr"), py::arg("r_lo"), py::arg("r_hi"),
          py::arg("k_rmask_cache_opt") = c10::nullopt, py::arg("v_rmask_cache_opt") = c10::nullopt,
          py::arg("k_res2_cache_opt") = c10::nullopt, py::arg("v_res2_cache_opt") = c10::nullopt,
          py::arg("LUT_Q2_H2_opt") = c10::nullopt,
          py::arg("res_scale_k") = 0.45, py::arg("res_scale_v") = 0.45,
          py::arg("page_k_absmax_opt") = c10::nullopt);
}
