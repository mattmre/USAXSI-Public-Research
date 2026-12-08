// Hand-Written CUDA SMEM-LUT q_len-Amortized D4_ASYM_2P69
// Block-Speculative Verification Kernel (sm_89 Tensor-Core mma.sync.aligned.m16n8k16).
//
// Eliminates the Triton D4_ASYM_2P69 bottleneck (7.9-19.1 GB/s, 0.37-0.56x BF16 at q_len=16)
// caused by Triton lacking explicit __shared__ LUTs (4,096 scattered global gathers per 32-tok tile):
//   - Keeps 2.0 KB D4/q4 LUT (smem_d4[256]) and 128 B D4/q2 LUT (smem_d4_q2[16]) 100% in SMEM!
//   - Cooperative 128-thread SMEM-LUT dequant (only 2 uint4s/thread per 16-token KV tile!)
//   - Amortizes every compressed D4 K (50 B/tok) + V (36 B/tok) load across BLOCK_M=64 queries
//     (4 warps x 16 query rows/warp) via native mma.sync.aligned.m16n8k16 Tensor Cores!
//   - Exact D4_ASYM_2P69 flat-slab ABI including per-page FP32 James-Stein `page_mu_k_rot`!
//   - Dual-path dispatch:
//       * M_total <= 16 (q_len=1):  4 warps split the 4x16-tok sub-tiles of each 64-tok page
//                                   with ZERO __syncthreads() in the main loop.
//       * M_total > 16 (q_len=4,8,16): BLOCK_M=32 or BLOCK_M=64 cooperative-dequant Tensor-Core
//                                   tile kernel (ZERO cross-warp output merge!).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cstdint>
#include <cmath>

namespace {

constexpr int HEAD_DIM = 128;
constexpr int BLOCKS_PER_TOK = 16;  // 16 * 8 = 128
constexpr int PAGE_SIZE = 64;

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

// ===========================================================================
// Kernel 1A: Cooperative SMEM-LUT Block-Verify Stage 1 (BLOCK_M in {32, 64})
//   - NUM_WARPS = BLOCK_M / 16 (2 warps for BM=32, 4 warps for BM=64)
//   - All warps cooperatively dequantize 16 KV tokens ONCE into smem_kv_u4[16][16],
//     then each warp runs mma.m16n8k16 on its disjoint 16 query rows!
//   - Zero cross-warp output reduction!
// ===========================================================================
template <int BLOCK_M>
__global__ void
__launch_bounds__((BLOCK_M / 16) * 32, (BLOCK_M <= 64 ? 2 : 1))
d4_q16_smem_lut_coop_stage1_kernel(
    const __half* __restrict__ Q,          // [B, H_kv, M_total, 128] fp16
    const uint8_t* __restrict__ kv_slab,   // [num_blocks, bytes_per_block] uint8
    const int32_t* __restrict__ block_tables, // [B, max_blocks] int32
    const int32_t* __restrict__ context_lens, // [B] int32
    const uint2* __restrict__ lut_d4_u2,   // [256] uint2 (2 KB)
    const uint2* __restrict__ lut_q2_u2,   // [16]  uint2 (128 B)
    float* __restrict__ Mid_O,             // [B, H_kv, num_splits, M_total, 128] fp32
    float* __restrict__ Mid_LSE,           // [B, H_kv, num_splits, M_total] fp32
    int64_t bytes_per_block,
    int64_t k_code_off,
    int64_t k_scale_off,
    int64_t k_res2_off,
    int64_t v_code_off,
    int64_t v_scale_off,
    int64_t page_mu_k_off,
    int H_kv,
    int M_total,
    int max_blocks,
    int num_splits,
    float sm_scale,
    float res_scale,
    float r_lo,
    float r_ratio
) {
    constexpr int NUM_WARPS = BLOCK_M / 16;
    constexpr int CTA_THREADS = NUM_WARPS * 32;
    constexpr int TOKS_PER_PASS = CTA_THREADS / 16;  // 8 for BM=64 (2 iters), 4 for BM=32 (4 iters)
    constexpr int DEQUANT_ITERS = 16 / TOKS_PER_PASS;

    const int bh = static_cast<int>(blockIdx.x);
    const int m_tile = static_cast<int>(blockIdx.y);
    const int split_id = static_cast<int>(blockIdx.z);

    const int b = bh / H_kv;
    const int h = bh - b * H_kv;
    const int m_base = m_tile * BLOCK_M;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int ctx_len = context_lens[b];
    const int n_pages = (ctx_len + PAGE_SIZE - 1) / PAGE_SIZE;
    const int pages_per_split = (n_pages + num_splits - 1) / num_splits;
    const int p_start = split_id * pages_per_split;
    const int p_end = min(p_start + pages_per_split, n_pages);

    const int64_t mid_split_base = (static_cast<int64_t>(bh) * num_splits + split_id) * M_total;

    if (p_start >= p_end) {
        if (tid < BLOCK_M && (m_base + tid) < M_total) {
            Mid_LSE[mid_split_base + m_base + tid] = -CUDART_INF_F;
        }
        for (int m = 0; m < BLOCK_M; ++m) {
            if ((m_base + m) < M_total) {
                for (int d = tid; d < HEAD_DIM; d += CTA_THREADS) {
                    Mid_O[(mid_split_base + m_base + m) * HEAD_DIM + d] = 0.0f;
                }
            }
        }
        return;
    }

    // Shared memory: 22.5 KB (BM=64) or 14.5 KB (BM=32) -> 2-4 CTAs/SM!
    __shared__ __align__(16) uint4 smem_q_u4[BLOCK_M][16];
    __shared__ __align__(16) uint4 smem_kv_u4[16][16];
    __shared__ __align__(16) uint2 smem_d4[256];
    __shared__ __align__(16) uint2 smem_d4_q2[16];
    __shared__ float smem_ks[16];
    __shared__ float smem_vs[16];
    __shared__ float smem_pmu[BLOCK_M];

    // 1. Load Q tile [BLOCK_M, 128] into XOR-swizzled SMEM + SMEM LUTs ONCE!
    const int64_t q_bh_base = static_cast<int64_t>(bh) * M_total * HEAD_DIM;
    for (int idx = tid; idx < BLOCK_M * 16; idx += CTA_THREADS) {
        const int r = idx >> 4;
        const int c = idx & 15;
        uint4 u = make_uint4(0u, 0u, 0u, 0u);
        if ((m_base + r) < M_total) {
            const uint4* q_ptr = reinterpret_cast<const uint4*>(
                Q + q_bh_base + static_cast<int64_t>(m_base + r) * HEAD_DIM
            );
            u = __ldg(&q_ptr[c]);
        }
        smem_q_u4[r][c ^ (r & 15)] = u;
    }
    for (int i = tid; i < 256; i += CTA_THREADS) {
        smem_d4[i] = __ldg(&lut_d4_u2[i]);
    }
    if (tid < 16) {
        smem_d4_q2[tid] = __ldg(&lut_q2_u2[tid]);
    }
    __syncthreads();

    // Per-lane MMA indices
    const int w_m_base = warp_id * 16;
    const int g0 = lane >> 2;        // 0..7
    const int g1 = g0 + 8;           // 8..15
    const int t2 = (lane & 3) * 2;   // 0, 2, 4, 6

    const int q_ld_row = ((lane >> 3) & 1) * 8 + (lane & 7);
    const int q_ld_sub = (lane >> 4);
    const int k_ld_r0  = (lane & 7);
    const int k_ld_sub = ((lane >> 3) & 1);
    const int v_ld_row = ((lane >> 3) & 1) * 8 + (lane & 7);

    const int dq_blk_m = tid & 15;
    const int dq_tok_base = tid >> 4;

    float m0 = -CUDART_INF_F, l0 = 0.0f;
    float m1 = -CUDART_INF_F, l1 = 0.0f;
    float o0[16][2];
    float o1[16][2];
    #pragma unroll
    for (int n = 0; n < 16; ++n) {
        o0[n][0] = 0.0f; o0[n][1] = 0.0f;
        o1[n][0] = 0.0f; o1[n][1] = 0.0f;
    }

    const __half2 h2_res_k = __float2half2_rn(res_scale);
    const __half2 h2_rr_v  = __float2half2_rn(r_ratio);
    const int32_t* bt_row = block_tables + static_cast<int64_t>(b) * max_blocks;
    const bool has_pmu = (page_mu_k_off >= 0);

    // 2. Main Page Loop (64 tokens per page = 4 x 16-token cooperative sub-tiles)
    for (int p_idx = p_start; p_idx < p_end; ++p_idx) {
        const int64_t pblk = static_cast<int64_t>(__ldg(&bt_row[p_idx]));
        const uint8_t* slab_blk = kv_slab + pblk * bytes_per_block;

        // --- Phase 0: Exact FP32 <q[m], page_mu_k_rot> * sm_scale ONCE per 64-token page! ---
        if (has_pmu) {
            const int half_lane = lane & 15;
            const int half_id = lane >> 4;  // 0 or 1 -> warp computes 2 rows simultaneously!
            const unsigned hmask = half_id ? 0xffff0000u : 0x0000ffffu;
            const uint4* mu_blk = reinterpret_cast<const uint4*>(slab_blk + page_mu_k_off);
            const uint4 mu_raw = __ldg(&mu_blk[static_cast<int64_t>(h) * 16 + half_lane]);
            const __half2* muh = reinterpret_cast<const __half2*>(&mu_raw);
            const float2 mf0 = __half22float2(muh[0]);
            const float2 mf1 = __half22float2(muh[1]);
            const float2 mf2 = __half22float2(muh[2]);
            const float2 mf3 = __half22float2(muh[3]);

            #pragma unroll
            for (int r2 = 0; r2 < 8; ++r2) {
                const int row = w_m_base + r2 * 2 + half_id;
                const uint4 q_u4 = smem_q_u4[row][half_lane ^ (row & 15)];
                const __half2* qh = reinterpret_cast<const __half2*>(&q_u4);
                const float2 qf0 = __half22float2(qh[0]);
                const float2 qf1 = __half22float2(qh[1]);
                const float2 qf2 = __half22float2(qh[2]);
                const float2 qf3 = __half22float2(qh[3]);
                float acc_m = fmaf(qf0.x, mf0.x, fmaf(qf0.y, mf0.y,
                              fmaf(qf1.x, mf1.x, fmaf(qf1.y, mf1.y,
                              fmaf(qf2.x, mf2.x, fmaf(qf2.y, mf2.y,
                              fmaf(qf3.x, mf3.x, qf3.y * mf3.y)))))));
                acc_m += __shfl_xor_sync(hmask, acc_m, 8, 16);
                acc_m += __shfl_xor_sync(hmask, acc_m, 4, 16);
                acc_m += __shfl_xor_sync(hmask, acc_m, 2, 16);
                acc_m += __shfl_xor_sync(hmask, acc_m, 1, 16);
                if (half_lane == 0) {
                    smem_pmu[row] = acc_m * sm_scale;
                }
            }
            __syncwarp();
        }
        const float pmu0 = has_pmu ? smem_pmu[w_m_base + g0] : 0.0f;
        const float pmu1 = has_pmu ? smem_pmu[w_m_base + g1] : 0.0f;

        const uint16_t* k_code_blk = reinterpret_cast<const uint16_t*>(slab_blk + k_code_off);
        const __half*   k_s_blk    = reinterpret_cast<const __half*>(slab_blk + k_scale_off);
        const uint8_t*  k_r2_blk   = slab_blk + k_res2_off;
        const uint16_t* v_code_blk = reinterpret_cast<const uint16_t*>(slab_blk + v_code_off);
        const uint32_t* v_sr_blk   = reinterpret_cast<const uint32_t*>(slab_blk + v_scale_off);

        const int page_tok_start = p_idx * PAGE_SIZE;

        // 4 x 16-token sub-tiles within this 64-token physical page
        #pragma unroll 1
        for (int sub = 0; sub < 4; ++sub) {
            const int sub_tok_off = sub * 16;
            const int t_base = page_tok_start + sub_tok_off;
            if (t_base >= ctx_len) break;

            // --- Phase 1: Cooperative SMEM-LUT K Dequant (ONLY 2 uint4s/thread for BM=64!) ---
            #pragma unroll
            for (int it = 0; it < DEQUANT_ITERS; ++it) {
                const int r = dq_tok_base + it * TOKS_PER_PASS;
                const int abs_t = t_base + r;
                uint4 k_raw = make_uint4(0u, 0u, 0u, 0u);
                if (abs_t < ctx_len) {
                    const int slot_h = (sub_tok_off + r) * H_kv + h;
                    const int code_idx = slot_h * BLOCKS_PER_TOK + dq_blk_m;
                    const uint16_t kc = __ldg(&k_code_blk[code_idx]);
                    const uint8_t  rc = __ldg(&k_r2_blk[code_idx]);
                    if (dq_blk_m == 0) {
                        smem_ks[r] = __half2float(__ldg(&k_s_blk[slot_h])) * sm_scale;
                    }
                    const uint2 d0 = smem_d4[kc & 0xffu];
                    const uint2 d1 = smem_d4[kc >> 8];
                    k_raw = make_uint4(d0.x, d0.y, d1.x, d1.y);
                    const uint2 r0 = smem_d4_q2[rc & 0x0fu];
                    const uint2 r1 = smem_d4_q2[rc >> 4];
                    const uint4 r_raw = make_uint4(r0.x, r0.y, r1.x, r1.y);
                    __half2* kh = reinterpret_cast<__half2*>(&k_raw);
                    const __half2* rh = reinterpret_cast<const __half2*>(&r_raw);
                    kh[0] = __hfma2(rh[0], h2_res_k, kh[0]);
                    kh[1] = __hfma2(rh[1], h2_res_k, kh[1]);
                    kh[2] = __hfma2(rh[2], h2_res_k, kh[2]);
                    kh[3] = __hfma2(rh[3], h2_res_k, kh[3]);
                } else if (dq_blk_m == 0) {
                    smem_ks[r] = 0.0f;
                }
                smem_kv_u4[r][dq_blk_m ^ r] = k_raw;
            }
            __syncthreads();

            // --- Phase 2: Tensor-Core QK^T ([16, 128] x [128, 16] per warp!) ---
            float s00 = 0.f, s01 = 0.f, s10 = 0.f, s11 = 0.f;
            float s02 = 0.f, s03 = 0.f, s12 = 0.f, s13 = 0.f;
            const int q_smem_row = w_m_base + q_ld_row;

            #pragma unroll 2
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t qa0, qa1, qa2, qa3;
                const int q_col = ks * 2 + q_ld_sub;
                ldmatrix_x4(qa0, qa1, qa2, qa3, smem_u32addr(&smem_q_u4[q_smem_row][q_col ^ q_ld_row]));

                uint32_t kb0, kb1;
                const int k_col = ks * 2 + k_ld_sub;
                ldmatrix_x2(kb0, kb1, smem_u32addr(&smem_kv_u4[k_ld_r0][k_col ^ k_ld_r0]));
                mma_m16n8k16(s00, s01, s10, s11, qa0, qa1, qa2, qa3, kb0, kb1, s00, s01, s10, s11);

                const int k_r1 = k_ld_r0 + 8;
                ldmatrix_x2(kb0, kb1, smem_u32addr(&smem_kv_u4[k_r1][k_col ^ k_r1]));
                mma_m16n8k16(s02, s03, s12, s13, qa0, qa1, qa2, qa3, kb0, kb1, s02, s03, s12, s13);
            }

            const int c0 = t2, c1 = t2 + 1, c2 = t2 + 8, c3 = t2 + 9;
            const float ks0 = smem_ks[c0], ks1 = smem_ks[c1], ks2 = smem_ks[c2], ks3 = smem_ks[c3];
            const bool v0 = (t_base + c0) < ctx_len;
            const bool v1 = (t_base + c1) < ctx_len;
            const bool v2 = (t_base + c2) < ctx_len;
            const bool v3 = (t_base + c3) < ctx_len;

            s00 = v0 ? fmaf(s00, ks0, pmu0) : -CUDART_INF_F;
            s01 = v1 ? fmaf(s01, ks1, pmu0) : -CUDART_INF_F;
            s02 = v2 ? fmaf(s02, ks2, pmu0) : -CUDART_INF_F;
            s03 = v3 ? fmaf(s03, ks3, pmu0) : -CUDART_INF_F;

            s10 = v0 ? fmaf(s10, ks0, pmu1) : -CUDART_INF_F;
            s11 = v1 ? fmaf(s11, ks1, pmu1) : -CUDART_INF_F;
            s12 = v2 ? fmaf(s12, ks2, pmu1) : -CUDART_INF_F;
            s13 = v3 ? fmaf(s13, ks3, pmu1) : -CUDART_INF_F;

            // --- Phase 3: Warp Online Softmax ---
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
            l0 = fmaf(l0, alpha0, l_t0);
            m0 = m_new0;

            float m_t1 = fmaxf(fmaxf(s10, s11), fmaxf(s12, s13));
            m_t1 = fmaxf(m_t1, __shfl_xor_sync(0xffffffffu, m_t1, 1));
            m_t1 = fmaxf(m_t1, __shfl_xor_sync(0xffffffffu, m_t1, 2));
            const float m_new1 = fmaxf(m1, m_t1);
            const float alpha1 = (m1 > -CUDART_INF_F) ? __expf(m1 - m_new1) : 0.0f;
            const float p10 = v0 ? __expf(s10 - m_new1) : 0.0f;
            const float p11 = v1 ? __expf(s11 - m_new1) : 0.0f;
            const float p12 = v2 ? __expf(s12 - m_new1) : 0.0f;
            const float p13 = v3 ? __expf(s13 - m_new1) : 0.0f;
            float l_t1 = p10 + p11 + p12 + p13;
            l_t1 += __shfl_xor_sync(0xffffffffu, l_t1, 1);
            l_t1 += __shfl_xor_sync(0xffffffffu, l_t1, 2);
            l1 = fmaf(l1, alpha1, l_t1);
            m1 = m_new1;

            __syncthreads();

            // --- Phase 4: Cooperative SMEM-LUT V Dequant (reuse smem_kv_u4!) ---
            #pragma unroll
            for (int it = 0; it < DEQUANT_ITERS; ++it) {
                const int r = dq_tok_base + it * TOKS_PER_PASS;
                const int abs_t = t_base + r;
                uint4 v_raw = make_uint4(0u, 0u, 0u, 0u);
                if (abs_t < ctx_len) {
                    const int slot_h = (sub_tok_off + r) * H_kv + h;
                    const int code_idx = slot_h * BLOCKS_PER_TOK + dq_blk_m;
                    const uint16_t vc = __ldg(&v_code_blk[code_idx]);
                    const uint32_t sr = __ldg(&v_sr_blk[slot_h]);
                    if (dq_blk_m == 0) {
                        const __half hs = __ushort_as_half(static_cast<uint16_t>(sr & 0xffffu));
                        smem_vs[r] = __half2float(hs) * r_lo;
                    }
                    const uint2 d0 = smem_d4[vc & 0xffu];
                    const uint2 d1 = smem_d4[vc >> 8];
                    v_raw = make_uint4(d0.x, d0.y, d1.x, d1.y);
                    if ((sr >> (16 + dq_blk_m)) & 1u) {
                        __half2* vh = reinterpret_cast<__half2*>(&v_raw);
                        vh[0] = __hmul2(vh[0], h2_rr_v);
                        vh[1] = __hmul2(vh[1], h2_rr_v);
                        vh[2] = __hmul2(vh[2], h2_rr_v);
                        vh[3] = __hmul2(vh[3], h2_rr_v);
                    }
                } else if (dq_blk_m == 0) {
                    smem_vs[r] = 0.0f;
                }
                smem_kv_u4[r][dq_blk_m ^ r] = v_raw;
            }
            __syncthreads();

            const float vs0 = smem_vs[c0], vs1 = smem_vs[c1], vs2 = smem_vs[c2], vs3 = smem_vs[c3];
            float vs_max = fmaxf(fmaxf(fabsf(vs0), fabsf(vs1)), fmaxf(fabsf(vs2), fabsf(vs3)));
            vs_max = fmaxf(vs_max, __shfl_xor_sync(0xffffffffu, vs_max, 1));
            vs_max = fmaxf(vs_max, __shfl_xor_sync(0xffffffffu, vs_max, 2));
            const float inv_vs_max = (vs_max > 1e-12f) ? (1.0f / vs_max) : 0.0f;

            const float ns0 = vs0 * inv_vs_max, ns1 = vs1 * inv_vs_max;
            const float ns2 = vs2 * inv_vs_max, ns3 = vs3 * inv_vs_max;
            const uint32_t pa0 = pack_f2_h2(p00 * ns0, p01 * ns1);
            const uint32_t pa1 = pack_f2_h2(p10 * ns0, p11 * ns1);
            const uint32_t pa2 = pack_f2_h2(p02 * ns2, p03 * ns3);
            const uint32_t pa3 = pack_f2_h2(p12 * ns2, p13 * ns3);

            // --- Phase 5: Tensor-Core PV ([16, 16] x [16, 128] per warp!) ---
            #pragma unroll
            for (int n = 0; n < 16; ++n) {
                uint32_t vb0, vb1;
                ldmatrix_x2_trans(vb0, vb1, smem_u32addr(&smem_kv_u4[v_ld_row][n ^ v_ld_row]));
                float pv0, pv1, pv2, pv3;
                mma_m16n8k16(pv0, pv1, pv2, pv3, pa0, pa1, pa2, pa3, vb0, vb1, 0.f, 0.f, 0.f, 0.f);
                o0[n][0] = fmaf(vs_max, pv0, o0[n][0] * alpha0);
                o0[n][1] = fmaf(vs_max, pv1, o0[n][1] * alpha0);
                o1[n][0] = fmaf(vs_max, pv2, o1[n][0] * alpha1);
                o1[n][1] = fmaf(vs_max, pv3, o1[n][1] * alpha1);
            }
            __syncthreads();
        }
    }

    // 3. Direct Output Store (ZERO cross-warp merge needed!)
    const int row0_abs = m_base + w_m_base + g0;
    const int row1_abs = m_base + w_m_base + g1;
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

    if ((lane & 3) == 0) {
        if (row0_abs < M_total) {
            Mid_LSE[mid_split_base + row0_abs] = (l0 > 0.0f) ? (m0 + logf(l0)) : -CUDART_INF_F;
        }
        if (row1_abs < M_total) {
            Mid_LSE[mid_split_base + row1_abs] = (l1 > 0.0f) ? (m1 + logf(l1)) : -CUDART_INF_F;
        }
    }
    if (row0_abs < M_total) {
        float* mo0 = Mid_O + (mid_split_base + row0_abs) * HEAD_DIM;
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            mo0[n * 8 + t2]     = o0[n][0] * inv_l0;
            mo0[n * 8 + t2 + 1] = o0[n][1] * inv_l0;
        }
    }
    if (row1_abs < M_total) {
        float* mo1 = Mid_O + (mid_split_base + row1_abs) * HEAD_DIM;
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            mo1[n * 8 + t2]     = o1[n][0] * inv_l1;
            mo1[n * 8 + t2 + 1] = o1[n][1] * inv_l1;
        }
    }
}

// ===========================================================================
// Kernel 1B: Small-M (M_total <= 16, i.e., q_len=1) 4-Warp Warp-Independent Stage 1
//   - Each warp owns 1 of the 4 16-token sub-tiles of each 64-token page!
//   - ZERO __syncthreads() inside the entire page loop!
// ===========================================================================
__global__ void
__launch_bounds__(128, 2)
d4_q16_smem_lut_m16_stage1_kernel(
    const __half* __restrict__ Q,
    const uint8_t* __restrict__ kv_slab,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ context_lens,
    const uint2* __restrict__ lut_d4_u2,
    const uint2* __restrict__ lut_q2_u2,
    float* __restrict__ Mid_O,
    float* __restrict__ Mid_LSE,
    int64_t bytes_per_block,
    int64_t k_code_off,
    int64_t k_scale_off,
    int64_t k_res2_off,
    int64_t v_code_off,
    int64_t v_scale_off,
    int64_t page_mu_k_off,
    int H_kv,
    int M_total,
    int max_blocks,
    int num_splits,
    float sm_scale,
    float res_scale,
    float r_lo,
    float r_ratio
) {
    constexpr int NUM_WARPS = 4;
    constexpr int CTA_THREADS = 128;

    const int bh = static_cast<int>(blockIdx.x);
    const int split_id = static_cast<int>(blockIdx.z);
    const int b = bh / H_kv;
    const int h = bh - b * H_kv;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int ctx_len = context_lens[b];
    const int n_pages = (ctx_len + PAGE_SIZE - 1) / PAGE_SIZE;
    const int pages_per_split = (n_pages + num_splits - 1) / num_splits;
    const int p_start = split_id * pages_per_split;
    const int p_end = min(p_start + pages_per_split, n_pages);
    const int64_t mid_split_base = (static_cast<int64_t>(bh) * num_splits + split_id) * M_total;

    if (p_start >= p_end) {
        if (tid < M_total) Mid_LSE[mid_split_base + tid] = -CUDART_INF_F;
        for (int m = 0; m < M_total; ++m) Mid_O[(mid_split_base + m) * HEAD_DIM + tid] = 0.0f;
        return;
    }

    __shared__ __align__(16) uint4 smem_q_u4[16][16];           // 4 KB
    __shared__ __align__(16) uint4 smem_kv_u4[NUM_WARPS][16][16]; // 16 KB
    __shared__ __align__(16) uint2 smem_d4[256];                // 2 KB
    __shared__ __align__(16) uint2 smem_d4_q2[16];              // 128 B
    __shared__ float smem_ks[NUM_WARPS][16];
    __shared__ float smem_vs[NUM_WARPS][16];
    __shared__ float smem_pmu[NUM_WARPS][16];

    const int64_t q_bh_base = static_cast<int64_t>(bh) * M_total * HEAD_DIM;
    for (int idx = tid; idx < 16 * 16; idx += CTA_THREADS) {
        const int r = idx >> 4;
        const int c = idx & 15;
        uint4 u = make_uint4(0u, 0u, 0u, 0u);
        if (r < M_total) {
            u = __ldg(&reinterpret_cast<const uint4*>(Q + q_bh_base + static_cast<int64_t>(r) * HEAD_DIM)[c]);
        }
        smem_q_u4[r][c ^ r] = u;
    }
    for (int i = tid; i < 256; i += CTA_THREADS) smem_d4[i] = __ldg(&lut_d4_u2[i]);
    if (tid < 16) smem_d4_q2[tid] = __ldg(&lut_q2_u2[tid]);
    __syncthreads();

    const int g0 = lane >> 2;
    const int g1 = g0 + 8;
    const int t2 = (lane & 3) * 2;
    const int lane_tok_bit = lane >> 4;
    const int blk_m = lane & 15;
    const int q_ld_row = ((lane >> 3) & 1) * 8 + (lane & 7);
    const int q_ld_sub = (lane >> 4);
    const int k_ld_r0 = (lane & 7);
    const int k_ld_sub = ((lane >> 3) & 1);
    const int v_ld_row = ((lane >> 3) & 1) * 8 + (lane & 7);

    float m0 = -CUDART_INF_F, l0 = 0.0f;
    float m1 = -CUDART_INF_F, l1 = 0.0f;
    float o0[16][2], o1[16][2];
    #pragma unroll
    for (int n = 0; n < 16; ++n) {
        o0[n][0] = 0.0f; o0[n][1] = 0.0f;
        o1[n][0] = 0.0f; o1[n][1] = 0.0f;
    }

    const __half2 h2_res_k = __float2half2_rn(res_scale);
    const __half2 h2_rr_v = __float2half2_rn(r_ratio);
    const int32_t* bt_row = block_tables + static_cast<int64_t>(b) * max_blocks;
    const bool has_pmu = (page_mu_k_off >= 0);
    const int sub_tok_off = warp_id * 16;

    for (int p_idx = p_start; p_idx < p_end; ++p_idx) {
        const int t_base = p_idx * PAGE_SIZE + sub_tok_off;
        if (t_base >= ctx_len) break;

        const int64_t pblk = static_cast<int64_t>(__ldg(&bt_row[p_idx]));
        const uint8_t* slab_blk = kv_slab + pblk * bytes_per_block;

        if (has_pmu) {
            const unsigned hmask = lane_tok_bit ? 0xffff0000u : 0x0000ffffu;
            const uint4* mu_blk = reinterpret_cast<const uint4*>(slab_blk + page_mu_k_off);
            const uint4 mu_raw = __ldg(&mu_blk[static_cast<int64_t>(h) * 16 + blk_m]);
            const __half2* muh = reinterpret_cast<const __half2*>(&mu_raw);
            const float2 mf0 = __half22float2(muh[0]), mf1 = __half22float2(muh[1]);
            const float2 mf2 = __half22float2(muh[2]), mf3 = __half22float2(muh[3]);
            for (int r2 = 0; r2 < 8; ++r2) {
                const int row = r2 * 2 + lane_tok_bit;
                if (row < M_total) {
                    const uint4 q_u4 = smem_q_u4[row][blk_m ^ row];
                    const __half2* qh = reinterpret_cast<const __half2*>(&q_u4);
                    const float2 qf0 = __half22float2(qh[0]), qf1 = __half22float2(qh[1]);
                    const float2 qf2 = __half22float2(qh[2]), qf3 = __half22float2(qh[3]);
                    float acc_m = fmaf(qf0.x, mf0.x, fmaf(qf0.y, mf0.y,
                                  fmaf(qf1.x, mf1.x, fmaf(qf1.y, mf1.y,
                                  fmaf(qf2.x, mf2.x, fmaf(qf2.y, mf2.y,
                                  fmaf(qf3.x, mf3.x, qf3.y * mf3.y)))))));
                    acc_m += __shfl_xor_sync(hmask, acc_m, 8, 16);
                    acc_m += __shfl_xor_sync(hmask, acc_m, 4, 16);
                    acc_m += __shfl_xor_sync(hmask, acc_m, 2, 16);
                    acc_m += __shfl_xor_sync(hmask, acc_m, 1, 16);
                    if (blk_m == 0) smem_pmu[warp_id][row] = acc_m * sm_scale;
                }
            }
            __syncwarp();
        }
        const float pmu0 = has_pmu ? smem_pmu[warp_id][g0] : 0.0f;
        const float pmu1 = (has_pmu && g1 < M_total) ? smem_pmu[warp_id][g1] : 0.0f;

        const uint16_t* k_code_blk = reinterpret_cast<const uint16_t*>(slab_blk + k_code_off);
        const __half*   k_s_blk    = reinterpret_cast<const __half*>(slab_blk + k_scale_off);
        const uint8_t*  k_r2_blk   = slab_blk + k_res2_off;
        const uint16_t* v_code_blk = reinterpret_cast<const uint16_t*>(slab_blk + v_code_off);
        const uint32_t* v_sr_blk   = reinterpret_cast<const uint32_t*>(slab_blk + v_scale_off);

        #pragma unroll 2
        for (int it = 0; it < 8; ++it) {
            const int r = it * 2 + lane_tok_bit;
            const int abs_t = t_base + r;
            uint4 k_raw = make_uint4(0u, 0u, 0u, 0u);
            if (abs_t < ctx_len) {
                const int slot_h = (sub_tok_off + r) * H_kv + h;
                const int code_idx = slot_h * BLOCKS_PER_TOK + blk_m;
                const uint16_t kc = __ldg(&k_code_blk[code_idx]);
                const uint8_t  rc = __ldg(&k_r2_blk[code_idx]);
                if (blk_m == 0) smem_ks[warp_id][r] = __half2float(__ldg(&k_s_blk[slot_h])) * sm_scale;
                const uint2 d0 = smem_d4[kc & 0xffu];
                const uint2 d1 = smem_d4[kc >> 8];
                k_raw = make_uint4(d0.x, d0.y, d1.x, d1.y);
                const uint2 r0 = smem_d4_q2[rc & 0x0fu];
                const uint2 r1 = smem_d4_q2[rc >> 4];
                const uint4 r_raw = make_uint4(r0.x, r0.y, r1.x, r1.y);
                __half2* kh = reinterpret_cast<__half2*>(&k_raw);
                const __half2* rh = reinterpret_cast<const __half2*>(&r_raw);
                kh[0] = __hfma2(rh[0], h2_res_k, kh[0]);
                kh[1] = __hfma2(rh[1], h2_res_k, kh[1]);
                kh[2] = __hfma2(rh[2], h2_res_k, kh[2]);
                kh[3] = __hfma2(rh[3], h2_res_k, kh[3]);
            } else if (blk_m == 0) {
                smem_ks[warp_id][r] = 0.0f;
            }
            smem_kv_u4[warp_id][r][blk_m ^ r] = k_raw;
        }
        __syncwarp();

        float s00 = 0.f, s01 = 0.f, s10 = 0.f, s11 = 0.f;
        float s02 = 0.f, s03 = 0.f, s12 = 0.f, s13 = 0.f;
        #pragma unroll 2
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t qa0, qa1, qa2, qa3, kb0, kb1;
            const int q_col = ks * 2 + q_ld_sub;
            const int k_col = ks * 2 + k_ld_sub;
            ldmatrix_x4(qa0, qa1, qa2, qa3, smem_u32addr(&smem_q_u4[q_ld_row][q_col ^ q_ld_row]));
            ldmatrix_x2(kb0, kb1, smem_u32addr(&smem_kv_u4[warp_id][k_ld_r0][k_col ^ k_ld_r0]));
            mma_m16n8k16(s00, s01, s10, s11, qa0, qa1, qa2, qa3, kb0, kb1, s00, s01, s10, s11);
            const int k_r1 = k_ld_r0 + 8;
            ldmatrix_x2(kb0, kb1, smem_u32addr(&smem_kv_u4[warp_id][k_r1][k_col ^ k_r1]));
            mma_m16n8k16(s02, s03, s12, s13, qa0, qa1, qa2, qa3, kb0, kb1, s02, s03, s12, s13);
        }

        const int c0 = t2, c1 = t2 + 1, c2 = t2 + 8, c3 = t2 + 9;
        const float ks0 = smem_ks[warp_id][c0], ks1 = smem_ks[warp_id][c1];
        const float ks2 = smem_ks[warp_id][c2], ks3 = smem_ks[warp_id][c3];
        const bool v0 = (t_base + c0) < ctx_len, v1 = (t_base + c1) < ctx_len;
        const bool v2 = (t_base + c2) < ctx_len, v3 = (t_base + c3) < ctx_len;

        s00 = v0 ? fmaf(s00, ks0, pmu0) : -CUDART_INF_F;
        s01 = v1 ? fmaf(s01, ks1, pmu0) : -CUDART_INF_F;
        s02 = v2 ? fmaf(s02, ks2, pmu0) : -CUDART_INF_F;
        s03 = v3 ? fmaf(s03, ks3, pmu0) : -CUDART_INF_F;
        s10 = v0 ? fmaf(s10, ks0, pmu1) : -CUDART_INF_F;
        s11 = v1 ? fmaf(s11, ks1, pmu1) : -CUDART_INF_F;
        s12 = v2 ? fmaf(s12, ks2, pmu1) : -CUDART_INF_F;
        s13 = v3 ? fmaf(s13, ks3, pmu1) : -CUDART_INF_F;

        float m_t0 = fmaxf(fmaxf(s00, s01), fmaxf(s02, s03));
        m_t0 = fmaxf(m_t0, __shfl_xor_sync(0xffffffffu, m_t0, 1));
        m_t0 = fmaxf(m_t0, __shfl_xor_sync(0xffffffffu, m_t0, 2));
        const float m_new0 = fmaxf(m0, m_t0);
        const float alpha0 = (m0 > -CUDART_INF_F) ? __expf(m0 - m_new0) : 0.0f;
        const float p00 = v0 ? __expf(s00 - m_new0) : 0.0f, p01 = v1 ? __expf(s01 - m_new0) : 0.0f;
        const float p02 = v2 ? __expf(s02 - m_new0) : 0.0f, p03 = v3 ? __expf(s03 - m_new0) : 0.0f;
        float l_t0 = p00 + p01 + p02 + p03;
        l_t0 += __shfl_xor_sync(0xffffffffu, l_t0, 1);
        l_t0 += __shfl_xor_sync(0xffffffffu, l_t0, 2);
        l0 = fmaf(l0, alpha0, l_t0);
        m0 = m_new0;

        float m_t1 = fmaxf(fmaxf(s10, s11), fmaxf(s12, s13));
        m_t1 = fmaxf(m_t1, __shfl_xor_sync(0xffffffffu, m_t1, 1));
        m_t1 = fmaxf(m_t1, __shfl_xor_sync(0xffffffffu, m_t1, 2));
        const float m_new1 = fmaxf(m1, m_t1);
        const float alpha1 = (m1 > -CUDART_INF_F) ? __expf(m1 - m_new1) : 0.0f;
        const float p10 = v0 ? __expf(s10 - m_new1) : 0.0f, p11 = v1 ? __expf(s11 - m_new1) : 0.0f;
        const float p12 = v2 ? __expf(s12 - m_new1) : 0.0f, p13 = v3 ? __expf(s13 - m_new1) : 0.0f;
        float l_t1 = p10 + p11 + p12 + p13;
        l_t1 += __shfl_xor_sync(0xffffffffu, l_t1, 1);
        l_t1 += __shfl_xor_sync(0xffffffffu, l_t1, 2);
        l1 = fmaf(l1, alpha1, l_t1);
        m1 = m_new1;

        __syncwarp();
        #pragma unroll 2
        for (int it = 0; it < 8; ++it) {
            const int r = it * 2 + lane_tok_bit;
            const int abs_t = t_base + r;
            uint4 v_raw = make_uint4(0u, 0u, 0u, 0u);
            if (abs_t < ctx_len) {
                const int slot_h = (sub_tok_off + r) * H_kv + h;
                const int code_idx = slot_h * BLOCKS_PER_TOK + blk_m;
                const uint16_t vc = __ldg(&v_code_blk[code_idx]);
                const uint32_t sr = __ldg(&v_sr_blk[slot_h]);
                if (blk_m == 0) {
                    smem_vs[warp_id][r] = __half2float(__ushort_as_half(static_cast<uint16_t>(sr & 0xffffu))) * r_lo;
                }
                const uint2 d0 = smem_d4[vc & 0xffu];
                const uint2 d1 = smem_d4[vc >> 8];
                v_raw = make_uint4(d0.x, d0.y, d1.x, d1.y);
                if ((sr >> (16 + blk_m)) & 1u) {
                    __half2* vh = reinterpret_cast<__half2*>(&v_raw);
                    vh[0] = __hmul2(vh[0], h2_rr_v);
                    vh[1] = __hmul2(vh[1], h2_rr_v);
                    vh[2] = __hmul2(vh[2], h2_rr_v);
                    vh[3] = __hmul2(vh[3], h2_rr_v);
                }
            } else if (blk_m == 0) {
                smem_vs[warp_id][r] = 0.0f;
            }
            smem_kv_u4[warp_id][r][blk_m ^ r] = v_raw;
        }
        __syncwarp();

        const float vs0 = smem_vs[warp_id][c0], vs1 = smem_vs[warp_id][c1];
        const float vs2 = smem_vs[warp_id][c2], vs3 = smem_vs[warp_id][c3];
        float vs_max = fmaxf(fmaxf(fabsf(vs0), fabsf(vs1)), fmaxf(fabsf(vs2), fabsf(vs3)));
        vs_max = fmaxf(vs_max, __shfl_xor_sync(0xffffffffu, vs_max, 1));
        vs_max = fmaxf(vs_max, __shfl_xor_sync(0xffffffffu, vs_max, 2));
        const float inv_vs_max = (vs_max > 1e-12f) ? (1.0f / vs_max) : 0.0f;
        const uint32_t pa0 = pack_f2_h2(p00 * vs0 * inv_vs_max, p01 * vs1 * inv_vs_max);
        const uint32_t pa1 = pack_f2_h2(p10 * vs0 * inv_vs_max, p11 * vs1 * inv_vs_max);
        const uint32_t pa2 = pack_f2_h2(p02 * vs2 * inv_vs_max, p03 * vs3 * inv_vs_max);
        const uint32_t pa3 = pack_f2_h2(p12 * vs2 * inv_vs_max, p13 * vs3 * inv_vs_max);

        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            uint32_t vb0, vb1;
            ldmatrix_x2_trans(vb0, vb1, smem_u32addr(&smem_kv_u4[warp_id][v_ld_row][n ^ v_ld_row]));
            float pv0, pv1, pv2, pv3;
            mma_m16n8k16(pv0, pv1, pv2, pv3, pa0, pa1, pa2, pa3, vb0, vb1, 0.f, 0.f, 0.f, 0.f);
            o0[n][0] = fmaf(vs_max, pv0, o0[n][0] * alpha0);
            o0[n][1] = fmaf(vs_max, pv1, o0[n][1] * alpha0);
            o1[n][0] = fmaf(vs_max, pv2, o1[n][0] * alpha1);
            o1[n][1] = fmaf(vs_max, pv3, o1[n][1] * alpha1);
        }
        __syncwarp();
    }

    // Final 4-warp CTA reduction reusing smem_kv_u4
    __syncthreads();
    float (*smem_wo)[128] = reinterpret_cast<float (*)[128]>(smem_kv_u4);
    float* red = reinterpret_cast<float*>(smem_wo + NUM_WARPS);
    float (*smem_wm)[16] = reinterpret_cast<float (*)[16]>(red);
    float (*smem_wl)[16] = reinterpret_cast<float (*)[16]>(red + NUM_WARPS * 16);
    float (*smem_ww)[16] = reinterpret_cast<float (*)[16]>(red + 2 * NUM_WARPS * 16);
    float* smem_inv_gl   = red + 3 * NUM_WARPS * 16;

    if ((lane & 3) == 0) {
        smem_wm[warp_id][g0] = m0; smem_wl[warp_id][g0] = l0;
        smem_wm[warp_id][g1] = m1; smem_wl[warp_id][g1] = l1;
    }
    __syncthreads();
    if (tid < M_total) {
        float gm = -CUDART_INF_F;
        for (int w = 0; w < NUM_WARPS; ++w) gm = fmaxf(gm, smem_wm[w][tid]);
        float gl = 0.0f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            const float wt = (smem_wl[w][tid] > 0.0f) ? __expf(smem_wm[w][tid] - gm) : 0.0f;
            smem_ww[w][tid] = wt;
            gl = fmaf(smem_wl[w][tid], wt, gl);
        }
        smem_inv_gl[tid] = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        Mid_LSE[mid_split_base + tid] = (gl > 0.0f) ? (gm + logf(gl)) : -CUDART_INF_F;
    }
    __syncthreads();
    for (int m = 0; m < M_total; ++m) {
        const float wt = smem_ww[warp_id][m];
        if (m < 8) {
            if (g0 == m) {
                #pragma unroll
                for (int n = 0; n < 16; ++n) {
                    smem_wo[warp_id][n * 8 + t2]     = o0[n][0] * wt;
                    smem_wo[warp_id][n * 8 + t2 + 1] = o0[n][1] * wt;
                }
            }
        } else {
            if (g1 == m) {
                #pragma unroll
                for (int n = 0; n < 16; ++n) {
                    smem_wo[warp_id][n * 8 + t2]     = o1[n][0] * wt;
                    smem_wo[warp_id][n * 8 + t2 + 1] = o1[n][1] * wt;
                }
            }
        }
        __syncthreads();
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) sum += smem_wo[w][tid];
        Mid_O[(mid_split_base + m) * HEAD_DIM + tid] = sum * smem_inv_gl[m];
        __syncthreads();
    }
}

// ===========================================================================
// Kernel 2: Fast Split-K LSE Reduce Stage 2 (1 warp per (bh, m), 4 dims/lane)
// ===========================================================================
__global__ void d4_q16_splitk_reduce_kernel(
    const float* __restrict__ Mid_O,     // [B*H_kv, num_splits, M_total, 128]
    const float* __restrict__ Mid_LSE,   // [B*H_kv, num_splits, M_total]
    __half* __restrict__ Out,            // [B*H_kv, M_total, 128]
    int M_total,
    int num_splits
) {
    const int bh = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);

    const int64_t lse_bh = static_cast<int64_t>(bh) * num_splits * M_total + m;
    float gm = -CUDART_INF_F;
    for (int s = lane; s < num_splits; s += 32) {
        gm = fmaxf(gm, __ldg(&Mid_LSE[lse_bh + static_cast<int64_t>(s) * M_total]));
    }
    gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 16));
    gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 8));
    gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 4));
    gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 2));
    gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 1));

    float w_sum = 0.0f;
    for (int s = lane; s < num_splits; s += 32) {
        const float ls = __ldg(&Mid_LSE[lse_bh + static_cast<int64_t>(s) * M_total]);
        if (ls > -1e30f) w_sum += __expf(ls - gm);
    }
    w_sum += __shfl_xor_sync(0xffffffffu, w_sum, 16);
    w_sum += __shfl_xor_sync(0xffffffffu, w_sum, 8);
    w_sum += __shfl_xor_sync(0xffffffffu, w_sum, 4);
    w_sum += __shfl_xor_sync(0xffffffffu, w_sum, 2);
    w_sum += __shfl_xor_sync(0xffffffffu, w_sum, 1);
    const float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const int d0 = lane * 4;
    const int64_t o_bh = (static_cast<int64_t>(bh) * num_splits * M_total + m) * HEAD_DIM;
    for (int s = 0; s < num_splits; ++s) {
        const float ls = __ldg(&Mid_LSE[lse_bh + static_cast<int64_t>(s) * M_total]);
        if (ls > -1e30f) {
            const float wt = __expf(ls - gm) * inv_w;
            const float4 ov = __ldg(reinterpret_cast<const float4*>(
                Mid_O + o_bh + static_cast<int64_t>(s) * M_total * HEAD_DIM + d0));
            a0 = fmaf(wt, ov.x, a0);
            a1 = fmaf(wt, ov.y, a1);
            a2 = fmaf(wt, ov.z, a2);
            a3 = fmaf(wt, ov.w, a3);
        }
    }
    __half* out_row = Out + (static_cast<int64_t>(bh) * M_total + m) * HEAD_DIM;
    out_row[d0]     = __float2half_rn(a0);
    out_row[d0 + 1] = __float2half_rn(a1);
    out_row[d0 + 2] = __float2half_rn(a2);
    out_row[d0 + 3] = __float2half_rn(a3);
}

}  // namespace

void d4_q16_smem_lut_verify_cuda(
    torch::Tensor q_bhm,          // [B, H_kv, M_total, 128] fp16
    torch::Tensor kv_slab,        // [num_blocks, bytes_per_block] uint8
    torch::Tensor block_tables,   // [B, max_blocks] int32
    torch::Tensor context_lens,   // [B] int32
    torch::Tensor lut_d4_h2,      // [256, 4] fp16 (viewed as uint2[256])
    torch::Tensor lut_q2_h2,      // [16, 4]  fp16 (viewed as uint2[16])
    torch::Tensor mid_o,          // [B, H_kv, num_splits, M_total, 128] fp32
    torch::Tensor mid_lse,        // [B, H_kv, num_splits, M_total] fp32
    torch::Tensor out,            // [B, H_kv, M_total, 128] fp16
    int64_t bytes_per_block,
    int64_t k_code_off,
    int64_t k_scale_off,
    int64_t k_res2_off,
    int64_t v_code_off,
    int64_t v_scale_off,
    int64_t page_mu_k_off,
    double sm_scale,
    double res_scale,
    double r_lo,
    double r_hi
) {
    c10::cuda::CUDAGuard device_guard(q_bhm.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int B = static_cast<int>(q_bhm.size(0));
    const int H_kv = static_cast<int>(q_bhm.size(1));
    const int M_total = static_cast<int>(q_bhm.size(2));
    const int max_blocks = static_cast<int>(block_tables.size(1));
    const int num_splits = static_cast<int>(mid_lse.size(2));
    const float r_ratio = static_cast<float>(r_hi / r_lo);

    const __half* qp = reinterpret_cast<const __half*>(q_bhm.data_ptr<at::Half>());
    const uint8_t* slab_p = kv_slab.data_ptr<uint8_t>();
    const int32_t* bt_p = block_tables.data_ptr<int32_t>();
    const int32_t* cl_p = context_lens.data_ptr<int32_t>();
    const uint2* d4_p = reinterpret_cast<const uint2*>(lut_d4_h2.data_ptr());
    const uint2* q2_p = reinterpret_cast<const uint2*>(lut_q2_h2.data_ptr());
    float* mo_p = mid_o.data_ptr<float>();
    float* ml_p = mid_lse.data_ptr<float>();
    __half* op = reinterpret_cast<__half*>(out.data_ptr<at::Half>());

    if (M_total <= 16) {
        dim3 grid(B * H_kv, 1, num_splits);
        d4_q16_smem_lut_m16_stage1_kernel<<<grid, 128, 0, stream>>>(
            qp, slab_p, bt_p, cl_p, d4_p, q2_p, mo_p, ml_p,
            bytes_per_block, k_code_off, k_scale_off, k_res2_off,
            v_code_off, v_scale_off, page_mu_k_off,
            H_kv, M_total, max_blocks, num_splits,
            static_cast<float>(sm_scale), static_cast<float>(res_scale),
            static_cast<float>(r_lo), r_ratio);
    } else if (M_total <= 32) {
        dim3 grid(B * H_kv, 1, num_splits);
        d4_q16_smem_lut_coop_stage1_kernel<32><<<grid, 64, 0, stream>>>(
            qp, slab_p, bt_p, cl_p, d4_p, q2_p, mo_p, ml_p,
            bytes_per_block, k_code_off, k_scale_off, k_res2_off,
            v_code_off, v_scale_off, page_mu_k_off,
            H_kv, M_total, max_blocks, num_splits,
            static_cast<float>(sm_scale), static_cast<float>(res_scale),
            static_cast<float>(r_lo), r_ratio);
    } else if (M_total <= 64) {
        dim3 grid(B * H_kv, 1, num_splits);
        d4_q16_smem_lut_coop_stage1_kernel<64><<<grid, 128, 0, stream>>>(
            qp, slab_p, bt_p, cl_p, d4_p, q2_p, mo_p, ml_p,
            bytes_per_block, k_code_off, k_scale_off, k_res2_off,
            v_code_off, v_scale_off, page_mu_k_off,
            H_kv, M_total, max_blocks, num_splits,
            static_cast<float>(sm_scale), static_cast<float>(res_scale),
            static_cast<float>(r_lo), r_ratio);
    } else {
        const int grid_m = (M_total + 127) / 128;
        dim3 grid(B * H_kv, grid_m, num_splits);
        d4_q16_smem_lut_coop_stage1_kernel<128><<<grid, 256, 0, stream>>>(
            qp, slab_p, bt_p, cl_p, d4_p, q2_p, mo_p, ml_p,
            bytes_per_block, k_code_off, k_scale_off, k_res2_off,
            v_code_off, v_scale_off, page_mu_k_off,
            H_kv, M_total, max_blocks, num_splits,
            static_cast<float>(sm_scale), static_cast<float>(res_scale),
            static_cast<float>(r_lo), r_ratio);
    }
    d4_q16_splitk_reduce_kernel<<<dim3(B * H_kv, M_total), 32, 0, stream>>>(
        mo_p, ml_p, op, M_total, num_splits);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("d4_q16_smem_lut_verify", &d4_q16_smem_lut_verify_cuda,
          "SMEM-LUT q_len-amortized D4_ASYM_2P69 Tensor-Core verification kernel");
}
