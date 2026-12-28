#include "qsa_internal.cuh"

#include <atomic>

/* ======================= TENSOR CORE 1M INDEXER SCORING & HISTOGRAM ======================= */

__global__ void qpf_idx_short_topk_kernel(
    int start_pos,
    int T,
    const int32_t * __restrict__ d_blk_table,
    int32_t * __restrict__ topk_out
) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    if (t >= T) return;
    int pos = start_pos + t;
    int num_comp = (pos + 1) >> 2;
    int32_t *out = topk_out + (size_t)t * (size_t)QW_QSA_TOPK_LEN;
    for (int s = tid; s < 2048; s += blockDim.x) {
        int lb = s >> 2;
        if (lb < num_comp) {
            int pb = (d_blk_table != NULL) ? d_blk_table[lb] : lb;
            out[s] = pb * 4 + (s & 3);
        } else {
            out[s] = -1;
        }
    }
    if (tid < 3) {
        int tp = num_comp * 4 + tid;
        if (tp <= pos) {
            int pb_tail = (d_blk_table != NULL) ? d_blk_table[num_comp] : num_comp;
            out[2048 + tid] = pb_tail * 4 + tid;
        } else {
            out[2048 + tid] = -1;
        }
    }
}

__device__ __forceinline__ uint16_t qpf_nonneg_f32_to_key16(float x) {
    if (!(x > 0.0f)) return 0u;
    uint32_t u = qw_f32_to_bits(x);
    u += 0x7FFFu + ((u >> 16) & 1u);
    uint32_t k = u >> 16;
    return (uint16_t)(k > 0x7F7Fu ? 0x7F7Fu : k);
}

/*
 * Stage 9B+: Native INT8 Tensor Core indexer scorer (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32):
 *   Loads [64, 128] INT8 pooled_k_q ONCE per CTA into 8 KB swizzled smem and reuses it across
 *   tiles_per_cta x 16 tokens (up to 7x pooled_k_q HBM reuse at 1M context!). Dedicated 2 KB s_out
 *   eliminates the pre-epilogue __syncthreads() while preserving 5 CTAs/SM = 20 warps/SM.
 */
template <bool PAGED>
__global__ void __launch_bounds__(128, 5) qpf_idx_score_tc_i8_u16_kernel(
    const int8_t * __restrict__ iq_q_sub,     /* [sub_n * 4, 128] i8 */
    const float * __restrict__ iq_s_sub,      /* [sub_n * 4] f32 (includes rsqrt(128)) */
    const int8_t * __restrict__ pooled_k_q,   /* [max_blocks, 128] i8 */
    const float * __restrict__ pooled_k_s,    /* [max_blocks] f32 */
    const int32_t * __restrict__ d_blk_table, /* [max_blocks] when PAGED, else NULL */
    int sub_start_pos,
    int sub_n,
    int max_comp,
    int score_stride_u16,                     /* multiple of 64 */
    int tiles_per_cta,
    uint16_t * __restrict__ scores_u16        /* [sub_n, score_stride_u16] u16 */
) {
    __shared__ __align__(16) int8_t s_k[64 * 128];   /* 8 KB (persistent across t_tile loop) */
    __shared__ __align__(16) int8_t s_q[64 * 128];   /* 8 KB (aliased as s_pb during init) */
    __shared__ __align__(16) uint16_t s_out[16 * 64]; /* 2 KB (dedicated epilogue buffer -> 1 fewer barrier!) */
    __shared__ float s_ks[64];
    __shared__ float s_qs[64];

    int b0 = blockIdx.y * 64;
    int q_rows = sub_n * 4;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int warp_q = (warp >> 1) * 32;
    int warp_b = (warp & 1) * 32;

    /* Load [64, 128] INT8 pooled_k_q and pooled_k_s[64] ONCE per CTA. */
    if (PAGED) {
        int32_t *s_pb = (int32_t *)s_q;
        if (tid < 64) {
            int lb = b0 + tid;
            int pb = (lb < max_comp) ? d_blk_table[lb] : -1;
            s_pb[tid] = pb;
            s_ks[tid] = (pb >= 0) ? pooled_k_s[pb] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < 4; p++) {
            int i = tid + p * 128; /* 0..511 */
            int r = i >> 3;        /* 0..63 */
            int c16 = i & 7;       /* 0..7 */
            int pb = s_pb[r];
            bool vk = (pb >= 0);
            const int8_t *ksrc = vk ? (pooled_k_q + (size_t)pb * 128u + (size_t)(c16 << 4)) : pooled_k_q;
            qpf_cp_async16(s_k + qpf_swiz128_i8(r, c16), ksrc, vk);
        }
        qpf_cp_commit();
        qpf_cp_wait<0>();
        __syncthreads();
    } else {
        #pragma unroll
        for (int p = 0; p < 4; p++) {
            int i = tid + p * 128; /* 0..511 */
            int r = i >> 3;        /* 0..63 */
            int c16 = i & 7;       /* 0..7 */
            bool vk = (b0 + r) < max_comp;
            const int8_t *ksrc = vk ? (pooled_k_q + (size_t)(b0 + r) * 128u + (size_t)(c16 << 4)) : pooled_k_q;
            qpf_cp_async16(s_k + qpf_swiz128_i8(r, c16), ksrc, vk);
        }
        qpf_cp_commit();
        if (tid < 64) {
            s_ks[tid] = (b0 + tid < max_comp) ? pooled_k_s[b0 + tid] : 0.0f;
        }
        qpf_cp_wait<0>();
        __syncthreads();
    }

    int a_row0 = warp_q + (lane & 15);
    int a_row1 = a_row0 + 16;
    int a_c16 = lane >> 4;
    int b_row0 = warp_b + (lane >> 4) * 8 + (lane & 7);
    int b_row1 = b_row0 + 16;
    int b_c16 = (lane >> 3) & 1;
    int g = lane >> 2;
    int lt = lane & 3;

    auto issue_q_tile = [&](int t_tile0) {
        int q0 = t_tile0 * 4;
        #pragma unroll
        for (int p = 0; p < 4; p++) {
            int i = tid + p * 128;
            int r = i >> 3;
            int c16 = i & 7;
            bool vq = (q0 + r) < q_rows;
            const int8_t *qsrc = vq ? (iq_q_sub + (size_t)(q0 + r) * 128u + (size_t)(c16 << 4)) : iq_q_sub;
            qpf_cp_async16(s_q + qpf_swiz128_i8(r, c16), qsrc, vq);
        }
        qpf_cp_commit();
        if (tid < 64) {
            s_qs[tid] = (q0 + tid < q_rows) ? iq_s_sub[q0 + tid] : 0.0f;
        }
    };

    int t0_init = blockIdx.x * tiles_per_cta * 16;
    if (t0_init < sub_n) {
        issue_q_tile(t0_init);
        qpf_cp_wait<0>();
        __syncthreads();
    }

    int lt_out = tid >> 3; /* 0..15 */
    int c8 = tid & 7;      /* 0..7 -> 8 u16 each */

    for (int ti = 0; ti < tiles_per_cta; ti++) {
        int t0 = (blockIdx.x * tiles_per_cta + ti) * 16;
        if (t0 >= sub_n) break;

        int32_t acc[2][4][4] = {{{0}}};

        /* Software-pipelined ldmatrix.x4 across k32=0..3 to hide shared-memory load latency behind INT8 MMAs. */
        uint32_t a[2][4], bf0[2][4], bf1[2][4];
        qpf_ldmatrix_x4(a[0],   (const uint16_t *)(s_q + qpf_swiz128_i8(a_row0, a_c16)));
        qpf_ldmatrix_x4(a[1],   (const uint16_t *)(s_q + qpf_swiz128_i8(a_row1, a_c16)));
        qpf_ldmatrix_x4(bf0[0], (const uint16_t *)(s_k + qpf_swiz128_i8(b_row0, b_c16)));
        qpf_ldmatrix_x4(bf0[1], (const uint16_t *)(s_k + qpf_swiz128_i8(b_row1, b_c16)));
        #pragma unroll
        for (int k32 = 0; k32 < 4; k32++) {
            uint32_t (&bc)[2][4] = (k32 & 1) ? bf1 : bf0;
            uint32_t (&bn)[2][4] = (k32 & 1) ? bf0 : bf1;
            if (k32 < 3) {
                int kn = (k32 + 1) << 1;
                qpf_ldmatrix_x4(bn[0], (const uint16_t *)(s_k + qpf_swiz128_i8(b_row0, kn + b_c16)));
                qpf_ldmatrix_x4(bn[1], (const uint16_t *)(s_k + qpf_swiz128_i8(b_row1, kn + b_c16)));
            }
            qpf_mma_s8(acc[0][0], a[0][0], a[0][1], a[0][2], a[0][3], bc[0][0], bc[0][1]);
            qpf_mma_s8(acc[0][1], a[0][0], a[0][1], a[0][2], a[0][3], bc[0][2], bc[0][3]);
            qpf_mma_s8(acc[0][2], a[0][0], a[0][1], a[0][2], a[0][3], bc[1][0], bc[1][1]);
            qpf_mma_s8(acc[0][3], a[0][0], a[0][1], a[0][2], a[0][3], bc[1][2], bc[1][3]);
            if (k32 < 3) {
                qpf_ldmatrix_x4(a[0], (const uint16_t *)(s_q + qpf_swiz128_i8(a_row0, ((k32 + 1) << 1) + a_c16)));
            }
            qpf_mma_s8(acc[1][0], a[1][0], a[1][1], a[1][2], a[1][3], bc[0][0], bc[0][1]);
            qpf_mma_s8(acc[1][1], a[1][0], a[1][1], a[1][2], a[1][3], bc[0][2], bc[0][3]);
            qpf_mma_s8(acc[1][2], a[1][0], a[1][1], a[1][2], a[1][3], bc[1][0], bc[1][1]);
            qpf_mma_s8(acc[1][3], a[1][0], a[1][1], a[1][2], a[1][3], bc[1][2], bc[1][3]);
            if (k32 < 3) {
                qpf_ldmatrix_x4(a[1], (const uint16_t *)(s_q + qpf_swiz128_i8(a_row1, ((k32 + 1) << 1) + a_c16)));
            }
        }

        float qs0_lo = s_qs[warp_q + g];
        float qs0_hi = s_qs[warp_q + g + 8];
        float qs1_lo = s_qs[warp_q + 16 + g];
        float qs1_hi = s_qs[warp_q + 16 + g + 8];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int loc_b0 = warp_b + j * 8 + 2 * lt;
            float ks0 = s_ks[loc_b0];
            float ks1 = s_ks[loc_b0 + 1];
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                float qs_lo = (i == 0) ? qs0_lo : qs1_lo;
                float qs_hi = (i == 0) ? qs0_hi : qs1_hi;
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    float qs = (k < 2) ? qs_lo : qs_hi;
                    float v = fmaxf((float)acc[i][j][k] * qs, 0.0f);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
                    if ((g & 3) == 0) {
                        int loc_t = (warp_q >> 2) + i * 4 + (k >> 1) * 2 + (g >> 2);
                        int loc_b = loc_b0 + (k & 1);
                        int sub_t = t0 + loc_t;
                        int blk = b0 + loc_b;
                        uint16_t key16 = 0u;
                        if (sub_t < sub_n) {
                            int num_comp = (sub_start_pos + sub_t + 1) >> 2;
                            if (blk < num_comp) {
                                key16 = qpf_nonneg_f32_to_key16(v * ((k & 1) ? ks1 : ks0));
                            }
                        }
                        s_out[loc_t * 64 + loc_b] = key16;
                    }
                }
            }
        }
        __syncthreads();

        /* Overlap next Q tile cp.async with streaming __stcs output store (s_q & s_qs are dead now!). */
        int t_next = (blockIdx.x * tiles_per_cta + ti + 1) * 16;
        bool has_next = (ti + 1 < tiles_per_cta) && (t_next < sub_n);
        if (has_next) {
            issue_q_tile(t_next);
        }

        /* 1 coalesced streaming 128-bit store per thread (avoids L2 eviction of iq_q/pooled_k_q!). */
        int sub_t = t0 + lt_out;
        if (sub_t < sub_n) {
            int num_comp = (sub_start_pos + sub_t + 1) >> 2;
            if (num_comp > QW_QSA_BUDGET_BLOCKS) {
                uint4 vout = ((const uint4 *)s_out)[tid];
                __stcs((uint4 *)(scores_u16 + (size_t)sub_t * (size_t)score_stride_u16 + (size_t)b0) + c8, vout);
            }
        }
        if (has_next) {
            qpf_cp_wait<0>();
            __syncthreads();
        }
    }
}

/*
 * Stage 2a: 2-copy privatized 16 KB smem (6 CTAs/SM = 48 warps/SM w/ carveout=100!) 11-bit histogram.
 * Halves smem atomic bank contention (4 warps/copy) with ZERO __match_any_sync overhead + 2x-unrolled __ldcs!
 */
__global__ void __launch_bounds__(256, 6) qpf_idx_hist11_batch_u16_kernel(
    const uint16_t * __restrict__ scores_u16,
    int sub_start_pos,
    int sub_n,
    int score_stride_u16,
    uint32_t * __restrict__ hist_batch /* [sub_n, 2048] */
) {
    int sub_t = blockIdx.y;
    if (sub_t >= sub_n) return;
    int num_comp = (sub_start_pos + sub_t + 1) >> 2;
    if (num_comp <= QW_QSA_BUDGET_BLOCKS) return;

    __shared__ uint32_t s_hist[2][2048];
    int tid = threadIdx.x;
    int copy = (tid >> 5) & 1;
    #pragma unroll
    for (int i = tid; i < 2048; i += 256) {
        s_hist[0][i] = 0u;
        s_hist[1][i] = 0u;
    }
    __syncthreads();

    uint32_t *my_h = s_hist[copy];
    auto accum_vec = [&](uint4 v) {
        uint32_t b0 = (v.x & 0xFFFFu) >> 4;
        uint32_t b1 = (v.x >> 20) & 0x7FFu;
        uint32_t b2 = (v.y & 0xFFFFu) >> 4;
        uint32_t b3 = (v.y >> 20) & 0x7FFu;
        uint32_t b4 = (v.z & 0xFFFFu) >> 4;
        uint32_t b5 = (v.z >> 20) & 0x7FFu;
        uint32_t b6 = (v.w & 0xFFFFu) >> 4;
        uint32_t b7 = (v.w >> 20) & 0x7FFu;
        if (b0) atomicAdd(&my_h[b0], 1u);
        if (b1) atomicAdd(&my_h[b1], 1u);
        if (b2) atomicAdd(&my_h[b2], 1u);
        if (b3) atomicAdd(&my_h[b3], 1u);
        if (b4) atomicAdd(&my_h[b4], 1u);
        if (b5) atomicAdd(&my_h[b5], 1u);
        if (b6) atomicAdd(&my_h[b6], 1u);
        if (b7) atomicAdd(&my_h[b7], 1u);
    };

    const uint16_t *sc = scores_u16 + (size_t)sub_t * (size_t)score_stride_u16;
    const uint4 *sc_v = (const uint4 *)sc;
    int num_vec = num_comp >> 3;
    int gid = blockIdx.x * 256 + tid;
    int gstride = gridDim.x * 256;
    int iv = gid;
    for (; iv + gstride < num_vec; iv += gstride * 2) {
        uint4 v0 = __ldcs(sc_v + iv);
        uint4 v1 = __ldcs(sc_v + iv + gstride);
        accum_vec(v0);
        accum_vec(v1);
    }
    if (iv < num_vec) {
        accum_vec(__ldcs(sc_v + iv));
    }
    if (blockIdx.x == 0) {
        int b = (num_vec << 3) + tid;
        if (b < num_comp) {
            uint32_t bn = (uint32_t)sc[b] >> 4;
            if (bn) atomicAdd(&my_h[bn], 1u);
        }
    }
    __syncthreads();

    uint32_t *dst = hist_batch + (size_t)sub_t * 2048u;
    #pragma unroll
    for (int i = tid; i < 2048; i += 256) {
        uint32_t c = s_hist[0][i] + s_hist[1][i];
        if (c > 0u) atomicAdd(&dst[i], c);
    }
}

static std::atomic<uint64_t> g_qpf_idx_carveout_mask{0};

/* ======================= C EXPORTS ======================= */

extern "C" cudaError_t qw_qsa_indexer_chunk_i8_paged_mrope(
    const uint16_t *idx_qk, const uint16_t *idx_q_norm, const uint16_t *idx_k_norm,
    int start_pos, int rope_offset, const int32_t *d_pos3d, int32_t *d_tail_pos3d,
    const int32_t *d_blk_table,
    int T, int max_blocks, float eps, float rope_theta,
    uint16_t *tail_buf, int8_t *pooled_k_q, float *pooled_k_s,
    uint16_t *iq_buf, float *scores_buf, uint32_t *idx_hist_batch,
    int32_t *topk_indices_out, cudaStream_t stream
) {
    if (T <= 0 || start_pos < 0 || max_blocks <= 0 || ((start_pos + T) >> 2) > max_blocks) {
        return cudaErrorInvalidValue;
    }
    cudaError_t err;

    /* 1. Prepare quantized INT8 iq_q[T, 4, 128] + iq_s[T, 4] and pool closed blocks in parallel. */
    int8_t *iq_q = (int8_t *)iq_buf;
    float *iq_s = (float *)((uint8_t *)iq_buf + (size_t)T * 512u);
    err = qw_qpf_launch_prep_iq_and_pool(
        idx_qk, idx_q_norm, idx_k_norm, start_pos, rope_offset, d_pos3d, d_tail_pos3d, d_blk_table,
        T, eps, rope_theta, tail_buf, pooled_k_q, pooled_k_s, iq_q, iq_s, stream);
    if (err != cudaSuccess) return err;

    /* Ensure 100 KB smem partition so 18.9 KB qpf_idx_score_tc_i8_u16_kernel runs 5 CTAs/SM (vs 3)! */
    {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            uint64_t dev_bit = (dev >= 0 && dev < 64) ? (1ULL << dev) : 0ULL;
            if (dev_bit == 0ULL || (g_qpf_idx_carveout_mask.load(std::memory_order_acquire) & dev_bit) == 0ULL) {
                cudaFuncSetAttribute(qpf_idx_score_tc_i8_u16_kernel<false>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(qpf_idx_score_tc_i8_u16_kernel<true>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(qpf_idx_hist11_batch_u16_kernel,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                if (dev_bit != 0ULL) g_qpf_idx_carveout_mask.fetch_or(dev_bit, std::memory_order_release);
            }
        }
    }

    /* 3. Short-context bypass when total completed blocks <= 512. */
    int max_complete_all = (start_pos + T) >> 2;
    if (max_complete_all <= QW_QSA_BUDGET_BLOCKS) {
        qpf_idx_short_topk_kernel<<<T, 256, 0, stream>>>(start_pos, T, d_blk_table, topk_indices_out);
        return cudaGetLastError();
    }

    /* 4. Tensor Core scoring (uint16 BF16 keys) + exact top-512 selection.
     *    Fast fused path for <= 32K context (max_complete_all <= 8192): uses tight stride
     *    ((max_complete_all+63)&~63) so up to all T=1024 tokens run in ONE score + ONE fused
     *    hist+select launch (100% SM saturation, L1/L2 cached scores_u16, 0 idx_hist_batch traffic!).
     */
    uint16_t *scores_u16 = (uint16_t *)scores_buf;
    if (max_complete_all <= 8192) {
        int dyn_stride = (max_complete_all + 63) & ~63;
        size_t scores_cap_u16 =
            (size_t)(T < QW_KV_IDX_BATCH_MAX ? T : QW_KV_IDX_BATCH_MAX) * (size_t)max_blocks * 2u;
        int dyn_sub = (int)(scores_cap_u16 / (size_t)dyn_stride);
        if (dyn_sub >= T) {
            dyn_sub = T;
        } else {
            dyn_sub = (dyn_sub & ~15);
            if (dyn_sub < 16) dyn_sub = QW_KV_IDX_BATCH_MAX;
        }
        for (int sub = 0; sub < T; sub += dyn_sub) {
            int sub_n = T - sub;
            if (sub_n > dyn_sub) sub_n = dyn_sub;
            int sub_pos = start_pos + sub;
            int max_comp = (sub_pos + sub_n) >> 2;
            int32_t *topk_sub = topk_indices_out + (size_t)sub * (size_t)QW_QSA_TOPK_LEN;

            if (max_comp <= QW_QSA_BUDGET_BLOCKS) {
                qpf_idx_short_topk_kernel<<<sub_n, 256, 0, stream>>>(sub_pos, sub_n, d_blk_table, topk_sub);
                err = cudaGetLastError();
                if (err != cudaSuccess) return err;
                continue;
            }

            int num_t16 = (sub_n + 15) / 16;
            int y_blks = (max_comp + 63) / 64;
            int want_x = (246 + y_blks - 1) / y_blks;
            if (want_x < 1) want_x = 1;
            if (want_x > num_t16) want_x = num_t16;
            int tiles_per_cta = (num_t16 + want_x - 1) / want_x;
            dim3 sc_grid((num_t16 + tiles_per_cta - 1) / tiles_per_cta, y_blks);
            if (d_blk_table != NULL) {
                qpf_idx_score_tc_i8_u16_kernel<true><<<sc_grid, 128, 0, stream>>>(
                    iq_q + (size_t)sub * 512u, iq_s + (size_t)sub * 4u, pooled_k_q, pooled_k_s, d_blk_table,
                    sub_pos, sub_n, max_comp, dyn_stride, tiles_per_cta, scores_u16);
            } else {
                qpf_idx_score_tc_i8_u16_kernel<false><<<sc_grid, 128, 0, stream>>>(
                    iq_q + (size_t)sub * 512u, iq_s + (size_t)sub * 4u, pooled_k_q, pooled_k_s, NULL,
                    sub_pos, sub_n, max_comp, dyn_stride, tiles_per_cta, scores_u16);
            }
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;

            err = qw_qpf_launch_select_fused_u16(
                scores_u16, d_blk_table, sub_pos, sub_n, dyn_stride, topk_sub, stream);
            if (err != cudaSuccess) return err;
        }
        return cudaSuccess;
    }

    /*
     * Long-context path (max_complete_all > 8192, up to 1M):
     *   - Uses tight dyn_stride = (max_complete_all + 63) & ~63 and widens sub_n into available
     *     scores_buf capacity (up to 114 at 1M -> 5 passes @ T=512 / 9 passes @ T=1024; 352 @ 256K!).
     *   - Runs pure 284 TOPS INT8 TC scorer + warp-coalesced 2-copy smem histogram (zero TC stalls!).
     */
    int dyn_stride = (max_complete_all + 63) & ~63;
    size_t scores_cap_bytes =
        (size_t)(T < QW_KV_IDX_BATCH_MAX ? T : QW_KV_IDX_BATCH_MAX) * (size_t)max_blocks * sizeof(float);
    size_t per_tok_mc_base = (size_t)dyn_stride * sizeof(uint16_t)
                           + (size_t)QW_QSA_BUDGET_BLOCKS * sizeof(int32_t)
                           + (size_t)QPF_MC_META_STRIDE * sizeof(uint32_t)
                           + (size_t)QPF_MC_EQ_CAP * (sizeof(int32_t) + sizeof(uint16_t));
    size_t per_tok_mc_hist = per_tok_mc_base + 2048u * sizeof(uint32_t);

    int max_mc_sub = 0;
    if (scores_cap_bytes > 2048u) {
        int s_with_hist = (int)((scores_cap_bytes - 2048u) / per_tok_mc_hist);
        if (s_with_hist > QW_KV_IDX_BATCH_MAX) {
            max_mc_sub = s_with_hist;
        } else {
            int s_no_hist = (int)((scores_cap_bytes - 2048u) / per_tok_mc_base);
            max_mc_sub = (s_no_hist > QW_KV_IDX_BATCH_MAX) ? QW_KV_IDX_BATCH_MAX : s_no_hist;
        }
    }

    int use_mc = (max_mc_sub >= 16);
    int dyn_sub = QW_KV_IDX_BATCH_MAX;
    int32_t *strict_blk_all = NULL;
    uint32_t *meta_all = NULL;
    int32_t *eq_blk_all = NULL;
    uint16_t *eq_key_all = NULL;
    uint32_t *hist_ptr = idx_hist_batch;

    if (use_mc) {
        if (max_mc_sub >= T) {
            dyn_sub = T;
        } else {
            int n_passes = (T + max_mc_sub - 1) / max_mc_sub;
            int min_sub = (T + n_passes - 1) / n_passes;
            int r16 = (min_sub + 15) & ~15;
            dyn_sub = (r16 <= max_mc_sub) ? r16 : max_mc_sub;
        }
        auto align256 = [](size_t v) -> size_t { return (v + 255u) & ~(size_t)255u; };
        uint8_t *base_u8 = (uint8_t *)scores_buf;
        size_t off = align256((size_t)dyn_sub * (size_t)dyn_stride * sizeof(uint16_t));
        strict_blk_all = (int32_t *)(base_u8 + off);
        off = align256(off + (size_t)dyn_sub * (size_t)QW_QSA_BUDGET_BLOCKS * sizeof(int32_t));
        meta_all = (uint32_t *)(base_u8 + off);
        size_t meta_bytes_all = (size_t)dyn_sub * (size_t)QPF_MC_META_STRIDE * sizeof(uint32_t);
        off = align256(off + meta_bytes_all);
        eq_blk_all = (int32_t *)(base_u8 + off);
        off = align256(off + (size_t)dyn_sub * (size_t)QPF_MC_EQ_CAP * sizeof(int32_t));
        eq_key_all = (uint16_t *)(base_u8 + off);
        off = align256(off + (size_t)dyn_sub * (size_t)QPF_MC_EQ_CAP * sizeof(uint16_t));
        if (dyn_sub > QW_KV_IDX_BATCH_MAX) {
            hist_ptr = (uint32_t *)(base_u8 + off);
            err = cudaMemsetAsync(hist_ptr, 0, (size_t)dyn_sub * 2048u * sizeof(uint32_t), stream);
            if (err != cudaSuccess) return err;
        }
    }

    for (int sub = 0; sub < T; sub += dyn_sub) {
        int sub_n = T - sub;
        if (sub_n > dyn_sub) sub_n = dyn_sub;
        int sub_pos = start_pos + sub;
        int max_comp = (sub_pos + sub_n) >> 2;
        int32_t *topk_sub = topk_indices_out + (size_t)sub * (size_t)QW_QSA_TOPK_LEN;

        if (max_comp <= QW_QSA_BUDGET_BLOCKS) {
            qpf_idx_short_topk_kernel<<<sub_n, 256, 0, stream>>>(sub_pos, sub_n, d_blk_table, topk_sub);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            continue;
        }

        int num_t16 = (sub_n + 15) / 16;
        int y_blks = (max_comp + 63) / 64;
        int want_x = (y_blks >= 410) ? 1 : ((410 + y_blks - 1) / y_blks);
        if (want_x > num_t16) want_x = num_t16;
        int tiles_per_cta = (num_t16 + want_x - 1) / want_x;
        dim3 sc_grid((num_t16 + tiles_per_cta - 1) / tiles_per_cta, y_blks);
        if (d_blk_table != NULL) {
            qpf_idx_score_tc_i8_u16_kernel<true><<<sc_grid, 128, 0, stream>>>(
                iq_q + (size_t)sub * 512u, iq_s + (size_t)sub * 4u, pooled_k_q, pooled_k_s, d_blk_table,
                sub_pos, sub_n, max_comp, dyn_stride, tiles_per_cta, scores_u16);
        } else {
            qpf_idx_score_tc_i8_u16_kernel<false><<<sc_grid, 128, 0, stream>>>(
                iq_q + (size_t)sub * 512u, iq_s + (size_t)sub * 4u, pooled_k_q, pooled_k_s, NULL,
                sub_pos, sub_n, max_comp, dyn_stride, tiles_per_cta, scores_u16);
        }
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;

        int h_x = (sub_n <= 64) ? 6 : ((sub_n >= 256) ? 2 : 4);
        dim3 h_grid(h_x, sub_n);
        qpf_idx_hist11_batch_u16_kernel<<<h_grid, 256, 0, stream>>>(
            scores_u16, sub_pos, sub_n, dyn_stride, hist_ptr);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;

        if (use_mc) {
            err = qw_qpf_launch_select_mc_u16(
                scores_u16, hist_ptr, strict_blk_all, eq_blk_all, eq_key_all, meta_all, d_blk_table,
                sub_pos, sub_n, dyn_stride, topk_sub, stream);
            if (err != cudaSuccess) return err;
        } else {
            err = qw_qpf_launch_select_batch_u16(
                scores_u16, hist_ptr, d_blk_table, sub_pos, sub_n, dyn_stride, topk_sub, stream);
            if (err != cudaSuccess) return err;
        }
    }
    return cudaSuccess;
}

extern "C" cudaError_t qw_qsa_indexer_chunk_i8_fast_mrope(
    const uint16_t *idx_qk, const uint16_t *idx_q_norm, const uint16_t *idx_k_norm,
    int start_pos, int rope_offset, const int32_t *d_pos3d, int32_t *d_tail_pos3d,
    int T, int max_blocks, float eps, float rope_theta,
    uint16_t *tail_buf, int8_t *pooled_k_q, float *pooled_k_s,
    uint16_t *iq_buf, float *scores_buf, uint32_t *idx_hist_batch,
    int32_t *topk_indices_out, cudaStream_t stream
) {
    return qw_qsa_indexer_chunk_i8_paged_mrope(
        idx_qk, idx_q_norm, idx_k_norm, start_pos, rope_offset, d_pos3d, d_tail_pos3d, NULL,
        T, max_blocks, eps, rope_theta, tail_buf, pooled_k_q, pooled_k_s,
        iq_buf, scores_buf, idx_hist_batch, topk_indices_out, stream);
}

extern "C" cudaError_t qw_qsa_indexer_chunk_i8_fast_ex(
    const uint16_t *idx_qk, const uint16_t *idx_q_norm, const uint16_t *idx_k_norm,
    int start_pos, int rope_offset, int T, int max_blocks, float eps, float rope_theta,
    uint16_t *tail_buf, int8_t *pooled_k_q, float *pooled_k_s,
    uint16_t *iq_buf, float *scores_buf, uint32_t *idx_hist_batch,
    int32_t *topk_indices_out, cudaStream_t stream
) {
    return qw_qsa_indexer_chunk_i8_paged_mrope(
        idx_qk, idx_q_norm, idx_k_norm, start_pos, rope_offset, NULL, NULL, NULL,
        T, max_blocks, eps, rope_theta, tail_buf, pooled_k_q, pooled_k_s,
        iq_buf, scores_buf, idx_hist_batch, topk_indices_out, stream);
}

extern "C" cudaError_t qw_qsa_indexer_chunk_i8_fast(
    const uint16_t *idx_qk, const uint16_t *idx_q_norm, const uint16_t *idx_k_norm,
    int start_pos, int T, int max_blocks, float eps, float rope_theta,
    uint16_t *tail_buf, int8_t *pooled_k_q, float *pooled_k_s,
    uint16_t *iq_buf, float *scores_buf, uint32_t *idx_hist_batch,
    int32_t *topk_indices_out, cudaStream_t stream
) {
    return qw_qsa_indexer_chunk_i8_paged_mrope(
        idx_qk, idx_q_norm, idx_k_norm, start_pos, 0, NULL, NULL, NULL,
        T, max_blocks, eps, rope_theta, tail_buf, pooled_k_q, pooled_k_s,
        iq_buf, scores_buf, idx_hist_batch, topk_indices_out, stream);
}
