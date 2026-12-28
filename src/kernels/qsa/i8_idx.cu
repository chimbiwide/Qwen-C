#include "qsa_internal.cuh"

/* ======================= FAST STAGE 5 1M INDEXER SCORE / COMPACT / FINALIZE ======================= */

#define QSA_I8_EQ_CAP 65536

enum {
    QIDX_WIN_BIN = 0,
    QIDX_STRICT_CNT = 1,
    QIDX_REM_CNT = 2,
    QIDX_EQ_CNT = 3,
    QIDX_STRICT_WR = 4
};

/*
 * Parallel 256-thread 11-bit winning-bin finder over hist[1..2047] (bin 0 derived implicitly since
 * num_complete > QW_QSA_BUDGET_BLOCKS). Replaces 2048-step serial tid==0 loop and separate thresh launch.
 */
__device__ __forceinline__ uint32_t qi8_find_win_bin_2048(
    const uint32_t * __restrict__ hist,
    int tid,
    uint32_t *s_wsum,
    uint32_t *s_win_out
) {
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = 255 - tid;
    int base_bin = g << 3;
    uint32_t c0 = hist[base_bin + 7];
    uint32_t c1 = hist[base_bin + 6];
    uint32_t c2 = hist[base_bin + 5];
    uint32_t c3 = hist[base_bin + 4];
    uint32_t c4 = hist[base_bin + 3];
    uint32_t c5 = hist[base_bin + 2];
    uint32_t c6 = hist[base_bin + 1];
    uint32_t c7 = (g == 0) ? 0u : hist[base_bin + 0];
    uint32_t t_sum = c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7;

    uint32_t w_incl = t_sum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t n = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
        if (lane >= off) w_incl += n;
    }
    if (lane == 31) s_wsum[warp] = w_incl;
    if (tid == 0) *s_win_out = 0u;
    __syncthreads();

    uint32_t warp_base = 0u;
    #pragma unroll
    for (int w = 0; w < 8; w++) {
        if (w < warp) warp_base += s_wsum[w];
    }
    uint32_t incl = warp_base + w_incl;
    uint32_t excl = incl - t_sum;
    if (excl < (uint32_t)QW_QSA_BUDGET_BLOCKS && incl >= (uint32_t)QW_QSA_BUDGET_BLOCKS) {
        uint32_t acc = excl;
        uint32_t carr[8] = {c0, c1, c2, c3, c4, c5, c6, c7};
        uint32_t win = 0u;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            if (acc + carr[j] >= (uint32_t)QW_QSA_BUDGET_BLOCKS) {
                win = (uint32_t)(base_bin + 7 - j);
                break;
            }
            acc += carr[j];
        }
        *s_win_out = win;
    }
    __syncthreads();
    return *s_win_out;
}

__device__ __forceinline__ float qi8_eval_block_dp4a(
    int4 kv, float ks,
    int4 rq0, int4 rq1, int4 rq2, int4 rq3,
    float qs0, float qs1, float qs2, float qs3,
    uint32_t qmask
) {
    int d0 = __dp4a(rq0.x, kv.x, 0);
    d0 = __dp4a(rq0.y, kv.y, d0);
    d0 = __dp4a(rq0.z, kv.z, d0);
    d0 = __dp4a(rq0.w, kv.w, d0);

    int d1 = __dp4a(rq1.x, kv.x, 0);
    d1 = __dp4a(rq1.y, kv.y, d1);
    d1 = __dp4a(rq1.z, kv.z, d1);
    d1 = __dp4a(rq1.w, kv.w, d1);

    int d2 = __dp4a(rq2.x, kv.x, 0);
    d2 = __dp4a(rq2.y, kv.y, d2);
    d2 = __dp4a(rq2.z, kv.z, d2);
    d2 = __dp4a(rq2.w, kv.w, d2);

    int d3 = __dp4a(rq3.x, kv.x, 0);
    d3 = __dp4a(rq3.y, kv.y, d3);
    d3 = __dp4a(rq3.z, kv.z, d3);
    d3 = __dp4a(rq3.w, kv.w, d3);

    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        d0 += __shfl_down_sync(qmask, d0, off, 8);
        d1 += __shfl_down_sync(qmask, d1, off, 8);
        d2 += __shfl_down_sync(qmask, d2, off, 8);
        d3 += __shfl_down_sync(qmask, d3, off, 8);
    }
    return (fmaxf((float)d0 * qs0, 0.0f) + fmaxf((float)d1 * qs1, 0.0f)
          + fmaxf((float)d2 * qs2, 0.0f) + fmaxf((float)d3 * qs3, 0.0f)) * ks;
}

/*
 * Wave 2: Wave-balanced 328-CTA K_TILE=4 register-resident __dp4a INT8xINT8 1M indexer:
 *   - Vectorized 64B coalesced pooled_k_s loads (lanes 0..15 -> 2 full 32B sectors).
 *   - Coalesced 32B uint16_t scores_u16 stores (top 16 bits of non-negative FP32 -> 2x less HBM, fits L2!).
 *   - Warp __match_any_sync coalescing across 16 blocks + 2 privatized sub-histograms (8.5 KB smem -> 4-6 CTAs/SM).
 */
__global__ void indexer_score_hist11_i8_kernel(
    const uint16_t * __restrict__ iq,
    const int8_t * __restrict__ pooled_k_q,
    const float * __restrict__ pooled_k_s,
    const int * __restrict__ d_pos,
    float * __restrict__ scores_out,
    uint32_t * __restrict__ idx_hist11,
    uint32_t * __restrict__ idx_meta
) {
    int tid = threadIdx.x; /* 0..255 */
    if (blockIdx.x == 0 && tid < 8) {
        idx_meta[tid] = 0u;
    }

    int pos = *d_pos;
    int num_complete = (pos + 1) >> 2;
    if (num_complete <= QW_QSA_BUDGET_BLOCKS) return;

    __shared__ __align__(16) uint32_t s_iq_q[4][32]; /* 512 B (4 heads x 128 i8) */
    __shared__ float s_iq_s[4];                      /* 16 B */
    __shared__ __align__(16) uint32_t s_hist_u32[2][1024]; /* 8 KB (2 privatized 2048-bin u16-pair hists) */

    int warp = tid >> 5;
    int lane = tid & 31;

    if (warp < 4) {
        int h = warp;
        uint2 qv = ((const uint2 *)(iq + (size_t)h * 128u))[lane];
        float f0 = qw_bf16_lo(qv.x), f1 = qw_bf16_hi(qv.x);
        float f2 = qw_bf16_lo(qv.y), f3 = qw_bf16_hi(qv.y);
        float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
        amax = warp_max_f32(amax);
        amax = __shfl_sync(0xFFFFFFFFu, amax, 0);
        int ok = (amax >= 1e-35f && isfinite(amax));
        float inv = ok ? (127.0f / amax) : 0.0f;
        uint32_t b0 = (uint32_t)(uint8_t)qw_quant_i8_scalar(f0, inv);
        uint32_t b1 = (uint32_t)(uint8_t)qw_quant_i8_scalar(f1, inv);
        uint32_t b2 = (uint32_t)(uint8_t)qw_quant_i8_scalar(f2, inv);
        uint32_t b3 = (uint32_t)(uint8_t)qw_quant_i8_scalar(f3, inv);
        s_iq_q[h][lane] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        if (lane == 0) {
            s_iq_s[h] = ok ? (amax * (1.0f / 127.0f) * rsqrtf(128.0f)) : 0.0f;
        }
    }
    uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    ((uint4 *)s_hist_u32)[tid] = z4;
    ((uint4 *)s_hist_u32)[tid + 256] = z4;
    __syncthreads();

    int qw_in_warp = lane >> 3; /* 0..3 -> 4 consecutive blocks each = 16 blocks/warp */
    int qlane = lane & 7;       /* 0..7 -> 8 * 16 = 128 dims */
    uint32_t qmask = 0xFFu << (qw_in_warp * 8);
    int w_off = qlane << 2;

    int4 rq0 = *(const int4 *)(&s_iq_q[0][w_off]);
    int4 rq1 = *(const int4 *)(&s_iq_q[1][w_off]);
    int4 rq2 = *(const int4 *)(&s_iq_q[2][w_off]);
    int4 rq3 = *(const int4 *)(&s_iq_q[3][w_off]);
    float qs0 = s_iq_s[0], qs1 = s_iq_s[1], qs2 = s_iq_s[2], qs3 = s_iq_s[3];

    uint32_t *s_hist = s_hist_u32[warp & 1];
    uint16_t *scores_u16 = (uint16_t *)scores_out;
    int wstride = gridDim.x * 128;
    int wbase = (blockIdx.x * 8 + warp) * 16;
    int src_qw_lane = ((lane >> 1) & 3) * 8;

    for (; wbase + 16 <= num_complete; wbase += wstride) {
        float ks_lane = (lane < 16) ? __ldcs(pooled_k_s + wbase + lane) : 0.0f;
        float ks0 = __shfl_sync(0xFFFFFFFFu, ks_lane, qw_in_warp * 4 + 0);
        float ks1 = __shfl_sync(0xFFFFFFFFu, ks_lane, qw_in_warp * 4 + 1);
        float ks2 = __shfl_sync(0xFFFFFFFFu, ks_lane, qw_in_warp * 4 + 2);
        float ks3 = __shfl_sync(0xFFFFFFFFu, ks_lane, qw_in_warp * 4 + 3);

        int b0 = wbase + qw_in_warp * 4;
        int4 kv0 = __ldcs(((const int4 *)(pooled_k_q + (size_t)(b0 + 0) * 128u)) + qlane);
        int4 kv1 = __ldcs(((const int4 *)(pooled_k_q + (size_t)(b0 + 1) * 128u)) + qlane);
        float sc0 = qi8_eval_block_dp4a(kv0, ks0, rq0, rq1, rq2, rq3, qs0, qs1, qs2, qs3, qmask);
        float sc1 = qi8_eval_block_dp4a(kv1, ks1, rq0, rq1, rq2, rq3, qs0, qs1, qs2, qs3, qmask);
        uint32_t u0 = qw_nonneg_f32_to_key(sc0) >> 16;
        uint32_t u1 = qw_nonneg_f32_to_key(sc1) >> 16;
        uint32_t pair01 = u0 | (u1 << 16);

        int4 kv2 = __ldcs(((const int4 *)(pooled_k_q + (size_t)(b0 + 2) * 128u)) + qlane);
        int4 kv3 = __ldcs(((const int4 *)(pooled_k_q + (size_t)(b0 + 3) * 128u)) + qlane);
        float sc2 = qi8_eval_block_dp4a(kv2, ks2, rq0, rq1, rq2, rq3, qs0, qs1, qs2, qs3, qmask);
        float sc3 = qi8_eval_block_dp4a(kv3, ks3, rq0, rq1, rq2, rq3, qs0, qs1, qs2, qs3, qmask);
        uint32_t u2 = qw_nonneg_f32_to_key(sc2) >> 16;
        uint32_t u3 = qw_nonneg_f32_to_key(sc3) >> 16;
        uint32_t pair23 = u2 | (u3 << 16);

        uint32_t p_lo = __shfl_sync(0xFFFFFFFFu, pair01, src_qw_lane);
        uint32_t p_hi = __shfl_sync(0xFFFFFFFFu, pair23, src_qw_lane);
        uint32_t my_pair = (lane & 1) ? p_hi : p_lo;
        if (lane < 8) {
            ((uint32_t *)(scores_u16 + wbase))[lane] = my_pair;
        }
        uint32_t p_u16 = __shfl_sync(0xFFFFFFFFu, my_pair, lane >> 1);
        uint32_t my_u16 = (lane & 1) ? (p_u16 >> 16) : (p_u16 & 0xFFFFu);
        uint32_t bin = (lane < 16) ? (my_u16 >> 4) : 0u;
        uint32_t nz_mask = __ballot_sync(0xFFFFFFFFu, bin != 0u);
        if (bin != 0u) {
            uint32_t peer = __match_any_sync(nz_mask, bin);
            if (lane == (__ffs(peer) - 1)) {
                uint32_t cnt = (uint32_t)__popc(peer);
                atomicAdd(&s_hist[bin >> 1], (bin & 1u) ? (cnt << 16) : cnt);
            }
        }
    }

    if (wbase < num_complete) {
        int rem = num_complete - wbase;
        float ks_lane = (lane < rem) ? __ldcs(pooled_k_s + wbase + lane) : 0.0f;
        int b0 = wbase + qw_in_warp * 4;
        uint32_t u[4] = {0u, 0u, 0u, 0u};
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            float kst = __shfl_sync(0xFFFFFFFFu, ks_lane, qw_in_warp * 4 + t);
            int bt = b0 + t;
            int4 kv = (bt < num_complete)
                ? __ldcs(((const int4 *)(pooled_k_q + (size_t)bt * 128u)) + qlane)
                : make_int4(0, 0, 0, 0);
            float sc = qi8_eval_block_dp4a(kv, kst, rq0, rq1, rq2, rq3, qs0, qs1, qs2, qs3, qmask);
            u[t] = (bt < num_complete) ? (qw_nonneg_f32_to_key(sc) >> 16) : 0u;
        }
        uint32_t pair01 = u[0] | (u[1] << 16);
        uint32_t pair23 = u[2] | (u[3] << 16);
        uint32_t p_lo = __shfl_sync(0xFFFFFFFFu, pair01, src_qw_lane);
        uint32_t p_hi = __shfl_sync(0xFFFFFFFFu, pair23, src_qw_lane);
        uint32_t my_pair = (lane & 1) ? p_hi : p_lo;
        uint32_t p_u16 = __shfl_sync(0xFFFFFFFFu, my_pair, lane >> 1);
        uint32_t my_u16 = (lane & 1) ? (p_u16 >> 16) : (p_u16 & 0xFFFFu);
        if (lane < rem) {
            scores_u16[wbase + lane] = (uint16_t)my_u16;
        }
        uint32_t bin = (lane < rem) ? (my_u16 >> 4) : 0u;
        uint32_t nz_mask = __ballot_sync(0xFFFFFFFFu, bin != 0u);
        if (bin != 0u) {
            uint32_t peer = __match_any_sync(nz_mask, bin);
            if (lane == (__ffs(peer) - 1)) {
                uint32_t cnt = (uint32_t)__popc(peer);
                atomicAdd(&s_hist[bin >> 1], (bin & 1u) ? (cnt << 16) : cnt);
            }
        }
    }
    __syncthreads();

    #pragma unroll
    for (int i = tid; i < 1024; i += 256) {
        uint32_t p0 = s_hist_u32[0][i];
        uint32_t p1 = s_hist_u32[1][i];
        uint32_t c_lo = (p0 & 0xFFFFu) + (p1 & 0xFFFFu);
        uint32_t c_hi = (p0 >> 16) + (p1 >> 16);
        if (c_lo > 0u) atomicAdd(&idx_hist11[i * 2], c_lo);
        if (c_hi > 0u) atomicAdd(&idx_hist11[i * 2 + 1], c_hi);
    }
}

/* Stage 2: 164-CTA vectorized uint4 L2 scan over uint16_t scores with warp-skip + warp-aggregated compaction. */
__global__ void indexer_compact_top_blocks_kernel(
    const float * __restrict__ scores,
    const int * __restrict__ d_pos,
    const uint32_t * __restrict__ idx_hist11,
    uint32_t * __restrict__ idx_meta,
    int32_t * __restrict__ idx_strict_blk,
    int32_t * __restrict__ idx_eq_blk,
    uint32_t * __restrict__ idx_eq_key
) {
    int pos = *d_pos;
    int num_complete = (pos + 1) >> 2;
    if (num_complete <= QW_QSA_BUDGET_BLOCKS) return;

    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_win;
    int tid = threadIdx.x;
    int lane = tid & 31;
    uint32_t win_bin = qi8_find_win_bin_2048(idx_hist11, tid, s_wsum, &s_win);
    uint32_t win_u16_lo = win_bin << 4;

    const uint16_t *scores_u16 = (const uint16_t *)scores;
    int n_u4 = num_complete >> 3;
    int n_u4_aligned = ((n_u4 + 31) >> 5) << 5;
    int gtid = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;

    for (int blk8 = gtid; blk8 < n_u4_aligned; blk8 += stride) {
        int valid8 = (blk8 < n_u4);
        uint4 v = valid8 ? ((const uint4 *)scores_u16)[blk8] : make_uint4(0u, 0u, 0u, 0u);
        uint32_t us[8] = {
            v.x & 0xFFFFu, v.x >> 16, v.y & 0xFFFFu, v.y >> 16,
            v.z & 0xFFFFu, v.z >> 16, v.w & 0xFFFFu, v.w >> 16
        };
        uint32_t mx = max(max(max(us[0], us[1]), max(us[2], us[3])),
                          max(max(us[4], us[5]), max(us[6], us[7])));
        if (!__any_sync(0xFFFFFFFFu, valid8 && (mx >= win_u16_lo))) continue;

        int base_b = blk8 << 3;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            uint32_t uj = us[j];
            uint32_t bin = uj >> 4;
            int is_strict = valid8 && (bin > win_bin);
            int is_eq = valid8 && (bin == win_bin);

            uint32_t smask = __ballot_sync(0xFFFFFFFFu, is_strict);
            if (smask != 0u) {
                int leader = __ffs(smask) - 1;
                uint32_t base_slot = 0u;
                if (lane == leader) {
                    base_slot = atomicAdd(&idx_meta[QIDX_STRICT_WR], (uint32_t)__popc(smask));
                }
                base_slot = __shfl_sync(0xFFFFFFFFu, base_slot, leader);
                if (is_strict) {
                    uint32_t slot = base_slot + (uint32_t)__popc(smask & ((1u << lane) - 1u));
                    if (slot < (uint32_t)QW_QSA_BUDGET_BLOCKS) {
                        idx_strict_blk[slot] = base_b + j;
                    }
                }
            }

            uint32_t emask = __ballot_sync(0xFFFFFFFFu, is_eq);
            if (emask != 0u) {
                int leader = __ffs(emask) - 1;
                uint32_t base_slot = 0u;
                if (lane == leader) {
                    base_slot = atomicAdd(&idx_meta[QIDX_EQ_CNT], (uint32_t)__popc(emask));
                }
                base_slot = __shfl_sync(0xFFFFFFFFu, base_slot, leader);
                if (is_eq) {
                    uint32_t slot = base_slot + (uint32_t)__popc(emask & ((1u << lane) - 1u));
                    if (slot < (uint32_t)QSA_I8_EQ_CAP) {
                        idx_eq_blk[slot] = base_b + j;
                        idx_eq_key[slot] = uj;
                    }
                }
            }
        }
    }

    int tail_base = n_u4 << 3;
    if (blockIdx.x == 0 && tid < 32 && tail_base < num_complete) {
        int b = tail_base + lane;
        int valid = (b < num_complete);
        uint32_t u = valid ? (uint32_t)scores_u16[b] : 0u;
        uint32_t bin = u >> 4;
        int is_strict = valid && (bin > win_bin);
        int is_eq = valid && (bin == win_bin);

        uint32_t smask = __ballot_sync(0xFFFFFFFFu, is_strict);
        if (smask != 0u) {
            int leader = __ffs(smask) - 1;
            uint32_t base_slot = 0u;
            if (lane == leader) {
                base_slot = atomicAdd(&idx_meta[QIDX_STRICT_WR], (uint32_t)__popc(smask));
            }
            base_slot = __shfl_sync(0xFFFFFFFFu, base_slot, leader);
            if (is_strict) {
                uint32_t slot = base_slot + (uint32_t)__popc(smask & ((1u << lane) - 1u));
                if (slot < (uint32_t)QW_QSA_BUDGET_BLOCKS) idx_strict_blk[slot] = b;
            }
        }

        uint32_t emask = __ballot_sync(0xFFFFFFFFu, is_eq);
        if (emask != 0u) {
            int leader = __ffs(emask) - 1;
            uint32_t base_slot = 0u;
            if (lane == leader) {
                base_slot = atomicAdd(&idx_meta[QIDX_EQ_CNT], (uint32_t)__popc(emask));
            }
            base_slot = __shfl_sync(0xFFFFFFFFu, base_slot, leader);
            if (is_eq) {
                uint32_t slot = base_slot + (uint32_t)__popc(emask & ((1u << lane) - 1u));
                if (slot < (uint32_t)QSA_I8_EQ_CAP) {
                    idx_eq_blk[slot] = b;
                    idx_eq_key[slot] = u;
                }
            }
        }
    }
}

/* Stage 3: 1-pass 16-bin u16 refine + exact FP32 __dp4a tie-recompute (0 topk mismatch!) + 512 bitonic sort. */
__global__ void indexer_finalize_topk_kernel(
    const uint16_t * __restrict__ iq,
    const int8_t * __restrict__ pooled_k_q,
    const float * __restrict__ pooled_k_s,
    const float * __restrict__ scores,
    const int * __restrict__ d_pos,
    uint32_t * __restrict__ idx_hist11,
    const uint32_t * __restrict__ idx_meta,
    const int32_t * __restrict__ idx_strict_blk,
    const int32_t * __restrict__ idx_eq_blk,
    const uint32_t * __restrict__ idx_eq_key,
    int32_t * __restrict__ topk_indices_out
) {
    int tid = threadIdx.x; /* 0..255 */
    int pos = *d_pos;
    int num_complete = (pos + 1) >> 2;

    if (num_complete <= QW_QSA_BUDGET_BLOCKS) {
        for (int s = tid; s < 2048; s += blockDim.x) {
            int b = s >> 2;
            topk_indices_out[s] = (b < num_complete) ? s : -1;
        }
        if (tid < 3) {
            int tail_pos = num_complete * 4 + tid;
            topk_indices_out[2048 + tid] = (tail_pos <= pos) ? tail_pos : -1;
        }
        return;
    }

    __shared__ int32_t s_blocks[QW_QSA_BUDGET_BLOCKS];
    __shared__ int32_t s_cand[1024];
    __shared__ uint64_t s_tie_key[1024];
    __shared__ __align__(16) uint32_t s_iq_q[4][32];
    __shared__ float s_iq_s[4];
    __shared__ uint32_t s_hist[16];
    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_win;
    __shared__ uint32_t s_thresh_u16;
    __shared__ uint32_t s_eq_match_cnt;
    __shared__ int s_out_cnt;
    __shared__ int s_warp_cnt[8];
    __shared__ int s_warp_off[8];

    uint32_t win_bin = qi8_find_win_bin_2048(idx_hist11, tid, s_wsum, &s_win);
    #pragma unroll
    for (int i = tid; i < 2048; i += 256) {
        idx_hist11[i] = 0u;
    }

    int strict_n = (int)idx_meta[QIDX_STRICT_WR];
    if (strict_n > QW_QSA_BUDGET_BLOCKS) strict_n = QW_QSA_BUDGET_BLOCKS;
    uint32_t eq_cnt = idx_meta[QIDX_EQ_CNT];

    for (int i = tid; i < strict_n; i += 256) {
        s_blocks[i] = idx_strict_blk[i];
    }
    if (tid < 16) s_hist[tid] = 0u;
    if (tid == 0) {
        s_out_cnt = strict_n;
    }
    __syncthreads();

    int rem_init = QW_QSA_BUDGET_BLOCKS - strict_n;
    if (rem_init > 0) {
        const uint16_t *scores_u16 = (const uint16_t *)scores;
        int use_compact = (eq_cnt <= (uint32_t)QSA_I8_EQ_CAP);

        if (use_compact) {
            for (int i = tid; i < (int)eq_cnt; i += 256) {
                atomicAdd(&s_hist[idx_eq_key[i] & 0xFu], 1u);
            }
        } else {
            for (int b = tid; b < num_complete; b += 256) {
                uint32_t u = (uint32_t)scores_u16[b];
                if ((u >> 4) == win_bin) {
                    atomicAdd(&s_hist[u & 0xFu], 1u);
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            int acc = 0;
            uint32_t chosen = 0u;
            for (int bin = 15; bin >= 0; bin--) {
                int c = (int)s_hist[bin];
                if (acc + c >= rem_init) {
                    chosen = (uint32_t)bin;
                    break;
                }
                acc += c;
            }
            s_thresh_u16 = (win_bin << 4) | chosen;
        }
        __syncthreads();

        uint32_t thresh_u16 = s_thresh_u16;
        if (use_compact) {
            for (int i = tid; i < (int)eq_cnt; i += 256) {
                if (idx_eq_key[i] > thresh_u16) {
                    int slot = atomicAdd(&s_out_cnt, 1);
                    if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = idx_eq_blk[i];
                }
            }
        } else {
            for (int b = tid; b < num_complete; b += 256) {
                uint32_t u = (uint32_t)scores_u16[b];
                if ((u >> 4) == win_bin && u > thresh_u16) {
                    int slot = atomicAdd(&s_out_cnt, 1);
                    if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = b;
                }
            }
        }
        __syncthreads();

        if (s_out_cnt < QW_QSA_BUDGET_BLOCKS) {
            int need = QW_QSA_BUDGET_BLOCKS - s_out_cnt;
            int base_slot = s_out_cnt;
            if (tid == 0) s_eq_match_cnt = 0u;
            __syncthreads();

            if (use_compact) {
                for (uint32_t i = (uint32_t)tid; i < eq_cnt; i += 256u) {
                    if (idx_eq_key[i] == thresh_u16) {
                        uint32_t mslot = atomicAdd(&s_eq_match_cnt, 1u);
                        if (mslot < 1024u) s_cand[mslot] = idx_eq_blk[i];
                    }
                }
            } else {
                for (int b = tid; b < num_complete; b += 256) {
                    if ((uint32_t)scores_u16[b] == thresh_u16) {
                        uint32_t mslot = atomicAdd(&s_eq_match_cnt, 1u);
                        if (mslot < 1024u) s_cand[mslot] = b;
                    }
                }
            }
            __syncthreads();

            uint32_t mcnt = s_eq_match_cnt;
            if (mcnt <= 1024u) {
                int sort_n = 2;
                while (sort_n < (int)mcnt) sort_n <<= 1;

                if (thresh_u16 != 0u && mcnt > (uint32_t)need) {
                    /* Re-evaluate exact FP32 __dp4a score ONLY for the tiny mcnt ties -> 0 topk mismatch! */
                    int warp = tid >> 5;
                    int lane = tid & 31;
                    if (warp < 4) {
                        int h = warp;
                        uint2 qv = ((const uint2 *)(iq + (size_t)h * 128u))[lane];
                        float f0 = qw_bf16_lo(qv.x), f1 = qw_bf16_hi(qv.x);
                        float f2 = qw_bf16_lo(qv.y), f3 = qw_bf16_hi(qv.y);
                        float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
                        amax = warp_max_f32(amax);
                        amax = __shfl_sync(0xFFFFFFFFu, amax, 0);
                        int ok = (amax >= 1e-35f && isfinite(amax));
                        float inv = ok ? (127.0f / amax) : 0.0f;
                        uint32_t c0 = (uint32_t)(uint8_t)qw_quant_i8_scalar(f0, inv);
                        uint32_t c1 = (uint32_t)(uint8_t)qw_quant_i8_scalar(f1, inv);
                        uint32_t c2 = (uint32_t)(uint8_t)qw_quant_i8_scalar(f2, inv);
                        uint32_t c3 = (uint32_t)(uint8_t)qw_quant_i8_scalar(f3, inv);
                        s_iq_q[h][lane] = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
                        if (lane == 0) {
                            s_iq_s[h] = ok ? (amax * (1.0f / 127.0f) * rsqrtf(128.0f)) : 0.0f;
                        }
                    }
                    __syncthreads();

                    int qw_in_cta = tid >> 3;
                    int qlane = tid & 7;
                    int qw_in_warp = (tid >> 3) & 3;
                    uint32_t qmask = 0xFFu << (qw_in_warp * 8);
                    int w_off = qlane << 2;
                    int4 rq0 = *(const int4 *)(&s_iq_q[0][w_off]);
                    int4 rq1 = *(const int4 *)(&s_iq_q[1][w_off]);
                    int4 rq2 = *(const int4 *)(&s_iq_q[2][w_off]);
                    int4 rq3 = *(const int4 *)(&s_iq_q[3][w_off]);
                    float qs0 = s_iq_s[0], qs1 = s_iq_s[1], qs2 = s_iq_s[2], qs3 = s_iq_s[3];

                    for (uint32_t idx = (uint32_t)qw_in_cta; idx < mcnt; idx += 32u) {
                        int blk = s_cand[idx];
                        int4 kv = ((const int4 *)(pooled_k_q + (size_t)blk * 128u))[qlane];
                        float ks = (qlane == 0) ? pooled_k_s[blk] : 0.0f;
                        float sc = qi8_eval_block_dp4a(kv, ks, rq0, rq1, rq2, rq3, qs0, qs1, qs2, qs3, qmask);
                        if (qlane == 0) {
                            uint32_t fkey = qw_nonneg_f32_to_key(sc);
                            s_tie_key[idx] = ((uint64_t)fkey << 32) | (uint64_t)(0x7FFFFFFFu - (uint32_t)blk);
                        }
                    }
                    for (int i = tid; i < sort_n; i += 256) {
                        if ((uint32_t)i >= mcnt) s_tie_key[i] = 0ULL;
                    }
                    __syncthreads();

                    int half_n = sort_n >> 1;
                    for (int k = 2; k <= sort_n; k <<= 1) {
                        for (int j = k >> 1; j > 0; j >>= 1) {
                            for (int t = tid; t < half_n; t += 256) {
                                int idx0 = ((t & ~(j - 1)) << 1) | (t & (j - 1));
                                int idx1 = idx0 | j;
                                uint64_t a = s_tie_key[idx0];
                                uint64_t b = s_tie_key[idx1];
                                int desc = ((idx0 & k) == 0);
                                if ((desc && a < b) || (!desc && a > b)) {
                                    s_tie_key[idx0] = b;
                                    s_tie_key[idx1] = a;
                                }
                            }
                            __syncthreads();
                        }
                    }
                    for (int i = tid; i < need; i += 256) {
                        s_blocks[base_slot + i] = (int32_t)(0x7FFFFFFFu - (uint32_t)(s_tie_key[i] & 0xFFFFFFFFULL));
                    }
                    __syncthreads();
                } else {
                    for (int i = tid; i < sort_n; i += 256) {
                        if ((uint32_t)i >= mcnt) s_cand[i] = 0x7FFFFFFF;
                    }
                    __syncthreads();
                    if (mcnt > (uint32_t)need) {
                        int half_n = sort_n >> 1;
                        for (int k = 2; k <= sort_n; k <<= 1) {
                            for (int j = k >> 1; j > 0; j >>= 1) {
                                for (int t = tid; t < half_n; t += 256) {
                                    int idx0 = ((t & ~(j - 1)) << 1) | (t & (j - 1));
                                    int idx1 = idx0 | j;
                                    int32_t a = s_cand[idx0];
                                    int32_t b = s_cand[idx1];
                                    int asc = ((idx0 & k) == 0);
                                    if ((asc && a > b) || (!asc && a < b)) {
                                        s_cand[idx0] = b;
                                        s_cand[idx1] = a;
                                    }
                                }
                                __syncthreads();
                            }
                        }
                    }
                    for (int i = tid; i < need; i += 256) {
                        s_blocks[base_slot + i] = s_cand[i];
                    }
                    __syncthreads();
                }
            } else {
                int lane = tid & 31;
                int warp = tid >> 5;
                int filled = 0;
                for (int base = 0; base < num_complete && filled < need; base += 256) {
                    int b = base + tid;
                    int hit = (b < num_complete) && ((uint32_t)scores_u16[b] == thresh_u16);
                    if (!__syncthreads_or(hit)) continue;
                    uint32_t mask = __ballot_sync(0xFFFFFFFFu, hit);
                    int wcnt = __popc(mask);
                    if (lane == 0) s_warp_cnt[warp] = wcnt;
                    __syncthreads();
                    if (tid == 0) {
                        int acc = filled;
                        for (int w = 0; w < 8; w++) {
                            s_warp_off[w] = acc;
                            acc += s_warp_cnt[w];
                        }
                    }
                    __syncthreads();
                    if (hit) {
                        int rank = __popc(mask & ((1u << lane) - 1u));
                        int idx = s_warp_off[warp] + rank;
                        if (idx < need) s_blocks[base_slot + idx] = b;
                    }
                    filled = s_warp_off[7] + s_warp_cnt[7];
                    __syncthreads();
                }
            }
        }
    }

    /* Bitonic sort 512 selected block IDs ascending for deterministic order & KV locality. */
    for (int k = 2; k <= QW_QSA_BUDGET_BLOCKS; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int i = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
            int ixj = i | j;
            int32_t a = s_blocks[i];
            int32_t b = s_blocks[ixj];
            int asc = ((i & k) == 0);
            if ((asc && a > b) || (!asc && a < b)) {
                s_blocks[i] = b;
                s_blocks[ixj] = a;
            }
            __syncthreads();
        }
    }

    for (int s = tid; s < 2048; s += blockDim.x) {
        topk_indices_out[s] = s_blocks[s >> 2] * 4 + (s & 3);
    }
    if (tid < 3) {
        int tail_pos = num_complete * 4 + tid;
        topk_indices_out[2048 + tid] = (tail_pos <= pos) ? tail_pos : -1;
    }
}

/* ======================= C EXPORT ======================= */

extern "C" cudaError_t qw_qsa_indexer_score_and_topk_i8_fast(
    const uint16_t *iq, const int8_t *pooled_k_q, const float *pooled_k_s,
    const int *d_pos, float *scores_buf,
    uint32_t *idx_hist11, uint32_t *idx_meta,
    int32_t *idx_strict_blk, int32_t *idx_eq_blk, uint32_t *idx_eq_key,
    int32_t *topk_indices_out, cudaStream_t stream
) {
    cudaError_t err;
    indexer_score_hist11_i8_kernel<<<328, 256, 0, stream>>>(
        iq, pooled_k_q, pooled_k_s, d_pos, scores_buf, idx_hist11, idx_meta);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    indexer_compact_top_blocks_kernel<<<164, 256, 0, stream>>>(
        scores_buf, d_pos, idx_hist11, idx_meta, idx_strict_blk, idx_eq_blk, idx_eq_key);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    indexer_finalize_topk_kernel<<<1, 256, 0, stream>>>(
        iq, pooled_k_q, pooled_k_s, scores_buf, d_pos, idx_hist11, idx_meta,
        idx_strict_blk, idx_eq_blk, idx_eq_key, topk_indices_out);
    return cudaGetLastError();
}
