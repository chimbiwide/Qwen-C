#include "mtp_internal.cuh"

template <int BIN_SHIFT>
__device__ __forceinline__ void mtp_idx_emit16_u16_hist(
    uint32_t pair01, uint32_t pair23,
    uint16_t * __restrict__ scores_u16,
    int wbase,
    uint32_t * __restrict__ s_hist,
    int lane,
    int src_qw_lane
) {
    uint32_t p_lo = __shfl_sync(0xFFFFFFFFu, pair01, src_qw_lane);
    uint32_t p_hi = __shfl_sync(0xFFFFFFFFu, pair23, src_qw_lane);
    uint32_t my_pair = (lane & 1) ? p_hi : p_lo;
    if (lane < 8) {
        ((uint32_t *)(scores_u16 + wbase))[lane] = my_pair;
    }
    uint32_t p_u16 = __shfl_sync(0xFFFFFFFFu, my_pair, lane >> 1);
    uint32_t my_u16 = (lane & 1) ? (p_u16 >> 16) : (p_u16 & 0xFFFFu);
    uint32_t bin = (lane < 16) ? (my_u16 >> BIN_SHIFT) : 0u;
    uint32_t nz_mask = __ballot_sync(0xFFFFFFFFu, bin != 0u);
    if (bin != 0u) {
        uint32_t peer = __match_any_sync(nz_mask, bin);
        if (lane == (__ffs(peer) - 1)) {
            uint32_t cnt = (uint32_t)__popc(peer);
            atomicAdd(&s_hist[bin >> 1], (bin & 1u) ? (cnt << 16) : cnt);
        }
    }
}

/*
 * Wave 2 batched 1M __dp4a INT8xINT8 QSA indexer scorer (328 CTAs = 4 CTAs/SM x 82 SMs across ALL B=1..8!):
 *   - K_TILE=4 (16 blocks/warp/iter): coalesced 64B pooled_k_s load, coalesced 32B uint16_t scores_u16 store.
 *   - Warp __match_any_sync histogram coalescing (+ 2 privatized sub-hists for B=1).
 *   - B=1..4: 11-bit (2048-bin) hist; B=5..8: 10-bit (1024-bin) hist -> cuts B=8 smem 36.9 KB -> 20.6 KB (4 CTAs/SM!).
 *   - B=1..2: s_iq_q resident in registers; B=3..8: loads s_iq_q[b] ONCE across all 4 blocks in K_TILE (4x fewer smem loads!).
 */
template <int B>
__global__ void __launch_bounds__(256, 4) indexer_score_hist11_i8_batch_kernel(
    const uint16_t * __restrict__ iq_batch,
    const int8_t * __restrict__ pooled_k_q,
    const float * __restrict__ pooled_k_s,
    const int * __restrict__ d_pos_vec,
    int max_blocks,
    float * __restrict__ scores_batch,
    uint32_t * __restrict__ idx_hist_batch,
    uint32_t * __restrict__ idx_meta
) {
    enum {
        HIST_BINS   = (B <= 4) ? 2048 : 1024,
        PACKED_BINS = HIST_BINS >> 1,
        BIN_SHIFT   = (B <= 4) ? 4 : 5,
        SUB_HISTS   = (B == 1) ? 2 : B
    };

    int tid = threadIdx.x; /* 0..255 */
    if (blockIdx.x == 0 && tid < 2 * B) {
        idx_meta[tid] = 0u;
    }

    __shared__ int s_num_comp[B];
    __shared__ int s_max_comp;
    __shared__ int s_min_active;
    if (tid == 0) {
        int mx = 0;
        int mn = 0x7FFFFFFF;
        #pragma unroll
        for (int b = 0; b < B; b++) {
            int nc = (d_pos_vec[b] + 1) >> 2;
            s_num_comp[b] = nc;
            if (nc > mx) mx = nc;
            if (nc > QW_QSA_BUDGET_BLOCKS && nc < mn) mn = nc;
        }
        s_max_comp = mx;
        s_min_active = (mn == 0x7FFFFFFF) ? 0 : mn;
    }
    __syncthreads();

    int max_comp = s_max_comp;
    if (max_comp <= QW_QSA_BUDGET_BLOCKS) return;
    int min_active = s_min_active;

    __shared__ __align__(16) uint32_t s_iq_q[B][4][32];             /* B * 512 B */
    __shared__ float s_iq_s[B][4];
    __shared__ __align__(16) uint32_t s_hist_u32[SUB_HISTS][PACKED_BINS]; /* 8..16 KB */

    int warp = tid >> 5;
    int lane = tid & 31;
    const float rsqrt128 = rsqrtf(128.0f);

    for (int row = warp; row < B * 4; row += 8) {
        int b = row >> 2;
        int h = row & 3;
        uint2 qv = ((const uint2 *)(iq_batch + (size_t)row * 128u))[lane];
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
        s_iq_q[b][h][lane] = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
        if (lane == 0) {
            s_iq_s[b][h] = ok ? (amax * (1.0f / 127.0f) * rsqrt128) : 0.0f;
        }
    }
    {
        uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        uint4 *sh4 = (uint4 *)s_hist_u32;
        const int tot_u4 = (SUB_HISTS * PACKED_BINS) >> 2;
        for (int i = tid; i < tot_u4; i += 256) {
            sh4[i] = z4;
        }
    }
    __syncthreads();

    int qw_in_warp = lane >> 3; /* 0..3 */
    int qlane = lane & 7;       /* 0..7 */
    uint32_t qmask = 0xFFu << (qw_in_warp * 8);
    int w_off = qlane << 2;
    int src_qw_lane = ((lane >> 1) & 3) * 8;

    int wstride = gridDim.x * 128;
    int wbase = (blockIdx.x * 8 + warp) * 16;

    if (B == 1) {
        int4 rq0 = *(const int4 *)(&s_iq_q[0][0][w_off]);
        int4 rq1 = *(const int4 *)(&s_iq_q[0][1][w_off]);
        int4 rq2 = *(const int4 *)(&s_iq_q[0][2][w_off]);
        int4 rq3 = *(const int4 *)(&s_iq_q[0][3][w_off]);
        float qs0 = s_iq_s[0][0], qs1 = s_iq_s[0][1], qs2 = s_iq_s[0][2], qs3 = s_iq_s[0][3];

        for (; wbase + 16 <= min_active; wbase += wstride) {
            float ks_lane = (lane < 16) ? __ldcs(pooled_k_s + wbase + lane) : 0.0f;
            float ks0 = __shfl_sync(0xFFFFFFFFu, ks_lane, qw_in_warp * 4 + 0);
            float ks1 = __shfl_sync(0xFFFFFFFFu, ks_lane, qw_in_warp * 4 + 1);
            float ks2 = __shfl_sync(0xFFFFFFFFu, ks_lane, qw_in_warp * 4 + 2);
            float ks3 = __shfl_sync(0xFFFFFFFFu, ks_lane, qw_in_warp * 4 + 3);
            int b0 = wbase + qw_in_warp * 4;

            int4 kv0 = __ldcs(((const int4 *)(pooled_k_q + (size_t)(b0 + 0) * 128u)) + qlane);
            int4 kv1 = __ldcs(((const int4 *)(pooled_k_q + (size_t)(b0 + 1) * 128u)) + qlane);
            float sc0 = mtp_eval_idx_dp4a(kv0, ks0, rq0, rq1, rq2, rq3, qs0, qs1, qs2, qs3, qmask);
            float sc1 = mtp_eval_idx_dp4a(kv1, ks1, rq0, rq1, rq2, rq3, qs0, qs1, qs2, qs3, qmask);
            uint32_t pair01 = (qw_nonneg_f32_to_key(sc0) >> 16) | ((qw_nonneg_f32_to_key(sc1) >> 16) << 16);

            int4 kv2 = __ldcs(((const int4 *)(pooled_k_q + (size_t)(b0 + 2) * 128u)) + qlane);
            int4 kv3 = __ldcs(((const int4 *)(pooled_k_q + (size_t)(b0 + 3) * 128u)) + qlane);
            float sc2 = mtp_eval_idx_dp4a(kv2, ks2, rq0, rq1, rq2, rq3, qs0, qs1, qs2, qs3, qmask);
            float sc3 = mtp_eval_idx_dp4a(kv3, ks3, rq0, rq1, rq2, rq3, qs0, qs1, qs2, qs3, qmask);
            uint32_t pair23 = (qw_nonneg_f32_to_key(sc2) >> 16) | ((qw_nonneg_f32_to_key(sc3) >> 16) << 16);

            mtp_idx_emit16_u16_hist<BIN_SHIFT>(pair01, pair23, (uint16_t *)scores_batch, wbase,
                                               s_hist_u32[warp & 1], lane, src_qw_lane);
        }
    } else {
        /* B=2..8: Load 4 pooled_k_q blocks ONCE, reuse s_iq_q[b] across all 4 blocks (<=64 regs -> 4 CTAs/SM!). */
        for (; wbase + 16 <= min_active; wbase += wstride) {
            float ks_lane = (lane < 16) ? __ldcs(pooled_k_s + wbase + lane) : 0.0f;
            float ks0 = __shfl_sync(0xFFFFFFFFu, ks_lane, qw_in_warp * 4 + 0);
            float ks1 = __shfl_sync(0xFFFFFFFFu, ks_lane, qw_in_warp * 4 + 1);
            float ks2 = __shfl_sync(0xFFFFFFFFu, ks_lane, qw_in_warp * 4 + 2);
            float ks3 = __shfl_sync(0xFFFFFFFFu, ks_lane, qw_in_warp * 4 + 3);
            int b0 = wbase + qw_in_warp * 4;

            int4 kv0 = __ldcs(((const int4 *)(pooled_k_q + (size_t)(b0 + 0) * 128u)) + qlane);
            int4 kv1 = __ldcs(((const int4 *)(pooled_k_q + (size_t)(b0 + 1) * 128u)) + qlane);
            int4 kv2 = __ldcs(((const int4 *)(pooled_k_q + (size_t)(b0 + 2) * 128u)) + qlane);
            int4 kv3 = __ldcs(((const int4 *)(pooled_k_q + (size_t)(b0 + 3) * 128u)) + qlane);

            #pragma unroll 1
            for (int b = 0; b < B; b++) {
                if (s_num_comp[b] <= QW_QSA_BUDGET_BLOCKS) continue;
                int4 q0 = *(const int4 *)(&s_iq_q[b][0][w_off]);
                int4 q1 = *(const int4 *)(&s_iq_q[b][1][w_off]);
                int4 q2 = *(const int4 *)(&s_iq_q[b][2][w_off]);
                int4 q3 = *(const int4 *)(&s_iq_q[b][3][w_off]);
                float qs0 = s_iq_s[b][0], qs1 = s_iq_s[b][1], qs2 = s_iq_s[b][2], qs3 = s_iq_s[b][3];

                float sc0 = mtp_eval_idx_dp4a(kv0, ks0, q0, q1, q2, q3, qs0, qs1, qs2, qs3, qmask);
                float sc1 = mtp_eval_idx_dp4a(kv1, ks1, q0, q1, q2, q3, qs0, qs1, qs2, qs3, qmask);
                uint32_t pair01 = (qw_nonneg_f32_to_key(sc0) >> 16) | ((qw_nonneg_f32_to_key(sc1) >> 16) << 16);

                float sc2 = mtp_eval_idx_dp4a(kv2, ks2, q0, q1, q2, q3, qs0, qs1, qs2, qs3, qmask);
                float sc3 = mtp_eval_idx_dp4a(kv3, ks3, q0, q1, q2, q3, qs0, qs1, qs2, qs3, qmask);
                uint32_t pair23 = (qw_nonneg_f32_to_key(sc2) >> 16) | ((qw_nonneg_f32_to_key(sc3) >> 16) << 16);

                uint16_t *scores_u16 = (uint16_t *)(scores_batch + (size_t)b * (size_t)max_blocks);
                mtp_idx_emit16_u16_hist<BIN_SHIFT>(pair01, pair23, scores_u16, wbase,
                                                   s_hist_u32[b], lane, src_qw_lane);
            }
        }
    }

    /* Boundary tail tiles (at most 1-2 iterations across the entire grid; minimal register footprint). */
    for (; wbase < max_comp; wbase += wstride) {
        int b0 = wbase + qw_in_warp * 4;
        #pragma unroll 1
        for (int t = 0; t < 4; t++) {
            int blk_t = b0 + t;
            if (blk_t >= max_comp) continue;
            int4 kv = __ldcs(((const int4 *)(pooled_k_q + (size_t)blk_t * 128u)) + qlane);
            float ks = (qlane == 0) ? __ldcs(pooled_k_s + blk_t) : 0.0f;
            #pragma unroll 1
            for (int b = 0; b < B; b++) {
                int nc_b = s_num_comp[b];
                if (nc_b <= QW_QSA_BUDGET_BLOCKS || blk_t >= nc_b) continue;
                int4 q0 = *(const int4 *)(&s_iq_q[b][0][w_off]);
                int4 q1 = *(const int4 *)(&s_iq_q[b][1][w_off]);
                int4 q2 = *(const int4 *)(&s_iq_q[b][2][w_off]);
                int4 q3 = *(const int4 *)(&s_iq_q[b][3][w_off]);
                float sc = mtp_eval_idx_dp4a(kv, ks, q0, q1, q2, q3,
                                             s_iq_s[b][0], s_iq_s[b][1], s_iq_s[b][2], s_iq_s[b][3], qmask);
                if (qlane == 0) {
                    uint32_t u16 = qw_nonneg_f32_to_key(sc) >> 16;
                    ((uint16_t *)(scores_batch + (size_t)b * (size_t)max_blocks))[blk_t] = (uint16_t)u16;
                    uint32_t bin = u16 >> BIN_SHIFT;
                    if (bin != 0u) {
                        uint32_t *sh = s_hist_u32[(B == 1) ? (warp & 1) : b];
                        atomicAdd(&sh[bin >> 1], (bin & 1u) ? 0x00010000u : 1u);
                    }
                }
            }
        }
    }
    __syncthreads();

    if (B == 1) {
        uint32_t *gh = idx_hist_batch;
        #pragma unroll
        for (int i = tid; i < PACKED_BINS; i += 256) {
            uint32_t p0 = s_hist_u32[0][i];
            uint32_t p1 = s_hist_u32[1][i];
            uint32_t c_lo = (p0 & 0xFFFFu) + (p1 & 0xFFFFu);
            uint32_t c_hi = (p0 >> 16) + (p1 >> 16);
            if (c_lo > 0u) atomicAdd(&gh[i * 2], c_lo);
            if (c_hi > 0u) atomicAdd(&gh[i * 2 + 1], c_hi);
        }
    } else {
        #pragma unroll
        for (int b = 0; b < B; b++) {
            if (s_num_comp[b] <= QW_QSA_BUDGET_BLOCKS) continue;
            uint32_t *gh = idx_hist_batch + (size_t)b * 2048u;
            for (int i = tid; i < PACKED_BINS; i += 256) {
                uint32_t pair = s_hist_u32[b][i];
                uint32_t c_lo = pair & 0xFFFFu;
                uint32_t c_hi = pair >> 16;
                if (c_lo > 0u) atomicAdd(&gh[i * 2], c_lo);
                if (c_hi > 0u) atomicAdd(&gh[i * 2 + 1], c_hi);
            }
        }
    }
}

/*
 * Wave 2 batched compaction: vectorized uint4 L2 scan over uint16_t scores with warp-skip!
 * idx_meta[0..B-1] holds strict_wr[b], idx_meta[B..2*B-1] holds eq_cnt[b]; strict winners stage in topk_out[b, 0..511].
 */
template <int B>
__global__ void mtp_idx_compact_batch_kernel(
    const float * __restrict__ scores_batch,
    const int * __restrict__ d_pos_vec,
    int max_blocks,
    const uint32_t * __restrict__ idx_hist_batch,
    uint32_t * __restrict__ idx_meta,
    int32_t * __restrict__ idx_eq_blk,
    uint32_t * __restrict__ idx_eq_key,
    int32_t * __restrict__ topk_out_batch
) {
    enum {
        HIST_BINS = (B <= 4) ? 2048 : 1024,
        BIN_SHIFT = (B <= 4) ? 4 : 5
    };

    int b_tok = blockIdx.y;
    int num_complete = (d_pos_vec[b_tok] + 1) >> 2;
    if (num_complete <= QW_QSA_BUDGET_BLOCKS) return;

    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_win;
    int tid = threadIdx.x;
    int lane = tid & 31;
    uint32_t win_bin = mtp_find_win_bin<HIST_BINS>(idx_hist_batch + (size_t)b_tok * 2048u, tid, s_wsum, &s_win);
    uint32_t win_u16_lo = win_bin << BIN_SHIFT;

    const uint32_t eq_cap_b = (uint32_t)(MTP_QIDX_EQ_CAP / B);
    const uint16_t *scores_u16 = (const uint16_t *)(scores_batch + (size_t)b_tok * (size_t)max_blocks);
    int32_t *strict_dst = topk_out_batch + (size_t)b_tok * (size_t)QW_QSA_TOPK_LEN;
    int32_t *eq_blk = idx_eq_blk + (size_t)b_tok * (size_t)eq_cap_b;
    uint32_t *eq_key = idx_eq_key + (size_t)b_tok * (size_t)eq_cap_b;

    int gtid = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;
    int aligned16 = (((uintptr_t)scores_u16 & 15u) == 0u);

    if (aligned16) {
        int n_u4 = num_complete >> 3;
        int n_u4_aligned = ((n_u4 + 31) >> 5) << 5;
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

            int base_blk = blk8 << 3;
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                uint32_t uj = us[j];
                uint32_t bin = uj >> BIN_SHIFT;
                int is_strict = valid8 && (bin > win_bin);
                int is_eq = valid8 && (bin == win_bin);

                uint32_t smask = __ballot_sync(0xFFFFFFFFu, is_strict);
                if (smask != 0u) {
                    int leader = __ffs(smask) - 1;
                    uint32_t base_slot = 0u;
                    if (lane == leader) base_slot = atomicAdd(&idx_meta[b_tok], (uint32_t)__popc(smask));
                    base_slot = __shfl_sync(0xFFFFFFFFu, base_slot, leader);
                    if (is_strict) {
                        uint32_t slot = base_slot + (uint32_t)__popc(smask & ((1u << lane) - 1u));
                        if (slot < (uint32_t)QW_QSA_BUDGET_BLOCKS) strict_dst[slot] = base_blk + j;
                    }
                }

                uint32_t emask = __ballot_sync(0xFFFFFFFFu, is_eq);
                if (emask != 0u) {
                    int leader = __ffs(emask) - 1;
                    uint32_t base_slot = 0u;
                    if (lane == leader) base_slot = atomicAdd(&idx_meta[B + b_tok], (uint32_t)__popc(emask));
                    base_slot = __shfl_sync(0xFFFFFFFFu, base_slot, leader);
                    if (is_eq) {
                        uint32_t slot = base_slot + (uint32_t)__popc(emask & ((1u << lane) - 1u));
                        if (slot < eq_cap_b) {
                            eq_blk[slot] = base_blk + j;
                            eq_key[slot] = uj;
                        }
                    }
                }
            }
        }
        int tail_base = n_u4 << 3;
        if (blockIdx.x == 0 && tid < 32 && tail_base < num_complete) {
            int blk = tail_base + lane;
            int valid = (blk < num_complete);
            uint32_t u = valid ? (uint32_t)scores_u16[blk] : 0u;
            uint32_t bin = u >> BIN_SHIFT;
            int is_strict = valid && (bin > win_bin);
            int is_eq = valid && (bin == win_bin);

            uint32_t smask = __ballot_sync(0xFFFFFFFFu, is_strict);
            if (smask != 0u) {
                int leader = __ffs(smask) - 1;
                uint32_t base_slot = 0u;
                if (lane == leader) base_slot = atomicAdd(&idx_meta[b_tok], (uint32_t)__popc(smask));
                base_slot = __shfl_sync(0xFFFFFFFFu, base_slot, leader);
                if (is_strict) {
                    uint32_t slot = base_slot + (uint32_t)__popc(smask & ((1u << lane) - 1u));
                    if (slot < (uint32_t)QW_QSA_BUDGET_BLOCKS) strict_dst[slot] = blk;
                }
            }
            uint32_t emask = __ballot_sync(0xFFFFFFFFu, is_eq);
            if (emask != 0u) {
                int leader = __ffs(emask) - 1;
                uint32_t base_slot = 0u;
                if (lane == leader) base_slot = atomicAdd(&idx_meta[B + b_tok], (uint32_t)__popc(emask));
                base_slot = __shfl_sync(0xFFFFFFFFu, base_slot, leader);
                if (is_eq) {
                    uint32_t slot = base_slot + (uint32_t)__popc(emask & ((1u << lane) - 1u));
                    if (slot < eq_cap_b) {
                        eq_blk[slot] = blk;
                        eq_key[slot] = u;
                    }
                }
            }
        }
    } else {
        int n_aligned = ((num_complete + 31) >> 5) << 5;
        for (int blk = gtid; blk < n_aligned; blk += stride) {
            int valid = (blk < num_complete);
            uint32_t u = valid ? (uint32_t)scores_u16[blk] : 0u;
            uint32_t bin = u >> BIN_SHIFT;
            int is_strict = valid && (bin > win_bin);
            int is_eq = valid && (bin == win_bin);

            uint32_t smask = __ballot_sync(0xFFFFFFFFu, is_strict);
            if (smask != 0u) {
                int leader = __ffs(smask) - 1;
                uint32_t base_slot = 0u;
                if (lane == leader) base_slot = atomicAdd(&idx_meta[b_tok], (uint32_t)__popc(smask));
                base_slot = __shfl_sync(0xFFFFFFFFu, base_slot, leader);
                if (is_strict) {
                    uint32_t slot = base_slot + (uint32_t)__popc(smask & ((1u << lane) - 1u));
                    if (slot < (uint32_t)QW_QSA_BUDGET_BLOCKS) strict_dst[slot] = blk;
                }
            }
            uint32_t emask = __ballot_sync(0xFFFFFFFFu, is_eq);
            if (emask != 0u) {
                int leader = __ffs(emask) - 1;
                uint32_t base_slot = 0u;
                if (lane == leader) base_slot = atomicAdd(&idx_meta[B + b_tok], (uint32_t)__popc(emask));
                base_slot = __shfl_sync(0xFFFFFFFFu, base_slot, leader);
                if (is_eq) {
                    uint32_t slot = base_slot + (uint32_t)__popc(emask & ((1u << lane) - 1u));
                    if (slot < eq_cap_b) {
                        eq_blk[slot] = blk;
                        eq_key[slot] = u;
                    }
                }
            }
        }
    }
}

static void mtp_qsa_configure_smem_carveout_once(void) {
    static int configured = 0;
    if (configured) return;
    configured = 1;
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    (void)cudaThreadExchangeStreamCaptureMode(&mode);
    cudaFuncSetAttribute(indexer_score_hist11_i8_batch_kernel<3>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(indexer_score_hist11_i8_batch_kernel<4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(indexer_score_hist11_i8_batch_kernel<5>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(indexer_score_hist11_i8_batch_kernel<6>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(indexer_score_hist11_i8_batch_kernel<7>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(indexer_score_hist11_i8_batch_kernel<8>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaThreadExchangeStreamCaptureMode(&mode);
}

namespace qw_mtp_detail {

cudaError_t launch_idx_score_and_compact(
    const uint16_t *iq_batch,
    const int8_t *pooled_k_q,
    const float *pooled_k_s,
    const int *d_pos_vec,
    int max_blocks,
    float *scores_buf,
    uint32_t *idx_hist_batch,
    uint32_t *idx_meta,
    int32_t *idx_eq_blk,
    uint32_t *idx_eq_key,
    int32_t *topk_indices_out,
    int B,
    cudaStream_t stream
) {
    if (B >= 3) mtp_qsa_configure_smem_carveout_once();
    cudaError_t err;
    dim3 cgrid(164, B);
    switch (B) {
        case 1:
            indexer_score_hist11_i8_batch_kernel<1><<<328, 256, 0, stream>>>(iq_batch, pooled_k_q, pooled_k_s, d_pos_vec, max_blocks, scores_buf, idx_hist_batch, idx_meta);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            mtp_idx_compact_batch_kernel<1><<<cgrid, 256, 0, stream>>>(scores_buf, d_pos_vec, max_blocks, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out);
            break;
        case 2:
            indexer_score_hist11_i8_batch_kernel<2><<<328, 256, 0, stream>>>(iq_batch, pooled_k_q, pooled_k_s, d_pos_vec, max_blocks, scores_buf, idx_hist_batch, idx_meta);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            mtp_idx_compact_batch_kernel<2><<<cgrid, 256, 0, stream>>>(scores_buf, d_pos_vec, max_blocks, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out);
            break;
        case 3:
            indexer_score_hist11_i8_batch_kernel<3><<<328, 256, 0, stream>>>(iq_batch, pooled_k_q, pooled_k_s, d_pos_vec, max_blocks, scores_buf, idx_hist_batch, idx_meta);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            mtp_idx_compact_batch_kernel<3><<<cgrid, 256, 0, stream>>>(scores_buf, d_pos_vec, max_blocks, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out);
            break;
        case 4:
            indexer_score_hist11_i8_batch_kernel<4><<<328, 256, 0, stream>>>(iq_batch, pooled_k_q, pooled_k_s, d_pos_vec, max_blocks, scores_buf, idx_hist_batch, idx_meta);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            mtp_idx_compact_batch_kernel<4><<<cgrid, 256, 0, stream>>>(scores_buf, d_pos_vec, max_blocks, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out);
            break;
        case 5:
            indexer_score_hist11_i8_batch_kernel<5><<<328, 256, 0, stream>>>(iq_batch, pooled_k_q, pooled_k_s, d_pos_vec, max_blocks, scores_buf, idx_hist_batch, idx_meta);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            mtp_idx_compact_batch_kernel<5><<<cgrid, 256, 0, stream>>>(scores_buf, d_pos_vec, max_blocks, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out);
            break;
        case 6:
            indexer_score_hist11_i8_batch_kernel<6><<<328, 256, 0, stream>>>(iq_batch, pooled_k_q, pooled_k_s, d_pos_vec, max_blocks, scores_buf, idx_hist_batch, idx_meta);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            mtp_idx_compact_batch_kernel<6><<<cgrid, 256, 0, stream>>>(scores_buf, d_pos_vec, max_blocks, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out);
            break;
        case 7:
            indexer_score_hist11_i8_batch_kernel<7><<<328, 256, 0, stream>>>(iq_batch, pooled_k_q, pooled_k_s, d_pos_vec, max_blocks, scores_buf, idx_hist_batch, idx_meta);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            mtp_idx_compact_batch_kernel<7><<<cgrid, 256, 0, stream>>>(scores_buf, d_pos_vec, max_blocks, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out);
            break;
        case 8:
            indexer_score_hist11_i8_batch_kernel<8><<<328, 256, 0, stream>>>(iq_batch, pooled_k_q, pooled_k_s, d_pos_vec, max_blocks, scores_buf, idx_hist_batch, idx_meta);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            mtp_idx_compact_batch_kernel<8><<<cgrid, 256, 0, stream>>>(scores_buf, d_pos_vec, max_blocks, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out);
            break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

} /* namespace qw_mtp_detail */
