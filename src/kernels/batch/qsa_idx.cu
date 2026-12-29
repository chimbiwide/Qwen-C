#include "batch_internal.cuh"

__device__ __forceinline__ uint32_t bd_find_win_bin_2048(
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

__device__ __forceinline__ float bd_eval_idx_dp4a(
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
 * Wave 2 Stage 1: Per-sequence paged 1M INT8xINT8 __dp4a indexer (K_TILE=4, coalesced blk_table & pooled_k_s,
 * coalesced 32B uint16_t scores_u16, warp __match_any_sync + 2 privatized sub-histograms = 8.5 KB smem).
 */
__global__ void bd_idx_score_hist11_kernel(
    const uint16_t * __restrict__ iq_batch,
    const int8_t * __restrict__ pooled_k_q,
    const float * __restrict__ pooled_k_s,
    const int * __restrict__ d_pos,
    const int32_t *const * __restrict__ d_blk_tables,
    int max_blocks,
    float * __restrict__ scores_batch,
    uint32_t * __restrict__ idx_hist_batch,
    uint32_t * __restrict__ idx_meta
) {
    int tid = threadIdx.x; /* 0..255 */
    if (blockIdx.x == 0 && blockIdx.y == 0 && tid < 16) {
        idx_meta[tid] = 0u;
    }

    int b_seq = blockIdx.y;
    int pos = d_pos[b_seq];
    int num_comp = (pos + 1) >> 2;
    if (num_comp <= QW_QSA_BUDGET_BLOCKS) return;

    __shared__ __align__(16) uint32_t s_iq_q[4][32];
    __shared__ float s_iq_s[4];
    __shared__ __align__(16) uint32_t s_hist_u32[2][1024]; /* 8 KB */

    int warp = tid >> 5;
    int lane = tid & 31;
    const uint16_t *iq = iq_batch + (size_t)b_seq * 512u;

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
    uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    ((uint4 *)s_hist_u32)[tid] = z4;
    ((uint4 *)s_hist_u32)[tid + 256] = z4;
    __syncthreads();

    int qw_in_warp = lane >> 3; /* 0..3 */
    int qlane = lane & 7;       /* 0..7 */
    uint32_t qmask = 0xFFu << (qw_in_warp * 8);
    int w_off = qlane << 2;

    int4 rq0 = *(const int4 *)(&s_iq_q[0][w_off]);
    int4 rq1 = *(const int4 *)(&s_iq_q[1][w_off]);
    int4 rq2 = *(const int4 *)(&s_iq_q[2][w_off]);
    int4 rq3 = *(const int4 *)(&s_iq_q[3][w_off]);
    float qs0 = s_iq_s[0], qs1 = s_iq_s[1], qs2 = s_iq_s[2], qs3 = s_iq_s[3];

    const int32_t *bt = d_blk_tables[b_seq];
    uint16_t *scores_u16 = (uint16_t *)(scores_batch + (size_t)b_seq * (size_t)max_blocks);
    uint32_t *s_hist = s_hist_u32[warp & 1];
    int wstride = gridDim.x * 128;
    int wbase = (blockIdx.x * 8 + warp) * 16;
    int src_qw_lane = ((lane >> 1) & 3) * 8;

    for (; wbase + 16 <= num_comp; wbase += wstride) {
        int pb_lane = (lane < 16) ? ((bt != NULL) ? __ldg(bt + wbase + lane) : (wbase + lane)) : 0;
        float ks_lane = (lane < 16) ? __ldcs(pooled_k_s + pb_lane) : 0.0f;

        int pb0 = __shfl_sync(0xFFFFFFFFu, pb_lane, qw_in_warp * 4 + 0);
        int pb1 = __shfl_sync(0xFFFFFFFFu, pb_lane, qw_in_warp * 4 + 1);
        int pb2 = __shfl_sync(0xFFFFFFFFu, pb_lane, qw_in_warp * 4 + 2);
        int pb3 = __shfl_sync(0xFFFFFFFFu, pb_lane, qw_in_warp * 4 + 3);
        float ks0 = __shfl_sync(0xFFFFFFFFu, ks_lane, qw_in_warp * 4 + 0);
        float ks1 = __shfl_sync(0xFFFFFFFFu, ks_lane, qw_in_warp * 4 + 1);
        float ks2 = __shfl_sync(0xFFFFFFFFu, ks_lane, qw_in_warp * 4 + 2);
        float ks3 = __shfl_sync(0xFFFFFFFFu, ks_lane, qw_in_warp * 4 + 3);

        int4 kv0 = __ldcs(((const int4 *)(pooled_k_q + (size_t)pb0 * 128u)) + qlane);
        int4 kv1 = __ldcs(((const int4 *)(pooled_k_q + (size_t)pb1 * 128u)) + qlane);
        float sc0 = bd_eval_idx_dp4a(kv0, ks0, rq0, rq1, rq2, rq3, qs0, qs1, qs2, qs3, qmask);
        float sc1 = bd_eval_idx_dp4a(kv1, ks1, rq0, rq1, rq2, rq3, qs0, qs1, qs2, qs3, qmask);
        uint32_t pair01 = (qw_nonneg_f32_to_key(sc0) >> 16) | ((qw_nonneg_f32_to_key(sc1) >> 16) << 16);

        int4 kv2 = __ldcs(((const int4 *)(pooled_k_q + (size_t)pb2 * 128u)) + qlane);
        int4 kv3 = __ldcs(((const int4 *)(pooled_k_q + (size_t)pb3 * 128u)) + qlane);
        float sc2 = bd_eval_idx_dp4a(kv2, ks2, rq0, rq1, rq2, rq3, qs0, qs1, qs2, qs3, qmask);
        float sc3 = bd_eval_idx_dp4a(kv3, ks3, rq0, rq1, rq2, rq3, qs0, qs1, qs2, qs3, qmask);
        uint32_t pair23 = (qw_nonneg_f32_to_key(sc2) >> 16) | ((qw_nonneg_f32_to_key(sc3) >> 16) << 16);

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

    if (wbase < num_comp) {
        int rem = num_comp - wbase;
        int pb_lane = (lane < rem) ? ((bt != NULL) ? __ldg(bt + wbase + lane) : (wbase + lane)) : 0;
        float ks_lane = (lane < rem) ? __ldcs(pooled_k_s + pb_lane) : 0.0f;
        uint32_t u[4] = {0u, 0u, 0u, 0u};
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            int lb_t = wbase + qw_in_warp * 4 + t;
            int pb_t = __shfl_sync(0xFFFFFFFFu, pb_lane, qw_in_warp * 4 + t);
            float ks_t = __shfl_sync(0xFFFFFFFFu, ks_lane, qw_in_warp * 4 + t);
            int4 kv = (lb_t < num_comp)
                ? __ldcs(((const int4 *)(pooled_k_q + (size_t)pb_t * 128u)) + qlane)
                : make_int4(0, 0, 0, 0);
            float sc = bd_eval_idx_dp4a(kv, ks_t, rq0, rq1, rq2, rq3, qs0, qs1, qs2, qs3, qmask);
            u[t] = (lb_t < num_comp) ? (qw_nonneg_f32_to_key(sc) >> 16) : 0u;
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

    uint32_t *gh = idx_hist_batch + (size_t)b_seq * 2048u;
    #pragma unroll
    for (int i = tid; i < 1024; i += 256) {
        uint32_t p0 = s_hist_u32[0][i];
        uint32_t p1 = s_hist_u32[1][i];
        uint32_t c_lo = (p0 & 0xFFFFu) + (p1 & 0xFFFFu);
        uint32_t c_hi = (p0 >> 16) + (p1 >> 16);
        if (c_lo > 0u) atomicAdd(&gh[i * 2], c_lo);
        if (c_hi > 0u) atomicAdd(&gh[i * 2 + 1], c_hi);
    }
}

/* Wave 2 Stage 2: Per-sequence vectorized uint4 L2 scan over uint16_t scores with warp-skip compaction. */
__global__ void bd_idx_compact_kernel(
    const float * __restrict__ scores_batch,
    const int * __restrict__ d_pos,
    int max_blocks,
    uint32_t eq_cap_b,
    const uint32_t * __restrict__ idx_hist_batch,
    uint32_t * __restrict__ idx_meta,
    int32_t * __restrict__ idx_eq_blk,
    uint32_t * __restrict__ idx_eq_key,
    int32_t * __restrict__ topk_out_batch
) {
    int b_seq = blockIdx.y;
    int num_complete = (d_pos[b_seq] + 1) >> 2;
    if (num_complete <= QW_QSA_BUDGET_BLOCKS) return;

    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_win;
    int tid = threadIdx.x;
    int lane = tid & 31;
    uint32_t win_bin = bd_find_win_bin_2048(idx_hist_batch + (size_t)b_seq * 2048u, tid, s_wsum, &s_win);
    uint32_t win_u16_lo = win_bin << 4;

    const uint16_t *scores_u16 = (const uint16_t *)(scores_batch + (size_t)b_seq * (size_t)max_blocks);
    int32_t *strict_dst = topk_out_batch + (size_t)b_seq * (size_t)QW_QSA_TOPK_LEN;
    int32_t *eq_blk = idx_eq_blk + (size_t)b_seq * (size_t)eq_cap_b;
    uint32_t *eq_key = idx_eq_key + (size_t)b_seq * (size_t)eq_cap_b;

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

            int base_lb = blk8 << 3;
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
                    if (lane == leader) base_slot = atomicAdd(&idx_meta[b_seq], (uint32_t)__popc(smask));
                    base_slot = __shfl_sync(0xFFFFFFFFu, base_slot, leader);
                    if (is_strict) {
                        uint32_t slot = base_slot + (uint32_t)__popc(smask & ((1u << lane) - 1u));
                        if (slot < (uint32_t)QW_QSA_BUDGET_BLOCKS) strict_dst[slot] = base_lb + j;
                    }
                }

                uint32_t emask = __ballot_sync(0xFFFFFFFFu, is_eq);
                if (emask != 0u) {
                    int leader = __ffs(emask) - 1;
                    uint32_t base_slot = 0u;
                    if (lane == leader) base_slot = atomicAdd(&idx_meta[8 + b_seq], (uint32_t)__popc(emask));
                    base_slot = __shfl_sync(0xFFFFFFFFu, base_slot, leader);
                    if (is_eq) {
                        uint32_t slot = base_slot + (uint32_t)__popc(emask & ((1u << lane) - 1u));
                        if (slot < eq_cap_b) {
                            eq_blk[slot] = base_lb + j;
                            eq_key[slot] = uj;
                        }
                    }
                }
            }
        }
        int tail_base = n_u4 << 3;
        if (blockIdx.x == 0 && tid < 32 && tail_base < num_complete) {
            int lb = tail_base + lane;
            int valid = (lb < num_complete);
            uint32_t u = valid ? (uint32_t)scores_u16[lb] : 0u;
            uint32_t bin = u >> 4;
            int is_strict = valid && (bin > win_bin);
            int is_eq = valid && (bin == win_bin);

            uint32_t smask = __ballot_sync(0xFFFFFFFFu, is_strict);
            if (smask != 0u) {
                int leader = __ffs(smask) - 1;
                uint32_t base_slot = 0u;
                if (lane == leader) base_slot = atomicAdd(&idx_meta[b_seq], (uint32_t)__popc(smask));
                base_slot = __shfl_sync(0xFFFFFFFFu, base_slot, leader);
                if (is_strict) {
                    uint32_t slot = base_slot + (uint32_t)__popc(smask & ((1u << lane) - 1u));
                    if (slot < (uint32_t)QW_QSA_BUDGET_BLOCKS) strict_dst[slot] = lb;
                }
            }
            uint32_t emask = __ballot_sync(0xFFFFFFFFu, is_eq);
            if (emask != 0u) {
                int leader = __ffs(emask) - 1;
                uint32_t base_slot = 0u;
                if (lane == leader) base_slot = atomicAdd(&idx_meta[8 + b_seq], (uint32_t)__popc(emask));
                base_slot = __shfl_sync(0xFFFFFFFFu, base_slot, leader);
                if (is_eq) {
                    uint32_t slot = base_slot + (uint32_t)__popc(emask & ((1u << lane) - 1u));
                    if (slot < eq_cap_b) {
                        eq_blk[slot] = lb;
                        eq_key[slot] = u;
                    }
                }
            }
        }
    } else {
        int n_aligned = ((num_complete + 31) >> 5) << 5;
        for (int lb = gtid; lb < n_aligned; lb += stride) {
            int valid = (lb < num_complete);
            uint32_t u = valid ? (uint32_t)scores_u16[lb] : 0u;
            uint32_t bin = u >> 4;
            int is_strict = valid && (bin > win_bin);
            int is_eq = valid && (bin == win_bin);

            uint32_t smask = __ballot_sync(0xFFFFFFFFu, is_strict);
            if (smask != 0u) {
                int leader = __ffs(smask) - 1;
                uint32_t base_slot = 0u;
                if (lane == leader) base_slot = atomicAdd(&idx_meta[b_seq], (uint32_t)__popc(smask));
                base_slot = __shfl_sync(0xFFFFFFFFu, base_slot, leader);
                if (is_strict) {
                    uint32_t slot = base_slot + (uint32_t)__popc(smask & ((1u << lane) - 1u));
                    if (slot < (uint32_t)QW_QSA_BUDGET_BLOCKS) strict_dst[slot] = lb;
                }
            }
            uint32_t emask = __ballot_sync(0xFFFFFFFFu, is_eq);
            if (emask != 0u) {
                int leader = __ffs(emask) - 1;
                uint32_t base_slot = 0u;
                if (lane == leader) base_slot = atomicAdd(&idx_meta[8 + b_seq], (uint32_t)__popc(emask));
                base_slot = __shfl_sync(0xFFFFFFFFu, base_slot, leader);
                if (is_eq) {
                    uint32_t slot = base_slot + (uint32_t)__popc(emask & ((1u << lane) - 1u));
                    if (slot < eq_cap_b) {
                        eq_blk[slot] = lb;
                        eq_key[slot] = u;
                    }
                }
            }
        }
    }
}

/*
 * Wave 2 Stage 3: 1-pass 16-bin u16 refine + exact FP32 __dp4a tie-recompute (0 topk mismatch!),
 * deterministic lowest-LOGICAL-lb tie-break, ascending logical bitonic sort, then logical->physical translation.
 */
__global__ void bd_idx_finalize_kernel(
    const uint16_t * __restrict__ iq_batch,
    const int8_t * __restrict__ pooled_k_q,
    const float * __restrict__ pooled_k_s,
    const float * __restrict__ scores_batch,
    const int * __restrict__ d_pos,
    const int32_t *const * __restrict__ d_blk_tables,
    int max_blocks,
    uint32_t eq_cap_b,
    uint32_t * __restrict__ idx_hist_batch,
    const uint32_t * __restrict__ idx_meta,
    const int32_t * __restrict__ idx_eq_blk,
    const uint32_t * __restrict__ idx_eq_key,
    int32_t * __restrict__ topk_out_batch
) {
    int b_seq = blockIdx.x;
    int pos = d_pos[b_seq];
    int num_complete = (pos + 1) >> 2;
    const int32_t *bt = d_blk_tables[b_seq];
    int tid = threadIdx.x; /* 0..255 */
    int32_t *topk_out = topk_out_batch + (size_t)b_seq * (size_t)QW_QSA_TOPK_LEN;

    if (num_complete <= QW_QSA_BUDGET_BLOCKS) {
        for (int s = tid; s < 2048; s += 256) {
            int lb = s >> 2;
            if (lb < num_complete) {
                int pb = (bt != NULL) ? bt[lb] : lb;
                topk_out[s] = pb * 4 + (s & 3);
            } else {
                topk_out[s] = -1;
            }
        }
        if (tid < 3) {
            int tp = num_complete * 4 + tid;
            if (tp <= pos) {
                int pb = (bt != NULL) ? bt[num_complete] : num_complete;
                topk_out[2048 + tid] = pb * 4 + tid;
            } else {
                topk_out[2048 + tid] = -1;
            }
        }
        return;
    }

    __shared__ uint32_t s_hist[16];
    __shared__ int32_t s_blocks[QW_QSA_BUDGET_BLOCKS];
    __shared__ int32_t s_cand[1024];
    __shared__ uint64_t s_tie_key[1024];
    __shared__ __align__(16) uint32_t s_iq_q[4][32];
    __shared__ float s_iq_s[4];
    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_win;
    __shared__ uint32_t s_thresh_u16;
    __shared__ uint32_t s_eq_match_cnt;
    __shared__ int s_wr;
    __shared__ int s_warp_cnt[8];
    __shared__ int s_warp_off[8];

    uint32_t *hist_b = idx_hist_batch + (size_t)b_seq * 2048u;
    uint32_t win_bin = bd_find_win_bin_2048(hist_b, tid, s_wsum, &s_win);
    for (int i = tid; i < 2048; i += 256) hist_b[i] = 0u;

    const uint16_t *scores_u16 = (const uint16_t *)(scores_batch + (size_t)b_seq * (size_t)max_blocks);
    const int32_t *eq_blk = idx_eq_blk + (size_t)b_seq * (size_t)eq_cap_b;
    const uint32_t *eq_key = idx_eq_key + (size_t)b_seq * (size_t)eq_cap_b;

    uint32_t strict_cnt = idx_meta[b_seq];
    if (strict_cnt > (uint32_t)QW_QSA_BUDGET_BLOCKS) strict_cnt = (uint32_t)QW_QSA_BUDGET_BLOCKS;
    uint32_t rem_cnt = (uint32_t)QW_QSA_BUDGET_BLOCKS - strict_cnt;
    uint32_t eq_cnt = idx_meta[8 + b_seq];

    for (uint32_t i = (uint32_t)tid; i < strict_cnt; i += 256u) {
        s_blocks[i] = topk_out[i];
    }

    int use_eq_buf = (eq_cnt <= eq_cap_b);
    if (tid < 16) s_hist[tid] = 0u;
    if (tid == 0) {
        s_wr = (int)strict_cnt;
    }
    __syncthreads();

    if (rem_cnt > 0u) {
        if (use_eq_buf) {
            for (uint32_t i = (uint32_t)tid; i < eq_cnt; i += 256u) {
                atomicAdd(&s_hist[eq_key[i] & 0xFu], 1u);
            }
        } else {
            for (int b = tid; b < num_complete; b += 256) {
                uint32_t u = (uint32_t)scores_u16[b];
                if ((u >> 4) == win_bin) atomicAdd(&s_hist[u & 0xFu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int acc = 0, rem = (int)rem_cnt;
            uint32_t chosen = 0u;
            for (int bin = 15; bin >= 0; bin--) {
                int c = (int)s_hist[bin];
                if (acc + c >= rem) { chosen = (uint32_t)bin; break; }
                acc += c;
            }
            s_thresh_u16 = (win_bin << 4) | chosen;
        }
        __syncthreads();

        uint32_t thresh_u16 = s_thresh_u16;
        if (use_eq_buf) {
            for (uint32_t i = (uint32_t)tid; i < eq_cnt; i += 256u) {
                if (eq_key[i] > thresh_u16) {
                    int slot = atomicAdd(&s_wr, 1);
                    if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = eq_blk[i];
                }
            }
        } else {
            for (int b = tid; b < num_complete; b += 256) {
                uint32_t u = (uint32_t)scores_u16[b];
                if ((u >> 4) == win_bin && u > thresh_u16) {
                    int slot = atomicAdd(&s_wr, 1);
                    if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = b;
                }
            }
        }
        __syncthreads();

        if (s_wr < QW_QSA_BUDGET_BLOCKS) {
            int need = QW_QSA_BUDGET_BLOCKS - s_wr;
            int base_slot = s_wr;
            if (tid == 0) s_eq_match_cnt = 0u;
            __syncthreads();

            if (use_eq_buf) {
                for (uint32_t i = (uint32_t)tid; i < eq_cnt; i += 256u) {
                    if (eq_key[i] == thresh_u16) {
                        uint32_t mslot = atomicAdd(&s_eq_match_cnt, 1u);
                        if (mslot < 1024u) s_cand[mslot] = eq_blk[i];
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
                    int warp = tid >> 5;
                    int lane = tid & 31;
                    const uint16_t *iq = iq_batch + (size_t)b_seq * 512u;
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
                        int lb = s_cand[idx];
                        int pb = (bt != NULL) ? bt[lb] : lb;
                        int4 kv = ((const int4 *)(pooled_k_q + (size_t)pb * 128u))[qlane];
                        float ks = (qlane == 0) ? pooled_k_s[pb] : 0.0f;
                        float sc = bd_eval_idx_dp4a(kv, ks, rq0, rq1, rq2, rq3, qs0, qs1, qs2, qs3, qmask);
                        if (qlane == 0) {
                            uint32_t fkey = qw_nonneg_f32_to_key(sc);
                            s_tie_key[idx] = ((uint64_t)fkey << 32) | (uint64_t)(0x7FFFFFFFu - (uint32_t)lb);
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
                int lane = tid & 31, warp = tid >> 5;
                int filled = 0;
                for (int base = 0; base < num_complete && filled < need; base += 256) {
                    int b = base + tid;
                    int match = (b < num_complete && (uint32_t)scores_u16[b] == thresh_u16);
                    if (!__syncthreads_or(match)) continue;
                    uint32_t mask = __ballot_sync(0xFFFFFFFFu, match);
                    int wcnt = __popc(mask);
                    int rank = __popc(mask & ((1u << lane) - 1u));
                    if (lane == 0) s_warp_cnt[warp] = wcnt;
                    __syncthreads();
                    if (tid == 0) {
                        int acc = filled;
                        for (int w = 0; w < 8; w++) { s_warp_off[w] = acc; acc += s_warp_cnt[w]; }
                    }
                    __syncthreads();
                    if (match) {
                        int idx = s_warp_off[warp] + rank;
                        if (idx < need) s_blocks[base_slot + idx] = b;
                    }
                    filled = s_warp_off[7] + s_warp_cnt[7];
                    __syncthreads();
                }
            }
        }
    }

    /* Bitonic sort ascending on LOGICAL block IDs (guarantees 0-ULP identical reduction order vs B=1!). */
    for (int k = 2; k <= QW_QSA_BUDGET_BLOCKS; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int i = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
            int ixj = i | j;
            int32_t a = s_blocks[i], b = s_blocks[ixj];
            int asc = ((i & k) == 0);
            if ((asc && a > b) || (!asc && a < b)) { s_blocks[i] = b; s_blocks[ixj] = a; }
            __syncthreads();
        }
    }

    /* Translate logical block IDs -> physical block IDs in-place in smem, then emit physical token IDs. */
    if (bt != NULL) {
        for (int i = tid; i < QW_QSA_BUDGET_BLOCKS; i += 256) {
            s_blocks[i] = bt[s_blocks[i]];
        }
        __syncthreads();
    }
    for (int s = tid; s < 2048; s += 256) {
        topk_out[s] = s_blocks[s >> 2] * 4 + (s & 3);
    }
    if (tid < 3) {
        int tp = num_complete * 4 + tid;
        if (tp <= pos) {
            int pb = (bt != NULL) ? bt[num_complete] : num_complete;
            topk_out[2048 + tid] = pb * 4 + tid;
        } else {
            topk_out[2048 + tid] = -1;
        }
    }
}

static cudaError_t bd_idx_launch_common(
    const uint16_t *iq_batch, const int8_t *pooled_k_q, const float *pooled_k_s,
    const int *d_pos, const int32_t *const *d_blk_tables, int max_blocks,
    float *scores_buf, uint32_t *idx_hist_batch, uint32_t *idx_meta,
    int32_t *idx_eq_blk, uint32_t *idx_eq_key,
    int32_t *topk_indices_out, int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_BATCH_SPEC_MAX_M || !d_pos || !d_blk_tables || max_blocks <= 0) {
        return cudaErrorInvalidValue;
    }
    cudaError_t err;
    int score_gx = (328 + B - 1) / B;
    dim3 sgrid(score_gx, B);
    bd_idx_score_hist11_kernel<<<sgrid, 256, 0, stream>>>(
        iq_batch, pooled_k_q, pooled_k_s, d_pos, d_blk_tables, max_blocks,
        scores_buf, idx_hist_batch, idx_meta);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    int comp_gx = (164 + B - 1) / B;
    if (comp_gx < 41) comp_gx = 41;
    if (B <= QW_BATCH_MAX && comp_gx < 82) comp_gx = 82;
    uint32_t eq_cap_b = (uint32_t)(BD_QIDX_EQ_CAP / B);
    dim3 cgrid(comp_gx, B);
    bd_idx_compact_kernel<<<cgrid, 256, 0, stream>>>(
        scores_buf, d_pos, max_blocks, eq_cap_b, idx_hist_batch, idx_meta,
        idx_eq_blk, idx_eq_key, topk_indices_out);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    bd_idx_finalize_kernel<<<B, 256, 0, stream>>>(
        iq_batch, pooled_k_q, pooled_k_s, scores_buf, d_pos, d_blk_tables,
        max_blocks, eq_cap_b, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_qsa_indexer_score_and_topk_i8(
    const uint16_t *iq_batch, const int8_t *pooled_k_q, const float *pooled_k_s,
    const qw_batch_step_desc *d_desc, int max_blocks,
    float *scores_buf, uint32_t *idx_hist_batch, uint32_t *idx_meta,
    int32_t *idx_eq_blk, uint32_t *idx_eq_key,
    int32_t *topk_indices_out, int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_BATCH_MAX || !d_desc) return cudaErrorInvalidValue;
    const int *d_pos = (const int *)((const char *)d_desc + offsetof(qw_batch_step_desc, pos));
    const int32_t *const *d_bt =
        (const int32_t *const *)((const char *)d_desc + offsetof(qw_batch_step_desc, blk_table));
    return bd_idx_launch_common(
        iq_batch, pooled_k_q, pooled_k_s, d_pos, d_bt, max_blocks,
        scores_buf, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out, B, stream);
}

extern "C" cudaError_t qw_batch_spec_qsa_indexer_score_and_topk_i8(
    const uint16_t *iq_batch, const int8_t *pooled_k_q, const float *pooled_k_s,
    const qw_batch_spec_desc *d_desc, int max_blocks,
    float *scores_buf, uint32_t *idx_hist_batch, uint32_t *idx_meta,
    int32_t *idx_eq_blk, uint32_t *idx_eq_key,
    int32_t *topk_indices_out, int M, cudaStream_t stream
) {
    if (M <= 0 || M > QW_BATCH_SPEC_MAX_M || !d_desc) return cudaErrorInvalidValue;
    const int *d_pos = (const int *)((const char *)d_desc + offsetof(qw_batch_spec_desc, tok_pos));
    const int32_t *const *d_bt =
        (const int32_t *const *)((const char *)d_desc + offsetof(qw_batch_spec_desc, tok_blk_table));
    return bd_idx_launch_common(
        iq_batch, pooled_k_q, pooled_k_s, d_pos, d_bt, max_blocks,
        scores_buf, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out, M, stream);
}
