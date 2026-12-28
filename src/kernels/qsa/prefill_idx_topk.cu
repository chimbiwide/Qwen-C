#include "qsa_internal.cuh"

/* ======================= SINGLE-CTA BATCHED TOP-512 SELECTORS ======================= */

/* Stage 2b: Single-pass vectorized uint4 exact top-512 selection on 16-bit ordered keys! */
__global__ void qpf_idx_select_batch_u16_kernel(
    const uint16_t * __restrict__ scores_u16,
    uint32_t * __restrict__ hist_batch,
    const int32_t * __restrict__ d_blk_table,
    int sub_start_pos,
    int sub_n,
    int score_stride_u16,
    int32_t * __restrict__ topk_out
) {
    int sub_t = blockIdx.x;
    if (sub_t >= sub_n) return;
    int tid = threadIdx.x; /* 0..255 */

    int pos = sub_start_pos + sub_t;
    int num_comp = (pos + 1) >> 2;
    int32_t *out = topk_out + (size_t)sub_t * (size_t)QW_QSA_TOPK_LEN;

    if (num_comp <= QW_QSA_BUDGET_BLOCKS) {
        for (int s = tid; s < 2048; s += 256) {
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
        return;
    }

    __shared__ int32_t s_blocks[QW_QSA_BUDGET_BLOCKS];
    __shared__ int32_t s_eq_blk[QPF_EQ_SMEM_CAP];   /* 16 KB */
    __shared__ uint16_t s_eq_key[QPF_EQ_SMEM_CAP];  /*  8 KB */
    __shared__ int32_t s_tie_blk[QPF_EQ_SMEM_CAP];  /* 16 KB (in-smem deterministic lowest-ID tie sort) */
    __shared__ uint32_t s_sub_hist[16];
    __shared__ uint32_t s_win_bin;
    __shared__ uint32_t s_win_cnt;
    __shared__ uint32_t s_eq_wr;
    __shared__ uint32_t s_tie_cnt;
    __shared__ uint32_t s_thresh;
    __shared__ int s_rem;
    __shared__ int s_out_cnt;
    __shared__ int s_warp_cnt[8];
    __shared__ int s_warp_off[8];

    uint32_t *h11 = hist_batch + (size_t)sub_t * 2048u;
    __shared__ uint32_t s_wsum[8];
    {
        int warp = tid >> 5;
        int lane = tid & 31;
        uint32_t wsum = 0u;
        int base_bin = 2047 - warp * 256;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            int b = base_bin - k * 32 - lane;
            wsum += (b > 0) ? h11[b] : 0u;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, off);
        if (lane == 0) s_wsum[warp] = wsum;
    }
    if (tid < 16) s_sub_hist[tid] = 0u;
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0u;
        uint32_t win = 0u;
        uint32_t wcnt = 0u;
        int target_w = -1;
        for (int w = 0; w < 8; w++) {
            if (acc + s_wsum[w] >= (uint32_t)QW_QSA_BUDGET_BLOCKS) {
                target_w = w;
                break;
            }
            acc += s_wsum[w];
        }
        if (target_w >= 0) {
            int start_b = 2047 - target_w * 256;
            int end_b = start_b - 255;
            if (end_b < 1) end_b = 1;
            for (int bin = start_b; bin >= end_b; bin--) {
                uint32_t c = h11[bin];
                if (acc + c >= (uint32_t)QW_QSA_BUDGET_BLOCKS) {
                    win = (uint32_t)bin;
                    wcnt = c;
                    break;
                }
                acc += c;
            }
        } else {
            win = 0u;
            wcnt = (uint32_t)num_comp - acc;
        }
        s_win_bin = win;
        s_win_cnt = wcnt;
        s_rem = QW_QSA_BUDGET_BLOCKS - (int)acc;
        s_out_cnt = 0;
        s_eq_wr = 0u;
        s_tie_cnt = 0u;
    }
    __syncthreads();

    /* Clear hist_batch slice for next sub-batch. */
    #pragma unroll
    for (int i = tid; i < 2048; i += 256) h11[i] = 0u;

    const uint16_t *sc = scores_u16 + (size_t)sub_t * (size_t)score_stride_u16;
    const uint4 *sc_v = (const uint4 *)sc;
    uint32_t win_bin = s_win_bin;
    int use_compact = (s_win_cnt <= (uint32_t)QPF_EQ_SMEM_CAP);

    /* Single vectorized uint4 scan: collect strict winners (> win_bin), build 16-bin sub-hist, and compact win_bin. */
    int num_vec = num_comp >> 3;
    for (int iv = tid; iv < num_vec; iv += 256) {
        uint4 v = __ldcs(sc_v + iv);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        int base_b = iv << 3;
        #pragma unroll
        for (int q = 0; q < 4; q++) {
            uint32_t k0 = w[q] & 0xFFFFu;
            uint32_t b0 = k0 >> 4;
            if (b0 > win_bin) {
                int slot = atomicAdd(&s_out_cnt, 1);
                if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = base_b + q * 2;
            } else if (b0 == win_bin) {
                atomicAdd(&s_sub_hist[k0 & 15u], 1u);
                if (use_compact) {
                    uint32_t es = atomicAdd(&s_eq_wr, 1u);
                    if (es < (uint32_t)QPF_EQ_SMEM_CAP) {
                        s_eq_blk[es] = base_b + q * 2;
                        s_eq_key[es] = (uint16_t)k0;
                    }
                }
            }
            uint32_t k1 = w[q] >> 16;
            uint32_t b1 = k1 >> 4;
            if (b1 > win_bin) {
                int slot = atomicAdd(&s_out_cnt, 1);
                if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = base_b + q * 2 + 1;
            } else if (b1 == win_bin) {
                atomicAdd(&s_sub_hist[k1 & 15u], 1u);
                if (use_compact) {
                    uint32_t es = atomicAdd(&s_eq_wr, 1u);
                    if (es < (uint32_t)QPF_EQ_SMEM_CAP) {
                        s_eq_blk[es] = base_b + q * 2 + 1;
                        s_eq_key[es] = (uint16_t)k1;
                    }
                }
            }
        }
    }
    if (tid < 8) {
        int b = (num_vec << 3) + tid;
        if (b < num_comp) {
            uint32_t k = sc[b];
            uint32_t bin = k >> 4;
            if (bin > win_bin) {
                int slot = atomicAdd(&s_out_cnt, 1);
                if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = b;
            } else if (bin == win_bin) {
                atomicAdd(&s_sub_hist[k & 15u], 1u);
                if (use_compact) {
                    uint32_t es = atomicAdd(&s_eq_wr, 1u);
                    if (es < (uint32_t)QPF_EQ_SMEM_CAP) {
                        s_eq_blk[es] = b;
                        s_eq_key[es] = (uint16_t)k;
                    }
                }
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        if (s_out_cnt > QW_QSA_BUDGET_BLOCKS) s_out_cnt = QW_QSA_BUDGET_BLOCKS;
        s_rem = QW_QSA_BUDGET_BLOCKS - s_out_cnt;
        uint32_t acc = 0u;
        uint32_t sub_win = 0u;
        for (int sb = 15; sb >= 0; sb--) {
            uint32_t c = s_sub_hist[sb];
            if (acc + c >= (uint32_t)s_rem) {
                sub_win = (uint32_t)sb;
                break;
            }
            acc += c;
        }
        s_thresh = (win_bin << 4) | sub_win;
    }
    __syncthreads();

    if (s_rem > 0) {
        uint32_t thresh = s_thresh;
        int eq_n = (int)s_eq_wr;
        if (eq_n > QPF_EQ_SMEM_CAP) use_compact = 0;

        if (use_compact) {
            /* Zero extra global scans: resolve BOTH (> thresh) AND deterministic lowest-ID (== thresh) in smem! */
            for (int i = tid; i < eq_n; i += 256) {
                uint32_t k = s_eq_key[i];
                if (k > thresh) {
                    int slot = atomicAdd(&s_out_cnt, 1);
                    if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = s_eq_blk[i];
                } else if (k == thresh) {
                    uint32_t ts = atomicAdd(&s_tie_cnt, 1u);
                    if (ts < (uint32_t)QPF_EQ_SMEM_CAP) s_tie_blk[ts] = s_eq_blk[i];
                }
            }
            __syncthreads();

            int need = QW_QSA_BUDGET_BLOCKS - s_out_cnt;
            int tn = (int)s_tie_cnt;
            if (tn > QPF_EQ_SMEM_CAP) tn = QPF_EQ_SMEM_CAP;
            if (need > 0 && tn > 0) {
                if (tn > need) {
                    /* Pad to power-of-2 <= QPF_EQ_SMEM_CAP and bitonic-sort ascending for lowest-ID ties. */
                    int p2 = 1;
                    while (p2 < tn) p2 <<= 1;
                    for (int i = tn + tid; i < p2; i += 256) s_tie_blk[i] = 0x7FFFFFFF;
                    __syncthreads();
                    int half = p2 >> 1;
                    for (int k = 2; k <= p2; k <<= 1) {
                        for (int j = k >> 1; j > 0; j >>= 1) {
                            for (int idx = tid; idx < half; idx += 256) {
                                int i = ((idx & ~(j - 1)) << 1) | (idx & (j - 1));
                                int ixj = i | j;
                                int32_t a = s_tie_blk[i];
                                int32_t b = s_tie_blk[ixj];
                                int asc = ((i & k) == 0);
                                if ((asc && a > b) || (!asc && a < b)) {
                                    s_tie_blk[i] = b;
                                    s_tie_blk[ixj] = a;
                                }
                            }
                            __syncthreads();
                        }
                    }
                }
                int base_out = s_out_cnt;
                int take = (tn < need) ? tn : need;
                for (int i = tid; i < take; i += 256) {
                    s_blocks[base_out + i] = s_tie_blk[i];
                }
                __syncthreads();
            }
        } else {
            /* Fallback when s_win_cnt > 4096: 1 vectorized scan for (> thresh), then early-exit tie scan. */
            for (int iv = tid; iv < num_vec; iv += 256) {
                uint4 v = __ldcs(sc_v + iv);
                uint32_t w[4] = {v.x, v.y, v.z, v.w};
                int base_b = iv << 3;
                #pragma unroll
                for (int q = 0; q < 4; q++) {
                    uint32_t k0 = w[q] & 0xFFFFu;
                    if ((k0 >> 4) == win_bin && k0 > thresh) {
                        int slot = atomicAdd(&s_out_cnt, 1);
                        if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = base_b + q * 2;
                    }
                    uint32_t k1 = w[q] >> 16;
                    if ((k1 >> 4) == win_bin && k1 > thresh) {
                        int slot = atomicAdd(&s_out_cnt, 1);
                        if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = base_b + q * 2 + 1;
                    }
                }
            }
            if (tid < 8) {
                int b = (num_vec << 3) + tid;
                if (b < num_comp) {
                    uint32_t k = sc[b];
                    if ((k >> 4) == win_bin && k > thresh) {
                        int slot = atomicAdd(&s_out_cnt, 1);
                        if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = b;
                    }
                }
            }
            __syncthreads();

            if (s_out_cnt < QW_QSA_BUDGET_BLOCKS) {
                int lane = tid & 31;
                int warp = tid >> 5;
                for (int base = 0; base < num_comp && s_out_cnt < QW_QSA_BUDGET_BLOCKS; base += 256) {
                    int b = base + tid;
                    int hit = (b < num_comp) && ((uint32_t)sc[b] == thresh);
                    if (!__syncthreads_or(hit)) continue;
                    uint32_t mask = __ballot_sync(0xFFFFFFFFu, hit);
                    int wcnt = __popc(mask);
                    if (lane == 0) s_warp_cnt[warp] = wcnt;
                    __syncthreads();
                    if (tid == 0) {
                        int off = s_out_cnt;
                        for (int w = 0; w < 8; w++) {
                            s_warp_off[w] = off;
                            off += s_warp_cnt[w];
                        }
                        s_out_cnt = (off < QW_QSA_BUDGET_BLOCKS) ? off : QW_QSA_BUDGET_BLOCKS;
                    }
                    __syncthreads();
                    if (hit) {
                        int rank = __popc(mask & ((1u << lane) - 1u));
                        int slot = s_warp_off[warp] + rank;
                        if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = b;
                    }
                    __syncthreads();
                }
            }
        }
    }

    /* Bitonic sort 512 selected block IDs ascending. */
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

    if (d_blk_table != NULL) {
        for (int i = tid; i < QW_QSA_BUDGET_BLOCKS; i += 256) {
            s_blocks[i] = d_blk_table[s_blocks[i]];
        }
        __syncthreads();
    }
    for (int s = tid; s < 2048; s += 256) {
        out[s] = s_blocks[s >> 2] * 4 + (s & 3);
    }
    if (tid < 3) {
        int tp = num_comp * 4 + tid;
        if (tp <= pos) {
            int32_t pb_tail = (d_blk_table != NULL) ? d_blk_table[num_comp] : num_comp;
            out[2048 + tid] = pb_tail * 4 + tid;
        } else {
            out[2048 + tid] = -1;
        }
    }
}

/*
 * Stage 13 single-launch fused 11-bit histogram + exact top-512 selector (for max_comp <= 8192):
 *   - Runs across ALL dynamic sub_n tokens (up to full T=1024 CTAs!) in ONE kernel launch!
 *   - Uses L1-cached __ldg reads over compact scores_u16 (1.5-16 KB/CTA) + 8-warp smem prefix sum
 *     + zero-contention win_bin==0 fast path; 30.9 KB smem -> 3 CTAs/SM = 24 warps/SM on sm_86.
 */
__global__ void __launch_bounds__(256, 3) qpf_idx_select_fused_u16_kernel(
    const uint16_t * __restrict__ scores_u16,
    const int32_t * __restrict__ d_blk_table,
    int sub_start_pos,
    int sub_n,
    int score_stride_u16,
    int32_t * __restrict__ topk_out
) {
    int sub_t = blockIdx.x;
    if (sub_t >= sub_n) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    int pos = sub_start_pos + sub_t;
    int num_comp = (pos + 1) >> 2;
    int32_t *out = topk_out + (size_t)sub_t * (size_t)QW_QSA_TOPK_LEN;

    if (num_comp <= QW_QSA_BUDGET_BLOCKS) {
        for (int s = tid; s < 2048; s += 256) {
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
        return;
    }

    __shared__ uint32_t s_hist[2048];                  /*  8 KB */
    __shared__ int32_t s_blocks[QW_QSA_BUDGET_BLOCKS]; /*  2 KB */
    __shared__ int32_t s_eq_blk[QPF_FUSED_EQ_CAP];     /*  8 KB */
    __shared__ uint16_t s_eq_key[QPF_FUSED_EQ_CAP];    /*  4 KB */
    __shared__ int32_t s_tie_blk[QPF_FUSED_EQ_CAP];    /*  8 KB */
    __shared__ uint32_t s_sub_hist[16];
    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_win_bin;
    __shared__ uint32_t s_win_cnt;
    __shared__ uint32_t s_eq_wr;
    __shared__ uint32_t s_tie_cnt;
    __shared__ uint32_t s_thresh;
    __shared__ int s_rem;
    __shared__ int s_out_cnt;
    __shared__ int s_warp_cnt[8];
    __shared__ int s_warp_off[8];

    #pragma unroll
    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    if (tid < 16) s_sub_hist[tid] = 0u;
    __syncthreads();

    const uint16_t *sc = scores_u16 + (size_t)sub_t * (size_t)score_stride_u16;
    const uint4 *sc_v = (const uint4 *)sc;
    int num_vec = num_comp >> 3;

    /* Pass 1: Build 11-bit histogram in smem (L1-cached __ldg keeps sc hot for Pass 2!). */
    for (int iv = tid; iv < num_vec; iv += 256) {
        uint4 v = __ldg(sc_v + iv);
        uint32_t b0 = (v.x & 0xFFFFu) >> 4;
        uint32_t b1 = (v.x >> 20) & 0x7FFu;
        uint32_t b2 = (v.y & 0xFFFFu) >> 4;
        uint32_t b3 = (v.y >> 20) & 0x7FFu;
        uint32_t b4 = (v.z & 0xFFFFu) >> 4;
        uint32_t b5 = (v.z >> 20) & 0x7FFu;
        uint32_t b6 = (v.w & 0xFFFFu) >> 4;
        uint32_t b7 = (v.w >> 20) & 0x7FFu;
        if (b0) atomicAdd(&s_hist[b0], 1u);
        if (b1) atomicAdd(&s_hist[b1], 1u);
        if (b2) atomicAdd(&s_hist[b2], 1u);
        if (b3) atomicAdd(&s_hist[b3], 1u);
        if (b4) atomicAdd(&s_hist[b4], 1u);
        if (b5) atomicAdd(&s_hist[b5], 1u);
        if (b6) atomicAdd(&s_hist[b6], 1u);
        if (b7) atomicAdd(&s_hist[b7], 1u);
    }
    if (tid < 8) {
        int b = (num_vec << 3) + tid;
        if (b < num_comp) {
            uint32_t bn = (uint32_t)__ldg(sc + b) >> 4;
            if (bn) atomicAdd(&s_hist[bn], 1u);
        }
    }
    __syncthreads();

    /* 8-warp parallel descending prefix sum over s_hist[2047..1] in smem. */
    uint32_t wsum = 0u;
    int base_bin = 2047 - warp * 256;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        int b = base_bin - k * 32 - lane;
        wsum += (b > 0) ? s_hist[b] : 0u;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, off);
    if (lane == 0) s_wsum[warp] = wsum;
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0u;
        uint32_t win = 0u;
        uint32_t wcnt = 0u;
        int target_w = -1;
        for (int w = 0; w < 8; w++) {
            if (acc + s_wsum[w] >= (uint32_t)QW_QSA_BUDGET_BLOCKS) {
                target_w = w;
                break;
            }
            acc += s_wsum[w];
        }
        if (target_w >= 0) {
            int start_b = 2047 - target_w * 256;
            int end_b = start_b - 255;
            if (end_b < 1) end_b = 1;
            for (int bin = start_b; bin >= end_b; bin--) {
                uint32_t c = s_hist[bin];
                if (acc + c >= (uint32_t)QW_QSA_BUDGET_BLOCKS) {
                    win = (uint32_t)bin;
                    wcnt = c;
                    break;
                }
                acc += c;
            }
        } else {
            win = 0u;
            wcnt = (uint32_t)num_comp - acc;
        }
        s_win_bin = win;
        s_win_cnt = wcnt;
        s_rem = QW_QSA_BUDGET_BLOCKS - (int)acc;
        s_out_cnt = 0;
        s_eq_wr = 0u;
        s_tie_cnt = 0u;
    }
    __syncthreads();

    uint32_t win_bin = s_win_bin;
    int use_compact = (win_bin > 0u && s_win_cnt <= (uint32_t)QPF_FUSED_EQ_CAP);

    /* Pass 2: Collect strict winners (> win_bin), build 16-bin sub-hist (zero-contention for win_bin==0). */
    for (int iv = tid; iv < num_vec; iv += 256) {
        uint4 v = __ldg(sc_v + iv);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        int base_b = iv << 3;
        #pragma unroll
        for (int q = 0; q < 4; q++) {
            uint32_t k0 = w[q] & 0xFFFFu;
            uint32_t b0 = k0 >> 4;
            if (b0 > win_bin) {
                int slot = atomicAdd(&s_out_cnt, 1);
                if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = base_b + q * 2;
            } else if (b0 == win_bin) {
                if (win_bin > 0u || k0 > 0u) atomicAdd(&s_sub_hist[k0 & 15u], 1u);
                if (use_compact) {
                    uint32_t es = atomicAdd(&s_eq_wr, 1u);
                    if (es < (uint32_t)QPF_FUSED_EQ_CAP) {
                        s_eq_blk[es] = base_b + q * 2;
                        s_eq_key[es] = (uint16_t)k0;
                    }
                }
            }
            uint32_t k1 = w[q] >> 16;
            uint32_t b1 = k1 >> 4;
            if (b1 > win_bin) {
                int slot = atomicAdd(&s_out_cnt, 1);
                if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = base_b + q * 2 + 1;
            } else if (b1 == win_bin) {
                if (win_bin > 0u || k1 > 0u) atomicAdd(&s_sub_hist[k1 & 15u], 1u);
                if (use_compact) {
                    uint32_t es = atomicAdd(&s_eq_wr, 1u);
                    if (es < (uint32_t)QPF_FUSED_EQ_CAP) {
                        s_eq_blk[es] = base_b + q * 2 + 1;
                        s_eq_key[es] = (uint16_t)k1;
                    }
                }
            }
        }
    }
    if (tid < 8) {
        int b = (num_vec << 3) + tid;
        if (b < num_comp) {
            uint32_t k = __ldg(sc + b);
            uint32_t bin = k >> 4;
            if (bin > win_bin) {
                int slot = atomicAdd(&s_out_cnt, 1);
                if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = b;
            } else if (bin == win_bin) {
                if (win_bin > 0u || k > 0u) atomicAdd(&s_sub_hist[k & 15u], 1u);
                if (use_compact) {
                    uint32_t es = atomicAdd(&s_eq_wr, 1u);
                    if (es < (uint32_t)QPF_FUSED_EQ_CAP) {
                        s_eq_blk[es] = b;
                        s_eq_key[es] = (uint16_t)k;
                    }
                }
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        if (s_out_cnt > QW_QSA_BUDGET_BLOCKS) s_out_cnt = QW_QSA_BUDGET_BLOCKS;
        s_rem = QW_QSA_BUDGET_BLOCKS - s_out_cnt;
        uint32_t acc = 0u;
        uint32_t sub_win = 0u;
        int min_sb = (win_bin == 0u) ? 1 : 0;
        for (int sb = 15; sb >= min_sb; sb--) {
            uint32_t c = s_sub_hist[sb];
            if (acc + c >= (uint32_t)s_rem) {
                sub_win = (uint32_t)sb;
                break;
            }
            acc += c;
        }
        s_thresh = (win_bin << 4) | sub_win;
    }
    __syncthreads();

    if (s_rem > 0) {
        uint32_t thresh = s_thresh;
        int eq_n = (int)s_eq_wr;
        if (eq_n > QPF_FUSED_EQ_CAP) use_compact = 0;

        if (use_compact) {
            for (int i = tid; i < eq_n; i += 256) {
                uint32_t k = s_eq_key[i];
                if (k > thresh) {
                    int slot = atomicAdd(&s_out_cnt, 1);
                    if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = s_eq_blk[i];
                } else if (k == thresh) {
                    uint32_t ts = atomicAdd(&s_tie_cnt, 1u);
                    if (ts < (uint32_t)QPF_FUSED_EQ_CAP) s_tie_blk[ts] = s_eq_blk[i];
                }
            }
            __syncthreads();

            int need = QW_QSA_BUDGET_BLOCKS - s_out_cnt;
            int tn = (int)s_tie_cnt;
            if (tn > QPF_FUSED_EQ_CAP) tn = QPF_FUSED_EQ_CAP;
            if (need > 0 && tn > 0) {
                if (tn > need) {
                    int p2 = 1;
                    while (p2 < tn) p2 <<= 1;
                    for (int i = tn + tid; i < p2; i += 256) s_tie_blk[i] = 0x7FFFFFFF;
                    __syncthreads();
                    int half = p2 >> 1;
                    for (int k = 2; k <= p2; k <<= 1) {
                        for (int j = k >> 1; j > 0; j >>= 1) {
                            for (int idx = tid; idx < half; idx += 256) {
                                int i = ((idx & ~(j - 1)) << 1) | (idx & (j - 1));
                                int ixj = i | j;
                                int32_t a = s_tie_blk[i];
                                int32_t b = s_tie_blk[ixj];
                                int asc = ((i & k) == 0);
                                if ((asc && a > b) || (!asc && a < b)) {
                                    s_tie_blk[i] = b;
                                    s_tie_blk[ixj] = a;
                                }
                            }
                            __syncthreads();
                        }
                    }
                }
                int base_out = s_out_cnt;
                int take = (tn < need) ? tn : need;
                for (int i = tid; i < take; i += 256) s_blocks[base_out + i] = s_tie_blk[i];
                __syncthreads();
            }
        } else {
            /* Non-compact (incl. win_bin==0): skip >thresh scan if no sub-bins above thresh exist! */
            int need_gt = (win_bin > 0u) ? ((thresh & 15u) < 15u) : 1;
            if (need_gt) {
                for (int iv = tid; iv < num_vec; iv += 256) {
                    uint4 v = __ldg(sc_v + iv);
                    uint32_t w[4] = {v.x, v.y, v.z, v.w};
                    int base_b = iv << 3;
                    #pragma unroll
                    for (int q = 0; q < 4; q++) {
                        uint32_t k0 = w[q] & 0xFFFFu;
                        if ((k0 >> 4) == win_bin && k0 > thresh) {
                            int slot = atomicAdd(&s_out_cnt, 1);
                            if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = base_b + q * 2;
                        }
                        uint32_t k1 = w[q] >> 16;
                        if ((k1 >> 4) == win_bin && k1 > thresh) {
                            int slot = atomicAdd(&s_out_cnt, 1);
                            if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = base_b + q * 2 + 1;
                        }
                    }
                }
                if (tid < 8) {
                    int b = (num_vec << 3) + tid;
                    if (b < num_comp) {
                        uint32_t k = __ldg(sc + b);
                        if ((k >> 4) == win_bin && k > thresh) {
                            int slot = atomicAdd(&s_out_cnt, 1);
                            if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = b;
                        }
                    }
                }
                __syncthreads();
            }

            if (s_out_cnt < QW_QSA_BUDGET_BLOCKS) {
                for (int base = 0; base < num_comp && s_out_cnt < QW_QSA_BUDGET_BLOCKS; base += 256) {
                    int b = base + tid;
                    int hit = (b < num_comp) && ((uint32_t)__ldg(sc + b) == thresh);
                    if (!__syncthreads_or(hit)) continue;
                    uint32_t mask = __ballot_sync(0xFFFFFFFFu, hit);
                    int wcnt = __popc(mask);
                    if (lane == 0) s_warp_cnt[warp] = wcnt;
                    __syncthreads();
                    if (tid == 0) {
                        int off = s_out_cnt;
                        for (int w = 0; w < 8; w++) {
                            s_warp_off[w] = off;
                            off += s_warp_cnt[w];
                        }
                        s_out_cnt = (off < QW_QSA_BUDGET_BLOCKS) ? off : QW_QSA_BUDGET_BLOCKS;
                    }
                    __syncthreads();
                    if (hit) {
                        int rank = __popc(mask & ((1u << lane) - 1u));
                        int slot = s_warp_off[warp] + rank;
                        if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = b;
                    }
                    __syncthreads();
                }
            }
        }
    }

    /* Bitonic sort 512 selected logical block IDs ascending. */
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

    if (d_blk_table != NULL) {
        for (int i = tid; i < QW_QSA_BUDGET_BLOCKS; i += 256) {
            s_blocks[i] = d_blk_table[s_blocks[i]];
        }
        __syncthreads();
    }
    for (int s = tid; s < 2048; s += 256) {
        out[s] = s_blocks[s >> 2] * 4 + (s & 3);
    }
    if (tid < 3) {
        int tp = num_comp * 4 + tid;
        if (tp <= pos) {
            int32_t pb_tail = (d_blk_table != NULL) ? d_blk_table[num_comp] : num_comp;
            out[2048 + tid] = pb_tail * 4 + tid;
        } else {
            out[2048 + tid] = -1;
        }
    }
}

/* ======================= INTERNAL LAUNCH HELPERS ======================= */

cudaError_t qw_qpf_launch_select_fused_u16(
    const uint16_t *scores_u16, const int32_t *d_blk_table,
    int sub_start_pos, int sub_n, int score_stride_u16,
    int32_t *topk_out, cudaStream_t stream
) {
    qpf_idx_select_fused_u16_kernel<<<sub_n, 256, 0, stream>>>(
        scores_u16, d_blk_table, sub_start_pos, sub_n, score_stride_u16, topk_out);
    return cudaGetLastError();
}

cudaError_t qw_qpf_launch_select_batch_u16(
    const uint16_t *scores_u16, uint32_t *hist_batch, const int32_t *d_blk_table,
    int sub_start_pos, int sub_n, int score_stride_u16,
    int32_t *topk_out, cudaStream_t stream
) {
    qpf_idx_select_batch_u16_kernel<<<sub_n, 256, 0, stream>>>(
        scores_u16, hist_batch, d_blk_table, sub_start_pos, sub_n, score_stride_u16, topk_out);
    return cudaGetLastError();
}
