#include "mtp_internal.cuh"

/*
 * Wave 2 parallel B-CTA finalize: 1-pass sub-bin u16 refine + exact FP32 __dp4a tie-recompute (0 topk mismatch!)
 * + adaptive bitonic sort + 512 ascending block sort.
 */
template <int B>
__global__ void mtp_idx_finalize_topk_batch_kernel(
    const uint16_t * __restrict__ iq_batch,
    const int8_t * __restrict__ pooled_k_q,
    const float * __restrict__ pooled_k_s,
    const float * __restrict__ scores_batch,
    const int * __restrict__ d_pos_vec,
    int max_blocks,
    uint32_t * __restrict__ idx_hist_batch,
    const uint32_t * __restrict__ idx_meta,
    const int32_t * __restrict__ idx_eq_blk,
    const uint32_t * __restrict__ idx_eq_key,
    int32_t * __restrict__ topk_out_batch
) {
    enum {
        HIST_BINS = (B <= 4) ? 2048 : 1024,
        BIN_SHIFT = (B <= 4) ? 4 : 5,
        SUB_BINS  = 1 << BIN_SHIFT,
        SUB_MASK  = SUB_BINS - 1
    };

    int b_tok = blockIdx.x;
    int pos = d_pos_vec[b_tok];
    int num_complete = (pos + 1) >> 2;
    int tid = threadIdx.x; /* 0..255 */
    int32_t *topk_out = topk_out_batch + (size_t)b_tok * (size_t)QW_QSA_TOPK_LEN;

    if (num_complete <= QW_QSA_BUDGET_BLOCKS) {
        for (int s = tid; s < 2048; s += 256) topk_out[s] = ((s >> 2) < num_complete) ? s : -1;
        if (tid < 3) {
            int tp = num_complete * 4 + tid;
            topk_out[2048 + tid] = (tp <= pos) ? tp : -1;
        }
        return;
    }

    __shared__ uint32_t s_hist[SUB_BINS];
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

    uint32_t *hist_b = idx_hist_batch + (size_t)b_tok * 2048u;
    uint32_t win_bin = mtp_find_win_bin<HIST_BINS>(hist_b, tid, s_wsum, &s_win);
    for (int i = tid; i < HIST_BINS; i += 256) hist_b[i] = 0u;

    const uint32_t eq_cap_b = (uint32_t)(MTP_QIDX_EQ_CAP / B);
    const uint16_t *scores_u16 = (const uint16_t *)(scores_batch + (size_t)b_tok * (size_t)max_blocks);
    const int32_t *eq_blk = idx_eq_blk + (size_t)b_tok * (size_t)eq_cap_b;
    const uint32_t *eq_key = idx_eq_key + (size_t)b_tok * (size_t)eq_cap_b;

    uint32_t strict_cnt = idx_meta[b_tok];
    if (strict_cnt > (uint32_t)QW_QSA_BUDGET_BLOCKS) strict_cnt = (uint32_t)QW_QSA_BUDGET_BLOCKS;
    uint32_t rem_cnt = (uint32_t)QW_QSA_BUDGET_BLOCKS - strict_cnt;
    uint32_t eq_cnt = idx_meta[B + b_tok];

    for (uint32_t i = (uint32_t)tid; i < strict_cnt; i += 256u) {
        s_blocks[i] = topk_out[i];
    }

    int use_eq_buf = (eq_cnt <= eq_cap_b);
    if (tid < SUB_BINS) s_hist[tid] = 0u;
    if (tid == 0) s_wr = (int)strict_cnt;
    __syncthreads();

    if (rem_cnt > 0u) {
        if (use_eq_buf) {
            for (uint32_t i = (uint32_t)tid; i < eq_cnt; i += 256u) {
                atomicAdd(&s_hist[eq_key[i] & (uint32_t)SUB_MASK], 1u);
            }
        } else {
            for (int b = tid; b < num_complete; b += 256) {
                uint32_t u = (uint32_t)scores_u16[b];
                if ((u >> BIN_SHIFT) == win_bin) atomicAdd(&s_hist[u & (uint32_t)SUB_MASK], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int acc = 0, rem = (int)rem_cnt;
            uint32_t chosen = 0u;
            for (int bin = SUB_BINS - 1; bin >= 0; bin--) {
                int c = (int)s_hist[bin];
                if (acc + c >= rem) { chosen = (uint32_t)bin; break; }
                acc += c;
            }
            s_thresh_u16 = (win_bin << BIN_SHIFT) | chosen;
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
                if ((u >> BIN_SHIFT) == win_bin && u > thresh_u16) {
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
                    const uint16_t *iq = iq_batch + (size_t)b_tok * 512u;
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
                        float sc = mtp_eval_idx_dp4a(kv, ks, rq0, rq1, rq2, rq3, qs0, qs1, qs2, qs3, qmask);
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

    for (int s = tid; s < 2048; s += 256) topk_out[s] = s_blocks[s >> 2] * 4 + (s & 3);
    if (tid < 3) {
        int tp = num_complete * 4 + tid;
        topk_out[2048 + tid] = (tp <= pos) ? tp : -1;
    }
}

__global__ void qsa_tail_save_batch_kernel(
    const uint16_t * __restrict__ tail_buf,
    const uint16_t * __restrict__ idx_qk_batch,
    const int32_t * __restrict__ tail_pos3d,
    uint16_t * __restrict__ tail_bak,
    uint16_t * __restrict__ idxk_bak,
    int32_t * __restrict__ tail_pos3d_bak,
    int B
) {
    int tid = threadIdx.x; /* 0..127 */
    for (int s = 0; s < 4; s++) tail_bak[(size_t)s * 128u + (size_t)tid] = tail_buf[(size_t)s * 128u + (size_t)tid];
    for (int b = 0; b < B; b++) {
        idxk_bak[(size_t)b * 128u + (size_t)tid] = idx_qk_batch[(size_t)b * 640u + 512u + (size_t)tid];
    }
    if (tid < 3 && tail_pos3d != NULL && tail_pos3d_bak != NULL) {
        tail_pos3d_bak[tid] = tail_pos3d[tid];
    }
}

__global__ void qsa_tail_restore_layers_kernel(
    uint16_t *const * __restrict__ d_tail_ptrs,
    const uint16_t * __restrict__ tail_bak_all,
    const uint16_t * __restrict__ idxk_bak_all,
    int32_t * __restrict__ d_tail_pos3d_all,
    const int32_t * __restrict__ tail_pos3d_bak_all,
    int start_pos,
    int rope_delta,
    int n_accepted,
    int n_layers
) {
    int l = blockIdx.x;
    int tid = threadIdx.x; /* 0..127 */
    if (l >= n_layers) return;
    uint16_t *dst = d_tail_ptrs[l];
    const uint16_t *tb = tail_bak_all + (size_t)l * (4u * 128u);
    const uint16_t *kb = idxk_bak_all + (size_t)l * ((size_t)QW_MTP_MAX_VERIFY * 128u);
    for (int s = 0; s < 4; s++) dst[(size_t)s * 128u + (size_t)tid] = tb[(size_t)s * 128u + (size_t)tid];
    if (tid < 3 && d_tail_pos3d_all != NULL && tail_pos3d_bak_all != NULL) {
        d_tail_pos3d_all[(size_t)l * 3u + (size_t)tid] = tail_pos3d_bak_all[(size_t)l * 3u + (size_t)tid];
    }
    for (int t = 0; t < n_accepted; t++) {
        int slot = (start_pos + t) & 3;
        dst[(size_t)slot * 128u + (size_t)tid] = kb[(size_t)t * 128u + (size_t)tid];
        if (slot == 0 && tid < 3 && d_tail_pos3d_all != NULL) {
            d_tail_pos3d_all[(size_t)l * 3u + (size_t)tid] = start_pos + t + rope_delta;
        }
    }
}

extern "C" cudaError_t qw_qsa_indexer_score_and_topk_i8_batch_fast(
    const uint16_t *iq_batch, const int8_t *pooled_k_q, const float *pooled_k_s,
    const int *d_pos_vec, int max_blocks,
    float *scores_buf, uint32_t *idx_hist_batch, uint32_t *idx_meta,
    int32_t *idx_strict_blk, int32_t *idx_eq_blk, uint32_t *idx_eq_key,
    int32_t *topk_indices_out, int B, cudaStream_t stream
) {
    (void)idx_strict_blk;
    if (B <= 0 || B > QW_MTP_MAX_VERIFY || max_blocks <= 0) return cudaErrorInvalidValue;
    cudaError_t err = qw_mtp_detail::launch_idx_score_and_compact(
        iq_batch, pooled_k_q, pooled_k_s, d_pos_vec, max_blocks,
        scores_buf, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out, B, stream);
    if (err != cudaSuccess) return err;
    switch (B) {
        case 1: mtp_idx_finalize_topk_batch_kernel<1><<<1, 256, 0, stream>>>(iq_batch, pooled_k_q, pooled_k_s, scores_buf, d_pos_vec, max_blocks, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out); break;
        case 2: mtp_idx_finalize_topk_batch_kernel<2><<<2, 256, 0, stream>>>(iq_batch, pooled_k_q, pooled_k_s, scores_buf, d_pos_vec, max_blocks, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out); break;
        case 3: mtp_idx_finalize_topk_batch_kernel<3><<<3, 256, 0, stream>>>(iq_batch, pooled_k_q, pooled_k_s, scores_buf, d_pos_vec, max_blocks, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out); break;
        case 4: mtp_idx_finalize_topk_batch_kernel<4><<<4, 256, 0, stream>>>(iq_batch, pooled_k_q, pooled_k_s, scores_buf, d_pos_vec, max_blocks, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out); break;
        case 5: mtp_idx_finalize_topk_batch_kernel<5><<<5, 256, 0, stream>>>(iq_batch, pooled_k_q, pooled_k_s, scores_buf, d_pos_vec, max_blocks, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out); break;
        case 6: mtp_idx_finalize_topk_batch_kernel<6><<<6, 256, 0, stream>>>(iq_batch, pooled_k_q, pooled_k_s, scores_buf, d_pos_vec, max_blocks, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out); break;
        case 7: mtp_idx_finalize_topk_batch_kernel<7><<<7, 256, 0, stream>>>(iq_batch, pooled_k_q, pooled_k_s, scores_buf, d_pos_vec, max_blocks, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out); break;
        case 8: mtp_idx_finalize_topk_batch_kernel<8><<<8, 256, 0, stream>>>(iq_batch, pooled_k_q, pooled_k_s, scores_buf, d_pos_vec, max_blocks, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_qsa_tail_save_batch_ex(
    const uint16_t *tail_buf, const uint16_t *idx_qk_batch, const int32_t *tail_pos3d,
    uint16_t *tail_bak, uint16_t *idxk_bak, int32_t *tail_pos3d_bak, int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_MTP_MAX_VERIFY) return cudaErrorInvalidValue;
    qsa_tail_save_batch_kernel<<<1, 128, 0, stream>>>(
        tail_buf, idx_qk_batch, tail_pos3d, tail_bak, idxk_bak, tail_pos3d_bak, B);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_qsa_tail_save_batch_fast(
    const uint16_t *tail_buf, const uint16_t *idx_qk_batch,
    uint16_t *tail_bak, uint16_t *idxk_bak, int B, cudaStream_t stream
) {
    return qw_qsa_tail_save_batch_ex(tail_buf, idx_qk_batch, NULL, tail_bak, idxk_bak, NULL, B, stream);
}

extern "C" cudaError_t qw_qsa_tail_restore_layers_ex(
    uint16_t *const *d_tail_ptrs, const uint16_t *tail_bak_all, const uint16_t *idxk_bak_all,
    int32_t *d_tail_pos3d_all, const int32_t *tail_pos3d_bak_all,
    int start_pos, int rope_delta, int n_accepted, int n_layers, cudaStream_t stream
) {
    if (n_layers <= 0 || n_accepted <= 0 || n_accepted > QW_MTP_MAX_VERIFY) return cudaErrorInvalidValue;
    qsa_tail_restore_layers_kernel<<<n_layers, 128, 0, stream>>>(
        d_tail_ptrs, tail_bak_all, idxk_bak_all, d_tail_pos3d_all, tail_pos3d_bak_all,
        start_pos, rope_delta, n_accepted, n_layers);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_qsa_tail_restore_layers_fast(
    uint16_t *const *d_tail_ptrs, const uint16_t *tail_bak_all, const uint16_t *idxk_bak_all,
    int start_pos, int n_accepted, int n_layers, cudaStream_t stream
) {
    return qw_qsa_tail_restore_layers_ex(
        d_tail_ptrs, tail_bak_all, idxk_bak_all, NULL, NULL, start_pos, 0, n_accepted, n_layers, stream);
}
