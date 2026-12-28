#include "sample_internal.cuh"

__global__ void sample_spec_init_kernel(uint32_t * __restrict__ meta_u32) {
    if (threadIdx.x != 0) return;
    meta_u32[META_OUT_TOK] = 0u;
    meta_u32[META_SPEC_STATE] = 0u;
    #pragma unroll
    for (int j = 0; j < SAMPLE_MAX_SPEC_DRAFTS; j++) {
        meta_u32[META_ROW_STATUS + j] = 0u;
        meta_u32[META_ROW_ACC + j] = 0u;
        meta_u32[META_ROW_DO_RES + j] = 0u;
        meta_u32[META_RES_TOK + j] = 0u;
    }
}

__global__ void sample_spec_decide_kernel(
    int j,
    float q_val,
    float u_acc,
    int is_stop,
    uint32_t * __restrict__ meta_u32,
    const double * __restrict__ meta_f64
) {
    if (threadIdx.x != 0) return;
    if (meta_u32[META_SPEC_STATE] != 0u) {
        meta_u32[META_ROW_DO_RES + j] = 0u;
        return;
    }
    if (meta_u32[META_ROW_STATUS + j] == 0xFFFFFFFFu) {
        meta_u32[META_SPEC_STATE] = 2u;
        meta_u32[META_ROW_ACC + j] = 2u;
        meta_u32[META_ROW_DO_RES + j] = 0u;
        return;
    }
    float p_val = (float)meta_f64[META_ROW_PEEK_BASE + j * 2];
    int acc = (q_val > 0.0f && (p_val >= q_val || (double)u_acc * (double)q_val < (double)p_val));
    meta_u32[META_ROW_ACC + j] = (uint32_t)acc;
    if (acc) {
        meta_u32[META_ROW_DO_RES + j] = 0u;
        if (is_stop) meta_u32[META_SPEC_STATE] = 1u;
    } else {
        meta_u32[META_ROW_DO_RES + j] = 1u;
        meta_u32[META_SPEC_STATE] = 1u;
    }
}

/*
 * Fused single-block candidate speculative verify + exact in-shared-memory residual draw.
 * Eliminates 5 launches + 1 MB d_p_prob zero + 2-3 MB residual scan per draft row on use_cand=1.
 */
__global__ void sample_cand_spec_verify_row_kernel(
    const double * __restrict__ block_sum,
    const int32_t * __restrict__ cand_idx,
    const float * __restrict__ cand_prob,
    int vocab_size,
    int top_k,
    float top_p,
    int do_topk,
    int do_topp,
    int row_j,
    int32_t draft_tok,
    float q_val,
    float u_acc,
    float u_res,
    int is_onehot,
    int is_stop,
    const float * __restrict__ q_probs_short,
    int v_short_eff,
    int tail_start_eff,
    uint32_t * __restrict__ meta_u32
) {
    if (meta_u32[META_SPEC_STATE] != 0u) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    __shared__ float s_p[SAMPLE_CAND_CAP];
    __shared__ float s_r[SAMPLE_CAND_CAP];
    __shared__ int32_t s_i[SAMPLE_CAND_CAP];
    __shared__ double s_w[8];
    __shared__ double s_tot;
    __shared__ int s_lim;
    __shared__ int s_fail;

    double bs = block_sum[tid];
    for (int off = 16; off > 0; off >>= 1) {
        bs += __shfl_down_sync(0xFFFFFFFFu, bs, off);
    }
    if (lane == 0) s_w[warp] = bs;
    __syncthreads();
    if (warp == 0) {
        double t = (lane < 8) ? s_w[lane] : 0.0;
        for (int off = 4; off > 0; off >>= 1) {
            t += __shfl_down_sync(0xFFFFFFFFu, t, off);
        }
        if (lane == 0) s_tot = t;
    }
    __syncthreads();

    if (!(s_tot > 0.0)) {
        if (tid == 0) {
            uint32_t bt = meta_u32[META_BEST_TOK];
            float p_val = ((uint32_t)draft_tok == bt) ? 1.0f : 0.0f;
            int acc = (q_val > 0.0f && (p_val >= q_val || (double)u_acc * (double)q_val < (double)p_val));
            meta_u32[META_ROW_ACC + row_j] = (uint32_t)acc;
            if (acc) {
                if (is_stop) meta_u32[META_SPEC_STATE] = 1u;
            } else {
                meta_u32[META_RES_TOK + row_j] = bt;
                meta_u32[META_SPEC_STATE] = 1u;
            }
        }
        return;
    }

    uint32_t cnt = meta_u32[META_CAND_CNT];
    int has_tail = (meta_u32[META_HAS_TAIL_NZ] != 0u);
    if (cnt == 0u || cnt > (uint32_t)SAMPLE_CAND_CAP ||
        (do_topk && !do_topp && has_tail && cnt < (uint32_t)top_k)) {
        if (tid == 0) {
            meta_u32[META_SPEC_STATE] = 2u;
            meta_u32[META_ROW_ACC + row_j] = 2u;
        }
        return;
    }

    int n_pow2 = 1;
    while (n_pow2 < (int)cnt) n_pow2 <<= 1;

    for (int j = tid; j < n_pow2; j += SAMPLE_THREADS) {
        if (j < (int)cnt) {
            s_p[j] = cand_prob[j];
            s_i[j] = cand_idx[j];
        } else {
            s_p[j] = -1.0f;
            s_i[j] = vocab_size;
        }
    }
    __syncthreads();

    /* Bitonic sort descending by (prob, -idx). */
    for (int size = 2; size <= n_pow2; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            int half_n = n_pow2 >> 1;
            for (int pair = tid; pair < half_n; pair += SAMPLE_THREADS) {
                int pos = (pair / stride) * (stride << 1) + (pair & (stride - 1));
                int ixj = pos + stride;
                int desc = ((pos & size) == 0);
                float pa = s_p[pos], pb = s_p[ixj];
                int32_t ia = s_i[pos], ib = s_i[ixj];
                int a_before_b = (pa > pb) || (pa == pb && ia < ib);
                int swap = desc ? !a_before_b : a_before_b;
                if (swap) {
                    s_p[pos] = pb; s_p[ixj] = pa;
                    s_i[pos] = ib; s_i[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        s_fail = 0;
        int partial_topk = (do_topk && has_tail && (int)cnt < top_k);
        int k_lim = (do_topk && !partial_topk && top_k < (int)cnt) ? top_k : (int)cnt;
        int final_lim = k_lim;

        if (partial_topk) {
            double lo_ref = 0.0;
            for (int j = 0; j < (int)cnt; j++) lo_ref += (double)s_p[j];
            double hi_ref = lo_ref + (double)(top_k - (int)cnt) * (double)SAMPLE_CAND_THRESH;
            if (hi_ref > s_tot) hi_ref = s_tot;
            double eps_ref = 1e-12 * lo_ref;
            lo_ref = fmax(0.0, fmin(lo_ref, s_tot) - eps_ref);
            hi_ref = hi_ref + eps_ref;
            if (lo_ref > hi_ref) lo_ref = hi_ref;

            double target_lo = (double)top_p * lo_ref;
            double target_hi = (double)top_p * hi_ref;
            int lim_lo = 0, lim_hi = 0;
            double acc = 0.0;
            for (int j = 0; j < (int)cnt; j++) {
                acc += (double)s_p[j];
                if (lim_lo == 0 && acc >= target_lo) lim_lo = j + 1;
                if (lim_hi == 0 && acc >= target_hi) { lim_hi = j + 1; break; }
            }
            if (lim_lo > 0 && lim_lo == lim_hi) {
                final_lim = lim_lo;
            } else {
                s_fail = 1;
            }
        } else {
            double ref_total = s_tot;
            if (do_topk) {
                double kt = 0.0;
                for (int j = 0; j < k_lim; j++) kt += (double)s_p[j];
                ref_total = kt;
            }
            if (do_topp) {
                double target_m = (double)top_p * ref_total;
                double acc = 0.0;
                int found = 0;
                for (int j = 0; j < k_lim; j++) {
                    acc += (double)s_p[j];
                    if (acc >= target_m) {
                        final_lim = j + 1;
                        found = 1;
                        break;
                    }
                }
                if (!found) {
                    if (!do_topk && has_tail) {
                        s_fail = 1;
                    } else {
                        final_lim = k_lim;
                    }
                }
            }
        }
        if (final_lim < 1) final_lim = 1;
        s_lim = final_lim;
    }
    __syncthreads();

    if (s_fail) {
        if (tid == 0) {
            meta_u32[META_SPEC_STATE] = 2u;
            meta_u32[META_ROW_ACC + row_j] = 2u;
        }
        return;
    }

    int final_lim = s_lim;
    int m_pow2 = 1;
    while (m_pow2 < final_lim) m_pow2 <<= 1;

    for (int j = tid; j < m_pow2; j += SAMPLE_THREADS) {
        if (j >= final_lim) {
            s_p[j] = 0.0f;
            s_i[j] = vocab_size;
        }
    }
    __syncthreads();

    /* Sort surviving candidates ascending by vocab idx (exact vocab-order CDF). */
    for (int size = 2; size <= m_pow2; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            int half_m = m_pow2 >> 1;
            for (int pair = tid; pair < half_m; pair += SAMPLE_THREADS) {
                int pos = (pair / stride) * (stride << 1) + (pair & (stride - 1));
                int ixj = pos + stride;
                int asc = ((pos & size) == 0);
                int32_t ia = s_i[pos], ib = s_i[ixj];
                int swap = asc ? (ia > ib) : (ia < ib);
                if (swap) {
                    float tp = s_p[pos]; s_p[pos] = s_p[ixj]; s_p[ixj] = tp;
                    s_i[pos] = ib; s_i[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        double kept_total = 0.0;
        for (int j = 0; j < final_lim; j++) kept_total += (double)s_p[j];

        float p_val = 0.0f;
        double inv_kt = (kept_total > 0.0) ? (1.0 / kept_total) : 0.0;
        if (!(kept_total > 0.0)) {
            uint32_t bt = meta_u32[META_BEST_TOK];
            p_val = ((uint32_t)draft_tok == bt) ? 1.0f : 0.0f;
        } else {
            int lo = 0, hi = final_lim - 1;
            while (lo <= hi) {
                int mid = (lo + hi) >> 1;
                int32_t iv = s_i[mid];
                if (iv == draft_tok) {
                    p_val = (float)((double)s_p[mid] * inv_kt);
                    break;
                } else if (iv < draft_tok) {
                    lo = mid + 1;
                } else {
                    hi = mid - 1;
                }
            }
        }

        int acc = (q_val > 0.0f && (p_val >= q_val || (double)u_acc * (double)q_val < (double)p_val));
        meta_u32[META_ROW_ACC + row_j] = (uint32_t)acc;
        if (acc) {
            if (is_stop) meta_u32[META_SPEC_STATE] = 1u;
            return;
        }

        /* Rejected: exact lossless residual draw over sparse support s_i[0..final_lim-1]. */
        meta_u32[META_SPEC_STATE] = 1u;
        if (!(kept_total > 0.0)) {
            meta_u32[META_RES_TOK + row_j] = meta_u32[META_BEST_TOK];
            return;
        }

        double res_sum = 0.0;
        double p_sum = 0.0;
        for (int j = 0; j < final_lim; j++) {
            float pk = (float)((double)s_p[j] * inv_kt);
            int32_t tok = s_i[j];
            float rk = 0.0f;
            if (is_onehot) {
                rk = (tok == draft_tok) ? 0.0f : pk;
                if (!(rk > 0.0f) || !isfinite(rk)) rk = 0.0f;
            } else {
                float qv = 0.0f;
                if (tok < v_short_eff) {
                    qv = q_probs_short[tok];
                } else if (tok >= tail_start_eff) {
                    qv = q_probs_short[v_short_eff + (tok - tail_start_eff)];
                }
                float d = pk - qv;
                rk = (d > 0.0f && isfinite(d)) ? d : 0.0f;
            }
            s_p[j] = pk;
            s_r[j] = rk;
            res_sum += (double)rk;
            p_sum += (double)pk;
        }

        uint32_t res_tok = meta_u32[META_BEST_TOK];
        if (res_sum > 0.0) {
            double target = (double)u_res * res_sum;
            double acc_m = 0.0;
            for (int j = 0; j < final_lim; j++) {
                double r = (double)s_r[j];
                if (r > 0.0) {
                    res_tok = (uint32_t)s_i[j];
                    acc_m += r;
                    if (acc_m > target) break;
                }
            }
        } else if (p_sum > 0.0) {
            double target = (double)u_res * p_sum;
            double acc_m = 0.0;
            for (int j = 0; j < final_lim; j++) {
                double pk = (double)s_p[j];
                if (pk > 0.0) {
                    res_tok = (uint32_t)s_i[j];
                    acc_m += pk;
                    if (acc_m > target) break;
                }
            }
        }
        meta_u32[META_RES_TOK + row_j] = res_tok;
    }
}

extern "C" cudaError_t qw_sample_spec_verify_batch_masked_gpu(
    const float *d_logits_batch,
    const uint8_t *d_presence,
    uint8_t *d_temp_presence,
    const uint32_t *const *d_allowed_masks,
    int D_eff,
    int vocab_size,
    float temperature,
    float top_p,
    int top_k,
    float min_p,
    float presence_penalty,
    const int32_t *draft_ids,
    const float *draft_q_probs,
    const int *draft_is_onehot,
    const int *draft_is_stop,
    const float *d_q_probs_batch,
    size_t q_stride,
    int v_short,
    int tail_start,
    const float *rand_r,
    qw_sample_scratch *sc,
    float *d_p_prob,
    int32_t *out_tokens,
    int *out_n_tokens,
    int *out_n_accepted,
    int *out_n_commit_extra,
    int *out_rng_consumed,
    cudaStream_t stream
) {
    if (!d_logits_batch || !draft_ids || !draft_q_probs || !draft_is_onehot || !draft_is_stop ||
        !rand_r || !sc || !d_p_prob || !out_tokens || !out_n_tokens || !out_n_accepted ||
        !out_n_commit_extra || !out_rng_consumed ||
        D_eff < 1 || D_eff > SAMPLE_MAX_SPEC_DRAFTS || vocab_size <= 0 || vocab_size > sc->vocab_size) {
        return cudaErrorInvalidValue;
    }
    for (int j = 0; j < D_eff; j++) {
        if (draft_ids[j] < 0 || draft_ids[j] >= vocab_size) return cudaErrorInvalidValue;
        if (!draft_is_onehot[j] && d_q_probs_batch == NULL) return cudaErrorInvalidValue;
    }

    int is_greedy = !(temperature > 0.0f) || !isfinite(temperature) || top_k == 1
        || (isfinite(top_p) && top_p <= 0.0f);
    if (is_greedy) {
        int32_t argmax[SAMPLE_MAX_BATCH];
        cudaError_t err = qw_sample_greedy_batch_masked_gpu(
            d_logits_batch, d_presence, draft_ids, d_allowed_masks, D_eff + 1, vocab_size,
            presence_penalty, sc, argmax, stream);
        if (err != cudaSuccess) return err;
        int n_acc = 0, n_extra = 0, n_out = 0, done = 0;
        for (int j = 0; j < D_eff; j++) {
            if (argmax[j] == draft_ids[j]) {
                out_tokens[j] = draft_ids[j];
                n_acc++;
                if (draft_is_stop[j]) {
                    n_out = j + 1;
                    n_extra = j;
                    done = 1;
                    break;
                }
                n_extra = j + 1;
            } else {
                out_tokens[j] = argmax[j];
                n_out = j + 1;
                n_extra = j;
                done = 1;
                break;
            }
        }
        if (!done) {
            out_tokens[D_eff] = argmax[D_eff];
            n_out = D_eff + 1;
            n_extra = D_eff;
        }
        *out_n_tokens = n_out;
        *out_n_accepted = n_acc;
        *out_n_commit_extra = n_extra;
        *out_rng_consumed = 0;
        return cudaSuccess;
    }

    int v_short_eff = 0, tail_start_eff = 0, tail_gap = 0, v_eff = 0;
    resolve_shortlist_geom(v_short, tail_start, vocab_size, &v_short_eff, &tail_start_eff, &tail_gap, &v_eff);
    (void)tail_gap;
    (void)v_eff;

    int do_topk = (top_k > 1 && top_k < vocab_size);
    int do_topp = (top_p > 0.0f && top_p < 1.0f);
    int use_cand = (do_topk || do_topp);
    int use_min_p = (isfinite(min_p) && min_p > 0.0f);
    float log_min_p = !use_min_p ? -INFINITY : ((min_p >= 1.0f) ? 0.0f : logf(min_p));
    float inv_temp = 1.0f / temperature;
    int use_pres = (d_presence != NULL && presence_penalty != 0.0f);

    float rr[SAMPLE_MAX_BATCH];
    for (int k = 0; k < SAMPLE_MAX_BATCH; k++) rr[k] = 0.0f;
    for (int k = 0; k <= D_eff; k++) {
        float u = rand_r[k];
        if (u < 0.0f) u = 0.0f;
        if (u >= 1.0f) u = 0.99999994f;
        rr[k] = u;
    }

    cudaError_t err;
    sample_spec_init_kernel<<<1, 1, 0, stream>>>(sc->d_meta_u32);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    const uint32_t *d_state = sc->d_meta_u32 + META_SPEC_STATE;

    for (int j = 0; j < D_eff; j++) {
        const float *vl_j = d_logits_batch + (size_t)j * (size_t)vocab_size;
        const uint32_t *skip_ptr = (j == 0) ? NULL : d_state;
        const uint32_t *mask_j = (d_allowed_masks != NULL) ? d_allowed_masks[j] : NULL;
        qw_extra_pen_t ep = (use_pres && j > 0) ? make_extra_pen(draft_ids, j) : make_extra_pen(NULL, 0);

        if (mask_j != NULL) {
            err = qw_sample_detail::launch_prep_max_full(
                1, vl_j, use_pres ? d_presence : NULL, mask_j, vocab_size, presence_penalty, ep,
                sc->block_max, sc->block_idx,
                sc->cand_prob + SAMPLE_FB_OFF, sc->cand_idx + SAMPLE_FB_OFF, skip_ptr, stream);
            if (err != cudaSuccess) return err;

            err = qw_sample_detail::launch_reduce_max(
                sc->block_max, sc->block_idx, vocab_size, sc->d_meta_u32, sc->d_meta_f64, skip_ptr,
                sc->cand_prob + SAMPLE_FB_OFF, sc->cand_idx + SAMPLE_FB_OFF, NULL, NULL, stream);
            if (err != cudaSuccess) return err;

            err = qw_sample_detail::launch_exp_minp_sum_cand_full(
                1, vl_j, use_pres ? d_presence : NULL, mask_j, ep, use_cand ? NULL : sc->work_probs,
                vocab_size, presence_penalty, inv_temp, log_min_p, use_min_p, use_cand,
                sc->d_meta_f64, sc->block_sum, sc->cand_idx, sc->cand_prob, sc->d_meta_u32, skip_ptr, stream);
        } else {
            err = qw_sample_detail::launch_prep_max_full(
                0, vl_j, use_pres ? d_presence : NULL, NULL, vocab_size, presence_penalty, ep,
                sc->block_max, sc->block_idx, NULL, NULL, skip_ptr, stream);
            if (err != cudaSuccess) return err;

            err = qw_sample_detail::launch_reduce_max(
                sc->block_max, sc->block_idx, vocab_size, sc->d_meta_u32, sc->d_meta_f64, skip_ptr,
                NULL, NULL, NULL, NULL, stream);
            if (err != cudaSuccess) return err;

            err = qw_sample_detail::launch_exp_minp_sum_cand_full(
                0, vl_j, use_pres ? d_presence : NULL, NULL, ep, use_cand ? NULL : sc->work_probs,
                vocab_size, presence_penalty, inv_temp, log_min_p, use_min_p, use_cand,
                sc->d_meta_f64, sc->block_sum, sc->cand_idx, sc->cand_prob, sc->d_meta_u32, skip_ptr, stream);
        }
        if (err != cudaSuccess) return err;

        if (use_cand) {
            sample_cand_spec_verify_row_kernel<<<1, SAMPLE_THREADS, 0, stream>>>(
                sc->block_sum, sc->cand_idx, sc->cand_prob, vocab_size,
                top_k, top_p, do_topk, do_topp, j, draft_ids[j],
                draft_q_probs[j], rr[j], rr[j + 1], draft_is_onehot[j], draft_is_stop[j],
                draft_is_onehot[j] ? NULL : (d_q_probs_batch + (size_t)j * q_stride),
                v_short_eff, tail_start_eff, sc->d_meta_u32);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
        } else {
            err = qw_sample_detail::launch_normalize_probs(
                sc->work_probs, sc->block_sum, sc->d_meta_u32, d_p_prob, vocab_size,
                draft_ids[j], sc->d_meta_u32 + META_ROW_STATUS + j,
                sc->d_meta_f64 + META_ROW_PEEK_BASE + j * 2, skip_ptr, stream);
            if (err != cudaSuccess) return err;

            sample_spec_decide_kernel<<<1, 1, 0, stream>>>(
                j, draft_q_probs[j], rr[j], draft_is_stop[j], sc->d_meta_u32, sc->d_meta_f64);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;

            const uint32_t *do_res_ptr = sc->d_meta_u32 + META_ROW_DO_RES + j;
            if (draft_is_onehot[j]) {
                err = qw_sample_detail::launch_residual_onehot_probs(
                    d_p_prob, draft_ids[j], sc->work_probs, vocab_size, sc->block_sum, do_res_ptr, stream);
            } else {
                err = qw_sample_detail::launch_residual_shortlist_probs(
                    d_p_prob, d_q_probs_batch + (size_t)j * q_stride, sc->work_probs,
                    vocab_size, v_short_eff, tail_start_eff, sc->block_sum, do_res_ptr, stream);
            }
            if (err != cudaSuccess) return err;

            err = qw_sample_detail::launch_residual_fallback(
                d_p_prob, sc->work_probs, vocab_size, sc->block_sum, sc->hist_mass, sc->d_meta_u32, do_res_ptr, stream);
            if (err != cudaSuccess) return err;

            err = qw_sample_detail::launch_cdf_draw(
                sc->work_probs, vocab_size, rr[j + 1], sc->block_sum, sc->hist_mass,
                sc->d_meta_u32, NULL, -1, NULL,
                sc->d_meta_u32 + META_RES_TOK + j, NULL, do_res_ptr, NULL, stream);
            if (err != cudaSuccess) return err;
        }
    }

    /* Bonus row D_eff (runs ONLY when all D_eff drafts accepted and none is stop!). */
    int launch_bonus = !draft_is_stop[D_eff - 1];
    if (launch_bonus) {
        const float *vl_bonus = d_logits_batch + (size_t)D_eff * (size_t)vocab_size;
        const uint32_t *mask_b = (d_allowed_masks != NULL) ? d_allowed_masks[D_eff] : NULL;
        qw_extra_pen_t ep = use_pres ? make_extra_pen(draft_ids, D_eff) : make_extra_pen(NULL, 0);

        if (mask_b != NULL) {
            err = qw_sample_detail::launch_prep_max_full(
                1, vl_bonus, use_pres ? d_presence : NULL, mask_b, vocab_size, presence_penalty, ep,
                sc->block_max, sc->block_idx,
                sc->cand_prob + SAMPLE_FB_OFF, sc->cand_idx + SAMPLE_FB_OFF, d_state, stream);
            if (err != cudaSuccess) return err;

            err = qw_sample_detail::launch_reduce_max(
                sc->block_max, sc->block_idx, vocab_size, sc->d_meta_u32, sc->d_meta_f64, d_state,
                sc->cand_prob + SAMPLE_FB_OFF, sc->cand_idx + SAMPLE_FB_OFF, NULL, NULL, stream);
            if (err != cudaSuccess) return err;

            err = qw_sample_detail::launch_exp_minp_sum_cand_full(
                1, vl_bonus, use_pres ? d_presence : NULL, mask_b, ep, use_cand ? NULL : sc->work_probs,
                vocab_size, presence_penalty, inv_temp, log_min_p, use_min_p, use_cand,
                sc->d_meta_f64, sc->block_sum, sc->cand_idx, sc->cand_prob, sc->d_meta_u32, d_state, stream);
        } else {
            err = qw_sample_detail::launch_prep_max_full(
                0, vl_bonus, use_pres ? d_presence : NULL, NULL, vocab_size, presence_penalty, ep,
                sc->block_max, sc->block_idx, NULL, NULL, d_state, stream);
            if (err != cudaSuccess) return err;

            err = qw_sample_detail::launch_reduce_max(
                sc->block_max, sc->block_idx, vocab_size, sc->d_meta_u32, sc->d_meta_f64, d_state,
                NULL, NULL, NULL, NULL, stream);
            if (err != cudaSuccess) return err;

            err = qw_sample_detail::launch_exp_minp_sum_cand_full(
                0, vl_bonus, use_pres ? d_presence : NULL, NULL, ep, use_cand ? NULL : sc->work_probs,
                vocab_size, presence_penalty, inv_temp, log_min_p, use_min_p, use_cand,
                sc->d_meta_f64, sc->block_sum, sc->cand_idx, sc->cand_prob, sc->d_meta_u32, d_state, stream);
        }
        if (err != cudaSuccess) return err;

        if (use_cand) {
            err = qw_sample_detail::launch_cand_select_draw(
                sc->block_sum, sc->cand_idx, sc->cand_prob, vocab_size,
                top_k, top_p, do_topk, do_topp, rr[D_eff], -1,
                sc->d_meta_u32, sc->d_meta_u32 + META_OUT_TOK, NULL, NULL, d_state, NULL, stream);
        } else {
            err = qw_sample_detail::launch_cdf_draw(
                sc->work_probs, vocab_size, rr[D_eff], sc->block_sum, NULL,
                sc->d_meta_u32, NULL, -1, NULL,
                sc->d_meta_u32 + META_OUT_TOK, d_state, NULL, NULL, stream);
        }
        if (err != cudaSuccess) return err;
    }

    /* ---- Single Host Sync (pinned host staging) ---- */
    uint32_t *h_meta = sc->h_meta_u32;
    err = cudaMemcpyAsync(h_meta, sc->d_meta_u32, 48u * sizeof(uint32_t),
                          cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return err;
    err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) return err;

    int n_acc = 0;
    int n_extra = 0;
    int n_out = 0;
    int rng_used = 0;
    int done = 0;
    int fallback_row = -1;

    for (int j = 0; j < D_eff; j++) {
        uint32_t acc_code = h_meta[META_ROW_ACC + j];
        if (acc_code == 2u) {
            fallback_row = j;
            break;
        }
        if (acc_code == 1u) {
            out_tokens[j] = draft_ids[j];
            n_acc++;
            if (draft_is_stop[j]) {
                n_out = j + 1;
                n_extra = j;
                rng_used = j + 1;
                done = 1;
                break;
            }
            n_extra = j + 1;
        } else {
            out_tokens[j] = (int32_t)h_meta[META_RES_TOK + j];
            n_out = j + 1;
            n_extra = j;
            rng_used = j + 2;
            done = 1;
            break;
        }
    }

    if (fallback_row >= 0) {
        /* Rare (<0.01%) cand_cnt > 2048 radix fallback starting from fallback_row. */
        const uint8_t *d_pres_cur = NULL;
        if (use_pres) {
            if (!d_temp_presence) return cudaErrorInvalidValue;
            err = cudaMemcpyAsync(d_temp_presence, d_presence, (size_t)vocab_size,
                                  cudaMemcpyDeviceToDevice, stream);
            if (err != cudaSuccess) return err;
            for (int r = 0; r < fallback_row; r++) {
                err = cudaMemsetAsync(d_temp_presence + draft_ids[r], 1, 1u, stream);
                if (err != cudaSuccess) return err;
            }
            d_pres_cur = d_temp_presence;
        }
        for (int r = fallback_row; r < D_eff; r++) {
            const float *vl_r = d_logits_batch + (size_t)r * (size_t)vocab_size;
            const uint32_t *mask_r = (d_allowed_masks != NULL) ? d_allowed_masks[r] : NULL;
            float p_val = 0.0f;
            float q_val = draft_q_probs[r];
            err = qw_sample_dist_peek_masked_gpu(
                vl_r, d_pres_cur, mask_r, vocab_size,
                temperature, top_p, top_k, min_p, presence_penalty,
                0.0f, sc, d_p_prob, NULL, draft_ids[r], &p_val, NULL, stream);
            if (err != cudaSuccess) return err;

            if (q_val > 0.0f && (p_val >= q_val || (double)rr[r] * (double)q_val < (double)p_val)) {
                out_tokens[r] = draft_ids[r];
                n_acc++;
                if (draft_is_stop[r]) {
                    n_out = r + 1;
                    n_extra = r;
                    rng_used = r + 1;
                    done = 1;
                    break;
                }
                if (use_pres) {
                    err = cudaMemsetAsync(d_temp_presence + draft_ids[r], 1, 1u, stream);
                    if (err != cudaSuccess) return err;
                }
                n_extra = r + 1;
            } else {
                int32_t y_res = 0;
                if (draft_is_onehot[r]) {
                    err = qw_sample_residual_onehot_gpu(
                        d_p_prob, draft_ids[r], vocab_size, rr[r + 1], sc, &y_res, stream);
                } else {
                    err = qw_sample_residual_shortlist_gpu(
                        d_p_prob, d_q_probs_batch + (size_t)r * q_stride, vocab_size,
                        v_short, tail_start, rr[r + 1], sc, &y_res, stream);
                }
                if (err != cudaSuccess) return err;
                out_tokens[r] = y_res;
                n_out = r + 1;
                n_extra = r;
                rng_used = r + 2;
                done = 1;
                break;
            }
        }
        if (!done) {
            int32_t y_bonus = 0;
            const float *vl_bonus = d_logits_batch + (size_t)D_eff * (size_t)vocab_size;
            const uint32_t *mask_b = (d_allowed_masks != NULL) ? d_allowed_masks[D_eff] : NULL;
            err = qw_sample_masked_gpu(
                vl_bonus, d_pres_cur, mask_b, vocab_size,
                temperature, top_p, top_k, min_p, presence_penalty,
                rr[D_eff], sc, &y_bonus, stream);
            if (err != cudaSuccess) return err;
            out_tokens[D_eff] = y_bonus;
            n_out = D_eff + 1;
            n_extra = D_eff;
            rng_used = D_eff + 1;
        }
    } else if (!done) {
        uint32_t bonus_u32 = h_meta[META_OUT_TOK];
        if (use_cand && bonus_u32 == 0xFFFFFFFFu) {
            /* Rare (<0.01%) bonus-row radix fallback: materialize work_probs for bonus row. */
            const float *vl_bonus = d_logits_batch + (size_t)D_eff * (size_t)vocab_size;
            const uint32_t *mask_b = (d_allowed_masks != NULL) ? d_allowed_masks[D_eff] : NULL;
            qw_extra_pen_t ep = use_pres ? make_extra_pen(draft_ids, D_eff) : make_extra_pen(NULL, 0);
            err = qw_sample_detail::launch_exp_minp_sum_cand_full(
                mask_b != NULL ? 1 : 0, vl_bonus, use_pres ? d_presence : NULL, mask_b, ep, sc->work_probs,
                vocab_size, presence_penalty, inv_temp, log_min_p, use_min_p, 0,
                sc->d_meta_f64, sc->block_sum, sc->cand_idx, sc->cand_prob, sc->d_meta_u32, NULL, stream);
            if (err != cudaSuccess) return err;
            if (do_topk) {
                err = qw_sample_detail::run_radix_filter(sc, vocab_size, top_k, 1.0f, 0, stream);
                if (err != cudaSuccess) return err;
            }
            if (do_topp) {
                err = qw_sample_detail::run_radix_filter(sc, vocab_size, 0, top_p, 1, stream);
                if (err != cudaSuccess) return err;
            }
            err = qw_sample_detail::launch_cdf_draw(
                sc->work_probs, vocab_size, rr[D_eff], sc->block_sum, NULL,
                sc->d_meta_u32, NULL, -1, NULL, NULL, NULL, NULL, NULL, stream);
            if (err != cudaSuccess) return err;
            err = cudaMemcpyAsync(sc->h_meta_u32, sc->d_meta_u32 + META_OUT_TOK, sizeof(uint32_t),
                                  cudaMemcpyDeviceToHost, stream);
            if (err != cudaSuccess) return err;
            err = cudaStreamSynchronize(stream);
            if (err != cudaSuccess) return err;
            bonus_u32 = sc->h_meta_u32[0];
        }
        out_tokens[D_eff] = (int32_t)bonus_u32;
        n_out = D_eff + 1;
        n_extra = D_eff;
        rng_used = D_eff + 1;
    }

    *out_n_tokens = n_out;
    *out_n_accepted = n_acc;
    *out_n_commit_extra = n_extra;
    *out_rng_consumed = rng_used;
    return cudaSuccess;
}

extern "C" cudaError_t qw_sample_spec_verify_batch_gpu(
    const float *d_logits_batch,
    const uint8_t *d_presence,
    uint8_t *d_temp_presence,
    int D_eff,
    int vocab_size,
    float temperature,
    float top_p,
    int top_k,
    float min_p,
    float presence_penalty,
    const int32_t *draft_ids,
    const float *draft_q_probs,
    const int *draft_is_onehot,
    const int *draft_is_stop,
    const float *d_q_probs_batch,
    size_t q_stride,
    int v_short,
    int tail_start,
    const float *rand_r,
    qw_sample_scratch *sc,
    float *d_p_prob,
    int32_t *out_tokens,
    int *out_n_tokens,
    int *out_n_accepted,
    int *out_n_commit_extra,
    int *out_rng_consumed,
    cudaStream_t stream
) {
    return qw_sample_spec_verify_batch_masked_gpu(
        d_logits_batch, d_presence, d_temp_presence, NULL,
        D_eff, vocab_size, temperature, top_p, top_k, min_p, presence_penalty,
        draft_ids, draft_q_probs, draft_is_onehot, draft_is_stop,
        d_q_probs_batch, q_stride, v_short, tail_start, rand_r, sc, d_p_prob,
        out_tokens, out_n_tokens, out_n_accepted, out_n_commit_extra, out_rng_consumed,
        stream);
}
