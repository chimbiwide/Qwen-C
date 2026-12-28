#include "sample_internal.cuh"

/*
 * Fast-path exact top_k + top_p + vocab-order CDF draw on compacted candidates (<= 2048).
 * Strictly equivalent to full-vocab radix + CDF whenever:
 *   1) cand_cnt <= SAMPLE_CAND_CAP
 *   2) !do_topk || cand_cnt >= top_k
 *   3) !do_topp || cand_mass_sufficient (guaranteed no excluded p < SAMPLE_CAND_THRESH can enter)
 * Otherwise writes *out_tok_slot = 0xFFFFFFFFu so host triggers exact full-vocab radix fallback.
 */
__global__ void sample_cand_select_draw_kernel(
    const double * __restrict__ block_sum,
    const int32_t * __restrict__ cand_idx,
    const float * __restrict__ cand_prob,
    int vocab_size,
    int top_k,
    float top_p,
    int do_topk,
    int do_topp,
    float rand_u,
    int32_t peek_idx,
    const uint32_t * __restrict__ meta_u32,
    uint32_t * __restrict__ out_tok_slot,
    double * __restrict__ out_peek_top1_f64,
    float * __restrict__ out_probs_norm,
    const uint32_t * __restrict__ skip_if_nz = NULL,
    uint8_t * __restrict__ out_presence_upd = NULL
) {
    if (skip_if_nz != NULL && *skip_if_nz != 0u) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    __shared__ float s_p[SAMPLE_CAND_CAP];
    __shared__ int32_t s_i[SAMPLE_CAND_CAP];
    __shared__ double s_w[8];
    __shared__ double s_tot;
    __shared__ double s_top1_raw;
    __shared__ int s_lim;
    __shared__ int s_fail;

    /* Compute exact total_sum_exp from block_sum[0..255]. */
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
            *out_tok_slot = bt;
            if (out_presence_upd != NULL && bt < (uint32_t)vocab_size) out_presence_upd[bt] = 1u;
            if (out_peek_top1_f64 != NULL) {
                double pk = (peek_idx < 0 || (uint32_t)peek_idx == bt) ? 1.0 : 0.0;
                out_peek_top1_f64[0] = pk;
                out_peek_top1_f64[1] = 1.0;
            }
            if (out_probs_norm != NULL && bt < (uint32_t)vocab_size) out_probs_norm[bt] = 1.0f;
        }
        return;
    }

    uint32_t cnt = meta_u32[META_CAND_CNT];
    int has_tail = (meta_u32[META_HAS_TAIL_NZ] != 0u);
    if (cnt == 0u || cnt > (uint32_t)SAMPLE_CAND_CAP ||
        (do_topk && !do_topp && has_tail && cnt < (uint32_t)top_k)) {
        if (tid == 0) *out_tok_slot = 0xFFFFFFFFu;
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

    /* Apply exact top_k and top_p cutoffs on sorted candidates. */
    if (tid == 0) {
        s_top1_raw = (double)s_p[0];
        s_fail = 0;
        int partial_topk = (do_topk && has_tail && (int)cnt < top_k);
        int k_lim = (do_topk && !partial_topk && top_k < (int)cnt) ? top_k : (int)cnt;
        int final_lim = k_lim;

        if (partial_topk) {
            /*
             * Peaked-distribution exact interval proof (do_topk && do_topp && cnt < top_k):
             * Every omitted token has p < SAMPLE_CAND_THRESH, so the exact top_k mass ref_total lies in:
             *   [cand_sum, min(s_tot, cand_sum + (top_k - cnt) * SAMPLE_CAND_THRESH)].
             * If top_p selects the exact same prefix length <= cnt for BOTH endpoints, no omitted
             * token can ever enter or shift the cutoff -> bit-exact match with full-vocab radix!
             */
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
                        /* Tail tokens < SAMPLE_CAND_THRESH are required to reach top_p. */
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
        if (tid == 0) *out_tok_slot = 0xFFFFFFFFu;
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

    /* Sort surviving candidates ascending by vocab idx for exact vocab-order CDF draw. */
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

    __shared__ double s_kept_tot;
    if (tid == 0) {
        double kept_total = 0.0;
        for (int j = 0; j < final_lim; j++) kept_total += (double)s_p[j];
        s_kept_tot = kept_total;
        uint32_t out_tok_u32;
        double drawn_prob = 1.0;
        double top1_prob = 1.0;
        if (!(kept_total > 0.0)) {
            out_tok_u32 = meta_u32[META_BEST_TOK];
        } else {
            double inv_kt = 1.0 / kept_total;
            double target = (double)rand_u * kept_total;
            double acc = 0.0;
            int32_t out = s_i[final_lim - 1];
            double out_p = (double)s_p[final_lim - 1];
            for (int j = 0; j < final_lim; j++) {
                double p = (double)s_p[j];
                if (p > 0.0) {
                    out = s_i[j];
                    out_p = p;
                    acc += p;
                    if (acc > target) break;
                }
            }
            out_tok_u32 = (uint32_t)out;
            drawn_prob = (double)((float)(out_p * inv_kt));
            top1_prob = (double)((float)(s_top1_raw * inv_kt));
        }
        *out_tok_slot = out_tok_u32;
        if (out_presence_upd != NULL && out_tok_u32 < (uint32_t)vocab_size) {
            out_presence_upd[out_tok_u32] = 1u;
        }
        if (out_peek_top1_f64 != NULL) {
            double peek_prob = drawn_prob;
            if (peek_idx >= 0) {
                if (!(kept_total > 0.0)) {
                    peek_prob = ((uint32_t)peek_idx == out_tok_u32) ? 1.0 : 0.0;
                } else {
                    int lo = 0, hi = final_lim - 1;
                    peek_prob = 0.0;
                    while (lo <= hi) {
                        int mid = (lo + hi) >> 1;
                        int32_t iv = s_i[mid];
                        if (iv == peek_idx) {
                            peek_prob = (double)((float)((double)s_p[mid] * (1.0 / kept_total)));
                            break;
                        } else if (iv < peek_idx) {
                            lo = mid + 1;
                        } else {
                            hi = mid - 1;
                        }
                    }
                }
            }
            out_peek_top1_f64[0] = peek_prob;
            out_peek_top1_f64[1] = top1_prob;
        }
    }
    __syncthreads();
    if (out_probs_norm != NULL) {
        double kt = s_kept_tot;
        if (kt > 0.0) {
            double inv_kt = 1.0 / kt;
            for (int j = tid; j < final_lim; j += SAMPLE_THREADS) {
                int32_t idx = s_i[j];
                if (idx >= 0 && idx < vocab_size) {
                    out_probs_norm[idx] = (float)((double)s_p[j] * inv_kt);
                }
            }
        } else if (tid == 0) {
            uint32_t bt = meta_u32[META_BEST_TOK];
            if (bt < (uint32_t)vocab_size) out_probs_norm[bt] = 1.0f;
        }
    }
}

namespace qw_sample_detail {

cudaError_t launch_cand_select_draw(
    const double *block_sum,
    const int32_t *cand_idx,
    const float *cand_prob,
    int vocab_size,
    int top_k,
    float top_p,
    int do_topk,
    int do_topp,
    float rand_u,
    int32_t peek_idx,
    const uint32_t *meta_u32,
    uint32_t *out_tok_slot,
    double *out_peek_top1_f64,
    float *out_probs_norm,
    const uint32_t *skip_if_nz,
    uint8_t *out_presence_upd,
    cudaStream_t stream
) {
    sample_cand_select_draw_kernel<<<1, SAMPLE_THREADS, 0, stream>>>(
        block_sum, cand_idx, cand_prob, vocab_size,
        top_k, top_p, do_topk, do_topp, rand_u, peek_idx,
        meta_u32, out_tok_slot, out_peek_top1_f64, out_probs_norm,
        skip_if_nz, out_presence_upd);
    return cudaGetLastError();
}

} /* namespace qw_sample_detail */

static inline size_t sample_align256(size_t n) {
    return (n + 255u) & ~(size_t)255u;
}

extern "C" int qw_sample_scratch_alloc(qw_sample_scratch *sc, int vocab_size) {
    if (!sc || vocab_size <= 0) return -1;
    memset(sc, 0, sizeof(*sc));
    sc->vocab_size = vocab_size;
    /* Allocate SAMPLE_MAX_BATCH (8) slots per scratch array inside 1 slab (~180 KB) for true parallel batch sampling. */
    size_t o_bmax  = 0;
    size_t o_bidx  = sample_align256(o_bmax  + (size_t)SAMPLE_MAX_BATCH * SAMPLE_BLOCKS * sizeof(float));
    size_t o_bsum  = sample_align256(o_bidx  + (size_t)SAMPLE_MAX_BATCH * SAMPLE_BLOCKS * sizeof(int32_t));
    size_t o_hcnt  = sample_align256(o_bsum  + (size_t)SAMPLE_MAX_BATCH * SAMPLE_BLOCKS * sizeof(double));
    size_t o_hmass = sample_align256(o_hcnt  + 256u * sizeof(uint32_t));
    size_t o_cidx  = sample_align256(o_hmass + 256u * sizeof(double));
    size_t o_cprob = sample_align256(o_cidx  + (size_t)SAMPLE_MAX_BATCH * SAMPLE_CAND_CAP * sizeof(int32_t));
    size_t o_mu32  = sample_align256(o_cprob + (size_t)SAMPLE_MAX_BATCH * SAMPLE_CAND_CAP * sizeof(float));
    size_t o_mf64  = sample_align256(o_mu32  + (size_t)SAMPLE_MAX_BATCH * 64u * sizeof(uint32_t));
    size_t slab_sz = sample_align256(o_mf64  + (size_t)SAMPLE_MAX_BATCH * 32u * sizeof(double));

    if (cudaMalloc((void **)&sc->work_probs, (size_t)vocab_size * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&sc->d_small_slab, slab_sz) != cudaSuccess ||
        cudaHostAlloc((void **)&sc->h_meta_u32, 64u * sizeof(uint32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void **)&sc->h_meta_f64, 32u * sizeof(double), cudaHostAllocDefault) != cudaSuccess) {
        qw_sample_scratch_free(sc);
        return -1;
    }
    uint8_t *base = (uint8_t *)sc->d_small_slab;
    sc->block_max  = (float *)(base + o_bmax);
    sc->block_idx  = (int32_t *)(base + o_bidx);
    sc->block_sum  = (double *)(base + o_bsum);
    sc->hist_cnt   = (uint32_t *)(base + o_hcnt);
    sc->hist_mass  = (double *)(base + o_hmass);
    sc->cand_idx   = (int32_t *)(base + o_cidx);
    sc->cand_prob  = (float *)(base + o_cprob);
    sc->d_meta_u32 = (uint32_t *)(base + o_mu32);
    sc->d_meta_f64 = (double *)(base + o_mf64);
    return 0;
}

extern "C" void qw_sample_scratch_free(qw_sample_scratch *sc) {
    if (!sc) return;
    cudaFree(sc->work_probs);
    cudaFree(sc->d_small_slab);
    if (sc->h_meta_u32) cudaFreeHost(sc->h_meta_u32);
    if (sc->h_meta_f64) cudaFreeHost(sc->h_meta_f64);
    memset(sc, 0, sizeof(*sc));
}

extern "C" cudaError_t qw_sample_masked_gpu(
    const float *d_logits,
    const uint8_t *d_presence,
    const uint32_t *d_allowed_mask,
    int vocab_size,
    float temperature,
    float top_p,
    int top_k,
    float min_p,
    float presence_penalty,
    float rand_u,
    qw_sample_scratch *sc,
    int32_t *out_token,
    cudaStream_t stream
) {
    if (!d_logits || !sc || !out_token || vocab_size <= 0 || vocab_size > sc->vocab_size) {
        return cudaErrorInvalidValue;
    }

    int is_greedy = !(temperature > 0.0f) || !isfinite(temperature) || top_k == 1
        || (isfinite(top_p) && top_p <= 0.0f);
    int do_topk = (!is_greedy && top_k > 1 && top_k < vocab_size);
    int do_topp = (!is_greedy && top_p > 0.0f && top_p < 1.0f);
    int use_cand = (do_topk || do_topp);
    float inv_temp = is_greedy ? 1.0f : (1.0f / temperature);
    cudaError_t err;

    if (d_allowed_mask == NULL) {
        err = qw_sample_detail::launch_prep_max(
            d_logits, d_presence, vocab_size, presence_penalty, sc->block_max, sc->block_idx, stream);
        if (err != cudaSuccess) return err;

        err = qw_sample_detail::launch_reduce_max(
            sc->block_max, sc->block_idx, vocab_size, sc->d_meta_u32, sc->d_meta_f64,
            NULL, NULL, NULL, NULL, NULL, stream);
        if (err != cudaSuccess) return err;
    } else {
        qw_extra_pen_t no_extra = make_extra_pen(NULL, 0);
        err = qw_sample_detail::launch_prep_max_full(
            1, d_logits, d_presence, d_allowed_mask, vocab_size, presence_penalty, no_extra,
            sc->block_max, sc->block_idx,
            sc->cand_prob + SAMPLE_FB_OFF, sc->cand_idx + SAMPLE_FB_OFF, NULL, stream);
        if (err != cudaSuccess) return err;

        err = qw_sample_detail::launch_reduce_max(
            sc->block_max, sc->block_idx, vocab_size, sc->d_meta_u32, sc->d_meta_f64, NULL,
            sc->cand_prob + SAMPLE_FB_OFF, sc->cand_idx + SAMPLE_FB_OFF, NULL, NULL, stream);
        if (err != cudaSuccess) return err;
    }

    if (!is_greedy) {
        int use_min_p = (isfinite(min_p) && min_p > 0.0f);
        float log_min_p = !use_min_p ? -INFINITY : ((min_p >= 1.0f) ? 0.0f : logf(min_p));

        if (rand_u < 0.0f) rand_u = 0.0f;
        if (rand_u >= 1.0f) rand_u = 0.99999994f;

        if (d_allowed_mask == NULL) {
            err = qw_sample_detail::launch_exp_minp_sum_cand(
                d_logits, d_presence, -1, use_cand ? NULL : sc->work_probs, vocab_size, presence_penalty,
                inv_temp, log_min_p, use_min_p, use_cand,
                sc->d_meta_f64, sc->block_sum, sc->cand_idx, sc->cand_prob, sc->d_meta_u32, stream);
        } else {
            qw_extra_pen_t no_extra = make_extra_pen(NULL, 0);
            err = qw_sample_detail::launch_exp_minp_sum_cand_full(
                1, d_logits, d_presence, d_allowed_mask, no_extra, use_cand ? NULL : sc->work_probs,
                vocab_size, presence_penalty, inv_temp, log_min_p, use_min_p, use_cand,
                sc->d_meta_f64, sc->block_sum, sc->cand_idx, sc->cand_prob, sc->d_meta_u32, NULL, stream);
        }
        if (err != cudaSuccess) return err;

        if (use_cand) {
            sample_cand_select_draw_kernel<<<1, SAMPLE_THREADS, 0, stream>>>(
                sc->block_sum, sc->cand_idx, sc->cand_prob, vocab_size,
                top_k, top_p, do_topk, do_topp, rand_u, -1,
                sc->d_meta_u32, sc->d_meta_u32 + META_OUT_TOK, NULL, NULL);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
        } else {
            err = qw_sample_detail::launch_cdf_draw(
                sc->work_probs, vocab_size, rand_u, sc->block_sum, NULL,
                sc->d_meta_u32, NULL, -1, NULL, NULL, NULL, NULL, NULL, stream);
            if (err != cudaSuccess) return err;
        }
    }

    err = cudaMemcpyAsync(sc->h_meta_u32, sc->d_meta_u32 + META_OUT_TOK, sizeof(uint32_t),
                          cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return err;
    err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) return err;
    uint32_t tok_u32 = sc->h_meta_u32[0];

    if (!is_greedy && use_cand && tok_u32 == 0xFFFFFFFFu) {
        int use_min_p = (isfinite(min_p) && min_p > 0.0f);
        float log_min_p = !use_min_p ? -INFINITY : ((min_p >= 1.0f) ? 0.0f : logf(min_p));
        if (d_allowed_mask == NULL) {
            err = qw_sample_detail::launch_exp_minp_sum_cand(
                d_logits, d_presence, -1, sc->work_probs, vocab_size, presence_penalty,
                inv_temp, log_min_p, use_min_p, 0,
                sc->d_meta_f64, sc->block_sum, sc->cand_idx, sc->cand_prob, sc->d_meta_u32, stream);
        } else {
            qw_extra_pen_t no_extra = make_extra_pen(NULL, 0);
            err = qw_sample_detail::launch_exp_minp_sum_cand_full(
                1, d_logits, d_presence, d_allowed_mask, no_extra, sc->work_probs,
                vocab_size, presence_penalty, inv_temp, log_min_p, use_min_p, 0,
                sc->d_meta_f64, sc->block_sum, sc->cand_idx, sc->cand_prob, sc->d_meta_u32, NULL, stream);
        }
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
            sc->work_probs, vocab_size, rand_u, sc->block_sum, NULL,
            sc->d_meta_u32, NULL, -1, NULL, NULL, NULL, NULL, NULL, stream);
        if (err != cudaSuccess) return err;
        err = cudaMemcpyAsync(sc->h_meta_u32, sc->d_meta_u32 + META_OUT_TOK, sizeof(uint32_t),
                              cudaMemcpyDeviceToHost, stream);
        if (err != cudaSuccess) return err;
        err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) return err;
        tok_u32 = sc->h_meta_u32[0];
    }

    *out_token = (int32_t)tok_u32;
    return cudaSuccess;
}

extern "C" cudaError_t qw_sample_gpu_masked(
    const float *d_logits,
    const uint8_t *d_presence,
    const uint32_t *d_allowed_mask,
    int vocab_size,
    float temperature,
    float top_p,
    int top_k,
    float min_p,
    float presence_penalty,
    float rand_u,
    qw_sample_scratch *sc,
    int32_t *out_token,
    cudaStream_t stream
) {
    return qw_sample_masked_gpu(
        d_logits, d_presence, d_allowed_mask, vocab_size,
        temperature, top_p, top_k, min_p, presence_penalty, rand_u,
        sc, out_token, stream);
}

extern "C" cudaError_t qw_sample_gpu(
    const float *d_logits,
    const uint8_t *d_presence,
    int vocab_size,
    float temperature,
    float top_p,
    int top_k,
    float min_p,
    float presence_penalty,
    float rand_u,
    qw_sample_scratch *sc,
    int32_t *out_token,
    cudaStream_t stream
) {
    return qw_sample_masked_gpu(
        d_logits, d_presence, NULL, vocab_size,
        temperature, top_p, top_k, min_p, presence_penalty, rand_u,
        sc, out_token, stream);
}
