#include "sample_internal.cuh"

__global__ void sample_residual_probs_kernel(
    const float * __restrict__ p_probs,
    const float * __restrict__ q_probs,
    float * __restrict__ work_probs,
    int vocab_size,
    double * __restrict__ block_sum
) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int chunk = (vocab_size + SAMPLE_BLOCKS - 1) / SAMPLE_BLOCKS;
    int start = bid * chunk;
    int end = start + chunk;
    if (end > vocab_size) end = vocab_size;

    double sum = 0.0;
    for (int i = start + tid; i < end; i += SAMPLE_THREADS) {
        float d = p_probs[i] - q_probs[i];
        float r = (d > 0.0f && isfinite(d)) ? d : 0.0f;
        work_probs[i] = r;
        sum += (double)r;
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
    __shared__ double s_sum[8];
    if (lane == 0) s_sum[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        double tot = (lane < 8) ? s_sum[lane] : 0.0;
        for (int off = 4; off > 0; off >>= 1) tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
        if (lane == 0) block_sum[bid] = tot;
    }
}

__global__ void sample_residual_fallback_kernel(
    const float * __restrict__ src_probs,
    float * __restrict__ work_probs,
    int vocab_size,
    const double * __restrict__ res_block_sum,
    double * __restrict__ fallback_block_sum,
    uint32_t * __restrict__ meta_u32,
    const uint32_t * __restrict__ run_if_nz = NULL
) {
    if (run_if_nz != NULL && *run_if_nz == 0u) return;
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    __shared__ double s_w[8];
    __shared__ double s_tot;

    double bs = res_block_sum[tid];
    for (int off = 16; off > 0; off >>= 1) bs += __shfl_down_sync(0xFFFFFFFFu, bs, off);
    if (lane == 0) s_w[warp] = bs;
    __syncthreads();
    if (warp == 0) {
        double t = (lane < 8) ? s_w[lane] : 0.0;
        for (int off = 4; off > 0; off >>= 1) t += __shfl_down_sync(0xFFFFFFFFu, t, off);
        if (lane == 0) s_tot = t;
    }
    __syncthreads();

    if (s_tot > 0.0) return;

    int chunk = (vocab_size + SAMPLE_BLOCKS - 1) / SAMPLE_BLOCKS;
    int start = bid * chunk;
    int end = start + chunk;
    if (end > vocab_size) end = vocab_size;

    double sum = 0.0;
    for (int i = start + tid; i < end; i += SAMPLE_THREADS) {
        float p = src_probs[i];
        if (!(p > 0.0f) || !isfinite(p)) p = 0.0f;
        work_probs[i] = p;
        sum += (double)p;
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
    if (lane == 0) s_w[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        double tot = (lane < 8) ? s_w[lane] : 0.0;
        for (int off = 4; off > 0; off >>= 1) tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
        if (lane == 0) fallback_block_sum[bid] = tot;
    }
    if (bid == 0 && tid == 0) meta_u32[META_BEST_TOK] = 0u;
}

__global__ void sample_prep_max_extra_kernel(
    const float * __restrict__ logits,
    const uint8_t * __restrict__ presence,
    int vocab_size,
    float presence_penalty,
    int32_t ex0, int32_t ex1, int32_t ex2,
    float * __restrict__ block_max,
    int32_t * __restrict__ block_idx
) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int stride = gridDim.x * blockDim.x;
    int use_pres = (presence != NULL && presence_penalty != 0.0f);

    float best_v = -INFINITY;
    int32_t best_i = vocab_size;

    for (int i = bid * blockDim.x + tid; i < vocab_size; i += stride) {
        float v = logits[i];
        if (!isfinite(v)) {
            v = -INFINITY;
        } else if (use_pres && (presence[i] != 0 || i == ex0 || i == ex1 || i == ex2)) {
            v -= presence_penalty;
        }
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) { s_v[warp] = best_v; s_i[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_v[lane] : -INFINITY;
        int32_t idx = (lane < 8) ? s_i[lane] : vocab_size;
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) { block_max[bid] = v; block_idx[bid] = idx; }
    }
}

__global__ void sample_reduce_max_slot_kernel(
    const float * __restrict__ block_max,
    const int32_t * __restrict__ block_idx,
    int vocab_size,
    int32_t * __restrict__ out_slot
) {
    int tid = threadIdx.x;
    float v = block_max[tid];
    int32_t idx = block_idx[tid];
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
        int32_t oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) { s_v[warp] = v; s_i[warp] = idx; }
    __syncthreads();
    if (warp == 0) {
        float bv = (lane < 8) ? s_v[lane] : -INFINITY;
        int32_t bi = (lane < 8) ? s_i[lane] : vocab_size;
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            *out_slot = (bi >= 0 && bi < vocab_size) ? bi : 0;
        }
    }
}

__global__ void sample_prep_top2_kernel(
    const float * __restrict__ logits,
    const uint8_t * __restrict__ presence,
    int vocab_size,
    float presence_penalty,
    float * __restrict__ block_max1,
    int32_t * __restrict__ block_idx1,
    float * __restrict__ block_max2
) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int chunk = (vocab_size + SAMPLE_BLOCKS - 1) / SAMPLE_BLOCKS;
    int start = bid * chunk;
    int end = start + chunk;
    if (end > vocab_size) end = vocab_size;

    int use_pres = (presence != NULL && presence_penalty != 0.0f);
    float v1 = -INFINITY, v2 = -INFINITY;
    int32_t i1 = vocab_size;
    for (int i = start + tid; i < end; i += SAMPLE_THREADS) {
        float x = logits[i];
        if (!isfinite(x)) x = -INFINITY;
        else if (use_pres && presence[i]) x -= presence_penalty;
        if (x > v1 || (x == v1 && i < i1)) {
            v2 = v1; v1 = x; i1 = i;
        } else if (x > v2) {
            v2 = x;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov1 = __shfl_down_sync(0xFFFFFFFFu, v1, off);
        int32_t oi1 = __shfl_down_sync(0xFFFFFFFFu, i1, off);
        float ov2 = __shfl_down_sync(0xFFFFFFFFu, v2, off);
        if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) {
            v2 = fmaxf(v1, ov2); v1 = ov1; i1 = oi1;
        } else {
            v2 = fmaxf(v2, ov1);
        }
    }
    __shared__ float s_v1[8], s_v2[8];
    __shared__ int32_t s_i1[8];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) { s_v1[warp] = v1; s_v2[warp] = v2; s_i1[warp] = i1; }
    __syncthreads();
    if (warp == 0) {
        float bv1 = (lane < 8) ? s_v1[lane] : -INFINITY;
        float bv2 = (lane < 8) ? s_v2[lane] : -INFINITY;
        int32_t bi1 = (lane < 8) ? s_i1[lane] : vocab_size;
        for (int off = 4; off > 0; off >>= 1) {
            float ov1 = __shfl_down_sync(0xFFFFFFFFu, bv1, off);
            int32_t oi1 = __shfl_down_sync(0xFFFFFFFFu, bi1, off);
            float ov2 = __shfl_down_sync(0xFFFFFFFFu, bv2, off);
            if (ov1 > bv1 || (ov1 == bv1 && oi1 < bi1)) {
                bv2 = fmaxf(bv1, ov2); bv1 = ov1; bi1 = oi1;
            } else {
                bv2 = fmaxf(bv2, ov1);
            }
        }
        if (lane == 0) {
            block_max1[bid] = bv1;
            block_idx1[bid] = bi1;
            block_max2[bid] = bv2;
        }
    }
}

__global__ void sample_reduce_top2_kernel(
    const float * __restrict__ block_max1,
    const int32_t * __restrict__ block_idx1,
    const float * __restrict__ block_max2,
    int vocab_size,
    uint32_t * __restrict__ meta_u32,
    double * __restrict__ meta_f64
) {
    int tid = threadIdx.x;
    float v1 = block_max1[tid];
    int32_t i1 = block_idx1[tid];
    float v2 = block_max2[tid];
    for (int off = 16; off > 0; off >>= 1) {
        float ov1 = __shfl_down_sync(0xFFFFFFFFu, v1, off);
        int32_t oi1 = __shfl_down_sync(0xFFFFFFFFu, i1, off);
        float ov2 = __shfl_down_sync(0xFFFFFFFFu, v2, off);
        if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) {
            v2 = fmaxf(v1, ov2); v1 = ov1; i1 = oi1;
        } else {
            v2 = fmaxf(v2, ov1);
        }
    }
    __shared__ float s_v1[8], s_v2[8];
    __shared__ int32_t s_i1[8];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) { s_v1[warp] = v1; s_v2[warp] = v2; s_i1[warp] = i1; }
    __syncthreads();
    if (warp == 0) {
        float bv1 = (lane < 8) ? s_v1[lane] : -INFINITY;
        float bv2 = (lane < 8) ? s_v2[lane] : -INFINITY;
        int32_t bi1 = (lane < 8) ? s_i1[lane] : vocab_size;
        for (int off = 4; off > 0; off >>= 1) {
            float ov1 = __shfl_down_sync(0xFFFFFFFFu, bv1, off);
            int32_t oi1 = __shfl_down_sync(0xFFFFFFFFu, bi1, off);
            float ov2 = __shfl_down_sync(0xFFFFFFFFu, bv2, off);
            if (ov1 > bv1 || (ov1 == bv1 && oi1 < bi1)) {
                bv2 = fmaxf(bv1, ov2); bv1 = ov1; bi1 = oi1;
            } else {
                bv2 = fmaxf(bv2, ov1);
            }
        }
        if (lane == 0) {
            meta_u32[META_OUT_TOK] = (uint32_t)((bi1 >= 0 && bi1 < vocab_size) ? bi1 : 0);
            meta_f64[2] = isfinite(bv1) ? (isfinite(bv2) ? ((double)bv1 - (double)bv2) : 100.0) : 0.0;
        }
    }
}

namespace qw_sample_detail {

cudaError_t launch_residual_fallback(
    const float *src_probs,
    float *work_probs,
    int vocab_size,
    const double *res_block_sum,
    double *fallback_block_sum,
    uint32_t *meta_u32,
    const uint32_t *run_if_nz,
    cudaStream_t stream
) {
    sample_residual_fallback_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
        src_probs, work_probs, vocab_size, res_block_sum, fallback_block_sum, meta_u32, run_if_nz);
    return cudaGetLastError();
}

cudaError_t launch_reduce_top2(
    const float *block_max1,
    const int32_t *block_idx1,
    const float *block_max2,
    int vocab_size,
    uint32_t *meta_u32,
    double *meta_f64,
    cudaStream_t stream
) {
    sample_reduce_top2_kernel<<<1, SAMPLE_BLOCKS, 0, stream>>>(
        block_max1, block_idx1, block_max2, vocab_size, meta_u32, meta_f64);
    return cudaGetLastError();
}

} /* namespace qw_sample_detail */

extern "C" cudaError_t qw_sample_greedy_margin_gpu(
    const float *d_logits, const uint8_t *d_presence, int vocab_size,
    float presence_penalty, qw_sample_scratch *sc,
    int32_t *out_token, float *out_margin, cudaStream_t stream
) {
    if (!d_logits || !sc || !out_token || vocab_size <= 0 || vocab_size > sc->vocab_size) {
        return cudaErrorInvalidValue;
    }
    sample_prep_top2_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
        d_logits, d_presence, vocab_size, presence_penalty,
        sc->block_max, sc->block_idx, sc->cand_prob);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    sample_reduce_top2_kernel<<<1, SAMPLE_BLOCKS, 0, stream>>>(
        sc->block_max, sc->block_idx, sc->cand_prob, vocab_size, sc->d_meta_u32, sc->d_meta_f64);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    uint32_t tok_u32 = 0;
    double margin_d = 0.0;
    err = cudaMemcpyAsync(&tok_u32, sc->d_meta_u32 + META_OUT_TOK, sizeof(uint32_t),
                          cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return err;
    if (out_margin) {
        err = cudaMemcpyAsync(&margin_d, sc->d_meta_f64 + 2, sizeof(double),
                              cudaMemcpyDeviceToHost, stream);
        if (err != cudaSuccess) return err;
    }
    err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) return err;
    *out_token = (int32_t)tok_u32;
    if (out_margin) *out_margin = (float)margin_d;
    return cudaSuccess;
}

extern "C" cudaError_t qw_sample_greedy_batch_masked_gpu(
    const float *d_logits_batch, const uint8_t *d_presence, const int32_t *extra_ids,
    const uint32_t *const *d_allowed_masks,
    int B, int vocab_size, float presence_penalty, qw_sample_scratch *sc,
    int32_t *out_tokens, cudaStream_t stream
) {
    if (!d_logits_batch || !sc || !out_tokens || B <= 0 || B > SAMPLE_MAX_BATCH ||
        vocab_size <= 0 || vocab_size > sc->vocab_size) {
        return cudaErrorInvalidValue;
    }
    cudaError_t err;
    for (int b = 0; b < B; b++) {
        const float *row = d_logits_batch + (size_t)b * (size_t)vocab_size;
        const uint32_t *mask_b = (d_allowed_masks != NULL) ? d_allowed_masks[b] : NULL;
        int use_extra = (d_presence != NULL && presence_penalty != 0.0f && b > 0 && extra_ids != NULL);
        qw_extra_pen_t ep = use_extra ? make_extra_pen(extra_ids, b) : make_extra_pen(NULL, 0);

        if (mask_b != NULL) {
            err = qw_sample_detail::launch_prep_max_full(
                1, row, d_presence, mask_b, vocab_size, presence_penalty, ep,
                sc->block_max, sc->block_idx,
                sc->cand_prob + SAMPLE_FB_OFF, sc->cand_idx + SAMPLE_FB_OFF, NULL, stream);
            if (err != cudaSuccess) return err;

            err = qw_sample_detail::launch_reduce_max(
                sc->block_max, sc->block_idx, vocab_size, sc->d_meta_u32, sc->d_meta_f64, NULL,
                sc->cand_prob + SAMPLE_FB_OFF, sc->cand_idx + SAMPLE_FB_OFF,
                (uint32_t *)(sc->cand_idx + b), NULL, stream);
            if (err != cudaSuccess) return err;
        } else {
            if (use_extra) {
                err = qw_sample_detail::launch_prep_max_full(
                    0, row, d_presence, NULL, vocab_size, presence_penalty, ep,
                    sc->block_max, sc->block_idx, NULL, NULL, NULL, stream);
            } else {
                err = qw_sample_detail::launch_prep_max(
                    row, d_presence, vocab_size, presence_penalty, sc->block_max, sc->block_idx, stream);
            }
            if (err != cudaSuccess) return err;

            sample_reduce_max_slot_kernel<<<1, SAMPLE_BLOCKS, 0, stream>>>(
                sc->block_max, sc->block_idx, vocab_size, sc->cand_idx + b);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
        }
    }
    err = cudaMemcpyAsync(out_tokens, sc->cand_idx, (size_t)B * sizeof(int32_t),
                          cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return err;
    return cudaStreamSynchronize(stream);
}

extern "C" cudaError_t qw_sample_greedy_batch_gpu(
    const float *d_logits_batch, const uint8_t *d_presence, const int32_t *extra_ids,
    int B, int vocab_size, float presence_penalty, qw_sample_scratch *sc,
    int32_t *out_tokens, cudaStream_t stream
) {
    return qw_sample_greedy_batch_masked_gpu(
        d_logits_batch, d_presence, extra_ids, NULL, B, vocab_size,
        presence_penalty, sc, out_tokens, stream);
}

extern "C" cudaError_t qw_sample_dist_peek_masked_gpu(
    const float *d_logits, const uint8_t *d_presence, const uint32_t *d_allowed_mask, int vocab_size,
    float temperature, float top_p, int top_k, float min_p, float presence_penalty,
    float rand_u, qw_sample_scratch *sc, float *d_out_probs, int32_t *out_token,
    int32_t peek_idx, float *out_peek_prob, float *out_top1_prob,
    cudaStream_t stream
) {
    if (!d_logits || !sc || !d_out_probs || vocab_size <= 0 || vocab_size > sc->vocab_size) {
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

    if (is_greedy) {
        err = cudaMemsetAsync(d_out_probs, 0, (size_t)vocab_size * sizeof(float), stream);
        if (err != cudaSuccess) return err;
        err = qw_sample_detail::launch_onehot_prob(sc->d_meta_u32, d_out_probs, vocab_size, stream);
        if (err != cudaSuccess) return err;
        if (out_token || out_peek_prob || out_top1_prob) {
            uint32_t tok_u32 = 0;
            err = cudaMemcpyAsync(&tok_u32, sc->d_meta_u32 + META_OUT_TOK, sizeof(uint32_t),
                                  cudaMemcpyDeviceToHost, stream);
            if (err != cudaSuccess) return err;
            err = cudaStreamSynchronize(stream);
            if (err != cudaSuccess) return err;
            if (out_token) *out_token = (int32_t)tok_u32;
            if (out_peek_prob) *out_peek_prob = (peek_idx < 0 || (uint32_t)peek_idx == tok_u32) ? 1.0f : 0.0f;
            if (out_top1_prob) *out_top1_prob = 1.0f;
        }
        return cudaSuccess;
    }

    int use_min_p = (isfinite(min_p) && min_p > 0.0f);
    float log_min_p = !use_min_p ? -INFINITY : ((min_p >= 1.0f) ? 0.0f : logf(min_p));
    if (rand_u < 0.0f) rand_u = 0.0f;
    if (rand_u >= 1.0f) rand_u = 0.99999994f;

    if (d_allowed_mask == NULL) {
        err = qw_sample_detail::launch_exp_minp_sum_cand(
            d_logits, d_presence, -1, sc->work_probs, vocab_size, presence_penalty,
            inv_temp, log_min_p, use_min_p, use_cand,
            sc->d_meta_f64, sc->block_sum, sc->cand_idx, sc->cand_prob, sc->d_meta_u32, stream);
    } else {
        qw_extra_pen_t no_extra = make_extra_pen(NULL, 0);
        err = qw_sample_detail::launch_exp_minp_sum_cand_full(
            1, d_logits, d_presence, d_allowed_mask, no_extra, sc->work_probs, vocab_size, presence_penalty,
            inv_temp, log_min_p, use_min_p, use_cand,
            sc->d_meta_f64, sc->block_sum, sc->cand_idx, sc->cand_prob, sc->d_meta_u32, NULL, stream);
    }
    if (err != cudaSuccess) return err;

    int need_probs = (out_peek_prob != NULL || out_top1_prob != NULL);
    if (use_cand) {
        err = cudaMemsetAsync(d_out_probs, 0, (size_t)vocab_size * sizeof(float), stream);
        if (err != cudaSuccess) return err;
        err = qw_sample_detail::launch_cand_select_draw(
            sc->block_sum, sc->cand_idx, sc->cand_prob, vocab_size,
            top_k, top_p, do_topk, do_topp, rand_u, peek_idx,
            sc->d_meta_u32, sc->d_meta_u32 + META_OUT_TOK,
            need_probs ? (sc->d_meta_f64 + 2) : NULL, d_out_probs, NULL, NULL, stream);
        if (err != cudaSuccess) return err;

        uint32_t tok_u32 = 0;
        double h_p2[2] = {0.0, 0.0};
        err = cudaMemcpyAsync(&tok_u32, sc->d_meta_u32 + META_OUT_TOK, sizeof(uint32_t),
                              cudaMemcpyDeviceToHost, stream);
        if (err != cudaSuccess) return err;
        if (need_probs) {
            err = cudaMemcpyAsync(h_p2, sc->d_meta_f64 + 2, 2u * sizeof(double),
                                  cudaMemcpyDeviceToHost, stream);
            if (err != cudaSuccess) return err;
        }
        err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) return err;

        if (tok_u32 != 0xFFFFFFFFu) {
            if (out_token) *out_token = (int32_t)tok_u32;
            if (out_peek_prob) *out_peek_prob = (float)h_p2[0];
            if (out_top1_prob) *out_top1_prob = (float)h_p2[1];
            return cudaSuccess;
        }

        if (do_topk) {
            err = qw_sample_detail::run_radix_filter(sc, vocab_size, top_k, 1.0f, 0, stream);
            if (err != cudaSuccess) return err;
        }
        if (do_topp) {
            err = qw_sample_detail::run_radix_filter(sc, vocab_size, 0, top_p, 1, stream);
            if (err != cudaSuccess) return err;
        }
    }

    int need_draw = (out_token != NULL || (out_peek_prob != NULL && peek_idx < 0));
    err = qw_sample_detail::launch_normalize_probs(
        sc->work_probs, sc->block_sum, sc->d_meta_u32, d_out_probs, vocab_size,
        peek_idx, NULL, need_probs ? (sc->d_meta_f64 + 2) : NULL, NULL, stream);
    if (err != cudaSuccess) return err;

    if (need_draw) {
        err = qw_sample_detail::launch_cdf_draw(
            sc->work_probs, vocab_size, rand_u, sc->block_sum, NULL,
            sc->d_meta_u32,
            (out_peek_prob != NULL && peek_idx < 0) ? d_out_probs : NULL,
            peek_idx,
            (out_peek_prob != NULL && peek_idx < 0) ? (sc->d_meta_f64 + 2) : NULL,
            NULL, NULL, NULL, NULL, stream);
        if (err != cudaSuccess) return err;
    }

    if (need_draw || need_probs) {
        uint32_t tok_u32 = 0;
        double h_p2[2] = {0.0, 0.0};
        if (need_draw) {
            err = cudaMemcpyAsync(&tok_u32, sc->d_meta_u32 + META_OUT_TOK, sizeof(uint32_t),
                                  cudaMemcpyDeviceToHost, stream);
            if (err != cudaSuccess) return err;
        }
        if (need_probs) {
            err = cudaMemcpyAsync(h_p2, sc->d_meta_f64 + 2, 2u * sizeof(double),
                                  cudaMemcpyDeviceToHost, stream);
            if (err != cudaSuccess) return err;
        }
        err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) return err;
        if (out_token) *out_token = (int32_t)tok_u32;
        if (out_peek_prob) *out_peek_prob = (float)h_p2[0];
        if (out_top1_prob) *out_top1_prob = (float)h_p2[1];
    }
    return cudaSuccess;
}

extern "C" cudaError_t qw_sample_dist_peek_gpu(
    const float *d_logits, const uint8_t *d_presence, int vocab_size,
    float temperature, float top_p, int top_k, float min_p, float presence_penalty,
    float rand_u, qw_sample_scratch *sc, float *d_out_probs, int32_t *out_token,
    int32_t peek_idx, float *out_peek_prob, float *out_top1_prob,
    cudaStream_t stream
) {
    return qw_sample_dist_peek_masked_gpu(
        d_logits, d_presence, NULL, vocab_size,
        temperature, top_p, top_k, min_p, presence_penalty,
        rand_u, sc, d_out_probs, out_token, peek_idx, out_peek_prob, out_top1_prob, stream);
}

extern "C" cudaError_t qw_sample_dist_gpu(
    const float *d_logits, const uint8_t *d_presence, int vocab_size,
    float temperature, float top_p, int top_k, float min_p, float presence_penalty,
    float rand_u, qw_sample_scratch *sc, float *d_out_probs, int32_t *out_token,
    cudaStream_t stream
) {
    return qw_sample_dist_peek_gpu(
        d_logits, d_presence, vocab_size, temperature, top_p, top_k, min_p, presence_penalty,
        rand_u, sc, d_out_probs, out_token, -1, NULL, NULL, stream);
}

extern "C" cudaError_t qw_sample_residual_gpu(
    const float *d_p_probs, const float *d_q_probs, int vocab_size,
    float rand_u, qw_sample_scratch *sc, int32_t *out_token, cudaStream_t stream
) {
    if (!d_p_probs || !d_q_probs || !sc || !out_token || vocab_size <= 0 || vocab_size > sc->vocab_size) {
        return cudaErrorInvalidValue;
    }
    if (rand_u < 0.0f) rand_u = 0.0f;
    if (rand_u >= 1.0f) rand_u = 0.99999994f;

    sample_residual_probs_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
        d_p_probs, d_q_probs, sc->work_probs, vocab_size, sc->block_sum);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    /* Zero-sync GPU-side fallback to d_p_probs (via sc->hist_mass) when residual mass == 0 (p == q). */
    sample_residual_fallback_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
        d_p_probs, sc->work_probs, vocab_size, sc->block_sum, sc->hist_mass, sc->d_meta_u32);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    err = qw_sample_detail::launch_cdf_draw(
        sc->work_probs, vocab_size, rand_u, sc->block_sum, sc->hist_mass,
        sc->d_meta_u32, NULL, -1, NULL, NULL, NULL, NULL, NULL, stream);
    if (err != cudaSuccess) return err;

    uint32_t tok_u32 = 0;
    err = cudaMemcpyAsync(&tok_u32, sc->d_meta_u32 + META_OUT_TOK, sizeof(uint32_t),
                          cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return err;
    err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) return err;
    *out_token = (int32_t)tok_u32;
    return cudaSuccess;
}

extern "C" cudaError_t qw_sample_spec_d1_verify_gpu(
    const float *d_logits0,
    const float *d_logits1,
    const uint8_t *d_presence,
    int vocab_size,
    float temperature,
    float top_p,
    int top_k,
    float min_p,
    float presence_penalty,
    int32_t draft0,
    int sample_bonus,
    float rand_u_bonus,
    qw_sample_scratch *sc,
    float *d_out_p_prob0,
    float *out_p_draft0,
    int32_t *out_bonus_token,
    cudaStream_t stream
) {
    if (!d_logits0 || (sample_bonus && (!d_logits1 || !out_bonus_token)) ||
        !sc || !d_out_p_prob0 || !out_p_draft0 ||
        vocab_size <= 0 || vocab_size > sc->vocab_size || draft0 < 0 || draft0 >= vocab_size) {
        return cudaErrorInvalidValue;
    }

    int is_greedy = !(temperature > 0.0f) || !isfinite(temperature) || top_k == 1
        || (isfinite(top_p) && top_p <= 0.0f);
    if (is_greedy) {
        cudaError_t err = qw_sample_dist_peek_gpu(
            d_logits0, d_presence, vocab_size, temperature, top_p, top_k, min_p, presence_penalty,
            0.0f, sc, d_out_p_prob0, NULL, draft0, out_p_draft0, NULL, stream);
        if (err != cudaSuccess) return err;
        if (sample_bonus) {
            int32_t argmax[2] = {0, 0};
            int use_pres = (d_presence != NULL && presence_penalty != 0.0f);
            if (use_pres) {
                sample_prep_max_extra_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
                    d_logits1, d_presence, vocab_size, presence_penalty, draft0, -1, -1,
                    sc->block_max, sc->block_idx);
                err = cudaGetLastError();
            } else {
                err = qw_sample_detail::launch_prep_max(
                    d_logits1, d_presence, vocab_size, presence_penalty, sc->block_max, sc->block_idx, stream);
            }
            if (err != cudaSuccess) return err;
            sample_reduce_max_slot_kernel<<<1, SAMPLE_BLOCKS, 0, stream>>>(
                sc->block_max, sc->block_idx, vocab_size, sc->cand_idx);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            err = cudaMemcpyAsync(&argmax[1], sc->cand_idx, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
            if (err != cudaSuccess) return err;
            err = cudaStreamSynchronize(stream);
            if (err != cudaSuccess) return err;
            *out_bonus_token = argmax[1];
        }
        return cudaSuccess;
    }

    int do_topk = (top_k > 1 && top_k < vocab_size);
    int do_topp = (top_p > 0.0f && top_p < 1.0f);
    int use_cand = (do_topk || do_topp);
    int use_min_p = (isfinite(min_p) && min_p > 0.0f);
    float log_min_p = !use_min_p ? -INFINITY : ((min_p >= 1.0f) ? 0.0f : logf(min_p));
    float inv_temp = 1.0f / temperature;
    int use_pres = (d_presence != NULL && presence_penalty != 0.0f);

    if (rand_u_bonus < 0.0f) rand_u_bonus = 0.0f;
    if (rand_u_bonus >= 1.0f) rand_u_bonus = 0.99999994f;

    cudaError_t err;

    /* ---- Row 0: target distribution d_out_p_prob0 + peek p(draft0) -> META_ROW0_TOK & META_ROW0_PEEK ---- */
    err = qw_sample_detail::launch_prep_max(
        d_logits0, d_presence, vocab_size, presence_penalty, sc->block_max, sc->block_idx, stream);
    if (err != cudaSuccess) return err;

    err = qw_sample_detail::launch_reduce_max(
        sc->block_max, sc->block_idx, vocab_size, sc->d_meta_u32, sc->d_meta_f64,
        NULL, NULL, NULL, NULL, NULL, stream);
    if (err != cudaSuccess) return err;

    err = qw_sample_detail::launch_exp_minp_sum_cand(
        d_logits0, d_presence, -1, sc->work_probs, vocab_size, presence_penalty,
        inv_temp, log_min_p, use_min_p, use_cand,
        sc->d_meta_f64, sc->block_sum, sc->cand_idx, sc->cand_prob, sc->d_meta_u32, stream);
    if (err != cudaSuccess) return err;

    if (use_cand) {
        err = cudaMemsetAsync(d_out_p_prob0, 0, (size_t)vocab_size * sizeof(float), stream);
        if (err != cudaSuccess) return err;
        err = qw_sample_detail::launch_cand_select_draw(
            sc->block_sum, sc->cand_idx, sc->cand_prob, vocab_size,
            top_k, top_p, do_topk, do_topp, 0.0f, draft0,
            sc->d_meta_u32, sc->d_meta_u32 + META_ROW0_TOK,
            sc->d_meta_f64 + META_ROW0_PEEK, d_out_p_prob0, NULL, NULL, stream);
    } else {
        err = qw_sample_detail::launch_normalize_probs(
            sc->work_probs, sc->block_sum, sc->d_meta_u32, d_out_p_prob0, vocab_size,
            draft0, sc->d_meta_u32 + META_ROW0_TOK, sc->d_meta_f64 + META_ROW0_PEEK, NULL, stream);
    }
    if (err != cudaSuccess) return err;

    /* ---- Row 1: bonus draw on d_logits1 (with extra presence penalty on draft0) -> META_OUT_TOK ---- */
    if (sample_bonus) {
        int32_t ex0 = use_pres ? draft0 : -1;
        if (use_pres) {
            sample_prep_max_extra_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
                d_logits1, d_presence, vocab_size, presence_penalty, ex0, -1, -1,
                sc->block_max, sc->block_idx);
            err = cudaGetLastError();
        } else {
            err = qw_sample_detail::launch_prep_max(
                d_logits1, d_presence, vocab_size, presence_penalty, sc->block_max, sc->block_idx, stream);
        }
        if (err != cudaSuccess) return err;

        err = qw_sample_detail::launch_reduce_max(
            sc->block_max, sc->block_idx, vocab_size, sc->d_meta_u32, sc->d_meta_f64,
            NULL, NULL, NULL, NULL, NULL, stream);
        if (err != cudaSuccess) return err;

        err = qw_sample_detail::launch_exp_minp_sum_cand(
            d_logits1, d_presence, ex0, sc->work_probs, vocab_size, presence_penalty,
            inv_temp, log_min_p, use_min_p, use_cand,
            sc->d_meta_f64, sc->block_sum, sc->cand_idx, sc->cand_prob, sc->d_meta_u32, stream);
        if (err != cudaSuccess) return err;

        if (use_cand) {
            err = qw_sample_detail::launch_cand_select_draw(
                sc->block_sum, sc->cand_idx, sc->cand_prob, vocab_size,
                top_k, top_p, do_topk, do_topp, rand_u_bonus, -1,
                sc->d_meta_u32, sc->d_meta_u32 + META_OUT_TOK, NULL, NULL, NULL, NULL, stream);
        } else {
            err = qw_sample_detail::launch_cdf_draw(
                sc->work_probs, vocab_size, rand_u_bonus, sc->block_sum, NULL,
                sc->d_meta_u32, NULL, -1, NULL, NULL, NULL, NULL, NULL, stream);
        }
        if (err != cudaSuccess) return err;
    }

    /* ---- Single Host Sync ---- */
    uint32_t h_u32[4] = {0, 0, 0, 0}; /* [0]=META_OUT_TOK(6), [3]=META_ROW0_TOK(9) */
    double h_peek = 0.0;
    err = cudaMemcpyAsync(h_u32, sc->d_meta_u32 + META_OUT_TOK, 4u * sizeof(uint32_t),
                          cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return err;
    err = cudaMemcpyAsync(&h_peek, sc->d_meta_f64 + META_ROW0_PEEK, sizeof(double),
                          cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return err;
    err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) return err;

    uint32_t bonus_u32 = h_u32[0];
    uint32_t row0_u32 = h_u32[3];

    /* Rare radix fallback (< 0.01% when cand_cnt > 2048 under use_cand) */
    if (use_cand && sample_bonus && bonus_u32 == 0xFFFFFFFFu) {
        if (do_topk) {
            err = qw_sample_detail::run_radix_filter(sc, vocab_size, top_k, 1.0f, 0, stream);
            if (err != cudaSuccess) return err;
        }
        if (do_topp) {
            err = qw_sample_detail::run_radix_filter(sc, vocab_size, 0, top_p, 1, stream);
            if (err != cudaSuccess) return err;
        }
        err = qw_sample_detail::launch_cdf_draw(
            sc->work_probs, vocab_size, rand_u_bonus, sc->block_sum, NULL,
            sc->d_meta_u32, NULL, -1, NULL, NULL, NULL, NULL, NULL, stream);
        if (err != cudaSuccess) return err;
        err = cudaMemcpyAsync(&bonus_u32, sc->d_meta_u32 + META_OUT_TOK, sizeof(uint32_t),
                              cudaMemcpyDeviceToHost, stream);
        if (err != cudaSuccess) return err;
        err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) return err;
    }
    if (use_cand && row0_u32 == 0xFFFFFFFFu) {
        err = qw_sample_dist_peek_gpu(
            d_logits0, d_presence, vocab_size, temperature, top_p, top_k, min_p, presence_penalty,
            0.0f, sc, d_out_p_prob0, NULL, draft0, out_p_draft0, NULL, stream);
        if (err != cudaSuccess) return err;
    } else {
        *out_p_draft0 = (float)h_peek;
    }

    if (sample_bonus && out_bonus_token) {
        *out_bonus_token = (int32_t)bonus_u32;
    }
    return cudaSuccess;
}
