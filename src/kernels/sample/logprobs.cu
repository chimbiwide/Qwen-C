#include "sample_internal.cuh"

/* ======================= EXTENDED PENALTIES, LOGIT BIAS, LOGPROBS & COUNTS ======================= */

__global__ void sample_transform_penalties_kernel(
    const float * __restrict__ logits,
    float * __restrict__ out_logits,
    const uint8_t * __restrict__ presence,
    const uint16_t * __restrict__ tok_counts,
    int vocab_size,
    float presence_penalty,
    float frequency_penalty,
    float repetition_penalty,
    int use_pres,
    int use_freq,
    int use_rep
) {
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < vocab_size; i += stride) {
        float v = logits[i];
        if (isfinite(v)) {
            if (use_rep || use_freq) {
                uint16_t cnt = tok_counts[i];
                if (cnt > 0u) {
                    if (use_rep) {
                        v = (v > 0.0f) ? (v / repetition_penalty) : (v * repetition_penalty);
                    }
                    if (use_freq) {
                        v -= frequency_penalty * (float)cnt;
                    }
                }
            }
            if (use_pres && presence[i] != 0u) {
                v -= presence_penalty;
            }
        }
        out_logits[i] = v;
    }
}

__global__ void sample_apply_logit_bias_kernel(
    float * __restrict__ out_logits,
    int vocab_size,
    const int32_t * __restrict__ bias_ids,
    const float * __restrict__ bias_vals,
    int n_bias
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    for (int i = 0; i < n_bias; i++) {
        int32_t tok = bias_ids[i];
        float b = bias_vals[i];
        if (tok >= 0 && tok < vocab_size && !isnan(b)) {
            float v = out_logits[tok];
            if (isfinite(v)) {
                out_logits[tok] = v + b;
            }
        }
    }
}

extern "C" cudaError_t qw_sample_transform_logits_gpu(
    const float *d_logits,
    float *d_out_logits,
    const uint8_t *d_presence,
    const uint16_t *d_tok_counts,
    int vocab_size,
    float presence_penalty,
    float frequency_penalty,
    float repetition_penalty,
    const int32_t *d_bias_ids,
    const float *d_bias_vals,
    int n_bias,
    cudaStream_t stream
) {
    if (!d_logits || !d_out_logits || vocab_size <= 0) return cudaErrorInvalidValue;
    if (n_bias < 0 || n_bias > QW_SAMPLE_MAX_LOGIT_BIAS ||
        (n_bias > 0 && (!d_bias_ids || !d_bias_vals))) {
        return cudaErrorInvalidValue;
    }

    int use_pres = (d_presence != NULL && isfinite(presence_penalty) && presence_penalty != 0.0f);
    int use_freq = (d_tok_counts != NULL && isfinite(frequency_penalty) && frequency_penalty != 0.0f);
    int use_rep = (d_tok_counts != NULL && isfinite(repetition_penalty) &&
                   repetition_penalty > 0.0f && repetition_penalty != 1.0f);

    cudaError_t err = cudaSuccess;
    if (use_pres || use_freq || use_rep) {
        sample_transform_penalties_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
            d_logits, d_out_logits, d_presence, d_tok_counts, vocab_size,
            presence_penalty, frequency_penalty, repetition_penalty,
            use_pres, use_freq, use_rep);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    } else if (d_out_logits != d_logits) {
        err = cudaMemcpyAsync(d_out_logits, d_logits, (size_t)vocab_size * sizeof(float),
                              cudaMemcpyDeviceToDevice, stream);
        if (err != cudaSuccess) return err;
    }

    if (n_bias > 0) {
        sample_apply_logit_bias_kernel<<<1, 1, 0, stream>>>(
            d_out_logits, vocab_size, d_bias_ids, d_bias_vals, n_bias);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }
    return cudaSuccess;
}

template <int HAS_MASK>
__global__ void sample_logprobs_pass1_kernel(
    const float * __restrict__ logits,
    const uint32_t * __restrict__ allowed_mask,
    int vocab_size,
    int top_k,
    float * __restrict__ block_max,
    float * __restrict__ cand_val,
    int32_t * __restrict__ cand_idx
) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    int chunk = (vocab_size + SAMPLE_BLOCKS - 1) / SAMPLE_BLOCKS;
    int start = bid * chunk;
    if (start > vocab_size) start = vocab_size;
    int end = start + chunk;
    if (end > vocab_size) end = vocab_size;

    if (top_k <= 0) {
        float best_v = -INFINITY;
        for (int i = start + tid; i < end; i += SAMPLE_THREADS) {
            if (!HAS_MASK || bitmask_allows(allowed_mask, i)) {
                float raw = logits[i];
                if (isfinite(raw) && raw > best_v) best_v = raw;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
            if (ov > best_v) best_v = ov;
        }
        __shared__ float s_w[8];
        if (lane == 0) s_w[warp] = best_v;
        __syncthreads();
        if (warp == 0) {
            float bv = (lane < 8) ? s_w[lane] : -INFINITY;
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
                if (ov > bv) bv = ov;
            }
            if (lane == 0) block_max[bid] = bv;
        }
        return;
    }

    __shared__ float s_buf_v[512];
    __shared__ int32_t s_buf_i[512];
    __shared__ int s_top_n;
    __shared__ float s_kth_v;
    __shared__ int32_t s_kth_i;
    __shared__ uint32_t s_cand_cnt;

    if (tid == 0) {
        s_top_n = 0;
        s_kth_v = -INFINITY;
        s_kth_i = vocab_size;
        s_cand_cnt = 0u;
    }
    __syncthreads();

    for (int base = start; base < end; base += SAMPLE_THREADS) {
        int i = base + tid;
        float v = -INFINITY;
        if (i < end && (!HAS_MASK || bitmask_allows(allowed_mask, i))) {
            float raw = logits[i];
            if (isfinite(raw)) v = raw;
        }
        int top_n = s_top_n;
        int qual = isfinite(v) && (top_n < top_k || v > s_kth_v || (v == s_kth_v && i < s_kth_i));

        uint32_t cmask = __ballot_sync(0xFFFFFFFFu, qual);
        if (cmask != 0u) {
            uint32_t wbase = 0u;
            int leader = __ffs(cmask) - 1;
            if (lane == leader) {
                wbase = atomicAdd(&s_cand_cnt, (uint32_t)__popc(cmask));
            }
            wbase = __shfl_sync(0xFFFFFFFFu, wbase, leader);
            if (qual) {
                uint32_t rank = (uint32_t)__popc(cmask & ((1u << lane) - 1u));
                uint32_t dst = (uint32_t)top_n + wbase + rank;
                s_buf_v[dst] = v;
                s_buf_i[dst] = i;
            }
        }
        __syncthreads();

        uint32_t ccnt = s_cand_cnt;
        __syncthreads();
        if (ccnt > 0u) {
            int total = top_n + (int)ccnt;
            int n_pow2 = 1;
            while (n_pow2 < total) n_pow2 <<= 1;
            for (int j = total + tid; j < n_pow2; j += SAMPLE_THREADS) {
                s_buf_v[j] = -INFINITY;
                s_buf_i[j] = vocab_size;
            }
            __syncthreads();

            for (int size = 2; size <= n_pow2; size <<= 1) {
                for (int stride = size >> 1; stride > 0; stride >>= 1) {
                    int half_n = n_pow2 >> 1;
                    for (int pair = tid; pair < half_n; pair += SAMPLE_THREADS) {
                        int pos = (pair / stride) * (stride << 1) + (pair & (stride - 1));
                        int ixj = pos + stride;
                        int desc = ((pos & size) == 0);
                        float pa = s_buf_v[pos], pb = s_buf_v[ixj];
                        int32_t ia = s_buf_i[pos], ib = s_buf_i[ixj];
                        int a_before_b = (pa > pb) || (pa == pb && ia < ib);
                        if (desc ? !a_before_b : a_before_b) {
                            s_buf_v[pos] = pb; s_buf_v[ixj] = pa;
                            s_buf_i[pos] = ib; s_buf_i[ixj] = ia;
                        }
                    }
                    __syncthreads();
                }
            }

            if (tid == 0) {
                int nn = (total < top_k) ? total : top_k;
                s_top_n = nn;
                if (nn == top_k) {
                    s_kth_v = s_buf_v[top_k - 1];
                    s_kth_i = s_buf_i[top_k - 1];
                }
                s_cand_cnt = 0u;
            }
            __syncthreads();
        }
    }

    int final_n = s_top_n;
    if (tid < top_k) {
        cand_val[bid * top_k + tid] = (tid < final_n) ? s_buf_v[tid] : -INFINITY;
        cand_idx[bid * top_k + tid] = (tid < final_n) ? s_buf_i[tid] : vocab_size;
    }
    if (tid == 0) {
        block_max[bid] = (final_n > 0) ? s_buf_v[0] : -INFINITY;
    }
}

template <int HAS_MASK>
__global__ void sample_logprobs_pass2_kernel(
    const float * __restrict__ logits,
    const uint32_t * __restrict__ allowed_mask,
    int vocab_size,
    const float * __restrict__ block_max,
    double * __restrict__ block_sum,
    double * __restrict__ meta_f64
) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    float bm = block_max[tid];
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, bm, off);
        if (ov > bm) bm = ov;
    }
    __shared__ float s_wm[8];
    __shared__ float s_gmax;
    if (lane == 0) s_wm[warp] = bm;
    __syncthreads();
    if (warp == 0) {
        float bv = (lane < 8) ? s_wm[lane] : -INFINITY;
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            if (ov > bv) bv = ov;
        }
        if (lane == 0) {
            s_gmax = bv;
            if (bid == 0) meta_f64[META_MAX_VAL] = (double)bv;
        }
    }
    __syncthreads();

    float gmax = s_gmax;
    if (!isfinite(gmax)) {
        if (tid == 0) block_sum[bid] = 0.0;
        return;
    }

    int chunk = (vocab_size + SAMPLE_BLOCKS - 1) / SAMPLE_BLOCKS;
    int start = bid * chunk;
    if (start > vocab_size) start = vocab_size;
    int end = start + chunk;
    if (end > vocab_size) end = vocab_size;

    double gmax_d = (double)gmax;
    double sum = 0.0;
    for (int i = start + tid; i < end; i += SAMPLE_THREADS) {
        if (!HAS_MASK || bitmask_allows(allowed_mask, i)) {
            float raw = logits[i];
            if (isfinite(raw)) {
                sum += exp((double)raw - gmax_d);
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
    }
    __shared__ double s_ws[8];
    if (lane == 0) s_ws[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        double tot = (lane < 8) ? s_ws[lane] : 0.0;
        for (int off = 4; off > 0; off >>= 1) {
            tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
        }
        if (lane == 0) block_sum[bid] = tot;
    }
}

template <int HAS_MASK>
__global__ void sample_logprobs_pass3_kernel(
    const float * __restrict__ logits,
    const uint32_t * __restrict__ allowed_mask,
    int vocab_size,
    int32_t chosen_token,
    int top_k,
    const double * __restrict__ block_sum,
    const float * __restrict__ cand_val,
    const int32_t * __restrict__ cand_idx,
    const double * __restrict__ meta_f64,
    uint32_t * __restrict__ meta_u32
) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    double gmax_d = meta_f64[META_MAX_VAL];
    if (!isfinite(gmax_d)) {
        if (tid == 0) {
            meta_u32[0] = 0u;
            meta_u32[41] = qw_f32_to_bits(-INFINITY);
            meta_u32[42] = HAS_MASK ? 1u : 0u;
        }
        return;
    }

    double bs = block_sum[tid];
    for (int off = 16; off > 0; off >>= 1) {
        bs += __shfl_down_sync(0xFFFFFFFFu, bs, off);
    }
    __shared__ double s_ws[8];
    __shared__ double s_log_z;
    if (lane == 0) s_ws[warp] = bs;
    __syncthreads();
    if (warp == 0) {
        double tot = (lane < 8) ? s_ws[lane] : 0.0;
        for (int off = 4; off > 0; off >>= 1) {
            tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
        }
        if (lane == 0) {
            s_log_z = (tot > 0.0) ? (gmax_d + log(tot)) : gmax_d;
        }
    }
    __syncthreads();

    double log_z = s_log_z;
    if (tid == 0) {
        float chosen_lp = -INFINITY;
        if (chosen_token >= 0 && chosen_token < vocab_size &&
            (!HAS_MASK || bitmask_allows(allowed_mask, chosen_token))) {
            float cv = logits[chosen_token];
            if (isfinite(cv)) {
                double lp = (double)cv - log_z;
                if (lp > 0.0) lp = 0.0;
                chosen_lp = (float)lp;
            }
        }
        meta_u32[41] = qw_f32_to_bits(chosen_lp);
        meta_u32[42] = 0u;
    }

    int pos = 0;
    int n_top = 0;
    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ int32_t s_wt[8];
    __shared__ float s_win_v;
    __shared__ int32_t s_win_i;
    __shared__ int32_t s_win_t;

    for (int r = 0; r < top_k; r++) {
        float v = (pos < top_k) ? cand_val[tid * top_k + pos] : -INFINITY;
        int32_t idx = (pos < top_k) ? cand_idx[tid * top_k + pos] : vocab_size;
        int32_t owner_t = tid;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
            int32_t ot = __shfl_down_sync(0xFFFFFFFFu, owner_t, off);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov; idx = oi; owner_t = ot;
            }
        }
        if (lane == 0) {
            s_wv[warp] = v;
            s_wi[warp] = idx;
            s_wt[warp] = owner_t;
        }
        __syncthreads();
        if (warp == 0) {
            float bv = (lane < 8) ? s_wv[lane] : -INFINITY;
            int32_t bi = (lane < 8) ? s_wi[lane] : vocab_size;
            int32_t bt = (lane < 8) ? s_wt[lane] : 0;
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
                int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
                int32_t ot = __shfl_down_sync(0xFFFFFFFFu, bt, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov; bi = oi; bt = ot;
                }
            }
            if (lane == 0) {
                s_win_v = bv;
                s_win_i = bi;
                s_win_t = bt;
            }
        }
        __syncthreads();

        if (!isfinite(s_win_v) || s_win_i >= vocab_size) break;
        if (tid == s_win_t) pos++;
        if (tid == 0) {
            double lp = (double)s_win_v - log_z;
            if (lp > 0.0) lp = 0.0;
            meta_u32[1 + r] = (uint32_t)s_win_i;
            meta_u32[21 + r] = qw_f32_to_bits((float)lp);
        }
        n_top = r + 1;
        __syncthreads();
    }
    if (tid == 0) {
        meta_u32[0] = (uint32_t)n_top;
    }
}

static inline float host_u32_to_f32(uint32_t u) {
    float f = 0.0f;
    memcpy(&f, &u, sizeof(float));
    return f;
}

extern "C" cudaError_t qw_sample_logprobs_gpu(
    const float *d_logits,
    const uint32_t *d_allowed_mask,
    int vocab_size,
    int32_t chosen_token,
    int top_k_lp,
    qw_sample_scratch *sc,
    float *out_chosen_logprob,
    int32_t *out_top_ids,
    float *out_top_logprobs,
    int *out_n_top,
    cudaStream_t stream
) {
    if (!d_logits || !sc || !out_chosen_logprob || vocab_size <= 0 || vocab_size > sc->vocab_size ||
        top_k_lp < 0 || top_k_lp > QW_SAMPLE_MAX_TOP_LOGPROBS) {
        return cudaErrorInvalidValue;
    }
    if (top_k_lp > 0 && (!out_top_ids || !out_top_logprobs)) {
        return cudaErrorInvalidValue;
    }

    cudaError_t err;
    if (d_allowed_mask == NULL) {
        sample_logprobs_pass1_kernel<0><<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
            d_logits, NULL, vocab_size, top_k_lp, sc->block_max, sc->cand_prob, sc->cand_idx);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;

        sample_logprobs_pass2_kernel<0><<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
            d_logits, NULL, vocab_size, sc->block_max, sc->block_sum, sc->d_meta_f64);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;

        sample_logprobs_pass3_kernel<0><<<1, SAMPLE_BLOCKS, 0, stream>>>(
            d_logits, NULL, vocab_size, chosen_token, top_k_lp,
            sc->block_sum, sc->cand_prob, sc->cand_idx, sc->d_meta_f64, sc->d_meta_u32);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    } else {
        sample_logprobs_pass1_kernel<1><<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
            d_logits, d_allowed_mask, vocab_size, top_k_lp, sc->block_max, sc->cand_prob, sc->cand_idx);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;

        sample_logprobs_pass2_kernel<1><<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
            d_logits, d_allowed_mask, vocab_size, sc->block_max, sc->block_sum, sc->d_meta_f64);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;

        sample_logprobs_pass3_kernel<1><<<1, SAMPLE_BLOCKS, 0, stream>>>(
            d_logits, d_allowed_mask, vocab_size, chosen_token, top_k_lp,
            sc->block_sum, sc->cand_prob, sc->cand_idx, sc->d_meta_f64, sc->d_meta_u32);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }

    err = cudaMemcpyAsync(sc->h_meta_u32, sc->d_meta_u32, 43u * sizeof(uint32_t),
                          cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return err;
    err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) return err;

    if (d_allowed_mask != NULL && sc->h_meta_u32[42] != 0u) {
        return qw_sample_logprobs_gpu(
            d_logits, NULL, vocab_size, chosen_token, top_k_lp, sc,
            out_chosen_logprob, out_top_ids, out_top_logprobs, out_n_top, stream);
    }

    int n_top = (int)sc->h_meta_u32[0];
    if (n_top > top_k_lp) n_top = top_k_lp;
    *out_chosen_logprob = host_u32_to_f32(sc->h_meta_u32[41]);
    for (int r = 0; r < n_top; r++) {
        out_top_ids[r] = (int32_t)sc->h_meta_u32[1 + r];
        out_top_logprobs[r] = host_u32_to_f32(sc->h_meta_u32[21 + r]);
    }
    if (out_n_top != NULL) *out_n_top = n_top;
    return cudaSuccess;
}

typedef struct {
    uint16_t *ptrs[SAMPLE_MAX_BATCH];
    int32_t toks[SAMPLE_MAX_BATCH];
    int B;
} qw_inc_tok_cfg_t;

__global__ void sample_inc_tok_count_kernel(uint16_t *d_tok_counts, int32_t token, int vocab_size) {
    if (threadIdx.x == 0 && blockIdx.x == 0 && d_tok_counts != NULL && token >= 0 && token < vocab_size) {
        uint16_t c = d_tok_counts[token];
        if (c < 65535u) d_tok_counts[token] = (uint16_t)(c + 1u);
    }
}

__global__ void sample_inc_tok_counts_batch_kernel(qw_inc_tok_cfg_t cfg, int vocab_size) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    #pragma unroll
    for (int b = 0; b < SAMPLE_MAX_BATCH; b++) {
        if (b < cfg.B) {
            uint16_t *p = cfg.ptrs[b];
            int32_t tok = cfg.toks[b];
            if (p != NULL && tok >= 0 && tok < vocab_size) {
                uint16_t c = p[tok];
                if (c < 65535u) p[tok] = (uint16_t)(c + 1u);
            }
        }
    }
}

extern "C" cudaError_t qw_inc_tok_count_gpu(
    uint16_t *d_tok_counts,
    int32_t token,
    int vocab_size,
    cudaStream_t stream
) {
    if (!d_tok_counts || vocab_size <= 0) return cudaErrorInvalidValue;
    if (token < 0 || token >= vocab_size) return cudaSuccess;
    sample_inc_tok_count_kernel<<<1, 1, 0, stream>>>(d_tok_counts, token, vocab_size);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_inc_tok_counts_batch_gpu(
    uint16_t *const *d_tok_counts_ptrs,
    const int32_t *tokens,
    int B,
    int vocab_size,
    cudaStream_t stream
) {
    if (B < 0 || vocab_size <= 0) return cudaErrorInvalidValue;
    if (B == 0) return cudaSuccess;
    if (!d_tok_counts_ptrs || !tokens) return cudaErrorInvalidValue;

    int off = 0;
    while (off < B) {
        int n = B - off;
        if (n > SAMPLE_MAX_BATCH) n = SAMPLE_MAX_BATCH;
        qw_inc_tok_cfg_t cfg;
        cfg.B = n;
        int any = 0;
        for (int i = 0; i < n; i++) {
            cfg.ptrs[i] = d_tok_counts_ptrs[off + i];
            cfg.toks[i] = tokens[off + i];
            if (cfg.ptrs[i] != NULL && cfg.toks[i] >= 0 && cfg.toks[i] < vocab_size) any = 1;
        }
        if (any) {
            sample_inc_tok_counts_batch_kernel<<<1, 1, 0, stream>>>(cfg, vocab_size);
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return err;
        }
        off += n;
    }
    return cudaSuccess;
}
