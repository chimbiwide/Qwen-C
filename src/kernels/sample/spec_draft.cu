#include "sample_internal.cuh"

__global__ void sample_prep_max_shortlist_pred_kernel(
    const float * __restrict__ logits,
    const uint8_t * __restrict__ presence,
    int v_eff,
    int v_short_eff,
    int tail_gap,
    float presence_penalty,
    int32_t ex0, int32_t ex1, int32_t ex2,
    float * __restrict__ block_max,
    int32_t * __restrict__ block_idx,
    const uint32_t * __restrict__ skip_if_nz
) {
    if (skip_if_nz != NULL && *skip_if_nz != 0u) return;
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int stride = gridDim.x * blockDim.x;
    int use_pres = (presence != NULL && presence_penalty != 0.0f);

    float best_v = -INFINITY;
    int32_t best_i = v_eff;

    if (!use_pres && (((uintptr_t)logits & 15u) == 0u)) {
        int vec_n = v_eff >> 2;
        const float4 *l4 = (const float4 *)logits;
        for (int vi = bid * blockDim.x + tid; vi < vec_n; vi += stride) {
            float4 fv = l4[vi];
            int base = vi << 2;
            float vals[4] = {fv.x, fv.y, fv.z, fv.w};
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                float v = isfinite(vals[k]) ? vals[k] : -INFINITY;
                int32_t idx = base + k;
                if (v > best_v || (v == best_v && idx < best_i)) {
                    best_v = v;
                    best_i = idx;
                }
            }
        }
        int tail = vec_n << 2;
        for (int i = tail + bid * blockDim.x + tid; i < v_eff; i += stride) {
            float v = logits[i];
            if (!isfinite(v)) v = -INFINITY;
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }
    } else {
        for (int i = bid * blockDim.x + tid; i < v_eff; i += stride) {
            float v = logits[i];
            if (!isfinite(v)) {
                v = -INFINITY;
            } else if (use_pres) {
                int32_t tok = (i < v_short_eff) ? i : (i + tail_gap);
                if (presence[tok] != 0 || tok == ex0 || tok == ex1 || tok == ex2) {
                    v -= presence_penalty;
                }
            }
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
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
        int32_t idx = (lane < 8) ? s_i[lane] : v_eff;
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) { block_max[bid] = v; block_idx[bid] = idx; }
    }
}

__global__ void sample_prep_top2_shortlist_kernel(
    const float * __restrict__ logits,
    const uint8_t * __restrict__ presence,
    int v_eff,
    int v_short_eff,
    int tail_gap,
    float presence_penalty,
    int32_t ex0, int32_t ex1,
    float * __restrict__ block_max1,
    int32_t * __restrict__ block_idx1,
    float * __restrict__ block_max2
) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int chunk = (v_eff + SAMPLE_BLOCKS - 1) / SAMPLE_BLOCKS;
    int start = bid * chunk;
    if (start > v_eff) start = v_eff;
    int end = start + chunk;
    if (end > v_eff) end = v_eff;

    int use_pres = (presence != NULL && presence_penalty != 0.0f);
    float v1 = -INFINITY, v2 = -INFINITY;
    int32_t i1 = v_eff;
    for (int i = start + tid; i < end; i += SAMPLE_THREADS) {
        float x = logits[i];
        if (!isfinite(x)) {
            x = -INFINITY;
        } else if (use_pres) {
            int32_t tok = (i < v_short_eff) ? i : (i + tail_gap);
            if (presence[tok] != 0 || tok == ex0 || tok == ex1) x -= presence_penalty;
        }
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
        int32_t bi1 = (lane < 8) ? s_i1[lane] : v_eff;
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

__global__ void sample_exp_minp_sum_cand_shortlist_pred_kernel(
    const float * __restrict__ logits,
    const uint8_t * __restrict__ presence,
    int32_t ex0, int32_t ex1, int32_t ex2,
    float * __restrict__ work_probs,
    int v_eff,
    int v_short_eff,
    int tail_gap,
    float presence_penalty,
    float inv_temp,
    float log_min_p,
    int use_min_p,
    int collect_cand,
    const double * __restrict__ meta_f64,
    double * __restrict__ block_sum,
    int32_t * __restrict__ cand_idx,
    float * __restrict__ cand_prob,
    uint32_t * __restrict__ meta_u32,
    const uint32_t * __restrict__ skip_if_nz
) {
    if (skip_if_nz != NULL && *skip_if_nz != 0u) return;
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    float max_v = (float)meta_f64[META_MAX_VAL];
    int use_pres = (presence != NULL && presence_penalty != 0.0f);

    int chunk = (v_eff + SAMPLE_BLOCKS - 1) / SAMPLE_BLOCKS;
    int start = bid * chunk;
    if (start > v_eff) start = v_eff;
    int end = start + chunk;
    if (end > v_eff) end = v_eff;
    int aligned_end = start + (((end - start) + blockDim.x - 1) / blockDim.x) * blockDim.x;

    double sum = 0.0;
    for (int i = start + tid; i < aligned_end; i += blockDim.x) {
        float p = 0.0f;
        int valid = (i < end);
        if (valid) {
            float v = logits[i];
            if (isfinite(v)) {
                if (use_pres) {
                    int32_t tok = (i < v_short_eff) ? i : (i + tail_gap);
                    if (presence[tok] != 0 || tok == ex0 || tok == ex1 || tok == ex2) {
                        v -= presence_penalty;
                    }
                }
                float scaled_diff = (v - max_v) * inv_temp;
                if ((!use_min_p || scaled_diff >= log_min_p) && scaled_diff > -104.0f) {
                    p = expf(scaled_diff);
                }
            }
            if (work_probs != NULL) work_probs[i] = p;
            sum += (double)p;
        }
        if (collect_cand) {
            int is_cand = (valid && p >= SAMPLE_CAND_THRESH);
            uint32_t mask = __ballot_sync(0xFFFFFFFFu, is_cand);
            if (mask != 0u) {
                uint32_t wbase = 0u;
                int leader = __ffs(mask) - 1;
                if (lane == leader) {
                    wbase = atomicAdd(&meta_u32[META_CAND_CNT], (uint32_t)__popc(mask));
                }
                wbase = __shfl_sync(0xFFFFFFFFu, wbase, leader);
                if (is_cand) {
                    uint32_t rank = (uint32_t)__popc(mask & ((1u << lane) - 1u));
                    uint32_t slot = wbase + rank;
                    if (slot < (uint32_t)SAMPLE_CAND_CAP) {
                        cand_idx[slot] = i;
                        cand_prob[slot] = p;
                    }
                }
            }
            int is_tail_nz = (valid && p > 0.0f && p < SAMPLE_CAND_THRESH);
            if (__any_sync(0xFFFFFFFFu, is_tail_nz) && lane == 0) {
                meta_u32[META_HAS_TAIL_NZ] = 1u;
            }
        }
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

__global__ void sample_residual_shortlist_probs_kernel(
    const float * __restrict__ p_probs,
    const float * __restrict__ q_probs_short,
    float * __restrict__ work_probs,
    int vocab_size,
    int v_short_eff,
    int tail_start_eff,
    double * __restrict__ block_sum,
    const uint32_t * __restrict__ run_if_nz
) {
    if (run_if_nz != NULL && *run_if_nz == 0u) return;
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int chunk = (vocab_size + SAMPLE_BLOCKS - 1) / SAMPLE_BLOCKS;
    int start = bid * chunk;
    if (start > vocab_size) start = vocab_size;
    int end = start + chunk;
    if (end > vocab_size) end = vocab_size;

    double sum = 0.0;
    for (int i = start + tid; i < end; i += SAMPLE_THREADS) {
        float qv = 0.0f;
        if (i < v_short_eff) {
            qv = q_probs_short[i];
        } else if (i >= tail_start_eff) {
            qv = q_probs_short[v_short_eff + (i - tail_start_eff)];
        }
        float d = p_probs[i] - qv;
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

__global__ void sample_residual_onehot_probs_kernel(
    const float * __restrict__ p_probs,
    int32_t rejected_tok,
    float * __restrict__ work_probs,
    int vocab_size,
    double * __restrict__ block_sum,
    const uint32_t * __restrict__ run_if_nz
) {
    if (run_if_nz != NULL && *run_if_nz == 0u) return;
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int chunk = (vocab_size + SAMPLE_BLOCKS - 1) / SAMPLE_BLOCKS;
    int start = bid * chunk;
    if (start > vocab_size) start = vocab_size;
    int end = start + chunk;
    if (end > vocab_size) end = vocab_size;

    double sum = 0.0;
    for (int i = start + tid; i < end; i += SAMPLE_THREADS) {
        float r = (i == rejected_tok) ? 0.0f : p_probs[i];
        if (!(r > 0.0f) || !isfinite(r)) r = 0.0f;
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

namespace qw_sample_detail {

cudaError_t launch_residual_shortlist_probs(
    const float *p_probs,
    const float *q_probs_short,
    float *work_probs,
    int vocab_size,
    int v_short_eff,
    int tail_start_eff,
    double *block_sum,
    const uint32_t *run_if_nz,
    cudaStream_t stream
) {
    sample_residual_shortlist_probs_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
        p_probs, q_probs_short, work_probs, vocab_size, v_short_eff, tail_start_eff, block_sum, run_if_nz);
    return cudaGetLastError();
}

cudaError_t launch_residual_onehot_probs(
    const float *p_probs,
    int32_t rejected_tok,
    float *work_probs,
    int vocab_size,
    double *block_sum,
    const uint32_t *run_if_nz,
    cudaStream_t stream
) {
    sample_residual_onehot_probs_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
        p_probs, rejected_tok, work_probs, vocab_size, block_sum, run_if_nz);
    return cudaGetLastError();
}

} /* namespace qw_sample_detail */

extern "C" cudaError_t qw_sample_shortlist_greedy_gpu(
    const float *d_logits_short,
    const uint8_t *d_presence,
    int32_t ex0,
    int32_t ex1,
    int v_short,
    int tail_start,
    int vocab_size,
    float presence_penalty,
    qw_sample_scratch *sc,
    int32_t *out_token,
    float *out_margin,
    cudaStream_t stream
) {
    if (!d_logits_short || !sc || !out_token || vocab_size <= 0 || vocab_size > sc->vocab_size) {
        return cudaErrorInvalidValue;
    }
    int v_short_eff = 0, tail_start_eff = 0, tail_gap = 0, v_eff = 0;
    resolve_shortlist_geom(v_short, tail_start, vocab_size, &v_short_eff, &tail_start_eff, &tail_gap, &v_eff);
    (void)tail_start_eff;

    cudaError_t err;
    if (out_margin != NULL) {
        sample_prep_top2_shortlist_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
            d_logits_short, d_presence, v_eff, v_short_eff, tail_gap,
            presence_penalty, ex0, ex1, sc->block_max, sc->block_idx, sc->cand_prob);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        err = qw_sample_detail::launch_reduce_top2(
            sc->block_max, sc->block_idx, sc->cand_prob, v_eff, sc->d_meta_u32, sc->d_meta_f64, stream);
    } else {
        sample_prep_max_shortlist_pred_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
            d_logits_short, d_presence, v_eff, v_short_eff, tail_gap,
            presence_penalty, ex0, ex1, -1, sc->block_max, sc->block_idx, NULL);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        err = qw_sample_detail::launch_reduce_max(
            sc->block_max, sc->block_idx, v_eff, sc->d_meta_u32, sc->d_meta_f64,
            NULL, NULL, NULL, NULL, NULL, stream);
    }
    if (err != cudaSuccess) return err;

    uint32_t c_u32 = 0;
    double margin_d = 0.0;
    err = cudaMemcpyAsync(&c_u32, sc->d_meta_u32 + META_OUT_TOK, sizeof(uint32_t),
                          cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return err;
    if (out_margin != NULL) {
        err = cudaMemcpyAsync(&margin_d, sc->d_meta_f64 + 2, sizeof(double),
                              cudaMemcpyDeviceToHost, stream);
        if (err != cudaSuccess) return err;
    }
    err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) return err;

    int32_t c = (int32_t)c_u32;
    *out_token = (c < v_short_eff) ? c : (c + tail_gap);
    if (out_margin != NULL) *out_margin = (float)margin_d;
    return cudaSuccess;
}

#define SAMPLE_SHORT_BATCH_MAX 4
#define SAMPLE_SHORT_BATCH_BLKS 64 /* 64 * 4 = 256 <= SAMPLE_BLOCKS */

struct qw_shortlist_greedy4_args {
    const float *logits[SAMPLE_SHORT_BATCH_MAX];
    const uint8_t *presence[SAMPLE_SHORT_BATCH_MAX];
    float pen[SAMPLE_SHORT_BATCH_MAX];
};

__global__ void sample_prep_max_shortlist_batch4_kernel(
    qw_shortlist_greedy4_args args, int v_eff, int v_short_eff, int tail_gap,
    float * __restrict__ block_max, int32_t * __restrict__ block_idx
) {
    int row = (int)blockIdx.y, tid = (int)threadIdx.x, bid = (int)blockIdx.x;
    int stride = (int)gridDim.x * (int)blockDim.x;
    const float *logits = args.logits[row];
    const uint8_t *presence = args.presence[row];
    float presence_penalty = args.pen[row];
    int use_pres = (presence != NULL && presence_penalty != 0.0f);
    float best_v = -INFINITY;
    int32_t best_i = v_eff;

    if (!use_pres && (((uintptr_t)logits & 15u) == 0u)) {
        int vec_n = v_eff >> 2;
        const float4 *l4 = (const float4 *)logits;
        for (int vi = bid * (int)blockDim.x + tid; vi < vec_n; vi += stride) {
            float4 fv = l4[vi];
            int base = vi << 2;
            float vals[4] = {fv.x, fv.y, fv.z, fv.w};
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                float v = isfinite(vals[k]) ? vals[k] : -INFINITY;
                int32_t idx = base + k;
                if (v > best_v || (v == best_v && idx < best_i)) { best_v = v; best_i = idx; }
            }
        }
        for (int i = (vec_n << 2) + bid * (int)blockDim.x + tid; i < v_eff; i += stride) {
            float v = isfinite(logits[i]) ? logits[i] : -INFINITY;
            if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
        }
    } else {
        for (int i = bid * (int)blockDim.x + tid; i < v_eff; i += stride) {
            float v = logits[i];
            if (!isfinite(v)) v = -INFINITY;
            else if (use_pres && presence[(i < v_short_eff) ? i : (i + tail_gap)] != 0) v -= presence_penalty;
            if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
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
        int32_t idx = (lane < 8) ? s_i[lane] : v_eff;
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) {
            int out_off = row * SAMPLE_SHORT_BATCH_BLKS + bid;
            block_max[out_off] = v;
            block_idx[out_off] = idx;
        }
    }
}

__global__ void sample_reduce_max_shortlist_batch4_kernel(
    const float * __restrict__ block_max, const int32_t * __restrict__ block_idx,
    int v_eff, int v_short_eff, int tail_gap, uint32_t * __restrict__ out_meta_u32
) {
    int row = (int)blockIdx.x, tid = (int)threadIdx.x;
    float v = block_max[row * SAMPLE_SHORT_BATCH_BLKS + tid];
    int32_t idx = block_idx[row * SAMPLE_SHORT_BATCH_BLKS + tid];
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
        int32_t oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
    __shared__ float s_v[2];
    __shared__ int32_t s_i[2];
    if ((tid & 31) == 0) { s_v[tid >> 5] = v; s_i[tid >> 5] = idx; }
    __syncthreads();
    if (tid == 0) {
        float bv = s_v[0];
        int32_t bi = s_i[0];
        if (s_v[1] > bv || (s_v[1] == bv && s_i[1] < bi)) { bv = s_v[1]; bi = s_i[1]; }
        if (bi < 0 || bi >= v_eff || !isfinite(bv)) bi = 0;
        out_meta_u32[row] = (uint32_t)((bi < v_short_eff) ? bi : (bi + tail_gap));
    }
}

extern "C" cudaError_t qw_sample_shortlist_greedy_batch_gpu(
    const float *const *d_logits_short_ptrs, const uint8_t *const *d_presence_ptrs,
    const float *presence_penalties, int B, int v_short, int tail_start,
    int vocab_size, qw_sample_scratch *sc, int32_t *out_tokens, cudaStream_t stream
) {
    if (!d_logits_short_ptrs || !sc || !out_tokens || B <= 0 || B > SAMPLE_SHORT_BATCH_MAX ||
        vocab_size <= 0 || vocab_size > sc->vocab_size) return cudaErrorInvalidValue;
    qw_shortlist_greedy4_args args;
    for (int r = 0; r < SAMPLE_SHORT_BATCH_MAX; r++) {
        if (r < B && !d_logits_short_ptrs[r]) return cudaErrorInvalidValue;
        args.logits[r] = (r < B) ? d_logits_short_ptrs[r] : NULL;
        args.presence[r] = (r < B && d_presence_ptrs) ? d_presence_ptrs[r] : NULL;
        args.pen[r] = (r < B && presence_penalties) ? presence_penalties[r] : 0.0f;
    }
    int v_short_eff = 0, tail_start_eff = 0, tail_gap = 0, v_eff = 0;
    resolve_shortlist_geom(v_short, tail_start, vocab_size, &v_short_eff, &tail_start_eff, &tail_gap, &v_eff);
    (void)tail_start_eff;

    sample_prep_max_shortlist_batch4_kernel<<<dim3(SAMPLE_SHORT_BATCH_BLKS, (unsigned)B), SAMPLE_THREADS, 0, stream>>>(
        args, v_eff, v_short_eff, tail_gap, sc->block_max, sc->block_idx);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    sample_reduce_max_shortlist_batch4_kernel<<<(unsigned)B, SAMPLE_SHORT_BATCH_BLKS, 0, stream>>>(
        sc->block_max, sc->block_idx, v_eff, v_short_eff, tail_gap, sc->d_meta_u32 + META_BATCH_OUT);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    err = cudaMemcpyAsync(sc->h_meta_u32 + META_BATCH_OUT, sc->d_meta_u32 + META_BATCH_OUT,
                          (size_t)B * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return err;
    err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) return err;
    for (int r = 0; r < B; r++) out_tokens[r] = (int32_t)sc->h_meta_u32[META_BATCH_OUT + r];
    return cudaSuccess;
}

extern "C" cudaError_t qw_sample_shortlist_dist_peek_gpu(
    const float *d_logits_short,
    const uint8_t *d_presence,
    int32_t ex0,
    int32_t ex1,
    int v_short,
    int tail_start,
    int vocab_size,
    float temperature,
    float top_p,
    int top_k,
    float min_p,
    float presence_penalty,
    float rand_u,
    qw_sample_scratch *sc,
    float *d_out_probs_short,
    int32_t *out_token,
    float *out_peek_prob,
    float *out_top1_prob,
    cudaStream_t stream
) {
    if (!d_logits_short || !sc || !d_out_probs_short || !out_token ||
        vocab_size <= 0 || vocab_size > sc->vocab_size) {
        return cudaErrorInvalidValue;
    }
    int v_short_eff = 0, tail_start_eff = 0, tail_gap = 0, v_eff = 0;
    resolve_shortlist_geom(v_short, tail_start, vocab_size, &v_short_eff, &tail_start_eff, &tail_gap, &v_eff);
    (void)tail_start_eff;

    int is_greedy = !(temperature > 0.0f) || !isfinite(temperature) || top_k == 1
        || (isfinite(top_p) && top_p <= 0.0f);
    int do_topk = (!is_greedy && top_k > 1 && top_k < v_eff);
    int do_topp = (!is_greedy && top_p > 0.0f && top_p < 1.0f);
    int use_cand = (do_topk || do_topp);
    float inv_temp = is_greedy ? 1.0f : (1.0f / temperature);
    cudaError_t err;

    sample_prep_max_shortlist_pred_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
        d_logits_short, d_presence, v_eff, v_short_eff, tail_gap,
        presence_penalty, ex0, ex1, -1, sc->block_max, sc->block_idx, NULL);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    err = qw_sample_detail::launch_reduce_max(
        sc->block_max, sc->block_idx, v_eff, sc->d_meta_u32, sc->d_meta_f64,
        NULL, NULL, NULL, NULL, NULL, stream);
    if (err != cudaSuccess) return err;

    if (is_greedy) {
        err = cudaMemsetAsync(d_out_probs_short, 0, (size_t)v_eff * sizeof(float), stream);
        if (err != cudaSuccess) return err;
        err = qw_sample_detail::launch_onehot_prob(sc->d_meta_u32, d_out_probs_short, v_eff, stream);
        if (err != cudaSuccess) return err;
        uint32_t c_u32 = 0;
        err = cudaMemcpyAsync(&c_u32, sc->d_meta_u32 + META_OUT_TOK, sizeof(uint32_t),
                              cudaMemcpyDeviceToHost, stream);
        if (err != cudaSuccess) return err;
        err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) return err;
        int32_t c = (int32_t)c_u32;
        *out_token = (c < v_short_eff) ? c : (c + tail_gap);
        if (out_peek_prob) *out_peek_prob = 1.0f;
        if (out_top1_prob) *out_top1_prob = 1.0f;
        return cudaSuccess;
    }

    int use_min_p = (isfinite(min_p) && min_p > 0.0f);
    float log_min_p = !use_min_p ? -INFINITY : ((min_p >= 1.0f) ? 0.0f : logf(min_p));
    if (rand_u < 0.0f) rand_u = 0.0f;
    if (rand_u >= 1.0f) rand_u = 0.99999994f;

    sample_exp_minp_sum_cand_shortlist_pred_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
        d_logits_short, d_presence, ex0, ex1, -1, use_cand ? NULL : sc->work_probs, v_eff, v_short_eff, tail_gap,
        presence_penalty, inv_temp, log_min_p, use_min_p, use_cand,
        sc->d_meta_f64, sc->block_sum, sc->cand_idx, sc->cand_prob, sc->d_meta_u32, NULL);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    int need_probs = (out_peek_prob != NULL || out_top1_prob != NULL);
    if (use_cand) {
        err = cudaMemsetAsync(d_out_probs_short, 0, (size_t)v_eff * sizeof(float), stream);
        if (err != cudaSuccess) return err;
        err = qw_sample_detail::launch_cand_select_draw(
            sc->block_sum, sc->cand_idx, sc->cand_prob, v_eff,
            top_k, top_p, do_topk, do_topp, rand_u, -1,
            sc->d_meta_u32, sc->d_meta_u32 + META_OUT_TOK,
            need_probs ? (sc->d_meta_f64 + 2) : NULL, d_out_probs_short, NULL, NULL, stream);
        if (err != cudaSuccess) return err;

        err = cudaMemcpyAsync(sc->h_meta_u32, sc->d_meta_u32 + META_OUT_TOK, sizeof(uint32_t),
                              cudaMemcpyDeviceToHost, stream);
        if (err != cudaSuccess) return err;
        if (need_probs) {
            err = cudaMemcpyAsync(sc->h_meta_f64, sc->d_meta_f64 + 2, 2u * sizeof(double),
                                  cudaMemcpyDeviceToHost, stream);
            if (err != cudaSuccess) return err;
        }
        err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) return err;

        uint32_t c_u32 = sc->h_meta_u32[0];
        if (c_u32 != 0xFFFFFFFFu) {
            int32_t c = (int32_t)c_u32;
            *out_token = (c < v_short_eff) ? c : (c + tail_gap);
            if (out_peek_prob) *out_peek_prob = (float)sc->h_meta_f64[0];
            if (out_top1_prob) *out_top1_prob = (float)sc->h_meta_f64[1];
            return cudaSuccess;
        }

        sample_exp_minp_sum_cand_shortlist_pred_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
            d_logits_short, d_presence, ex0, ex1, -1, sc->work_probs, v_eff, v_short_eff, tail_gap,
            presence_penalty, inv_temp, log_min_p, use_min_p, 0,
            sc->d_meta_f64, sc->block_sum, sc->cand_idx, sc->cand_prob, sc->d_meta_u32, NULL);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;

        if (do_topk) {
            err = qw_sample_detail::run_radix_filter(sc, v_eff, top_k, 1.0f, 0, stream);
            if (err != cudaSuccess) return err;
        }
        if (do_topp) {
            err = qw_sample_detail::run_radix_filter(sc, v_eff, 0, top_p, 1, stream);
            if (err != cudaSuccess) return err;
        }
    }

    err = qw_sample_detail::launch_normalize_probs(
        sc->work_probs, sc->block_sum, sc->d_meta_u32, d_out_probs_short, v_eff,
        -1, NULL, need_probs ? (sc->d_meta_f64 + 2) : NULL, NULL, stream);
    if (err != cudaSuccess) return err;

    err = qw_sample_detail::launch_cdf_draw(
        sc->work_probs, v_eff, rand_u, sc->block_sum, NULL,
        sc->d_meta_u32,
        (out_peek_prob != NULL) ? d_out_probs_short : NULL,
        -1,
        (out_peek_prob != NULL) ? (sc->d_meta_f64 + 2) : NULL,
        NULL, NULL, NULL, NULL, stream);
    if (err != cudaSuccess) return err;

    uint32_t c_u32 = 0;
    double h_p2[2] = {0.0, 0.0};
    err = cudaMemcpyAsync(&c_u32, sc->d_meta_u32 + META_OUT_TOK, sizeof(uint32_t),
                          cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return err;
    if (need_probs) {
        err = cudaMemcpyAsync(h_p2, sc->d_meta_f64 + 2, 2u * sizeof(double),
                              cudaMemcpyDeviceToHost, stream);
        if (err != cudaSuccess) return err;
    }
    err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) return err;

    int32_t c = (int32_t)c_u32;
    *out_token = (c < v_short_eff) ? c : (c + tail_gap);
    if (out_peek_prob) *out_peek_prob = (float)h_p2[0];
    if (out_top1_prob) *out_top1_prob = (float)h_p2[1];
    return cudaSuccess;
}

extern "C" cudaError_t qw_sample_residual_shortlist_gpu(
    const float *d_p_probs,
    const float *d_q_probs_short,
    int vocab_size,
    int v_short,
    int tail_start,
    float rand_u,
    qw_sample_scratch *sc,
    int32_t *out_token,
    cudaStream_t stream
) {
    if (!d_p_probs || !d_q_probs_short || !sc || !out_token || vocab_size <= 0 || vocab_size > sc->vocab_size) {
        return cudaErrorInvalidValue;
    }
    int v_short_eff = 0, tail_start_eff = 0, tail_gap = 0, v_eff = 0;
    resolve_shortlist_geom(v_short, tail_start, vocab_size, &v_short_eff, &tail_start_eff, &tail_gap, &v_eff);
    (void)tail_gap;
    (void)v_eff;
    if (rand_u < 0.0f) rand_u = 0.0f;
    if (rand_u >= 1.0f) rand_u = 0.99999994f;

    sample_residual_shortlist_probs_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
        d_p_probs, d_q_probs_short, sc->work_probs, vocab_size, v_short_eff, tail_start_eff,
        sc->block_sum, NULL);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    err = qw_sample_detail::launch_residual_fallback(
        d_p_probs, sc->work_probs, vocab_size, sc->block_sum, sc->hist_mass, sc->d_meta_u32, NULL, stream);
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

extern "C" cudaError_t qw_sample_residual_onehot_gpu(
    const float *d_p_probs,
    int32_t rejected_tok,
    int vocab_size,
    float rand_u,
    qw_sample_scratch *sc,
    int32_t *out_token,
    cudaStream_t stream
) {
    if (!d_p_probs || !sc || !out_token || vocab_size <= 0 || vocab_size > sc->vocab_size) {
        return cudaErrorInvalidValue;
    }
    if (rand_u < 0.0f) rand_u = 0.0f;
    if (rand_u >= 1.0f) rand_u = 0.99999994f;

    sample_residual_onehot_probs_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
        d_p_probs, rejected_tok, sc->work_probs, vocab_size, sc->block_sum, NULL);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    err = qw_sample_detail::launch_residual_fallback(
        d_p_probs, sc->work_probs, vocab_size, sc->block_sum, sc->hist_mass, sc->d_meta_u32, NULL, stream);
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
