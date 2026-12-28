#include "sample_internal.cuh"

/* Warp-coalesced histogram update for radix fallback path. */
__device__ __forceinline__ void warp_hist_add(
    int active,
    uint32_t bin,
    double mass,
    int mode_topp,
    uint32_t *s_cnt,
    double *s_mass
) {
    uint32_t mask = __ballot_sync(0xFFFFFFFFu, active);
    if (!active) return;
    uint32_t peers = __match_any_sync(mask, bin);
    int lane = threadIdx.x & 31;
    if (!mode_topp) {
        int leader = __ffs(peers) - 1;
        if (lane == leader) {
            atomicAdd(&s_cnt[bin], (uint32_t)__popc(peers));
        }
        return;
    }
    if (peers == 0xFFFFFFFFu) {
        double sm = mass;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sm += __shfl_down_sync(0xFFFFFFFFu, sm, off);
        }
        if (lane == 0) {
            atomicAdd(&s_cnt[bin], 32u);
            atomicAdd(&s_mass[bin], sm);
        }
        return;
    }
    int leader = __ffs(peers) - 1;
    double sum_m = 0.0;
    uint32_t m = peers;
    while (m) {
        int src = __ffs(m) - 1;
        m &= m - 1u;
        double val = __shfl_sync(peers, mass, src);
        if (lane == leader) sum_m += val;
    }
    if (lane == leader) {
        atomicAdd(&s_cnt[bin], (uint32_t)__popc(peers));
        atomicAdd(&s_mass[bin], sum_m);
    }
}

/* Device helper for one 8-bit radix step (called by tid == 0). */
__device__ __forceinline__ void radix_step_choose(
    int shift,
    int mode_topp,
    const uint32_t *hist_cnt,
    const double *hist_mass,
    uint32_t *meta_u32,
    double *meta_f64
) {
    uint32_t pfx = meta_u32[META_PREFIX];
    uint32_t msk = meta_u32[META_MASK];
    uint32_t chosen = 0u;

    if (!mode_topp) {
        uint32_t acc = 0u;
        uint32_t rem = meta_u32[META_REM_CNT];
        int found = 0;
        for (int bin = 255; bin >= 0; bin--) {
            uint32_t c = hist_cnt[bin];
            if (acc + c >= rem) {
                chosen = (uint32_t)bin;
                meta_u32[META_STRICT_CNT] += acc;
                meta_u32[META_REM_CNT] = rem - acc;
                found = 1;
                break;
            }
            acc += c;
        }
        if (!found) {
            /* Fewer non-zero tokens than top_k (e.g. tight logit bitmask / min_p): keep all non-zero tokens. */
            pfx = 0u;
            chosen = 0u;
            meta_u32[META_PREFIX] = 0u;
            meta_u32[META_MASK] = msk | (0xFFu << shift);
            if (shift == 0) {
                meta_u32[META_THRESH] = 0u;
                meta_u32[META_EQ_KEEP] = 0xFFFFFFFFu;
            }
            return;
        }
    } else {
        double acc_m = 0.0;
        uint32_t acc_c = 0u;
        double rem_m = meta_f64[META_TARGET_MASS] - meta_f64[META_STRICT_MASS];
        int found = 0;
        for (int bin = 255; bin >= 0; bin--) {
            double m = hist_mass[bin];
            uint32_t c = hist_cnt[bin];
            if (c > 0u && acc_m + m >= rem_m) {
                chosen = (uint32_t)bin;
                meta_f64[META_STRICT_MASS] += acc_m;
                meta_u32[META_STRICT_CNT] += acc_c;
                found = 1;
                break;
            }
            acc_m += m;
            acc_c += c;
        }
        if (!found) {
            for (int bin = 0; bin < 256; bin++) {
                if (hist_cnt[bin] > 0u) {
                    chosen = (uint32_t)bin;
                    break;
                }
            }
            meta_f64[META_STRICT_MASS] += acc_m - hist_mass[chosen];
            meta_u32[META_STRICT_CNT] += acc_c - hist_cnt[chosen];
        }
    }

    pfx |= (chosen << shift);
    msk |= (0xFFu << shift);
    meta_u32[META_PREFIX] = pfx;
    meta_u32[META_MASK] = msk;

    if (shift == 0) {
        meta_u32[META_THRESH] = pfx;
        uint32_t keep = 0u;
        if (!mode_topp) {
            keep = meta_u32[META_REM_CNT];
        } else {
            float p_th = key_to_prob(pfx);
            double rem = meta_f64[META_TARGET_MASS] - meta_f64[META_STRICT_MASS];
            if (p_th > 0.0f && rem > 0.0) {
                double need = ceil(rem / (double)p_th);
                double cap = (double)hist_cnt[chosen];
                if (!(need <= cap)) need = cap;
                keep = (uint32_t)need;
                if (keep == 0u) keep = 1u;
            }
            if (meta_u32[META_STRICT_CNT] == 0u && keep == 0u) keep = 1u;
        }
        meta_u32[META_EQ_KEEP] = (hist_cnt[chosen] <= keep) ? 0xFFFFFFFFu : keep;
    }
}

__global__ void sample_radix_init_kernel(
    const double * __restrict__ block_sum,
    int top_k,
    float top_p,
    int mode_topp,
    uint32_t * __restrict__ hist_cnt,
    double * __restrict__ hist_mass,
    uint32_t * __restrict__ meta_u32,
    double * __restrict__ meta_f64
) {
    int tid = threadIdx.x;
    hist_cnt[tid] = 0u;
    hist_mass[tid] = 0.0;

    double sum_exp = 0.0;
    if (mode_topp) {
        double v = block_sum[tid];
        for (int offset = 16; offset > 0; offset >>= 1) {
            v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
        }
        __shared__ double s_v[8];
        int lane = tid & 31;
        int warp = tid >> 5;
        if (lane == 0) s_v[warp] = v;
        __syncthreads();
        if (warp == 0) {
            double tot = (lane < 8) ? s_v[lane] : 0.0;
            for (int offset = 4; offset > 0; offset >>= 1) {
                tot += __shfl_down_sync(0xFFFFFFFFu, tot, offset);
            }
            if (lane == 0) sum_exp = tot;
        }
    }

    if (tid == 0) {
        if (mode_topp) meta_f64[META_SUM_EXP] = sum_exp;
        meta_u32[META_PREFIX] = 0u;
        meta_u32[META_MASK] = 0u;
        meta_u32[META_STRICT_CNT] = 0u;
        meta_u32[META_REM_CNT] = (uint32_t)top_k;
        meta_f64[META_STRICT_MASS] = 0.0;
        meta_f64[META_TARGET_MASS] = mode_topp ? ((double)top_p * sum_exp) : 0.0;
    }
}

__global__ void sample_radix_hist_kernel(
    const float * __restrict__ work_probs,
    int vocab_size,
    int shift,
    int mode_topp,
    const uint32_t * __restrict__ meta_u32,
    uint32_t * __restrict__ hist_cnt,
    double * __restrict__ hist_mass
) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int stride = gridDim.x * blockDim.x;

    __shared__ uint32_t s_cnt[256];
    __shared__ double s_mass[256];
    s_cnt[tid] = 0u;
    if (mode_topp) s_mass[tid] = 0.0;
    __syncthreads();

    uint32_t pfx = meta_u32[META_PREFIX];
    uint32_t msk = meta_u32[META_MASK];

    int vec_n = vocab_size >> 2;
    int aligned_vec = ((vec_n + stride - 1) / stride) * stride;
    const float4 *w4 = (const float4 *)work_probs;
    for (int vi = bid * blockDim.x + tid; vi < aligned_vec; vi += stride) {
        float vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (vi < vec_n) {
            float4 fv = w4[vi];
            vals[0] = fv.x; vals[1] = fv.y; vals[2] = fv.z; vals[3] = fv.w;
        }
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            float p = vals[k];
            uint32_t key = prob_to_key(p);
            int active = (key != 0u && (key & msk) == pfx);
            uint32_t bin = active ? ((key >> shift) & 0xFFu) : 0u;
            warp_hist_add(active, bin, (double)p, mode_topp, s_cnt, s_mass);
        }
    }

    int tail = vec_n << 2;
    if (tail < vocab_size) {
        int i = tail + bid * blockDim.x + tid;
        float p = (i < vocab_size) ? work_probs[i] : 0.0f;
        uint32_t key = prob_to_key(p);
        int active = (key != 0u && (key & msk) == pfx);
        uint32_t bin = active ? ((key >> shift) & 0xFFu) : 0u;
        warp_hist_add(active, bin, (double)p, mode_topp, s_cnt, s_mass);
    }
    __syncthreads();

    if (s_cnt[tid] > 0u) {
        atomicAdd(&hist_cnt[tid], s_cnt[tid]);
        if (mode_topp) atomicAdd(&hist_mass[tid], s_mass[tid]);
    }
}

__global__ void sample_radix_step_kernel(
    int shift,
    int mode_topp,
    uint32_t * __restrict__ hist_cnt,
    double * __restrict__ hist_mass,
    uint32_t * __restrict__ meta_u32,
    double * __restrict__ meta_f64
) {
    int tid = threadIdx.x;
    if (tid == 0) {
        radix_step_choose(shift, mode_topp, hist_cnt, hist_mass, meta_u32, meta_f64);
    }
    __syncthreads();
    hist_cnt[tid] = 0u;
    hist_mass[tid] = 0.0;
}

/* Fused threshold masking + contiguous block_sum recomputation in one pass. */
__global__ void sample_apply_thresh_and_sum_kernel(
    float * __restrict__ work_probs,
    int vocab_size,
    const uint32_t * __restrict__ meta_u32,
    double * __restrict__ block_sum
) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    uint32_t thresh = meta_u32[META_THRESH];

    int chunk = (vocab_size + SAMPLE_BLOCKS - 1) / SAMPLE_BLOCKS;
    int start = bid * chunk;
    int end = start + chunk;
    if (end > vocab_size) end = vocab_size;

    double sum = 0.0;
    for (int i = start + tid; i < end; i += blockDim.x) {
        float p = work_probs[i];
        uint32_t key = prob_to_key(p);
        if (key < thresh) {
            if (p != 0.0f) work_probs[i] = 0.0f;
        } else {
            sum += (double)p;
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
    }
    __shared__ double s_sum[8];
    int lane = tid & 31;
    int warp = tid >> 5;
    if (lane == 0) s_sum[warp] = sum;
    __syncthreads();

    if (warp == 0) {
        double tot = (lane < 8) ? s_sum[lane] : 0.0;
        for (int offset = 4; offset > 0; offset >>= 1) {
            tot += __shfl_down_sync(0xFFFFFFFFu, tot, offset);
        }
        if (lane == 0) block_sum[bid] = tot;
    }
}

/* Coalesced 256-thread deterministic tie trimming at key == thresh (instant no-op when no excess ties). */
__global__ void sample_trim_ties_kernel(
    float * __restrict__ work_probs,
    int vocab_size,
    const uint32_t * __restrict__ meta_u32,
    double * __restrict__ block_sum
) {
    uint32_t keep = meta_u32[META_EQ_KEEP];
    uint32_t thresh = meta_u32[META_THRESH];
    if (thresh == 0u || keep == 0xFFFFFFFFu) return;

    int tid = threadIdx.x;
    int chunk = (vocab_size + SAMPLE_BLOCKS - 1) / SAMPLE_BLOCKS;
    double p_th = (double)key_to_prob(thresh);

    __shared__ uint8_t s_match[256];
    __shared__ uint32_t s_seen;
    if (tid == 0) s_seen = 0u;
    __syncthreads();

    for (int base = 0; base < vocab_size; base += 256) {
        int i = base + tid;
        uint8_t m = (i < vocab_size && prob_to_key(work_probs[i]) == thresh) ? 1u : 0u;
        s_match[tid] = m;
        __syncthreads();

        if (m) {
            uint32_t rank = s_seen;
            for (int j = 0; j < tid; j++) rank += s_match[j];
            if (rank >= keep) {
                work_probs[i] = 0.0f;
                atomicAdd(&block_sum[i / chunk], -p_th);
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t cnt = 0u;
            for (int j = 0; j < 256; j++) cnt += s_match[j];
            s_seen += cnt;
        }
        __syncthreads();
    }
}

/* Parallel 256-thread exact inclusive prefix-sum CDF draw over block_sum[0..255] and target chunk. */
__global__ void sample_cdf_draw_kernel(
    const float * __restrict__ work_probs,
    int vocab_size,
    float rand_u,
    const double * __restrict__ block_sum,
    const double * __restrict__ fallback_block_sum,
    uint32_t * __restrict__ meta_u32,
    const float * __restrict__ norm_probs_for_peek,
    int32_t peek_idx,
    double * __restrict__ out_peek_f64,
    uint32_t * __restrict__ out_tok_slot = NULL,
    const uint32_t * __restrict__ skip_if_nz = NULL,
    const uint32_t * __restrict__ run_if_nz = NULL,
    uint8_t * __restrict__ out_presence_upd = NULL
) {
    if (skip_if_nz != NULL && *skip_if_nz != 0u) return;
    if (run_if_nz != NULL && *run_if_nz == 0u) return;
    uint32_t *tok_dst = (out_tok_slot != NULL) ? out_tok_slot : (meta_u32 + META_OUT_TOK);
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    __shared__ double s_warp[8];
    __shared__ double s_val[256];
    __shared__ int32_t s_hit;
    __shared__ int32_t s_last_nz;
    __shared__ double s_target;
    __shared__ double s_acc;
    __shared__ int s_chosen_b;

    double bval = block_sum[tid];
    double x = bval;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        double y = __shfl_up_sync(0xFFFFFFFFu, x, off);
        if (lane >= off) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();

    if (warp == 0) {
        double w = (lane < 8) ? s_warp[lane] : 0.0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            double y = __shfl_up_sync(0xFFFFFFFFu, w, off);
            if (lane >= off) w += y;
        }
        if (lane < 8) s_warp[lane] = w;
    }
    __syncthreads();

    double b_inc = x + ((warp > 0) ? s_warp[warp - 1] : 0.0);
    s_val[tid] = b_inc;
    __syncthreads();

    double total = s_val[SAMPLE_BLOCKS - 1];
    if (!(total > 0.0) && fallback_block_sum != NULL) {
        double fbval = fallback_block_sum[tid];
        double fx = fbval;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            double y = __shfl_up_sync(0xFFFFFFFFu, fx, off);
            if (lane >= off) fx += y;
        }
        if (lane == 31) s_warp[warp] = fx;
        __syncthreads();
        if (warp == 0) {
            double w = (lane < 8) ? s_warp[lane] : 0.0;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                double y = __shfl_up_sync(0xFFFFFFFFu, w, off);
                if (lane >= off) w += y;
            }
            if (lane < 8) s_warp[lane] = w;
        }
        __syncthreads();
        b_inc = fx + ((warp > 0) ? s_warp[warp - 1] : 0.0);
        s_val[tid] = b_inc;
        __syncthreads();
        total = s_val[SAMPLE_BLOCKS - 1];
    }

    if (tid == 0) {
        s_chosen_b = SAMPLE_BLOCKS - 1;
        s_hit = vocab_size;
        s_last_nz = -1;
    }
    __syncthreads();

    if (!(total > 0.0)) {
        if (tid == 0) {
            uint32_t out_u32 = meta_u32[META_BEST_TOK];
            *tok_dst = out_u32;
            if (out_presence_upd != NULL && out_u32 < (uint32_t)vocab_size) out_presence_upd[out_u32] = 1u;
            if (out_peek_f64 != NULL && norm_probs_for_peek != NULL) {
                int32_t pidx = (peek_idx >= 0) ? peek_idx : (int32_t)out_u32;
                *out_peek_f64 = (pidx >= 0 && pidx < vocab_size) ? (double)norm_probs_for_peek[pidx] : 0.0;
            }
        }
        return;
    }
    if (tid == 0) s_target = (double)rand_u * total;
    __syncthreads();

    double target = s_target;
    if (b_inc > target && (tid == 0 || s_val[tid - 1] <= target)) {
        atomicMin(&s_chosen_b, tid);
    }
    __syncthreads();

    int chosen_b = s_chosen_b;
    if (tid == 0) {
        s_acc = (chosen_b > 0) ? s_val[chosen_b - 1] : 0.0;
    }
    __syncthreads();

    int chunk = (vocab_size + SAMPLE_BLOCKS - 1) / SAMPLE_BLOCKS;
    int start = chosen_b * chunk;
    int end = start + chunk;
    if (end > vocab_size) end = vocab_size;

    for (int base = start; base < end; base += 256) {
        int i = base + tid;
        double p = (i < end) ? (double)work_probs[i] : 0.0;
        if (p > 0.0) {
            atomicMax(&s_last_nz, i);
        }
        double px = p;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            double y = __shfl_up_sync(0xFFFFFFFFu, px, off);
            if (lane >= off) px += y;
        }
        if (lane == 31) s_warp[warp] = px;
        __syncthreads();

        if (warp == 0) {
            double w = (lane < 8) ? s_warp[lane] : 0.0;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                double y = __shfl_up_sync(0xFFFFFFFFu, w, off);
                if (lane >= off) w += y;
            }
            if (lane < 8) s_warp[lane] = w;
        }
        __syncthreads();

        double acc_base = s_acc;
        double inc = acc_base + px + ((warp > 0) ? s_warp[warp - 1] : 0.0);
        if (i < end && p > 0.0 && inc > target) {
            atomicMin(&s_hit, i);
        }
        __syncthreads();

        if (s_hit < vocab_size) {
            if (tid == 0) {
                uint32_t out_u32 = (uint32_t)s_hit;
                *tok_dst = out_u32;
                if (out_presence_upd != NULL && out_u32 < (uint32_t)vocab_size) out_presence_upd[out_u32] = 1u;
                if (out_peek_f64 != NULL && norm_probs_for_peek != NULL) {
                    int32_t pidx = (peek_idx >= 0) ? peek_idx : (int32_t)out_u32;
                    *out_peek_f64 = (pidx >= 0 && pidx < vocab_size) ? (double)norm_probs_for_peek[pidx] : 0.0;
                }
            }
            return;
        }
        if (tid == 0) {
            s_acc = acc_base + s_warp[7];
        }
        __syncthreads();
    }

    if (tid == 0) {
        uint32_t out_u32 = (s_last_nz >= 0) ? (uint32_t)s_last_nz : meta_u32[META_BEST_TOK];
        *tok_dst = out_u32;
        if (out_presence_upd != NULL && out_u32 < (uint32_t)vocab_size) out_presence_upd[out_u32] = 1u;
        if (out_peek_f64 != NULL && norm_probs_for_peek != NULL) {
            int32_t pidx = (peek_idx >= 0) ? peek_idx : (int32_t)out_u32;
            *out_peek_f64 = (pidx >= 0 && pidx < vocab_size) ? (double)norm_probs_for_peek[pidx] : 0.0;
        }
    }
}

__global__ void sample_normalize_probs_kernel(
    const float * __restrict__ work_probs,
    const double * __restrict__ block_sum,
    const uint32_t * __restrict__ meta_u32,
    float * __restrict__ out_probs,
    int vocab_size,
    int32_t peek_idx,
    uint32_t * __restrict__ out_status_slot,
    double * __restrict__ out_peek_top1_f64,
    const uint32_t * __restrict__ skip_if_nz = NULL
) {
    if (skip_if_nz != NULL && *skip_if_nz != 0u) return;
    __shared__ double s_tot;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    __shared__ double s_w[8];

    double bs = block_sum[tid];
    for (int off = 16; off > 0; off >>= 1) bs += __shfl_down_sync(0xFFFFFFFFu, bs, off);
    if (lane == 0) s_w[warp] = bs;
    __syncthreads();
    if (warp == 0) {
        double t = (lane < 8) ? s_w[lane] : 0.0;
        for (int off = 4; off > 0; off >>= 1) t += __shfl_down_sync(0xFFFFFFFFu, t, off);
        if (lane == 0) s_tot = t;
    }
    __syncthreads();

    double tot = s_tot;
    uint32_t best_tok = meta_u32[META_BEST_TOK];
    if (out_status_slot != NULL && blockIdx.x == 0 && tid == 0) {
        *out_status_slot = 0u;
    }
    if (out_peek_top1_f64 != NULL && blockIdx.x == 0 && tid == 0) {
        if (peek_idx >= vocab_size) out_peek_top1_f64[0] = 0.0;
        if (best_tok >= (uint32_t)vocab_size) out_peek_top1_f64[1] = 1.0;
    }
    int stride = gridDim.x * blockDim.x;
    int idx = blockIdx.x * blockDim.x + tid;
    if (tot > 0.0) {
        double inv = 1.0 / tot;
        for (int i = idx; i < vocab_size; i += stride) {
            float p = (float)((double)work_probs[i] * inv);
            out_probs[i] = p;
            if (out_peek_top1_f64 != NULL) {
                if (i == peek_idx) out_peek_top1_f64[0] = (double)p;
                if ((uint32_t)i == best_tok) out_peek_top1_f64[1] = (double)p;
            }
        }
    } else {
        for (int i = idx; i < vocab_size; i += stride) {
            float p = ((uint32_t)i == best_tok) ? 1.0f : 0.0f;
            out_probs[i] = p;
            if (out_peek_top1_f64 != NULL) {
                if (i == peek_idx) out_peek_top1_f64[0] = (double)p;
                if ((uint32_t)i == best_tok) out_peek_top1_f64[1] = (double)p;
            }
        }
    }
}

__global__ void sample_onehot_prob_kernel(
    const uint32_t * __restrict__ meta_u32,
    float * __restrict__ out_probs,
    int vocab_size
) {
    uint32_t bt = meta_u32[META_BEST_TOK];
    if (threadIdx.x == 0 && bt < (uint32_t)vocab_size) out_probs[bt] = 1.0f;
}

namespace qw_sample_detail {

cudaError_t run_radix_filter(
    qw_sample_scratch *sc,
    int vocab_size,
    int top_k,
    float top_p,
    int mode_topp,
    cudaStream_t stream
) {
    cudaError_t err;
    sample_radix_init_kernel<<<1, SAMPLE_THREADS, 0, stream>>>(
        sc->block_sum, top_k, top_p, mode_topp,
        sc->hist_cnt, sc->hist_mass, sc->d_meta_u32, sc->d_meta_f64);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    for (int shift = 24; shift >= 0; shift -= 8) {
        sample_radix_hist_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
            sc->work_probs, vocab_size, shift, mode_topp, sc->d_meta_u32, sc->hist_cnt, sc->hist_mass);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;

        sample_radix_step_kernel<<<1, SAMPLE_THREADS, 0, stream>>>(
            shift, mode_topp, sc->hist_cnt, sc->hist_mass, sc->d_meta_u32, sc->d_meta_f64);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }

    sample_apply_thresh_and_sum_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
        sc->work_probs, vocab_size, sc->d_meta_u32, sc->block_sum);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    sample_trim_ties_kernel<<<1, SAMPLE_THREADS, 0, stream>>>(
        sc->work_probs, vocab_size, sc->d_meta_u32, sc->block_sum);
    return cudaGetLastError();
}

cudaError_t launch_cdf_draw(
    const float *work_probs,
    int vocab_size,
    float rand_u,
    const double *block_sum,
    const double *fallback_block_sum,
    uint32_t *meta_u32,
    const float *norm_probs_for_peek,
    int32_t peek_idx,
    double *out_peek_f64,
    uint32_t *out_tok_slot,
    const uint32_t *skip_if_nz,
    const uint32_t *run_if_nz,
    uint8_t *out_presence_upd,
    cudaStream_t stream
) {
    sample_cdf_draw_kernel<<<1, SAMPLE_THREADS, 0, stream>>>(
        work_probs, vocab_size, rand_u, block_sum, fallback_block_sum,
        meta_u32, norm_probs_for_peek, peek_idx, out_peek_f64,
        out_tok_slot, skip_if_nz, run_if_nz, out_presence_upd);
    return cudaGetLastError();
}

cudaError_t launch_normalize_probs(
    const float *work_probs,
    const double *block_sum,
    const uint32_t *meta_u32,
    float *out_probs,
    int vocab_size,
    int32_t peek_idx,
    uint32_t *out_status_slot,
    double *out_peek_top1_f64,
    const uint32_t *skip_if_nz,
    cudaStream_t stream
) {
    sample_normalize_probs_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
        work_probs, block_sum, meta_u32, out_probs, vocab_size,
        peek_idx, out_status_slot, out_peek_top1_f64, skip_if_nz);
    return cudaGetLastError();
}

cudaError_t launch_onehot_prob(
    const uint32_t *meta_u32,
    float *out_probs,
    int vocab_size,
    cudaStream_t stream
) {
    sample_onehot_prob_kernel<<<1, 1, 0, stream>>>(meta_u32, out_probs, vocab_size);
    return cudaGetLastError();
}

} /* namespace qw_sample_detail */
