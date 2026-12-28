#include "sample_internal.cuh"

/* Stage 1: find per-block penalized max + lowest-idx argmax (read-only, float4 vectorized). */
__global__ void sample_prep_max_kernel(
    const float * __restrict__ logits,
    const uint8_t * __restrict__ presence,
    int vocab_size,
    float presence_penalty,
    float * __restrict__ block_max,
    int32_t * __restrict__ block_idx
) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int stride = gridDim.x * blockDim.x;
    int use_pres = (presence != NULL && presence_penalty != 0.0f);

    float best_v = -INFINITY;
    int32_t best_i = vocab_size;

    if (!use_pres) {
        int vec_n = vocab_size >> 2;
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
        for (int i = tail + bid * blockDim.x + tid; i < vocab_size; i += stride) {
            float v = logits[i];
            if (!isfinite(v)) v = -INFINITY;
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }
    } else {
        for (int i = bid * blockDim.x + tid; i < vocab_size; i += stride) {
            float v = logits[i];
            if (!isfinite(v)) {
                v = -INFINITY;
            } else if (presence[i] != 0) {
                v -= presence_penalty;
            }
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, offset);
        int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    int lane = tid & 31;
    int warp = tid >> 5;
    if (lane == 0) {
        s_v[warp] = best_v;
        s_i[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0) {
        float v = (lane < 8) ? s_v[lane] : -INFINITY;
        int32_t idx = (lane < 8) ? s_i[lane] : vocab_size;
        for (int offset = 4; offset > 0; offset >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, v, offset);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, idx, offset);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) {
            block_max[bid] = v;
            block_idx[bid] = idx;
        }
    }
}

/*
 * Stage 1 (generalized): per-block penalized max + lowest-idx argmax with optional:
 *   - HAS_MASK=0: zero-overhead unconstrained path (identical float4 inner loop when !use_pres)
 *   - HAS_MASK=1: bitmask applied BEFORE argmax (bit t=1 allowed; masked -> -INFINITY), while
 *     simultaneously tracking unconstrained raw fallback in fb_block_max/idx in case all bits are 0.
 *   - up to 7 extra presence-penalized tokens via qw_extra_pen_t
 *   - optional GPU-side predicate skip_if_nz
 */
template <int HAS_MASK>
__global__ void sample_prep_max_full_kernel(
    const float * __restrict__ logits,
    const uint8_t * __restrict__ presence,
    const uint32_t * __restrict__ allowed_mask,
    int vocab_size,
    float presence_penalty,
    qw_extra_pen_t extra,
    float * __restrict__ block_max,
    int32_t * __restrict__ block_idx,
    float * __restrict__ fb_block_max,
    int32_t * __restrict__ fb_block_idx,
    const uint32_t * __restrict__ skip_if_nz
) {
    if (skip_if_nz != NULL && *skip_if_nz != 0u) return;
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int stride = gridDim.x * blockDim.x;
    int use_pres = (presence != NULL && presence_penalty != 0.0f);

    float best_v = -INFINITY;
    int32_t best_i = vocab_size;
    float fb_v = -INFINITY;
    int32_t fb_i = vocab_size;

    if (!use_pres && (((uintptr_t)logits & 15u) == 0u)) {
        int vec_n = vocab_size >> 2;
        const float4 *l4 = (const float4 *)logits;
        for (int vi = bid * blockDim.x + tid; vi < vec_n; vi += stride) {
            float4 fv = l4[vi];
            int base = vi << 2;
            float vals[4] = {fv.x, fv.y, fv.z, fv.w};
            uint32_t mw = HAS_MASK ? allowed_mask[base >> 5] : 0xFFFFFFFFu;
            int bshift = base & 31;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                float raw = vals[k];
                if (isfinite(raw)) {
                    int32_t idx = base + k;
                    if (HAS_MASK) {
                        if (raw > fb_v || (raw == fb_v && idx < fb_i)) {
                            fb_v = raw;
                            fb_i = idx;
                        }
                        if ((mw >> (bshift + k)) & 1u) {
                            if (raw > best_v || (raw == best_v && idx < best_i)) {
                                best_v = raw;
                                best_i = idx;
                            }
                        }
                    } else {
                        if (raw > best_v || (raw == best_v && idx < best_i)) {
                            best_v = raw;
                            best_i = idx;
                        }
                    }
                }
            }
        }
        int tail = vec_n << 2;
        for (int i = tail + bid * blockDim.x + tid; i < vocab_size; i += stride) {
            float v = logits[i];
            if (isfinite(v)) {
                if (HAS_MASK) {
                    if (v > fb_v || (v == fb_v && i < fb_i)) { fb_v = v; fb_i = i; }
                    if (bitmask_allows(allowed_mask, i) && (v > best_v || (v == best_v && i < best_i))) {
                        best_v = v;
                        best_i = i;
                    }
                } else {
                    if (v > best_v || (v == best_v && i < best_i)) {
                        best_v = v;
                        best_i = i;
                    }
                }
            }
        }
    } else {
        for (int i = bid * blockDim.x + tid; i < vocab_size; i += stride) {
            float v = logits[i];
            if (isfinite(v)) {
                if (use_pres && (presence[i] != 0 || extra_pen_contains(extra, i))) {
                    v -= presence_penalty;
                }
                if (HAS_MASK) {
                    if (v > fb_v || (v == fb_v && i < fb_i)) { fb_v = v; fb_i = i; }
                    if (bitmask_allows(allowed_mask, i) && (v > best_v || (v == best_v && i < best_i))) {
                        best_v = v;
                        best_i = i;
                    }
                } else {
                    if (v > best_v || (v == best_v && i < best_i)) {
                        best_v = v;
                        best_i = i;
                    }
                }
            }
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, offset);
        int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        if (HAS_MASK) {
            float ofv = __shfl_down_sync(0xFFFFFFFFu, fb_v, offset);
            int32_t ofi = __shfl_down_sync(0xFFFFFFFFu, fb_i, offset);
            if (ofv > fb_v || (ofv == fb_v && ofi < fb_i)) { fb_v = ofv; fb_i = ofi; }
        }
    }

    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    __shared__ float s_fv[8];
    __shared__ int32_t s_fi[8];
    int lane = tid & 31;
    int warp = tid >> 5;
    if (lane == 0) {
        s_v[warp] = best_v;
        s_i[warp] = best_i;
        if (HAS_MASK) {
            s_fv[warp] = fb_v;
            s_fi[warp] = fb_i;
        }
    }
    __syncthreads();

    if (warp == 0) {
        float v = (lane < 8) ? s_v[lane] : -INFINITY;
        int32_t idx = (lane < 8) ? s_i[lane] : vocab_size;
        float fv = (HAS_MASK && lane < 8) ? s_fv[lane] : -INFINITY;
        int32_t fidx = (HAS_MASK && lane < 8) ? s_fi[lane] : vocab_size;
        for (int offset = 4; offset > 0; offset >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, v, offset);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, idx, offset);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
            if (HAS_MASK) {
                float ofv = __shfl_down_sync(0xFFFFFFFFu, fv, offset);
                int32_t ofi = __shfl_down_sync(0xFFFFFFFFu, fidx, offset);
                if (ofv > fv || (ofv == fv && ofi < fidx)) { fv = ofv; fidx = ofi; }
            }
        }
        if (lane == 0) {
            block_max[bid] = v;
            block_idx[bid] = idx;
            if (HAS_MASK && fb_block_max != NULL && fb_block_idx != NULL) {
                fb_block_max[bid] = fv;
                fb_block_idx[bid] = fidx;
            }
        }
    }
}

/* Stage 2: reduce 256 block winners into global max_val and best_tok, optional all-masked fallback & presence update. */
__global__ void sample_reduce_max_kernel(
    const float * __restrict__ block_max,
    const int32_t * __restrict__ block_idx,
    int vocab_size,
    uint32_t * __restrict__ meta_u32,
    double * __restrict__ meta_f64,
    const uint32_t * __restrict__ skip_if_nz = NULL,
    const float * __restrict__ fb_block_max = NULL,
    const int32_t * __restrict__ fb_block_idx = NULL,
    uint32_t * __restrict__ out_tok_slot = NULL,
    uint8_t * __restrict__ out_presence_upd = NULL
) {
    if (skip_if_nz != NULL && *skip_if_nz != 0u) return;
    int tid = threadIdx.x;
    float v = block_max[tid];
    int32_t idx = block_idx[tid];

    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, v, offset);
        int32_t oi = __shfl_down_sync(0xFFFFFFFFu, idx, offset);
        if (ov > v || (ov == v && oi < idx)) {
            v = ov;
            idx = oi;
        }
    }

    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    __shared__ float s_bv;
    __shared__ int32_t s_bi;
    __shared__ int s_need_fb;
    int lane = tid & 31;
    int warp = tid >> 5;
    if (lane == 0) {
        s_v[warp] = v;
        s_i[warp] = idx;
    }
    __syncthreads();

    if (warp == 0) {
        float bv = (lane < 8) ? s_v[lane] : -INFINITY;
        int32_t bi = (lane < 8) ? s_i[lane] : vocab_size;
        for (int offset = 4; offset > 0; offset >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, bv, offset);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, offset);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_bv = bv;
            s_bi = bi;
            s_need_fb = (fb_block_max != NULL && fb_block_idx != NULL &&
                         (bi < 0 || bi >= vocab_size || !isfinite(bv))) ? 1 : 0;
        }
    }
    __syncthreads();

    if (s_need_fb) {
        float fv = fb_block_max[tid];
        int32_t fidx = fb_block_idx[tid];
        for (int offset = 16; offset > 0; offset >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, fv, offset);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, fidx, offset);
            if (ov > fv || (ov == fv && oi < fidx)) { fv = ov; fidx = oi; }
        }
        if (lane == 0) { s_v[warp] = fv; s_i[warp] = fidx; }
        __syncthreads();
        if (warp == 0) {
            float bv = (lane < 8) ? s_v[lane] : -INFINITY;
            int32_t bi = (lane < 8) ? s_i[lane] : vocab_size;
            for (int offset = 4; offset > 0; offset >>= 1) {
                float ov = __shfl_down_sync(0xFFFFFFFFu, bv, offset);
                int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, offset);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                s_bv = bv;
                s_bi = bi;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        float bv = s_bv;
        int32_t bi = s_bi;
        meta_f64[META_MAX_VAL] = (double)bv;
        uint32_t safe_bi = (bi >= 0 && bi < vocab_size) ? (uint32_t)bi : 0u;
        meta_u32[META_BEST_TOK] = safe_bi;
        meta_u32[META_OUT_TOK] = safe_bi;
        meta_u32[META_CAND_CNT] = 0u;
        meta_u32[META_MASK_ALL_BLOCKED] = (uint32_t)s_need_fb;
        meta_u32[META_HAS_TAIL_NZ] = 0u;
        if (out_tok_slot != NULL) {
            *out_tok_slot = safe_bi;
        }
        if (out_presence_upd != NULL && safe_bi < (uint32_t)vocab_size) {
            out_presence_upd[safe_bi] = 1u;
        }
    }
}

/*
 * Generalized fused exp((v - max_v)/T) + min_p cutoff + bitmask + contiguous block_sum + sparse candidate compaction.
 * HAS_MASK=0 eliminates all mask logic at compile time (zero overhead when unconstrained).
 */
template <int HAS_MASK>
__global__ void sample_exp_minp_sum_cand_full_kernel(
    const float * __restrict__ logits,
    const uint8_t * __restrict__ presence,
    const uint32_t * __restrict__ allowed_mask,
    qw_extra_pen_t extra,
    float * __restrict__ work_probs,
    int vocab_size,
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
    int ignore_mask = HAS_MASK ? (meta_u32[META_MASK_ALL_BLOCKED] != 0u) : 1;

    int chunk = (vocab_size + SAMPLE_BLOCKS - 1) / SAMPLE_BLOCKS;
    int start = bid * chunk;
    if (start > vocab_size) start = vocab_size;
    int end = start + chunk;
    if (end > vocab_size) end = vocab_size;
    int aligned_end = start + (((end - start) + blockDim.x - 1) / blockDim.x) * blockDim.x;

    double sum = 0.0;
    int any_tail_nz = 0;

    if (!use_pres && work_probs == NULL && (((uintptr_t)logits & 15u) == 0u) && ((vocab_size & 3) == 0)) {
        int vec_chunk = (((vocab_size >> 2) + SAMPLE_BLOCKS - 1) / SAMPLE_BLOCKS);
        int vstart = bid * vec_chunk;
        if (vstart > (vocab_size >> 2)) vstart = (vocab_size >> 2);
        int vend = vstart + vec_chunk;
        if (vend > (vocab_size >> 2)) vend = (vocab_size >> 2);
        int valign_end = vstart + (((vend - vstart) + blockDim.x - 1) / blockDim.x) * blockDim.x;
        const float4 *l4 = (const float4 *)logits;
        for (int vi = vstart + tid; vi < valign_end; vi += blockDim.x) {
            int valid = (vi < vend);
            float4 fv = valid ? l4[vi] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            int base = vi << 2;
            uint32_t mw = (HAS_MASK && !ignore_mask && valid) ? allowed_mask[base >> 5] : 0xFFFFFFFFu;
            int bshift = base & 31;
            float vals[4] = {fv.x, fv.y, fv.z, fv.w};
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                float p = 0.0f;
                if (valid && (!HAS_MASK || ignore_mask || ((mw >> (bshift + k)) & 1u))) {
                    float v = vals[k];
                    if (isfinite(v)) {
                        float scaled_diff = (v - max_v) * inv_temp;
                        if ((!use_min_p || scaled_diff >= log_min_p) && scaled_diff > -104.0f) {
                            p = expf(scaled_diff);
                        }
                    }
                    sum += (double)p;
                }
                if (collect_cand) {
                    int is_cand = (valid && p >= SAMPLE_CAND_THRESH);
                    uint32_t cmask = __ballot_sync(0xFFFFFFFFu, is_cand);
                    if (cmask != 0u) {
                        uint32_t wbase = 0u;
                        int leader = __ffs(cmask) - 1;
                        if (lane == leader) {
                            wbase = atomicAdd(&meta_u32[META_CAND_CNT], (uint32_t)__popc(cmask));
                        }
                        wbase = __shfl_sync(0xFFFFFFFFu, wbase, leader);
                        if (is_cand) {
                            uint32_t rank = (uint32_t)__popc(cmask & ((1u << lane) - 1u));
                            uint32_t slot = wbase + rank;
                            if (slot < (uint32_t)SAMPLE_CAND_CAP) {
                                cand_idx[slot] = base + k;
                                cand_prob[slot] = p;
                            }
                        }
                    }
                    if (valid && p > 0.0f && p < SAMPLE_CAND_THRESH) any_tail_nz = 1;
                }
            }
        }
    } else {
        for (int i = start + tid; i < aligned_end; i += blockDim.x) {
            float p = 0.0f;
            int valid = (i < end);
            if (valid) {
                int ok_tok = (!HAS_MASK || ignore_mask || bitmask_allows(allowed_mask, i));
                if (ok_tok) {
                    float v = logits[i];
                    if (isfinite(v)) {
                        if (use_pres && (presence[i] != 0 || extra_pen_contains(extra, i))) {
                            v -= presence_penalty;
                        }
                        float scaled_diff = (v - max_v) * inv_temp;
                        if ((!use_min_p || scaled_diff >= log_min_p) && scaled_diff > -104.0f) {
                            p = expf(scaled_diff);
                        }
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
                if (valid && p > 0.0f && p < SAMPLE_CAND_THRESH) any_tail_nz = 1;
            }
        }
    }
    if (collect_cand && __any_sync(0xFFFFFFFFu, any_tail_nz) && lane == 0) {
        meta_u32[META_HAS_TAIL_NZ] = 1u;
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
    }
    __shared__ double s_sum[8];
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

/*
 * Fused exp((v - max_v)/T) + min_p cutoff + contiguous block_sum + sparse candidate compaction.
 * Candidates with p >= SAMPLE_CAND_THRESH are compacted via warp-level ballot (1 atomic/warp only
 * when at least one lane qualifies, zero overhead on tail warps).
 */
__global__ void sample_exp_minp_sum_cand_kernel(
    const float * __restrict__ logits,
    const uint8_t * __restrict__ presence,
    int32_t extra_pen_tok,
    float * __restrict__ work_probs,
    int vocab_size,
    float presence_penalty,
    float inv_temp,
    float log_min_p,
    int use_min_p,
    int collect_cand,
    const double * __restrict__ meta_f64,
    double * __restrict__ block_sum,
    int32_t * __restrict__ cand_idx,
    float * __restrict__ cand_prob,
    uint32_t * __restrict__ meta_u32
) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    float max_v = (float)meta_f64[META_MAX_VAL];
    int use_pres = (presence != NULL && presence_penalty != 0.0f);

    int chunk = (vocab_size + SAMPLE_BLOCKS - 1) / SAMPLE_BLOCKS;
    int start = bid * chunk;
    if (start > vocab_size) start = vocab_size;
    int end = start + chunk;
    if (end > vocab_size) end = vocab_size;
    int aligned_end = start + (((end - start) + blockDim.x - 1) / blockDim.x) * blockDim.x;

    double sum = 0.0;
    int any_tail_nz = 0;

    if (!use_pres && work_probs == NULL && (((uintptr_t)logits & 15u) == 0u) && ((vocab_size & 3) == 0)) {
        int vec_chunk = (((vocab_size >> 2) + SAMPLE_BLOCKS - 1) / SAMPLE_BLOCKS);
        int vstart = bid * vec_chunk;
        if (vstart > (vocab_size >> 2)) vstart = (vocab_size >> 2);
        int vend = vstart + vec_chunk;
        if (vend > (vocab_size >> 2)) vend = (vocab_size >> 2);
        int valign_end = vstart + (((vend - vstart) + blockDim.x - 1) / blockDim.x) * blockDim.x;
        const float4 *l4 = (const float4 *)logits;
        for (int vi = vstart + tid; vi < valign_end; vi += blockDim.x) {
            int valid = (vi < vend);
            float4 fv = valid ? l4[vi] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            int base = vi << 2;
            float vals[4] = {fv.x, fv.y, fv.z, fv.w};
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                float p = 0.0f;
                if (valid) {
                    float v = vals[k];
                    if (isfinite(v)) {
                        float scaled_diff = (v - max_v) * inv_temp;
                        if ((!use_min_p || scaled_diff >= log_min_p) && scaled_diff > -104.0f) {
                            p = expf(scaled_diff);
                        }
                    }
                    sum += (double)p;
                }
                if (collect_cand) {
                    int is_cand = (valid && p >= SAMPLE_CAND_THRESH);
                    uint32_t cmask = __ballot_sync(0xFFFFFFFFu, is_cand);
                    if (cmask != 0u) {
                        uint32_t wbase = 0u;
                        int leader = __ffs(cmask) - 1;
                        if (lane == leader) {
                            wbase = atomicAdd(&meta_u32[META_CAND_CNT], (uint32_t)__popc(cmask));
                        }
                        wbase = __shfl_sync(0xFFFFFFFFu, wbase, leader);
                        if (is_cand) {
                            uint32_t rank = (uint32_t)__popc(cmask & ((1u << lane) - 1u));
                            uint32_t slot = wbase + rank;
                            if (slot < (uint32_t)SAMPLE_CAND_CAP) {
                                cand_idx[slot] = base + k;
                                cand_prob[slot] = p;
                            }
                        }
                    }
                    if (valid && p > 0.0f && p < SAMPLE_CAND_THRESH) any_tail_nz = 1;
                }
            }
        }
    } else {
        for (int i = start + tid; i < aligned_end; i += blockDim.x) {
            float p = 0.0f;
            int valid = (i < end);
            if (valid) {
                float v = logits[i];
                if (isfinite(v)) {
                    if (use_pres && (presence[i] != 0 || i == extra_pen_tok)) v -= presence_penalty;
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
                if (valid && p > 0.0f && p < SAMPLE_CAND_THRESH) any_tail_nz = 1;
            }
        }
    }
    if (collect_cand && __any_sync(0xFFFFFFFFu, any_tail_nz) && lane == 0) {
        meta_u32[META_HAS_TAIL_NZ] = 1u;
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
    }
    __shared__ double s_sum[8];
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

namespace qw_sample_detail {

cudaError_t launch_prep_max(
    const float *logits,
    const uint8_t *presence,
    int vocab_size,
    float presence_penalty,
    float *block_max,
    int32_t *block_idx,
    cudaStream_t stream
) {
    sample_prep_max_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
        logits, presence, vocab_size, presence_penalty, block_max, block_idx);
    return cudaGetLastError();
}

cudaError_t launch_prep_max_full(
    int has_mask,
    const float *logits,
    const uint8_t *presence,
    const uint32_t *allowed_mask,
    int vocab_size,
    float presence_penalty,
    qw_extra_pen_t extra,
    float *block_max,
    int32_t *block_idx,
    float *fb_block_max,
    int32_t *fb_block_idx,
    const uint32_t *skip_if_nz,
    cudaStream_t stream
) {
    if (has_mask) {
        sample_prep_max_full_kernel<1><<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
            logits, presence, allowed_mask, vocab_size, presence_penalty, extra,
            block_max, block_idx, fb_block_max, fb_block_idx, skip_if_nz);
    } else {
        sample_prep_max_full_kernel<0><<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
            logits, presence, allowed_mask, vocab_size, presence_penalty, extra,
            block_max, block_idx, fb_block_max, fb_block_idx, skip_if_nz);
    }
    return cudaGetLastError();
}

cudaError_t launch_reduce_max(
    const float *block_max,
    const int32_t *block_idx,
    int vocab_size,
    uint32_t *meta_u32,
    double *meta_f64,
    const uint32_t *skip_if_nz,
    const float *fb_block_max,
    const int32_t *fb_block_idx,
    uint32_t *out_tok_slot,
    uint8_t *out_presence_upd,
    cudaStream_t stream
) {
    sample_reduce_max_kernel<<<1, SAMPLE_BLOCKS, 0, stream>>>(
        block_max, block_idx, vocab_size, meta_u32, meta_f64,
        skip_if_nz, fb_block_max, fb_block_idx, out_tok_slot, out_presence_upd);
    return cudaGetLastError();
}

cudaError_t launch_exp_minp_sum_cand(
    const float *logits,
    const uint8_t *presence,
    int32_t extra_pen_tok,
    float *work_probs,
    int vocab_size,
    float presence_penalty,
    float inv_temp,
    float log_min_p,
    int use_min_p,
    int collect_cand,
    const double *meta_f64,
    double *block_sum,
    int32_t *cand_idx,
    float *cand_prob,
    uint32_t *meta_u32,
    cudaStream_t stream
) {
    sample_exp_minp_sum_cand_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
        logits, presence, extra_pen_tok, work_probs, vocab_size, presence_penalty,
        inv_temp, log_min_p, use_min_p, collect_cand,
        meta_f64, block_sum, cand_idx, cand_prob, meta_u32);
    return cudaGetLastError();
}

cudaError_t launch_exp_minp_sum_cand_full(
    int has_mask,
    const float *logits,
    const uint8_t *presence,
    const uint32_t *allowed_mask,
    qw_extra_pen_t extra,
    float *work_probs,
    int vocab_size,
    float presence_penalty,
    float inv_temp,
    float log_min_p,
    int use_min_p,
    int collect_cand,
    const double *meta_f64,
    double *block_sum,
    int32_t *cand_idx,
    float *cand_prob,
    uint32_t *meta_u32,
    const uint32_t *skip_if_nz,
    cudaStream_t stream
) {
    if (has_mask) {
        sample_exp_minp_sum_cand_full_kernel<1><<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
            logits, presence, allowed_mask, extra, work_probs, vocab_size, presence_penalty,
            inv_temp, log_min_p, use_min_p, collect_cand,
            meta_f64, block_sum, cand_idx, cand_prob, meta_u32, skip_if_nz);
    } else {
        sample_exp_minp_sum_cand_full_kernel<0><<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
            logits, presence, allowed_mask, extra, work_probs, vocab_size, presence_penalty,
            inv_temp, log_min_p, use_min_p, collect_cand,
            meta_f64, block_sum, cand_idx, cand_prob, meta_u32, skip_if_nz);
    }
    return cudaGetLastError();
}

} /* namespace qw_sample_detail */
