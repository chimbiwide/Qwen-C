#include "sample_internal.cuh"

/* ======================= MULTI-SEQUENCE CONTINUOUS BATCHING SAMPLER (B=1..4/8, 1 SYNC) ======================= */

typedef struct {
    const uint8_t *pres_read[SAMPLE_MAX_BATCH];
    uint8_t *pres_upd[SAMPLE_MAX_BATCH];
    const uint32_t *mask[SAMPLE_MAX_BATCH];
    float inv_temp[SAMPLE_MAX_BATCH];
    float top_p[SAMPLE_MAX_BATCH];
    float log_min_p[SAMPLE_MAX_BATCH];
    float presence_penalty[SAMPLE_MAX_BATCH];
    float rand_u[SAMPLE_MAX_BATCH];
    int top_k[SAMPLE_MAX_BATCH];
    uint8_t skip[SAMPLE_MAX_BATCH];
    uint8_t is_greedy[SAMPLE_MAX_BATCH];
    uint8_t do_topk[SAMPLE_MAX_BATCH];
    uint8_t do_topp[SAMPLE_MAX_BATCH];
    uint8_t use_min_p[SAMPLE_MAX_BATCH];
} qw_batch_sample_cfg_t;

__global__ void sample_batch_prep_max_kernel(
    const float * __restrict__ logits_batch,
    qw_batch_sample_cfg_t cfg,
    int vocab_size,
    float * __restrict__ block_max_all,
    int32_t * __restrict__ block_idx_all,
    float * __restrict__ cand_prob_all,
    int32_t * __restrict__ cand_idx_all
) {
    int b = blockIdx.y;
    if (cfg.skip[b]) return;

    const float *logits = logits_batch + (size_t)b * (size_t)vocab_size;
    const uint8_t *presence = cfg.pres_read[b];
    const uint32_t *allowed_mask = cfg.mask[b];
    float presence_penalty = cfg.presence_penalty[b];
    int has_mask = (allowed_mask != NULL);
    int use_pres = (presence != NULL && presence_penalty != 0.0f);

    float *block_max = block_max_all + (size_t)b * SAMPLE_BLOCKS;
    int32_t *block_idx = block_idx_all + (size_t)b * SAMPLE_BLOCKS;
    float *fb_block_max = cand_prob_all + (size_t)b * SAMPLE_CAND_CAP + SAMPLE_FB_OFF;
    int32_t *fb_block_idx = cand_idx_all + (size_t)b * SAMPLE_CAND_CAP + SAMPLE_FB_OFF;

    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int stride = gridDim.x * blockDim.x;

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
            uint32_t mw = has_mask ? allowed_mask[base >> 5] : 0xFFFFFFFFu;
            int bshift = base & 31;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                float raw = vals[k];
                if (isfinite(raw)) {
                    int32_t idx = base + k;
                    if (has_mask) {
                        if (raw > fb_v || (raw == fb_v && idx < fb_i)) { fb_v = raw; fb_i = idx; }
                        if ((mw >> (bshift + k)) & 1u) {
                            if (raw > best_v || (raw == best_v && idx < best_i)) { best_v = raw; best_i = idx; }
                        }
                    } else {
                        if (raw > best_v || (raw == best_v && idx < best_i)) { best_v = raw; best_i = idx; }
                    }
                }
            }
        }
        int tail = vec_n << 2;
        for (int i = tail + bid * blockDim.x + tid; i < vocab_size; i += stride) {
            float v = logits[i];
            if (isfinite(v)) {
                if (has_mask) {
                    if (v > fb_v || (v == fb_v && i < fb_i)) { fb_v = v; fb_i = i; }
                    if (bitmask_allows(allowed_mask, i) && (v > best_v || (v == best_v && i < best_i))) {
                        best_v = v; best_i = i;
                    }
                } else {
                    if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
                }
            }
        }
    } else {
        for (int i = bid * blockDim.x + tid; i < vocab_size; i += stride) {
            float v = logits[i];
            if (isfinite(v)) {
                if (use_pres && presence[i] != 0) v -= presence_penalty;
                if (has_mask) {
                    if (v > fb_v || (v == fb_v && i < fb_i)) { fb_v = v; fb_i = i; }
                    if (bitmask_allows(allowed_mask, i) && (v > best_v || (v == best_v && i < best_i))) {
                        best_v = v; best_i = i;
                    }
                } else {
                    if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
                }
            }
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, offset);
        int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        if (has_mask) {
            float ofv = __shfl_down_sync(0xFFFFFFFFu, fb_v, offset);
            int32_t ofi = __shfl_down_sync(0xFFFFFFFFu, fb_i, offset);
            if (ofv > fb_v || (ofv == fb_v && ofi < fb_i)) { fb_v = ofv; fb_i = ofi; }
        }
    }

    __shared__ float s_v[8], s_fv[8];
    __shared__ int32_t s_i[8], s_fi[8];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) {
        s_v[warp] = best_v; s_i[warp] = best_i;
        if (has_mask) { s_fv[warp] = fb_v; s_fi[warp] = fb_i; }
    }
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
        if (has_mask) {
            float fv = (lane < 8) ? s_fv[lane] : -INFINITY;
            int32_t fidx = (lane < 8) ? s_fi[lane] : vocab_size;
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xFFFFFFFFu, fv, off);
                int32_t oi = __shfl_down_sync(0xFFFFFFFFu, fidx, off);
                if (ov > fv || (ov == fv && oi < fidx)) { fv = ov; fidx = oi; }
            }
            if (lane == 0) { fb_block_max[bid] = fv; fb_block_idx[bid] = fidx; }
        }
    }
}

__global__ void sample_batch_reduce_max_kernel(
    qw_batch_sample_cfg_t cfg,
    int vocab_size,
    const float * __restrict__ block_max_all,
    const int32_t * __restrict__ block_idx_all,
    const float * __restrict__ cand_prob_all,
    const int32_t * __restrict__ cand_idx_all,
    uint32_t * __restrict__ meta_u32_all,
    double * __restrict__ meta_f64_all
) {
    int b = blockIdx.y;
    if (cfg.skip[b]) return;

    const float *block_max = block_max_all + (size_t)b * SAMPLE_BLOCKS;
    const int32_t *block_idx = block_idx_all + (size_t)b * SAMPLE_BLOCKS;
    const float *fb_block_max = (cfg.mask[b] != NULL) ? (cand_prob_all + (size_t)b * SAMPLE_CAND_CAP + SAMPLE_FB_OFF) : NULL;
    const int32_t *fb_block_idx = (cfg.mask[b] != NULL) ? (cand_idx_all + (size_t)b * SAMPLE_CAND_CAP + SAMPLE_FB_OFF) : NULL;
    uint32_t *meta_u32 = meta_u32_all + (size_t)b * 64u;
    double *meta_f64 = meta_f64_all + (size_t)b * 32u;

    int tid = threadIdx.x;
    int lane = tid & 31, warp = tid >> 5;
    float v = block_max[tid];
    int32_t idx = block_idx[tid];
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
        int32_t oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    __shared__ float s_bv;
    __shared__ int32_t s_bi;
    __shared__ int s_need_fb;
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
            s_bv = bv; s_bi = bi;
            s_need_fb = (fb_block_max != NULL && (!isfinite(bv) || bi >= vocab_size)) ? 1 : 0;
        }
    }
    __syncthreads();
    if (s_need_fb) {
        float fv = fb_block_max[tid];
        int32_t fidx = fb_block_idx[tid];
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, fv, off);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, fidx, off);
            if (ov > fv || (ov == fv && oi < fidx)) { fv = ov; fidx = oi; }
        }
        if (lane == 0) { s_v[warp] = fv; s_i[warp] = fidx; }
        __syncthreads();
        if (warp == 0) {
            float bv = (lane < 8) ? s_v[lane] : -INFINITY;
            int32_t bi = (lane < 8) ? s_i[lane] : vocab_size;
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
                int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) { s_bv = bv; s_bi = bi; }
        }
        __syncthreads();
    }
    if (tid == 0) {
        uint32_t safe_bi = (s_bi >= 0 && s_bi < vocab_size) ? (uint32_t)s_bi : 0u;
        meta_f64[META_MAX_VAL] = (double)s_bv;
        meta_u32[META_BEST_TOK] = safe_bi;
        meta_u32[META_OUT_TOK] = safe_bi;
        meta_u32[META_CAND_CNT] = 0u;
        meta_u32[META_MASK_ALL_BLOCKED] = (uint32_t)s_need_fb;
        meta_u32[META_HAS_TAIL_NZ] = 0u;
        if (cfg.is_greedy[b]) {
            meta_u32_all[META_BATCH_OUT + b] = safe_bi;
            if (cfg.pres_upd[b] != NULL && safe_bi < (uint32_t)vocab_size) {
                cfg.pres_upd[b][safe_bi] = 1u;
            }
        }
    }
}

__global__ void sample_batch_exp_minp_cand_kernel(
    const float * __restrict__ logits_batch,
    qw_batch_sample_cfg_t cfg,
    int vocab_size,
    const double * __restrict__ meta_f64_all,
    double * __restrict__ block_sum_all,
    int32_t * __restrict__ cand_idx_all,
    float * __restrict__ cand_prob_all,
    uint32_t * __restrict__ meta_u32_all
) {
    int b = blockIdx.y;
    if (cfg.skip[b] || cfg.is_greedy[b]) return;

    const float *logits = logits_batch + (size_t)b * (size_t)vocab_size;
    const uint8_t *presence = cfg.pres_read[b];
    const uint32_t *allowed_mask = cfg.mask[b];
    float presence_penalty = cfg.presence_penalty[b];
    float inv_temp = cfg.inv_temp[b];
    float log_min_p = cfg.log_min_p[b];
    int use_min_p = (int)cfg.use_min_p[b];
    int has_mask = (allowed_mask != NULL);
    int use_pres = (presence != NULL && presence_penalty != 0.0f);

    uint32_t *meta_u32 = meta_u32_all + (size_t)b * 64u;
    const double *meta_f64 = meta_f64_all + (size_t)b * 32u;
    double *block_sum = block_sum_all + (size_t)b * SAMPLE_BLOCKS;
    int32_t *cand_idx = cand_idx_all + (size_t)b * SAMPLE_CAND_CAP;
    float *cand_prob = cand_prob_all + (size_t)b * SAMPLE_CAND_CAP;

    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int lane = tid & 31, warp = tid >> 5;
    float max_v = (float)meta_f64[META_MAX_VAL];
    int ignore_mask = has_mask ? (meta_u32[META_MASK_ALL_BLOCKED] != 0u) : 1;

    double sum = 0.0;
    int any_tail_nz = 0;

    if (!use_pres && (((uintptr_t)logits & 15u) == 0u) && ((vocab_size & 3) == 0)) {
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
            uint32_t mw = (has_mask && !ignore_mask && valid) ? allowed_mask[base >> 5] : 0xFFFFFFFFu;
            int bshift = base & 31;
            float vals[4] = {fv.x, fv.y, fv.z, fv.w};
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                float p = 0.0f;
                if (valid && (!has_mask || ignore_mask || ((mw >> (bshift + k)) & 1u))) {
                    float v = vals[k];
                    if (isfinite(v)) {
                        float scaled_diff = (v - max_v) * inv_temp;
                        if ((!use_min_p || scaled_diff >= log_min_p) && scaled_diff > -104.0f) {
                            p = expf(scaled_diff);
                        }
                    }
                    sum += (double)p;
                }
                int is_cand = (valid && p >= SAMPLE_CAND_THRESH);
                uint32_t cmask = __ballot_sync(0xFFFFFFFFu, is_cand);
                if (cmask != 0u) {
                    uint32_t wbase = 0u;
                    int leader = __ffs(cmask) - 1;
                    if (lane == leader) wbase = atomicAdd(&meta_u32[META_CAND_CNT], (uint32_t)__popc(cmask));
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
    } else {
        int chunk = (vocab_size + SAMPLE_BLOCKS - 1) / SAMPLE_BLOCKS;
        int start = bid * chunk;
        if (start > vocab_size) start = vocab_size;
        int end = start + chunk;
        if (end > vocab_size) end = vocab_size;
        int aligned_end = start + (((end - start) + blockDim.x - 1) / blockDim.x) * blockDim.x;
        for (int i = start + tid; i < aligned_end; i += blockDim.x) {
            float p = 0.0f;
            int valid = (i < end);
            if (valid) {
                if (!has_mask || ignore_mask || bitmask_allows(allowed_mask, i)) {
                    float v = logits[i];
                    if (isfinite(v)) {
                        if (use_pres && presence[i] != 0) v -= presence_penalty;
                        float scaled_diff = (v - max_v) * inv_temp;
                        if ((!use_min_p || scaled_diff >= log_min_p) && scaled_diff > -104.0f) {
                            p = expf(scaled_diff);
                        }
                    }
                }
                sum += (double)p;
            }
            int is_cand = (valid && p >= SAMPLE_CAND_THRESH);
            uint32_t cmask = __ballot_sync(0xFFFFFFFFu, is_cand);
            if (cmask != 0u) {
                uint32_t wbase = 0u;
                int leader = __ffs(cmask) - 1;
                if (lane == leader) wbase = atomicAdd(&meta_u32[META_CAND_CNT], (uint32_t)__popc(cmask));
                wbase = __shfl_sync(0xFFFFFFFFu, wbase, leader);
                if (is_cand) {
                    uint32_t rank = (uint32_t)__popc(cmask & ((1u << lane) - 1u));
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

    if (__any_sync(0xFFFFFFFFu, any_tail_nz) && lane == 0) {
        meta_u32[META_HAS_TAIL_NZ] = 1u;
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

__global__ void sample_batch_cand_draw_kernel(
    qw_batch_sample_cfg_t cfg,
    int vocab_size,
    const double * __restrict__ block_sum_all,
    const int32_t * __restrict__ cand_idx_all,
    const float * __restrict__ cand_prob_all,
    uint32_t * __restrict__ meta_u32_all
) {
    int b = blockIdx.y;
    if (cfg.skip[b] || cfg.is_greedy[b]) return;

    const double *block_sum = block_sum_all + (size_t)b * SAMPLE_BLOCKS;
    const int32_t *cand_idx = cand_idx_all + (size_t)b * SAMPLE_CAND_CAP;
    const float *cand_prob = cand_prob_all + (size_t)b * SAMPLE_CAND_CAP;
    const uint32_t *meta_u32 = meta_u32_all + (size_t)b * 64u;
    uint32_t *out_tok_slot = meta_u32_all + META_BATCH_OUT + b;
    uint8_t *out_presence_upd = cfg.pres_upd[b];
    int top_k = cfg.top_k[b];
    float top_p = cfg.top_p[b];
    int do_topk = (int)cfg.do_topk[b];
    int do_topp = (int)cfg.do_topp[b];
    float rand_u = cfg.rand_u[b];

    int tid = threadIdx.x;
    int lane = tid & 31, warp = tid >> 5;
    __shared__ float s_p[SAMPLE_CAND_CAP];
    __shared__ int32_t s_i[SAMPLE_CAND_CAP];
    __shared__ double s_w[8];
    __shared__ double s_tot;
    __shared__ int s_lim;
    __shared__ int s_fail;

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

    if (!(s_tot > 0.0)) {
        if (tid == 0) {
            uint32_t bt = meta_u32[META_BEST_TOK];
            *out_tok_slot = bt;
            if (out_presence_upd != NULL && bt < (uint32_t)vocab_size) out_presence_upd[bt] = 1u;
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
        if (j < (int)cnt) { s_p[j] = cand_prob[j]; s_i[j] = cand_idx[j]; }
        else { s_p[j] = -1.0f; s_i[j] = vocab_size; }
    }
    __syncthreads();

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
                if (desc ? !a_before_b : a_before_b) {
                    s_p[pos] = pb; s_p[ixj] = pa; s_i[pos] = ib; s_i[ixj] = ia;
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
            if (lim_lo > 0 && lim_lo == lim_hi) final_lim = lim_lo;
            else s_fail = 1;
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
                    if (acc >= target_m) { final_lim = j + 1; found = 1; break; }
                }
                if (!found) {
                    if (!do_topk && has_tail) s_fail = 1;
                    else final_lim = k_lim;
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
        if (j >= final_lim) { s_p[j] = 0.0f; s_i[j] = vocab_size; }
    }
    __syncthreads();

    for (int size = 2; size <= m_pow2; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            int half_m = m_pow2 >> 1;
            for (int pair = tid; pair < half_m; pair += SAMPLE_THREADS) {
                int pos = (pair / stride) * (stride << 1) + (pair & (stride - 1));
                int ixj = pos + stride;
                int asc = ((pos & size) == 0);
                int32_t ia = s_i[pos], ib = s_i[ixj];
                if (asc ? (ia > ib) : (ia < ib)) {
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
        uint32_t out_tok_u32;
        if (!(kept_total > 0.0)) {
            out_tok_u32 = meta_u32[META_BEST_TOK];
        } else {
            double target = (double)rand_u * kept_total;
            double acc = 0.0;
            int32_t out = s_i[final_lim - 1];
            for (int j = 0; j < final_lim; j++) {
                double p = (double)s_p[j];
                if (p > 0.0) {
                    out = s_i[j];
                    acc += p;
                    if (acc > target) break;
                }
            }
            out_tok_u32 = (uint32_t)out;
        }
        *out_tok_slot = out_tok_u32;
        if (out_presence_upd != NULL && out_tok_u32 < (uint32_t)vocab_size) {
            out_presence_upd[out_tok_u32] = 1u;
        }
    }
}

extern "C" cudaError_t qw_sample_batch_gpu(
    const float *d_logits_batch,
    uint8_t *const *d_presence_ptrs,
    const uint32_t *const *d_allowed_mask_ptrs,
    const qw_sample_batch_params *params,
    int B,
    int vocab_size,
    int update_presence,
    qw_sample_scratch *sc,
    int32_t *out_tokens,
    cudaStream_t stream
) {
    if (!d_logits_batch || !params || !sc || !out_tokens ||
        B <= 0 || B > SAMPLE_MAX_BATCH || vocab_size <= 0 || vocab_size > sc->vocab_size) {
        return cudaErrorInvalidValue;
    }

    int any_active = 0;
    int all_parallel_ok = (B > 1);
    int any_stoch = 0;
    qw_batch_sample_cfg_t cfg;
    memset(&cfg, 0, sizeof(cfg));

    for (int b = 0; b < B; b++) {
        if (params[b].skip) {
            cfg.skip[b] = 1;
            continue;
        }
        any_active = 1;
        uint8_t *pres_b = (d_presence_ptrs != NULL) ? d_presence_ptrs[b] : NULL;
        const uint32_t *mask_b = (d_allowed_mask_ptrs != NULL) ? d_allowed_mask_ptrs[b] : NULL;
        float temperature = params[b].temperature;
        float top_p = params[b].top_p;
        int top_k = params[b].top_k;
        float min_p = params[b].min_p;
        float presence_penalty = params[b].presence_penalty;
        float rand_u = params[b].rand_u;
        if (rand_u < 0.0f) rand_u = 0.0f;
        if (rand_u >= 1.0f) rand_u = 0.99999994f;
        int is_greedy = !(temperature > 0.0f) || !isfinite(temperature) || top_k == 1
            || (isfinite(top_p) && top_p <= 0.0f);
        int do_topk = (!is_greedy && top_k > 1 && top_k < vocab_size);
        int do_topp = (!is_greedy && top_p > 0.0f && top_p < 1.0f);
        if (!is_greedy && !(do_topk || do_topp)) {
            all_parallel_ok = 0;
        }
        if (!is_greedy) any_stoch = 1;
        int use_min_p = (!is_greedy && isfinite(min_p) && min_p > 0.0f);
        cfg.pres_read[b] = (pres_b != NULL && presence_penalty != 0.0f) ? pres_b : NULL;
        cfg.pres_upd[b] = (update_presence && pres_b != NULL) ? pres_b : NULL;
        cfg.mask[b] = mask_b;
        cfg.inv_temp[b] = is_greedy ? 1.0f : (1.0f / temperature);
        cfg.top_p[b] = top_p;
        cfg.log_min_p[b] = !use_min_p ? -INFINITY : ((min_p >= 1.0f) ? 0.0f : logf(min_p));
        cfg.presence_penalty[b] = presence_penalty;
        cfg.rand_u[b] = rand_u;
        cfg.top_k[b] = top_k;
        cfg.is_greedy[b] = (uint8_t)is_greedy;
        cfg.do_topk[b] = (uint8_t)do_topk;
        cfg.do_topp[b] = (uint8_t)do_topp;
        cfg.use_min_p[b] = (uint8_t)use_min_p;
    }
    if (!any_active) {
        for (int b = 0; b < B; b++) out_tokens[b] = -1;
        return cudaSuccess;
    }

    cudaError_t err;
    if (all_parallel_ok) {
        /* 2 launches (all greedy) or 4 launches (stochastic/mixed) total across all B sequences! */
        sample_batch_prep_max_kernel<<<dim3(SAMPLE_BLOCKS, (unsigned)B), SAMPLE_THREADS, 0, stream>>>(
            d_logits_batch, cfg, vocab_size,
            sc->block_max, sc->block_idx, sc->cand_prob, sc->cand_idx);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;

        sample_batch_reduce_max_kernel<<<dim3(1, (unsigned)B), SAMPLE_BLOCKS, 0, stream>>>(
            cfg, vocab_size,
            sc->block_max, sc->block_idx, sc->cand_prob, sc->cand_idx,
            sc->d_meta_u32, sc->d_meta_f64);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;

        if (any_stoch) {
            sample_batch_exp_minp_cand_kernel<<<dim3(SAMPLE_BLOCKS, (unsigned)B), SAMPLE_THREADS, 0, stream>>>(
                d_logits_batch, cfg, vocab_size,
                sc->d_meta_f64, sc->block_sum, sc->cand_idx, sc->cand_prob, sc->d_meta_u32);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;

            sample_batch_cand_draw_kernel<<<dim3(1, (unsigned)B), SAMPLE_THREADS, 0, stream>>>(
                cfg, vocab_size,
                sc->block_sum, sc->cand_idx, sc->cand_prob, sc->d_meta_u32);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
        }
    } else {
        qw_extra_pen_t no_extra = make_extra_pen(NULL, 0);
        for (int b = 0; b < B; b++) {
            if (params[b].skip) continue;

            const float *row = d_logits_batch + (size_t)b * (size_t)vocab_size;
            uint8_t *pres_b = (d_presence_ptrs != NULL) ? d_presence_ptrs[b] : NULL;
            const uint32_t *mask_b = (d_allowed_mask_ptrs != NULL) ? d_allowed_mask_ptrs[b] : NULL;
            float temperature = params[b].temperature;
            float top_p = params[b].top_p;
            int top_k = params[b].top_k;
            float min_p = params[b].min_p;
            float presence_penalty = params[b].presence_penalty;
            float rand_u = params[b].rand_u;
            if (rand_u < 0.0f) rand_u = 0.0f;
            if (rand_u >= 1.0f) rand_u = 0.99999994f;

            int is_greedy = !(temperature > 0.0f) || !isfinite(temperature) || top_k == 1
                || (isfinite(top_p) && top_p <= 0.0f);
            int do_topk = (!is_greedy && top_k > 1 && top_k < vocab_size);
            int do_topp = (!is_greedy && top_p > 0.0f && top_p < 1.0f);
            int use_cand = (do_topk || do_topp);
            const uint8_t *pres_read = (pres_b != NULL && presence_penalty != 0.0f) ? pres_b : NULL;
            uint8_t *pres_upd = (update_presence && pres_b != NULL) ? pres_b : NULL;
            uint32_t *slot_b = sc->d_meta_u32 + META_BATCH_OUT + b;

            if (mask_b == NULL) {
                err = qw_sample_detail::launch_prep_max(
                    row, pres_read, vocab_size, presence_penalty, sc->block_max, sc->block_idx, stream);
                if (err != cudaSuccess) return err;

                err = qw_sample_detail::launch_reduce_max(
                    sc->block_max, sc->block_idx, vocab_size, sc->d_meta_u32, sc->d_meta_f64,
                    NULL, NULL, NULL,
                    is_greedy ? slot_b : NULL,
                    is_greedy ? pres_upd : NULL, stream);
                if (err != cudaSuccess) return err;
            } else {
                err = qw_sample_detail::launch_prep_max_full(
                    1, row, pres_read, mask_b, vocab_size, presence_penalty, no_extra,
                    sc->block_max, sc->block_idx,
                    sc->cand_prob + SAMPLE_FB_OFF, sc->cand_idx + SAMPLE_FB_OFF, NULL, stream);
                if (err != cudaSuccess) return err;

                err = qw_sample_detail::launch_reduce_max(
                    sc->block_max, sc->block_idx, vocab_size, sc->d_meta_u32, sc->d_meta_f64,
                    NULL,
                    sc->cand_prob + SAMPLE_FB_OFF, sc->cand_idx + SAMPLE_FB_OFF,
                    is_greedy ? slot_b : NULL,
                    is_greedy ? pres_upd : NULL, stream);
                if (err != cudaSuccess) return err;
            }

            if (!is_greedy) {
                float inv_temp = 1.0f / temperature;
                int use_min_p = (isfinite(min_p) && min_p > 0.0f);
                float log_min_p = !use_min_p ? -INFINITY : ((min_p >= 1.0f) ? 0.0f : logf(min_p));

                if (mask_b == NULL) {
                    err = qw_sample_detail::launch_exp_minp_sum_cand(
                        row, pres_read, -1, use_cand ? NULL : sc->work_probs, vocab_size, presence_penalty,
                        inv_temp, log_min_p, use_min_p, use_cand,
                        sc->d_meta_f64, sc->block_sum, sc->cand_idx, sc->cand_prob, sc->d_meta_u32, stream);
                } else {
                    err = qw_sample_detail::launch_exp_minp_sum_cand_full(
                        1, row, pres_read, mask_b, no_extra, use_cand ? NULL : sc->work_probs, vocab_size, presence_penalty,
                        inv_temp, log_min_p, use_min_p, use_cand,
                        sc->d_meta_f64, sc->block_sum, sc->cand_idx, sc->cand_prob, sc->d_meta_u32, NULL, stream);
                }
                if (err != cudaSuccess) return err;

                if (use_cand) {
                    err = qw_sample_detail::launch_cand_select_draw(
                        sc->block_sum, sc->cand_idx, sc->cand_prob, vocab_size,
                        top_k, top_p, do_topk, do_topp, rand_u, -1,
                        sc->d_meta_u32, slot_b, NULL, NULL, NULL, pres_upd, stream);
                } else {
                    err = qw_sample_detail::launch_cdf_draw(
                        sc->work_probs, vocab_size, rand_u, sc->block_sum, NULL,
                        sc->d_meta_u32, NULL, -1, NULL, slot_b, NULL, NULL, pres_upd, stream);
                }
                if (err != cudaSuccess) return err;
            }
        }
    }

    /* ---- Single Host Sync across all B sequences (pinned) ---- */
    err = cudaMemcpyAsync(sc->h_meta_u32, sc->d_meta_u32 + META_BATCH_OUT, (size_t)B * sizeof(uint32_t),
                          cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return err;
    err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) return err;

    /* Copy out of pinned sc->h_meta_u32 before any rare fallback qw_sample_masked_gpu calls. */
    uint32_t h_out[SAMPLE_MAX_BATCH];
    for (int b = 0; b < B; b++) h_out[b] = sc->h_meta_u32[b];

    for (int b = 0; b < B; b++) {
        if (params[b].skip) {
            out_tokens[b] = -1;
            continue;
        }
        if (h_out[b] != 0xFFFFFFFFu) {
            out_tokens[b] = (int32_t)h_out[b];
            continue;
        }
        /* Rare (<0.01%) cand_cnt > 2048 radix fallback for seq b. */
        const float *row = d_logits_batch + (size_t)b * (size_t)vocab_size;
        uint8_t *pres_b = (d_presence_ptrs != NULL) ? d_presence_ptrs[b] : NULL;
        const uint32_t *mask_b = (d_allowed_mask_ptrs != NULL) ? d_allowed_mask_ptrs[b] : NULL;
        const uint8_t *pres_read = (pres_b != NULL && params[b].presence_penalty != 0.0f) ? pres_b : NULL;
        int32_t tok_fb = 0;
        err = qw_sample_masked_gpu(
            row, pres_read, mask_b, vocab_size,
            params[b].temperature, params[b].top_p, params[b].top_k, params[b].min_p,
            params[b].presence_penalty, params[b].rand_u, sc, &tok_fb, stream);
        if (err != cudaSuccess) return err;
        out_tokens[b] = tok_fb;
        if (update_presence && pres_b != NULL && tok_fb >= 0 && tok_fb < vocab_size) {
            err = cudaMemsetAsync(pres_b + tok_fb, 1, 1u, stream);
            if (err != cudaSuccess) return err;
        }
    }
    return cudaSuccess;
}
