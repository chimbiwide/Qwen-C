#include "sample.h"
#include "common.cuh"

#include <math.h>
#include <stdio.h>
#include <string.h>

#define SAMPLE_BLOCKS 256
#define SAMPLE_THREADS 256
#define SAMPLE_CAND_CAP 2048
#define SAMPLE_CAND_THRESH 1e-6f
#define SAMPLE_MAX_SPEC_DRAFTS 7 /* B_max = 8 */
#define SAMPLE_MAX_BATCH 8
#define SAMPLE_FB_OFF 256        /* offset inside cand_idx/cand_prob [2048] for mask fallback */

typedef struct {
    int32_t id[SAMPLE_MAX_SPEC_DRAFTS];
    int n;
} qw_extra_pen_t;

static inline qw_extra_pen_t make_extra_pen(const int32_t *ids, int n) {
    qw_extra_pen_t ep;
    ep.n = (ids != NULL && n > 0) ? ((n > SAMPLE_MAX_SPEC_DRAFTS) ? SAMPLE_MAX_SPEC_DRAFTS : n) : 0;
    for (int i = 0; i < SAMPLE_MAX_SPEC_DRAFTS; i++) {
        ep.id[i] = (i < ep.n) ? ids[i] : -1;
    }
    return ep;
}

__device__ __forceinline__ int extra_pen_contains(qw_extra_pen_t extra, int32_t tok) {
    if (extra.n == 0) return 0;
    #pragma unroll
    for (int k = 0; k < SAMPLE_MAX_SPEC_DRAFTS; k++) {
        if (k < extra.n && tok == extra.id[k]) return 1;
    }
    return 0;
}

__device__ __forceinline__ int bitmask_allows(const uint32_t * __restrict__ mask, int32_t tok) {
    return (int)((mask[tok >> 5] >> (tok & 31)) & 1u);
}

/* Meta layout in d_meta_u32[64]: */
enum {
    META_PREFIX = 0,
    META_MASK = 1,
    META_THRESH = 2,
    META_STRICT_CNT = 3,
    META_REM_CNT = 4,
    META_BEST_TOK = 5,
    META_OUT_TOK = 6,
    META_EQ_KEEP = 7,
    META_CAND_CNT = 8,
    META_ROW0_TOK = 9,
    META_SPEC_STATE = 10,
    META_MASK_ALL_BLOCKED = 11,
    META_HAS_TAIL_NZ = 12,
    META_ROW_STATUS = 16, /* 16..22 (7 drafts) */
    META_ROW_ACC    = 23, /* 23..29 (7 drafts) */
    META_ROW_DO_RES = 30, /* 30..36 (7 drafts) */
    META_RES_TOK    = 37, /* 37..43 (7 drafts) */
    META_BATCH_OUT  = 48  /* 48..55 (8 seqs) */
};

/* Meta layout in d_meta_f64[32]: */
enum {
    META_MAX_VAL = 0,
    META_SUM_EXP = 1,
    META_TARGET_MASS = 2,
    META_STRICT_MASS = 3,
    META_ROW0_PEEK = 4,
    META_ROW_PEEK_BASE = 4 /* stride 2: row j=0..6 uses [4 + 2*j] (peek) and [5 + 2*j] (top1) */
};

__device__ __forceinline__ uint32_t prob_to_key(float p) {
    return (p > 0.0f) ? qw_f32_to_bits(p) : 0u;
}

__device__ __forceinline__ float key_to_prob(uint32_t k) {
    return (k == 0u) ? 0.0f : qw_bits_to_f32(k);
}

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

static cudaError_t run_radix_filter(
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
        sample_prep_max_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
            d_logits, d_presence, vocab_size, presence_penalty, sc->block_max, sc->block_idx);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;

        sample_reduce_max_kernel<<<1, SAMPLE_BLOCKS, 0, stream>>>(
            sc->block_max, sc->block_idx, vocab_size, sc->d_meta_u32, sc->d_meta_f64);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    } else {
        qw_extra_pen_t no_extra = make_extra_pen(NULL, 0);
        sample_prep_max_full_kernel<1><<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
            d_logits, d_presence, d_allowed_mask, vocab_size, presence_penalty, no_extra,
            sc->block_max, sc->block_idx,
            sc->cand_prob + SAMPLE_FB_OFF, sc->cand_idx + SAMPLE_FB_OFF, NULL);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;

        sample_reduce_max_kernel<<<1, SAMPLE_BLOCKS, 0, stream>>>(
            sc->block_max, sc->block_idx, vocab_size, sc->d_meta_u32, sc->d_meta_f64, NULL,
            sc->cand_prob + SAMPLE_FB_OFF, sc->cand_idx + SAMPLE_FB_OFF);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }

    if (!is_greedy) {
        int use_min_p = (isfinite(min_p) && min_p > 0.0f);
        float log_min_p = !use_min_p ? -INFINITY : ((min_p >= 1.0f) ? 0.0f : logf(min_p));

        if (rand_u < 0.0f) rand_u = 0.0f;
        if (rand_u >= 1.0f) rand_u = 0.99999994f;

        if (d_allowed_mask == NULL) {
            sample_exp_minp_sum_cand_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
                d_logits, d_presence, -1, use_cand ? NULL : sc->work_probs, vocab_size, presence_penalty,
                inv_temp, log_min_p, use_min_p, use_cand,
                sc->d_meta_f64, sc->block_sum, sc->cand_idx, sc->cand_prob, sc->d_meta_u32);
        } else {
            qw_extra_pen_t no_extra = make_extra_pen(NULL, 0);
            sample_exp_minp_sum_cand_full_kernel<1><<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
                d_logits, d_presence, d_allowed_mask, no_extra, use_cand ? NULL : sc->work_probs, vocab_size, presence_penalty,
                inv_temp, log_min_p, use_min_p, use_cand,
                sc->d_meta_f64, sc->block_sum, sc->cand_idx, sc->cand_prob, sc->d_meta_u32, NULL);
        }
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;

        if (use_cand) {
            sample_cand_select_draw_kernel<<<1, SAMPLE_THREADS, 0, stream>>>(
                sc->block_sum, sc->cand_idx, sc->cand_prob, vocab_size,
                top_k, top_p, do_topk, do_topp, rand_u, -1,
                sc->d_meta_u32, sc->d_meta_u32 + META_OUT_TOK, NULL, NULL);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
        } else {
            sample_cdf_draw_kernel<<<1, SAMPLE_THREADS, 0, stream>>>(
                sc->work_probs, vocab_size, rand_u, sc->block_sum, NULL,
                sc->d_meta_u32, NULL, -1, NULL);
            err = cudaGetLastError();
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
            sample_exp_minp_sum_cand_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
                d_logits, d_presence, -1, sc->work_probs, vocab_size, presence_penalty,
                inv_temp, log_min_p, use_min_p, 0,
                sc->d_meta_f64, sc->block_sum, sc->cand_idx, sc->cand_prob, sc->d_meta_u32);
        } else {
            qw_extra_pen_t no_extra = make_extra_pen(NULL, 0);
            sample_exp_minp_sum_cand_full_kernel<1><<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
                d_logits, d_presence, d_allowed_mask, no_extra, sc->work_probs, vocab_size, presence_penalty,
                inv_temp, log_min_p, use_min_p, 0,
                sc->d_meta_f64, sc->block_sum, sc->cand_idx, sc->cand_prob, sc->d_meta_u32, NULL);
        }
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        if (do_topk) {
            err = run_radix_filter(sc, vocab_size, top_k, 1.0f, 0, stream);
            if (err != cudaSuccess) return err;
        }
        if (do_topp) {
            err = run_radix_filter(sc, vocab_size, 0, top_p, 1, stream);
            if (err != cudaSuccess) return err;
        }
        sample_cdf_draw_kernel<<<1, SAMPLE_THREADS, 0, stream>>>(
            sc->work_probs, vocab_size, rand_u, sc->block_sum, NULL,
            sc->d_meta_u32, NULL, -1, NULL);
        err = cudaGetLastError();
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

/* ======================= STAGE 7 SPECULATIVE SAMPLING HELPERS ======================= */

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
            sample_prep_max_full_kernel<1><<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
                row, d_presence, mask_b, vocab_size, presence_penalty, ep,
                sc->block_max, sc->block_idx,
                sc->cand_prob + SAMPLE_FB_OFF, sc->cand_idx + SAMPLE_FB_OFF, NULL);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;

            sample_reduce_max_kernel<<<1, SAMPLE_BLOCKS, 0, stream>>>(
                sc->block_max, sc->block_idx, vocab_size, sc->d_meta_u32, sc->d_meta_f64, NULL,
                sc->cand_prob + SAMPLE_FB_OFF, sc->cand_idx + SAMPLE_FB_OFF,
                (uint32_t *)(sc->cand_idx + b), NULL);
        } else {
            if (use_extra) {
                sample_prep_max_full_kernel<0><<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
                    row, d_presence, NULL, vocab_size, presence_penalty, ep,
                    sc->block_max, sc->block_idx, NULL, NULL, NULL);
            } else {
                sample_prep_max_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
                    row, d_presence, vocab_size, presence_penalty, sc->block_max, sc->block_idx);
            }
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;

            sample_reduce_max_slot_kernel<<<1, SAMPLE_BLOCKS, 0, stream>>>(
                sc->block_max, sc->block_idx, vocab_size, sc->cand_idx + b);
        }
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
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
        sample_prep_max_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
            d_logits, d_presence, vocab_size, presence_penalty, sc->block_max, sc->block_idx);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;

        sample_reduce_max_kernel<<<1, SAMPLE_BLOCKS, 0, stream>>>(
            sc->block_max, sc->block_idx, vocab_size, sc->d_meta_u32, sc->d_meta_f64);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    } else {
        qw_extra_pen_t no_extra = make_extra_pen(NULL, 0);
        sample_prep_max_full_kernel<1><<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
            d_logits, d_presence, d_allowed_mask, vocab_size, presence_penalty, no_extra,
            sc->block_max, sc->block_idx,
            sc->cand_prob + SAMPLE_FB_OFF, sc->cand_idx + SAMPLE_FB_OFF, NULL);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;

        sample_reduce_max_kernel<<<1, SAMPLE_BLOCKS, 0, stream>>>(
            sc->block_max, sc->block_idx, vocab_size, sc->d_meta_u32, sc->d_meta_f64, NULL,
            sc->cand_prob + SAMPLE_FB_OFF, sc->cand_idx + SAMPLE_FB_OFF);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }

    if (is_greedy) {
        err = cudaMemsetAsync(d_out_probs, 0, (size_t)vocab_size * sizeof(float), stream);
        if (err != cudaSuccess) return err;
        sample_onehot_prob_kernel<<<1, 1, 0, stream>>>(sc->d_meta_u32, d_out_probs, vocab_size);
        err = cudaGetLastError();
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
        sample_exp_minp_sum_cand_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
            d_logits, d_presence, -1, sc->work_probs, vocab_size, presence_penalty,
            inv_temp, log_min_p, use_min_p, use_cand,
            sc->d_meta_f64, sc->block_sum, sc->cand_idx, sc->cand_prob, sc->d_meta_u32);
    } else {
        qw_extra_pen_t no_extra = make_extra_pen(NULL, 0);
        sample_exp_minp_sum_cand_full_kernel<1><<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
            d_logits, d_presence, d_allowed_mask, no_extra, sc->work_probs, vocab_size, presence_penalty,
            inv_temp, log_min_p, use_min_p, use_cand,
            sc->d_meta_f64, sc->block_sum, sc->cand_idx, sc->cand_prob, sc->d_meta_u32, NULL);
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    int need_probs = (out_peek_prob != NULL || out_top1_prob != NULL);
    if (use_cand) {
        err = cudaMemsetAsync(d_out_probs, 0, (size_t)vocab_size * sizeof(float), stream);
        if (err != cudaSuccess) return err;
        sample_cand_select_draw_kernel<<<1, SAMPLE_THREADS, 0, stream>>>(
            sc->block_sum, sc->cand_idx, sc->cand_prob, vocab_size,
            top_k, top_p, do_topk, do_topp, rand_u, peek_idx,
            sc->d_meta_u32, sc->d_meta_u32 + META_OUT_TOK,
            need_probs ? (sc->d_meta_f64 + 2) : NULL, d_out_probs);
        err = cudaGetLastError();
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
            err = run_radix_filter(sc, vocab_size, top_k, 1.0f, 0, stream);
            if (err != cudaSuccess) return err;
        }
        if (do_topp) {
            err = run_radix_filter(sc, vocab_size, 0, top_p, 1, stream);
            if (err != cudaSuccess) return err;
        }
    }

    int need_draw = (out_token != NULL || (out_peek_prob != NULL && peek_idx < 0));
    sample_normalize_probs_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
        sc->work_probs, sc->block_sum, sc->d_meta_u32, d_out_probs, vocab_size,
        peek_idx, NULL, need_probs ? (sc->d_meta_f64 + 2) : NULL);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    if (need_draw) {
        sample_cdf_draw_kernel<<<1, SAMPLE_THREADS, 0, stream>>>(
            sc->work_probs, vocab_size, rand_u, sc->block_sum, NULL,
            sc->d_meta_u32,
            (out_peek_prob != NULL && peek_idx < 0) ? d_out_probs : NULL,
            peek_idx,
            (out_peek_prob != NULL && peek_idx < 0) ? (sc->d_meta_f64 + 2) : NULL);
        err = cudaGetLastError();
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

    sample_cdf_draw_kernel<<<1, SAMPLE_THREADS, 0, stream>>>(
        sc->work_probs, vocab_size, rand_u, sc->block_sum, sc->hist_mass,
        sc->d_meta_u32, NULL, -1, NULL);
    err = cudaGetLastError();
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
            } else {
                sample_prep_max_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
                    d_logits1, d_presence, vocab_size, presence_penalty, sc->block_max, sc->block_idx);
            }
            err = cudaGetLastError();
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
    sample_prep_max_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
        d_logits0, d_presence, vocab_size, presence_penalty, sc->block_max, sc->block_idx);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    sample_reduce_max_kernel<<<1, SAMPLE_BLOCKS, 0, stream>>>(
        sc->block_max, sc->block_idx, vocab_size, sc->d_meta_u32, sc->d_meta_f64);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    sample_exp_minp_sum_cand_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
        d_logits0, d_presence, -1, sc->work_probs, vocab_size, presence_penalty,
        inv_temp, log_min_p, use_min_p, use_cand,
        sc->d_meta_f64, sc->block_sum, sc->cand_idx, sc->cand_prob, sc->d_meta_u32);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    if (use_cand) {
        err = cudaMemsetAsync(d_out_p_prob0, 0, (size_t)vocab_size * sizeof(float), stream);
        if (err != cudaSuccess) return err;
        sample_cand_select_draw_kernel<<<1, SAMPLE_THREADS, 0, stream>>>(
            sc->block_sum, sc->cand_idx, sc->cand_prob, vocab_size,
            top_k, top_p, do_topk, do_topp, 0.0f, draft0,
            sc->d_meta_u32, sc->d_meta_u32 + META_ROW0_TOK,
            sc->d_meta_f64 + META_ROW0_PEEK, d_out_p_prob0);
    } else {
        sample_normalize_probs_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
            sc->work_probs, sc->block_sum, sc->d_meta_u32, d_out_p_prob0, vocab_size,
            draft0, sc->d_meta_u32 + META_ROW0_TOK, sc->d_meta_f64 + META_ROW0_PEEK);
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    /* ---- Row 1: bonus draw on d_logits1 (with extra presence penalty on draft0) -> META_OUT_TOK ---- */
    if (sample_bonus) {
        int32_t ex0 = use_pres ? draft0 : -1;
        if (use_pres) {
            sample_prep_max_extra_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
                d_logits1, d_presence, vocab_size, presence_penalty, ex0, -1, -1,
                sc->block_max, sc->block_idx);
        } else {
            sample_prep_max_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
                d_logits1, d_presence, vocab_size, presence_penalty, sc->block_max, sc->block_idx);
        }
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;

        sample_reduce_max_kernel<<<1, SAMPLE_BLOCKS, 0, stream>>>(
            sc->block_max, sc->block_idx, vocab_size, sc->d_meta_u32, sc->d_meta_f64);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;

        sample_exp_minp_sum_cand_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
            d_logits1, d_presence, ex0, sc->work_probs, vocab_size, presence_penalty,
            inv_temp, log_min_p, use_min_p, use_cand,
            sc->d_meta_f64, sc->block_sum, sc->cand_idx, sc->cand_prob, sc->d_meta_u32);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;

        if (use_cand) {
            sample_cand_select_draw_kernel<<<1, SAMPLE_THREADS, 0, stream>>>(
                sc->block_sum, sc->cand_idx, sc->cand_prob, vocab_size,
                top_k, top_p, do_topk, do_topp, rand_u_bonus, -1,
                sc->d_meta_u32, sc->d_meta_u32 + META_OUT_TOK, NULL, NULL);
        } else {
            sample_cdf_draw_kernel<<<1, SAMPLE_THREADS, 0, stream>>>(
                sc->work_probs, vocab_size, rand_u_bonus, sc->block_sum, NULL,
                sc->d_meta_u32, NULL, -1, NULL);
        }
        err = cudaGetLastError();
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
            err = run_radix_filter(sc, vocab_size, top_k, 1.0f, 0, stream);
            if (err != cudaSuccess) return err;
        }
        if (do_topp) {
            err = run_radix_filter(sc, vocab_size, 0, top_p, 1, stream);
            if (err != cudaSuccess) return err;
        }
        sample_cdf_draw_kernel<<<1, SAMPLE_THREADS, 0, stream>>>(
            sc->work_probs, vocab_size, rand_u_bonus, sc->block_sum, NULL,
            sc->d_meta_u32, NULL, -1, NULL);
        err = cudaGetLastError();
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

/* ======================= SHORTLIST DRAFT + FUSED B=2..4 SPECULATIVE VERIFY ======================= */

static inline void resolve_shortlist_geom(
    int v_short, int tail_start, int vocab_size,
    int *out_v_short_eff, int *out_tail_start_eff, int *out_tail_gap, int *out_v_eff
) {
    if (tail_start < 0) tail_start = 0;
    if (tail_start > vocab_size) tail_start = vocab_size;
    if (v_short <= 0 || v_short >= tail_start) {
        *out_v_short_eff = vocab_size;
        *out_tail_start_eff = vocab_size;
        *out_tail_gap = 0;
        *out_v_eff = vocab_size;
    } else {
        *out_v_short_eff = v_short;
        *out_tail_start_eff = tail_start;
        *out_tail_gap = tail_start - v_short;
        *out_v_eff = v_short + (vocab_size - tail_start);
    }
}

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

__global__ void sample_zero_if_active_kernel(
    float * __restrict__ buf,
    int n,
    const uint32_t * __restrict__ skip_if_nz
) {
    if (skip_if_nz != NULL && *skip_if_nz != 0u) return;
    int stride = gridDim.x * blockDim.x;
    int gtid = blockIdx.x * blockDim.x + threadIdx.x;
    if (((uintptr_t)buf & 15u) == 0u) {
        int vec_n = n >> 2;
        float4 *b4 = (float4 *)buf;
        float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int vi = gtid; vi < vec_n; vi += stride) b4[vi] = z;
        int tail = vec_n << 2;
        for (int i = tail + gtid; i < n; i += stride) buf[i] = 0.0f;
    } else {
        for (int i = gtid; i < n; i += stride) buf[i] = 0.0f;
    }
}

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
        sample_reduce_top2_kernel<<<1, SAMPLE_BLOCKS, 0, stream>>>(
            sc->block_max, sc->block_idx, sc->cand_prob, v_eff, sc->d_meta_u32, sc->d_meta_f64);
    } else {
        sample_prep_max_shortlist_pred_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
            d_logits_short, d_presence, v_eff, v_short_eff, tail_gap,
            presence_penalty, ex0, ex1, -1, sc->block_max, sc->block_idx, NULL);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        sample_reduce_max_kernel<<<1, SAMPLE_BLOCKS, 0, stream>>>(
            sc->block_max, sc->block_idx, v_eff, sc->d_meta_u32, sc->d_meta_f64, NULL);
    }
    err = cudaGetLastError();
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

    sample_reduce_max_kernel<<<1, SAMPLE_BLOCKS, 0, stream>>>(
        sc->block_max, sc->block_idx, v_eff, sc->d_meta_u32, sc->d_meta_f64, NULL);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    if (is_greedy) {
        err = cudaMemsetAsync(d_out_probs_short, 0, (size_t)v_eff * sizeof(float), stream);
        if (err != cudaSuccess) return err;
        sample_onehot_prob_kernel<<<1, 1, 0, stream>>>(sc->d_meta_u32, d_out_probs_short, v_eff);
        err = cudaGetLastError();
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
        sample_cand_select_draw_kernel<<<1, SAMPLE_THREADS, 0, stream>>>(
            sc->block_sum, sc->cand_idx, sc->cand_prob, v_eff,
            top_k, top_p, do_topk, do_topp, rand_u, -1,
            sc->d_meta_u32, sc->d_meta_u32 + META_OUT_TOK,
            need_probs ? (sc->d_meta_f64 + 2) : NULL, d_out_probs_short, NULL);
        err = cudaGetLastError();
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
            err = run_radix_filter(sc, v_eff, top_k, 1.0f, 0, stream);
            if (err != cudaSuccess) return err;
        }
        if (do_topp) {
            err = run_radix_filter(sc, v_eff, 0, top_p, 1, stream);
            if (err != cudaSuccess) return err;
        }
    }

    sample_normalize_probs_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
        sc->work_probs, sc->block_sum, sc->d_meta_u32, d_out_probs_short, v_eff,
        -1, NULL, need_probs ? (sc->d_meta_f64 + 2) : NULL, NULL);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    sample_cdf_draw_kernel<<<1, SAMPLE_THREADS, 0, stream>>>(
        sc->work_probs, v_eff, rand_u, sc->block_sum, NULL,
        sc->d_meta_u32,
        (out_peek_prob != NULL) ? d_out_probs_short : NULL,
        -1,
        (out_peek_prob != NULL) ? (sc->d_meta_f64 + 2) : NULL,
        NULL, NULL, NULL);
    err = cudaGetLastError();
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

    sample_residual_fallback_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
        d_p_probs, sc->work_probs, vocab_size, sc->block_sum, sc->hist_mass, sc->d_meta_u32, NULL);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    sample_cdf_draw_kernel<<<1, SAMPLE_THREADS, 0, stream>>>(
        sc->work_probs, vocab_size, rand_u, sc->block_sum, sc->hist_mass,
        sc->d_meta_u32, NULL, -1, NULL, NULL, NULL, NULL);
    err = cudaGetLastError();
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

    sample_residual_fallback_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
        d_p_probs, sc->work_probs, vocab_size, sc->block_sum, sc->hist_mass, sc->d_meta_u32, NULL);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    sample_cdf_draw_kernel<<<1, SAMPLE_THREADS, 0, stream>>>(
        sc->work_probs, vocab_size, rand_u, sc->block_sum, sc->hist_mass,
        sc->d_meta_u32, NULL, -1, NULL, NULL, NULL, NULL);
    err = cudaGetLastError();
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
            sample_prep_max_full_kernel<1><<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
                vl_j, use_pres ? d_presence : NULL, mask_j, vocab_size, presence_penalty, ep,
                sc->block_max, sc->block_idx,
                sc->cand_prob + SAMPLE_FB_OFF, sc->cand_idx + SAMPLE_FB_OFF, skip_ptr);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;

            sample_reduce_max_kernel<<<1, SAMPLE_BLOCKS, 0, stream>>>(
                sc->block_max, sc->block_idx, vocab_size, sc->d_meta_u32, sc->d_meta_f64, skip_ptr,
                sc->cand_prob + SAMPLE_FB_OFF, sc->cand_idx + SAMPLE_FB_OFF);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;

            sample_exp_minp_sum_cand_full_kernel<1><<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
                vl_j, use_pres ? d_presence : NULL, mask_j, ep, use_cand ? NULL : sc->work_probs,
                vocab_size, presence_penalty, inv_temp, log_min_p, use_min_p, use_cand,
                sc->d_meta_f64, sc->block_sum, sc->cand_idx, sc->cand_prob, sc->d_meta_u32, skip_ptr);
        } else {
            sample_prep_max_full_kernel<0><<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
                vl_j, use_pres ? d_presence : NULL, NULL, vocab_size, presence_penalty, ep,
                sc->block_max, sc->block_idx, NULL, NULL, skip_ptr);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;

            sample_reduce_max_kernel<<<1, SAMPLE_BLOCKS, 0, stream>>>(
                sc->block_max, sc->block_idx, vocab_size, sc->d_meta_u32, sc->d_meta_f64, skip_ptr);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;

            sample_exp_minp_sum_cand_full_kernel<0><<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
                vl_j, use_pres ? d_presence : NULL, NULL, ep, use_cand ? NULL : sc->work_probs,
                vocab_size, presence_penalty, inv_temp, log_min_p, use_min_p, use_cand,
                sc->d_meta_f64, sc->block_sum, sc->cand_idx, sc->cand_prob, sc->d_meta_u32, skip_ptr);
        }
        err = cudaGetLastError();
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
            sample_normalize_probs_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
                sc->work_probs, sc->block_sum, sc->d_meta_u32, d_p_prob, vocab_size,
                draft_ids[j], sc->d_meta_u32 + META_ROW_STATUS + j,
                sc->d_meta_f64 + META_ROW_PEEK_BASE + j * 2, skip_ptr);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;

            sample_spec_decide_kernel<<<1, 1, 0, stream>>>(
                j, draft_q_probs[j], rr[j], draft_is_stop[j], sc->d_meta_u32, sc->d_meta_f64);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;

            const uint32_t *do_res_ptr = sc->d_meta_u32 + META_ROW_DO_RES + j;
            if (draft_is_onehot[j]) {
                sample_residual_onehot_probs_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
                    d_p_prob, draft_ids[j], sc->work_probs, vocab_size, sc->block_sum, do_res_ptr);
            } else {
                sample_residual_shortlist_probs_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
                    d_p_prob, d_q_probs_batch + (size_t)j * q_stride, sc->work_probs,
                    vocab_size, v_short_eff, tail_start_eff, sc->block_sum, do_res_ptr);
            }
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;

            sample_residual_fallback_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
                d_p_prob, sc->work_probs, vocab_size, sc->block_sum, sc->hist_mass, sc->d_meta_u32, do_res_ptr);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;

            sample_cdf_draw_kernel<<<1, SAMPLE_THREADS, 0, stream>>>(
                sc->work_probs, vocab_size, rr[j + 1], sc->block_sum, sc->hist_mass,
                sc->d_meta_u32, NULL, -1, NULL,
                sc->d_meta_u32 + META_RES_TOK + j, NULL, do_res_ptr);
            err = cudaGetLastError();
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
            sample_prep_max_full_kernel<1><<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
                vl_bonus, use_pres ? d_presence : NULL, mask_b, vocab_size, presence_penalty, ep,
                sc->block_max, sc->block_idx,
                sc->cand_prob + SAMPLE_FB_OFF, sc->cand_idx + SAMPLE_FB_OFF, d_state);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;

            sample_reduce_max_kernel<<<1, SAMPLE_BLOCKS, 0, stream>>>(
                sc->block_max, sc->block_idx, vocab_size, sc->d_meta_u32, sc->d_meta_f64, d_state,
                sc->cand_prob + SAMPLE_FB_OFF, sc->cand_idx + SAMPLE_FB_OFF);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;

            sample_exp_minp_sum_cand_full_kernel<1><<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
                vl_bonus, use_pres ? d_presence : NULL, mask_b, ep, use_cand ? NULL : sc->work_probs,
                vocab_size, presence_penalty, inv_temp, log_min_p, use_min_p, use_cand,
                sc->d_meta_f64, sc->block_sum, sc->cand_idx, sc->cand_prob, sc->d_meta_u32, d_state);
        } else {
            sample_prep_max_full_kernel<0><<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
                vl_bonus, use_pres ? d_presence : NULL, NULL, vocab_size, presence_penalty, ep,
                sc->block_max, sc->block_idx, NULL, NULL, d_state);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;

            sample_reduce_max_kernel<<<1, SAMPLE_BLOCKS, 0, stream>>>(
                sc->block_max, sc->block_idx, vocab_size, sc->d_meta_u32, sc->d_meta_f64, d_state);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;

            sample_exp_minp_sum_cand_full_kernel<0><<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
                vl_bonus, use_pres ? d_presence : NULL, NULL, ep, use_cand ? NULL : sc->work_probs,
                vocab_size, presence_penalty, inv_temp, log_min_p, use_min_p, use_cand,
                sc->d_meta_f64, sc->block_sum, sc->cand_idx, sc->cand_prob, sc->d_meta_u32, d_state);
        }
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;

        if (use_cand) {
            sample_cand_select_draw_kernel<<<1, SAMPLE_THREADS, 0, stream>>>(
                sc->block_sum, sc->cand_idx, sc->cand_prob, vocab_size,
                top_k, top_p, do_topk, do_topp, rr[D_eff], -1,
                sc->d_meta_u32, sc->d_meta_u32 + META_OUT_TOK, NULL, NULL, d_state);
        } else {
            sample_cdf_draw_kernel<<<1, SAMPLE_THREADS, 0, stream>>>(
                sc->work_probs, vocab_size, rr[D_eff], sc->block_sum, NULL,
                sc->d_meta_u32, NULL, -1, NULL,
                sc->d_meta_u32 + META_OUT_TOK, d_state, NULL);
        }
        err = cudaGetLastError();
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
            if (mask_b != NULL) {
                sample_exp_minp_sum_cand_full_kernel<1><<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
                    vl_bonus, use_pres ? d_presence : NULL, mask_b, ep, sc->work_probs,
                    vocab_size, presence_penalty, inv_temp, log_min_p, use_min_p, 0,
                    sc->d_meta_f64, sc->block_sum, sc->cand_idx, sc->cand_prob, sc->d_meta_u32, NULL);
            } else {
                sample_exp_minp_sum_cand_full_kernel<0><<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
                    vl_bonus, use_pres ? d_presence : NULL, NULL, ep, sc->work_probs,
                    vocab_size, presence_penalty, inv_temp, log_min_p, use_min_p, 0,
                    sc->d_meta_f64, sc->block_sum, sc->cand_idx, sc->cand_prob, sc->d_meta_u32, NULL);
            }
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            if (do_topk) {
                err = run_radix_filter(sc, vocab_size, top_k, 1.0f, 0, stream);
                if (err != cudaSuccess) return err;
            }
            if (do_topp) {
                err = run_radix_filter(sc, vocab_size, 0, top_p, 1, stream);
                if (err != cudaSuccess) return err;
            }
            sample_cdf_draw_kernel<<<1, SAMPLE_THREADS, 0, stream>>>(
                sc->work_probs, vocab_size, rr[D_eff], sc->block_sum, NULL,
                sc->d_meta_u32, NULL, -1, NULL, NULL, NULL, NULL);
            err = cudaGetLastError();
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
                sample_prep_max_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
                    row, pres_read, vocab_size, presence_penalty, sc->block_max, sc->block_idx);
                err = cudaGetLastError();
                if (err != cudaSuccess) return err;

                sample_reduce_max_kernel<<<1, SAMPLE_BLOCKS, 0, stream>>>(
                    sc->block_max, sc->block_idx, vocab_size, sc->d_meta_u32, sc->d_meta_f64,
                    NULL, NULL, NULL,
                    is_greedy ? slot_b : NULL,
                    is_greedy ? pres_upd : NULL);
                err = cudaGetLastError();
                if (err != cudaSuccess) return err;
            } else {
                sample_prep_max_full_kernel<1><<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
                    row, pres_read, mask_b, vocab_size, presence_penalty, no_extra,
                    sc->block_max, sc->block_idx,
                    sc->cand_prob + SAMPLE_FB_OFF, sc->cand_idx + SAMPLE_FB_OFF, NULL);
                err = cudaGetLastError();
                if (err != cudaSuccess) return err;

                sample_reduce_max_kernel<<<1, SAMPLE_BLOCKS, 0, stream>>>(
                    sc->block_max, sc->block_idx, vocab_size, sc->d_meta_u32, sc->d_meta_f64,
                    NULL,
                    sc->cand_prob + SAMPLE_FB_OFF, sc->cand_idx + SAMPLE_FB_OFF,
                    is_greedy ? slot_b : NULL,
                    is_greedy ? pres_upd : NULL);
                err = cudaGetLastError();
                if (err != cudaSuccess) return err;
            }

            if (!is_greedy) {
                float inv_temp = 1.0f / temperature;
                int use_min_p = (isfinite(min_p) && min_p > 0.0f);
                float log_min_p = !use_min_p ? -INFINITY : ((min_p >= 1.0f) ? 0.0f : logf(min_p));

                if (mask_b == NULL) {
                    sample_exp_minp_sum_cand_kernel<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
                        row, pres_read, -1, use_cand ? NULL : sc->work_probs, vocab_size, presence_penalty,
                        inv_temp, log_min_p, use_min_p, use_cand,
                        sc->d_meta_f64, sc->block_sum, sc->cand_idx, sc->cand_prob, sc->d_meta_u32);
                } else {
                    sample_exp_minp_sum_cand_full_kernel<1><<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, stream>>>(
                        row, pres_read, mask_b, no_extra, use_cand ? NULL : sc->work_probs, vocab_size, presence_penalty,
                        inv_temp, log_min_p, use_min_p, use_cand,
                        sc->d_meta_f64, sc->block_sum, sc->cand_idx, sc->cand_prob, sc->d_meta_u32, NULL);
                }
                err = cudaGetLastError();
                if (err != cudaSuccess) return err;

                if (use_cand) {
                    sample_cand_select_draw_kernel<<<1, SAMPLE_THREADS, 0, stream>>>(
                        sc->block_sum, sc->cand_idx, sc->cand_prob, vocab_size,
                        top_k, top_p, do_topk, do_topp, rand_u, -1,
                        sc->d_meta_u32, slot_b, NULL, NULL, NULL, pres_upd);
                } else {
                    sample_cdf_draw_kernel<<<1, SAMPLE_THREADS, 0, stream>>>(
                        sc->work_probs, vocab_size, rand_u, sc->block_sum, NULL,
                        sc->d_meta_u32, NULL, -1, NULL, slot_b, NULL, NULL, pres_upd);
                }
                err = cudaGetLastError();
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
