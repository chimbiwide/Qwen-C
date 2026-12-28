#ifndef QWEN_KERNELS_SAMPLE_INTERNAL_CUH
#define QWEN_KERNELS_SAMPLE_INTERNAL_CUH

#include "sample.h"
#include "common.cuh"
#include "common/bf16.cuh"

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
    return qw_nonneg_f32_to_key(p);
}

__device__ __forceinline__ float key_to_prob(uint32_t k) {
    return (k == 0u) ? 0.0f : qw_bits_to_f32(k);
}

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

namespace qw_sample_detail {

/* prep.cu */
cudaError_t launch_prep_max(
    const float *logits,
    const uint8_t *presence,
    int vocab_size,
    float presence_penalty,
    float *block_max,
    int32_t *block_idx,
    cudaStream_t stream
);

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
);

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
);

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
);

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
);

/* radix.cu */
cudaError_t run_radix_filter(
    qw_sample_scratch *sc,
    int vocab_size,
    int top_k,
    float top_p,
    int mode_topp,
    cudaStream_t stream
);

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
);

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
);

cudaError_t launch_onehot_prob(
    const uint32_t *meta_u32,
    float *out_probs,
    int vocab_size,
    cudaStream_t stream
);

/* single.cu */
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
);

/* spec_b2.cu */
cudaError_t launch_residual_fallback(
    const float *src_probs,
    float *work_probs,
    int vocab_size,
    const double *res_block_sum,
    double *fallback_block_sum,
    uint32_t *meta_u32,
    const uint32_t *run_if_nz,
    cudaStream_t stream
);

cudaError_t launch_reduce_top2(
    const float *block_max1,
    const int32_t *block_idx1,
    const float *block_max2,
    int vocab_size,
    uint32_t *meta_u32,
    double *meta_f64,
    cudaStream_t stream
);

/* spec_draft.cu */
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
);

cudaError_t launch_residual_onehot_probs(
    const float *p_probs,
    int32_t rejected_tok,
    float *work_probs,
    int vocab_size,
    double *block_sum,
    const uint32_t *run_if_nz,
    cudaStream_t stream
);

} /* namespace qw_sample_detail */

#endif
