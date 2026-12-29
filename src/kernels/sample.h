#ifndef QWEN_KERNELS_SAMPLE_H
#define QWEN_KERNELS_SAMPLE_H

#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    float *work_probs;     /* [vocab_size] */
    float *block_max;      /* [256] */
    int32_t *block_idx;    /* [256] */
    double *block_sum;     /* [256] */
    uint32_t *hist_cnt;    /* [256] */
    double *hist_mass;     /* [256] */
    int32_t *cand_idx;     /* [2048] fast-path candidate indices */
    float *cand_prob;      /* [2048] fast-path candidate unnormalized probs */
    uint32_t *d_meta_u32;  /* [64]: radix/fast-path/spec-verify(1..7)/batch-sample(1..8) meta */
    double *d_meta_f64;    /* [32]: max_val, sum_exp, target_mass, strict_mass, peek/top1 slots */
    int vocab_size;
    void *d_small_slab;    /* single coalesced GPU slab backing small metadata/scratch arrays */
    uint32_t *h_meta_u32;  /* [64] pinned host staging for low-latency D2H sync */
    double *h_meta_f64;    /* [32] pinned host staging for low-latency D2H sync */
} qw_sample_scratch;

#define QW_SAMPLE_MAX_SPEC_VERIFY 8
#define QW_SAMPLE_MAX_BATCH 8
#define QW_SAMPLE_MAX_TOP_LOGPROBS 20
#define QW_SAMPLE_MAX_LOGIT_BIAS 256

typedef struct {
    float temperature;
    float top_p;
    int top_k;
    float min_p;
    float presence_penalty;
    float rand_u;
    int skip;
} qw_sample_batch_params;

int qw_sample_scratch_alloc(qw_sample_scratch *sc, int vocab_size);
void qw_sample_scratch_free(qw_sample_scratch *sc);

/*
 * Full GPU sampler supporting greedy, temperature, min_p, top_k, top_p, presence_penalty.
 * rand_u must be in [0.0f, 1.0f). Writes sampled token ID into *out_token (host).
 * Does NOT modify d_logits.
 */
cudaError_t qw_sample_gpu(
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
);

/*
 * Full GPU sampler with optional constrained-decoding device bitmask `d_allowed_mask`:
 * - d_allowed_mask: ceil(vocab_size / 32) u32 words on device (bit t=1 allowed), or NULL (zero overhead).
 * - Masked tokens receive -INFINITY before argmax / softmax / min_p / top_k / top_p.
 * - Safe fallback to unconstrained raw logits if all bits are masked (no allowed finite token).
 * - Does NOT modify d_logits.
 */
cudaError_t qw_sample_masked_gpu(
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
);

/* Alias matching #91 naming convention; forwards directly to qw_sample_masked_gpu. */
cudaError_t qw_sample_gpu_masked(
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
);

/*
 * Stage 7 speculative sampling helpers:
 * 1. qw_sample_greedy_batch_gpu / qw_sample_greedy_batch_masked_gpu:
 *    Exact greedy argmax for B rows [B, vocab_size] (1 <= B <= 8) in one sync.
 *    When presence_penalty != 0, row b also penalizes extra_ids[0..b-1] (up to 7 prior drafts).
 *    d_allowed_masks: host array [B] of device bitmask ptrs (array or per-row entries may be NULL).
 */
cudaError_t qw_sample_greedy_batch_gpu(
    const float *d_logits_batch,     /* [B, vocab_size] */
    const uint8_t *d_presence,       /* [vocab_size] or NULL */
    const int32_t *extra_ids,        /* host array [B-1] of prior draft tokens, or NULL */
    int B,
    int vocab_size,
    float presence_penalty,
    qw_sample_scratch *sc,
    int32_t *out_tokens,             /* host array [B] */
    cudaStream_t stream
);

cudaError_t qw_sample_greedy_batch_masked_gpu(
    const float *d_logits_batch,
    const uint8_t *d_presence,
    const int32_t *extra_ids,
    const uint32_t *const *d_allowed_masks,
    int B,
    int vocab_size,
    float presence_penalty,
    qw_sample_scratch *sc,
    int32_t *out_tokens,
    cudaStream_t stream
);

/*
 * 1b. qw_sample_greedy_margin_gpu: exact greedy argmax + (top1 - top2) logit margin in 1 pass.
 */
cudaError_t qw_sample_greedy_margin_gpu(
    const float *d_logits,
    const uint8_t *d_presence,
    int vocab_size,
    float presence_penalty,
    qw_sample_scratch *sc,
    int32_t *out_token,
    float *out_margin,
    cudaStream_t stream
);

/*
 * 2. qw_sample_dist_gpu: computes the exact filtered & normalized probability vector d_out_probs[vocab_size]
 *    (matching qw_sample_gpu identically) AND optionally draws one token into *out_token (if non-NULL).
 */
cudaError_t qw_sample_dist_gpu(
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
    float *d_out_probs,              /* [vocab_size] normalized f32 probs (sum == 1) */
    int32_t *out_token,              /* host output or NULL */
    cudaStream_t stream
);

/*
 * 2b. qw_sample_dist_peek_gpu: same as qw_sample_dist_gpu, plus returns in the SAME sync:
 *     - *out_peek_prob: d_out_probs[peek_idx] (if peek_idx >= 0) or d_out_probs[*out_token] (if peek_idx < 0)
 *     - *out_top1_prob: max probability in the filtered & normalized distribution (if non-NULL).
 */
cudaError_t qw_sample_dist_peek_gpu(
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
    float *d_out_probs,
    int32_t *out_token,
    int32_t peek_idx,
    float *out_peek_prob,
    float *out_top1_prob,
    cudaStream_t stream
);

cudaError_t qw_sample_dist_peek_masked_gpu(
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
    float *d_out_probs,
    int32_t *out_token,
    int32_t peek_idx,
    float *out_peek_prob,
    float *out_top1_prob,
    cudaStream_t stream
);

/*
 * 3. qw_sample_residual_gpu: draws a token from norm(max(0, d_p_probs - d_q_probs)) for exact
 *    lossless speculative rejection sampling (falls back to d_p_probs if residual mass == 0).
 */
cudaError_t qw_sample_residual_gpu(
    const float *d_p_probs,          /* [vocab_size] normalized target probs */
    const float *d_q_probs,          /* [vocab_size] normalized draft probs */
    int vocab_size,
    float rand_u,
    qw_sample_scratch *sc,
    int32_t *out_token,              /* host output */
    cudaStream_t stream
);

/*
 * 4. qw_sample_spec_d1_verify_gpu: single-sync fused stochastic D=1 (B=2) speculative verification:
 *    - Row 0 (d_logits0): computes exact normalized target distribution into d_out_p_prob0[vocab_size]
 *      and peeks *out_p_draft0 = d_out_p_prob0[draft0].
 *    - Row 1 (d_logits1, when sample_bonus != 0): draws *out_bonus_token using rand_u_bonus, applying
 *      presence_penalty to both d_presence and draft0 (without mutating or copying d_presence!).
 *    Both rows execute back-to-back on stream with ONE host synchronization.
 */
cudaError_t qw_sample_spec_d1_verify_gpu(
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
);

/*
 * 5. Shortlist draft samplers (compact logits [v_eff] scoring [0..v_short) U [tail_start..vocab_size)):
 *    - Returns REAL vocab token IDs in [0..vocab_size), applying presence_penalty to d_presence + {ex0, ex1}.
 *    - When v_short <= 0 or v_short >= tail_start, operates identically over full [0..vocab_size).
 */
cudaError_t qw_sample_shortlist_greedy_gpu(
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
);

/* Single-sync batched shortlist greedy argmax across 1 <= B <= 4 compact [v_eff] draft rows. */
cudaError_t qw_sample_shortlist_greedy_batch_gpu(
    const float *const *d_logits_short_ptrs,
    const uint8_t *const *d_presence_ptrs,
    const float *presence_penalties,
    int B,
    int v_short,
    int tail_start,
    int vocab_size,
    qw_sample_scratch *sc,
    int32_t *out_tokens,
    cudaStream_t stream
);

cudaError_t qw_sample_shortlist_dist_peek_gpu(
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
    float *d_out_probs_short,        /* [v_eff] compact normalized probs (sum == 1) */
    int32_t *out_token,              /* host output: REAL vocab token ID */
    float *out_peek_prob,            /* host output: Q(out_token) */
    float *out_top1_prob,            /* optional host output: max Q(x) */
    cudaStream_t stream
);

/*
 * 6. Lossless residual samplers for shortlist Q (Q=0 outside shortlist) and one-hot Q(d)=1 (prompt-lookup).
 */
cudaError_t qw_sample_residual_shortlist_gpu(
    const float *d_p_probs,
    const float *d_q_probs_short,
    int vocab_size,
    int v_short,
    int tail_start,
    float rand_u,
    qw_sample_scratch *sc,
    int32_t *out_token,
    cudaStream_t stream
);

cudaError_t qw_sample_residual_onehot_gpu(
    const float *d_p_probs,
    int32_t rejected_tok,
    int vocab_size,
    float rand_u,
    qw_sample_scratch *sc,
    int32_t *out_token,
    cudaStream_t stream
);

/*
 * 7. Fused single-sync B=2..8 (D_eff=1..7) lossless speculative verification kernel.
 *    Supports greedy & stochastic, mixed shortlist-MTP (Q=0 OOV) and one-hot prompt-lookup (Q=1),
 *    up to 7 extra presence-penalized draft tokens, GPU-predicated early skip, inline residual +
 *    bonus draw, exact SplitMix64 RNG consumption count, and optional per-row logit bitmasks.
 */
cudaError_t qw_sample_spec_verify_batch_gpu(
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
);

cudaError_t qw_sample_spec_verify_batch_masked_gpu(
    const float *d_logits_batch,
    const uint8_t *d_presence,
    uint8_t *d_temp_presence,
    const uint32_t *const *d_allowed_masks, /* host array [D_eff+1] of device bitmask ptrs, or NULL */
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
);

/*
 * 8. Single-sync multi-sequence sampler for Continuous Batching (1 <= B <= 4, supports up to 8):
 *    - d_logits_batch: [B, vocab_size] on device.
 *    - d_presence_ptrs: host array [B] of device [vocab_size] byte masks (array or entries may be NULL).
 *    - d_allowed_mask_ptrs: host array [B] of device [ceil(V/32)] bitmasks (array or entries may be NULL).
 *    - params: host array [B] of per-seq sampling params + rand_u + skip flag.
 *    - update_presence != 0: updates d_presence_ptrs[b][tok] = 1 on GPU when !skip && d_presence_ptrs[b] != NULL.
 *    - Writes out_tokens[b] (-1 when params[b].skip != 0) in ONE GPU sync on the fast path.
 */
cudaError_t qw_sample_batch_gpu(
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
);

/*
 * 9. Extended sampling helpers: logit penalties/bias transform, exact GPU log_softmax + top_logprobs,
 *    and saturating uint16_t token frequency counters (0 extra VRAM beyond caller buffers).
 */
cudaError_t qw_sample_transform_logits_gpu(
    const float *d_logits,
    float *d_out_logits,
    const uint8_t *d_presence,      /* [vocab_size] or NULL */
    const uint16_t *d_tok_counts,   /* [vocab_size] or NULL */
    int vocab_size,
    float presence_penalty,         /* 0.0f disables */
    float frequency_penalty,        /* 0.0f disables */
    float repetition_penalty,       /* 1.0f or <= 0.0f disables */
    const int32_t *d_bias_ids,      /* [n_bias] on device or NULL */
    const float *d_bias_vals,       /* [n_bias] on device or NULL */
    int n_bias,                     /* 0 .. QW_SAMPLE_MAX_LOGIT_BIAS */
    cudaStream_t stream
);

cudaError_t qw_sample_logprobs_gpu(
    const float *d_logits,
    const uint32_t *d_allowed_mask, /* optional [ceil(V/32)] bitmask on device, or NULL */
    int vocab_size,
    int32_t chosen_token,
    int top_k_lp,                   /* 0 .. QW_SAMPLE_MAX_TOP_LOGPROBS (20) */
    qw_sample_scratch *sc,
    float *out_chosen_logprob,      /* host output (required) */
    int32_t *out_top_ids,           /* host output [top_k_lp] (optional if top_k_lp == 0) */
    float *out_top_logprobs,        /* host output [top_k_lp] (optional if top_k_lp == 0) */
    int *out_n_top,                 /* host output: actual top count written (optional) */
    cudaStream_t stream
);

cudaError_t qw_inc_tok_count_gpu(
    uint16_t *d_tok_counts,
    int32_t token,
    int vocab_size,
    cudaStream_t stream
);

cudaError_t qw_inc_tok_counts_batch_gpu(
    uint16_t *const *d_tok_counts_ptrs,
    const int32_t *tokens,
    int B,
    int vocab_size,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif

#endif
