#ifndef QWEN_H
#define QWEN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    QW_KV_BF16 = 0,
    QW_KV_INT8 = 1,
};

#define QW_ERR_CANCELLED (-2)
#define QW_MAX_SLOTS 8
#define QW_MAX_BATCH 4
#define QW_SPEC_MAX_OUT 8

typedef struct qw_engine qw_engine;

typedef struct {
    int max_context;
    int kv_dtype;
    int use_mtp;
    size_t vram_reserve_bytes;
} qw_options;

typedef struct {
    float temperature;
    float top_p;
    int top_k;
    float min_p;
    float presence_penalty;
    uint64_t seed;
} qw_sampling;

#define QW_MAX_TOP_LOGPROBS 20
#define QW_MAX_LOGIT_BIAS 256

typedef struct {
    int32_t token_id;
    float logprob;
} qw_logprob_entry;

typedef struct {
    int32_t token_id;
    float logprob;
    int n_top;
    qw_logprob_entry top[QW_MAX_TOP_LOGPROBS];
} qw_token_logprobs;

typedef struct {
    float frequency_penalty;     /* 0.0f disables */
    float repetition_penalty;    /* 1.0f or <=0.0f disables */
    const int32_t *bias_ids;     /* host array [n_bias] */
    const float *bias_vals;      /* host array [n_bias] */
    int n_bias;                  /* 0 .. QW_MAX_LOGIT_BIAS */
} qw_sampling_ext;

const char *qw_version(void);
qw_engine *qw_open(const char *weights_dir, const qw_options *opt);
void qw_close(qw_engine *e);
int qw_prefill(qw_engine *e, const int32_t *tokens, int n);
/* Cancellable prefill: checks *cancel_flag between chunks, rolls back cleanly and returns QW_ERR_CANCELLED (-2). */
int qw_prefill_cancellable(
    qw_engine *e,
    const int32_t *tokens,
    int n,
    const volatile int *cancel_flag
);
int qw_decode(qw_engine *e, int32_t token);
int qw_logits(qw_engine *e, float *out, int n_vocab);
int qw_sample(qw_engine *e, const qw_sampling *s, int32_t *token);
/* Sample with optional host logit bitmask: ceil(vocab/32) u32 words, bit t=1 allowed, NULL = unconstrained. */
int qw_sample_masked(
    qw_engine *e,
    const qw_sampling *s,
    const uint32_t *allowed_mask,
    int32_t *token
);
/* Cached-mask overload: mask_id==0 always uploads; non-zero skips H2D when cached on device. */
int qw_sample_masked_cached(
    qw_engine *e,
    const qw_sampling *s,
    const uint32_t *allowed_mask,
    uint64_t mask_id,
    int32_t *token
);
/* Extended sampler with optional frequency/repetition penalties, logit_bias, and exact GPU logprobs. */
int qw_sample_ext_cached(
    qw_engine *e,
    const qw_sampling *s,
    const qw_sampling_ext *ext,
    const uint32_t *allowed_mask,
    uint64_t mask_id,
    int top_logprobs,
    int32_t *token,
    qw_token_logprobs *out_lp
);
/* Compute exact GPU logprobs + top_logprobs on seq_id's current valid logits (0..QW_MAX_TOP_LOGPROBS). */
int qw_compute_logprobs(
    qw_engine *e,
    int seq_id,
    const uint32_t *allowed_mask,
    uint64_t mask_id,
    int32_t chosen_token,
    int top_logprobs,
    qw_token_logprobs *out_lp
);
int qw_truncate(qw_engine *e, int n_tokens);
int qw_set_dump_dir(qw_engine *e, const char *dir);

/* Session & telemetry helpers (ctypes-friendly). */
int qw_vocab_size(const qw_engine *e);
int qw_pos(const qw_engine *e);
int qw_history(const qw_engine *e, int32_t *out, int max_n);
int qw_save_snapshot(qw_engine *e);
/* Clears per-token presence mask and resets per-request RNG seeding state. */
int qw_reset_presence(qw_engine *e);
int qw_mem_info(
    const qw_engine *e,
    size_t *vram_used,
    size_t *vram_total,
    size_t *host_rss,
    int *n_snapshots
);

/*
 * Stage 7 MTP + Prompt-Lookup speculative decode step:
 *   Given the already-sampled token `base_token` (predicted from current logits at `pos`),
 *   drafts up to D speculative continuations (MTP D in 1..3 or Prompt-Lookup up to 7),
 *   verifies all B = 1 + D tokens (B <= QW_SPEC_MAX_OUT = 8) in one bit-exact batched trunk pass,
 *   commits accepted state, and returns 1 <= *out_n_tokens <= min(max_new, QW_SPEC_MAX_OUT)
 *   newly verified continuation tokens in out_tokens[0 .. *out_n_tokens - 1].
 *   Stops early if a stop token in stop_ids[0..n_stop_ids-1] is verified (without committing the stop token).
 *   When use_mtp == 0, runs a normal single-token qw_decode(base_token) + qw_sample (out_n_tokens = 1).
 */
int qw_spec_step(
    qw_engine *e,
    int32_t base_token,
    const qw_sampling *s,
    int max_new,
    const int32_t *stop_ids,
    int n_stop_ids,
    int32_t *out_tokens,
    int *out_n_tokens,
    int *out_drafted,
    int *out_accepted
);

/*
 * Dynamic speculative logit-mask callback for qw_spec_step_masked:
 *   Invoked on host WHILE GPU verify_graph[1 + n_draft] executes asynchronously.
 *   Fills out_masks[0..n_draft] (host ptr to ceil(vocab/32) u32 words, or NULL if unconstrained/unreachable)
 *   and out_mask_ids[0..n_draft] (0 = always upload; non-zero = cache key to dedupe / skip H2D).
 *   Returns 0 on success, non-zero to abort step.
 */
typedef int (*qw_spec_mask_cb)(
    void *ctx,
    const int32_t *draft_tokens,
    int n_draft,
    const uint32_t **out_masks,
    uint64_t *out_mask_ids
);

/*
 * Lossless masked MTP + Prompt-Lookup speculative decode step:
 *   - static_mask != NULL && mask_cb == NULL: applies uniform static_mask to all rows (cached by static_mask_id).
 *   - mask_cb != NULL: invokes mask_cb overlapped behind GPU verify_graph for per-row grammar masks
 *     (optional static_mask may be passed as read-only row-0 hint for lossless Phase-A pruning).
 *   - When MTP is disabled or falls back to B=1, still enforces row-0 mask via masked sampler.
 */
int qw_spec_step_masked(
    qw_engine *e,
    int32_t base_token,
    const qw_sampling *s,
    int max_new,
    const int32_t *stop_ids,
    int n_stop_ids,
    const uint32_t *static_mask,
    uint64_t static_mask_id,
    qw_spec_mask_cb mask_cb,
    void *mask_ctx,
    int32_t *out_tokens,
    int *out_n_tokens,
    int *out_drafted,
    int *out_accepted
);

/* Configure number of MTP speculative draft steps D in [1..3] (default 1, fixed D). */
int qw_set_mtp_draft_steps(qw_engine *e, int n_draft_steps);
/* Configure confidence-adaptive MTP drafting: drafts step j>=1 only when prior top-1 confidence >= min_top1_prob
 * (0 disables; automatically caps D to 1 at pos >= 131072 when min_top1_prob > 0). */
int qw_set_mtp_adaptive(qw_engine *e, int max_draft_steps, float min_top1_prob);

/* Lossless speculative decoding telemetry (cumulative since qw_open or last qw_reset_spec_stats). */
typedef struct {
    uint64_t spec_steps;        /* total qw_spec_step calls that ran speculative verification */
    uint64_t mtp_drafted;       /* draft tokens proposed by MTP */
    uint64_t mtp_accepted;      /* MTP draft tokens accepted by trunk verify */
    uint64_t lookup_drafted;    /* draft tokens proposed by prompt-lookup (full-skip + hybrid ext) */
    uint64_t lookup_accepted;   /* prompt-lookup draft tokens accepted by trunk verify */
    uint64_t lookup_full_hits;  /* steps where prompt-lookup skipped MTP draft completely */
    uint64_t lookup_ext_hits;   /* steps where prompt-lookup extended MTP draft_0 for free */
} qw_spec_stats;

int qw_get_spec_stats(const qw_engine *e, qw_spec_stats *out);
int qw_reset_spec_stats(qw_engine *e);
/* Enable/disable lossless prompt-lookup speculative decoding (enabled=1 by default; env QWEN_PROMPT_LOOKUP=0|1). */
int qw_set_prompt_lookup(qw_engine *e, int enable);
/* Configure shortlist vocab size V_short for NVFP4 MTP draft lm_head (0 = full vocab; >0 scores [0..V_short) + specials). */
int qw_set_mtp_shortlist(qw_engine *e, int v_short);

/* Stage 8 Vision / Multimodal API (zero permanent weight VRAM; double-buffered PCIe ViT + 3D M-RoPE). */
int qw_enable_vision(qw_engine *e, const char *weights_dir);
int qw_vision_enabled(const qw_engine *e);
int qw_rope_delta(const qw_engine *e);
/* Highest restorable snapshot position <= pos (0 if none; respects MTP & exact-hit final_hidden rules). */
int qw_snapshot_pos_le(const qw_engine *e, int pos);

/* Dynamic N-Slot RAM-Budgeted Warm Prefix Cache API (QW_KV_INT8; up to QW_MAX_SLOTS=8, 0 extra VRAM). */
int qw_slot_count(const qw_engine *e);
int qw_slot_active(const qw_engine *e);
int qw_slot_pos(const qw_engine *e, int slot_id);
int qw_slot_history(const qw_engine *e, int slot_id, int32_t *out, int max_n);
int qw_slot_prefix_match(const qw_engine *e, int slot_id, const int32_t *tokens, int n);
int qw_slot_snapshot_pos_le(const qw_engine *e, int slot_id, int pos);
int qw_slot_switch(qw_engine *e, int slot_id);
int qw_slot_clear(qw_engine *e, int slot_id);
/* Configure host-RAM byte budget shared by parked prefix-cache slots (default 16 GiB / env QWEN_SLOT_RAM_MIB). */
int qw_slot_set_ram_budget(qw_engine *e, size_t max_bytes);
/* Query current parked prefix-cache host-RAM usage & budget (lock-free safe for /v1/memory). */
int qw_slot_ram_info(const qw_engine *e, size_t *used_bytes, size_t *budget_bytes);
/* Query detailed per-slot metadata (all output pointers optional). */
int qw_slot_info(
    const qw_engine *e,
    int slot_id,
    int *out_occupied,
    int *out_pos,
    int *out_is_active,
    uint64_t *out_lru,
    size_t *out_ram_bytes
);

/* SGLang-inspired Copy-on-Write Radix Prefix Cache API (QW_KV_INT8, 0 extra VRAM). */
int qw_radix_stats(
    const qw_engine *e,
    int *out_nodes,
    int *out_cached_blocks,
    int *out_shared_blocks,
    uint64_t *out_hits,
    uint64_t *out_hit_tokens
);
int qw_radix_clear(qw_engine *e);
/* Pure-CPU lookup of deepest valid cached radix prefix length <= n matching tokens[0..n-1] (0 if none). */
int qw_radix_match_len(const qw_engine *e, const int32_t *tokens, int n);
/* Retain an active batch seq_id's current prefix + recurrent checkpoint in the CoW Radix Cache. */
int qw_batch_radix_insert(qw_engine *e, int seq_id);
/* Zero-copy fork deepest cached radix prefix matching tokens[0..n-1] into empty batch seq_id. Returns match_pos >= 0 or -1. */
int qw_batch_load_radix_prefix(qw_engine *e, int seq_id, const int32_t *tokens, int n);
/* Query physical KV block mapped at logical block lb for batch seq_id (-1 if unmapped). */
int32_t qw_batch_seq_phys_block(const qw_engine *e, int seq_id, int lb);
/* Query physical KV block pool usage (all output pointers optional). */
int qw_kv_pool_stats(const qw_engine *e, int *out_phys_used, int *out_phys_shared, int *out_max_blocks);

int qw_encode_image(
    qw_engine *e,
    const uint16_t *patches_bf16,   /* [grid_h * grid_w, 1536] bf16 on host (spatial-merge-block order) */
    int grid_h,
    int grid_w,
    uint16_t *out_embeds_bf16       /* [(grid_h * grid_w) / 4, 2048] bf16 on host */
);
int qw_prefill_multimodal(
    qw_engine *e,
    const int32_t *tokens,          /* [n] token IDs (with image_token_id at vision slots) */
    int n,
    const uint16_t *vis_embeds,     /* [n_vis_tokens, 2048] bf16 on host (or NULL if n_vis_tokens == 0) */
    int n_vis_tokens,
    const int32_t *pos3d,           /* [n, 3] (t, h, w) int32 M-RoPE positions on host (or NULL for 1D) */
    int next_rope_delta             /* scalar delta for subsequent 1D tokens: max_pos + 1 - (start_pos + n) */
);
int qw_prefill_multimodal_cancellable(
    qw_engine *e,
    const int32_t *tokens,
    int n,
    const uint16_t *vis_embeds,
    int n_vis_tokens,
    const int32_t *pos3d,
    int next_rope_delta,
    const volatile int *cancel_flag
);

/*
 * Continuous Batching API (up to QW_MAX_BATCH=4 concurrent active sequences on QW_KV_INT8):
 * - seq_id=0 aliases the primary B=1 GPU state & allocates physical KV blocks upward from 0
 *   while seq_id=1..3 allocate downward from hot_blocks-1, preserving zero-copy B=1 <-> B=2..4
 *   transitions and full 100% sequence isolation over the unified 1M INT8 KV + indexer pool.
 */
typedef struct {
    int seq_id;                    /* active seq_id in [0 .. QW_MAX_BATCH - 1] */
    int32_t token;                 /* input token to feed at seq's current pos */
    qw_sampling sampling;          /* per-seq sampling params (ignored when skip_sample != 0) */
    const uint32_t *allowed_mask;  /* optional host bitmask [ceil(vocab/32)] u32; NULL = unconstrained */
    int skip_sample;               /* 0 = sample next token into out_tokens[i]; 1 = feed token only (out_tokens[i] = -1) */
} qw_batch_step_item;

/* Maximum concurrent active batch sequences (4 for QW_KV_INT8, 1 for QW_KV_BF16). */
int qw_batch_max(const qw_engine *e);
/* Count of currently active batch sequences (0..qw_batch_max). Lock-free safe for /v1/memory. */
int qw_batch_active_count(const qw_engine *e);
/* Zero-copy promote the currently live B=1 engine state (active_slot) into batch seq_id=0. Returns 0 or -1. */
int qw_batch_adopt_active(qw_engine *e);
/* Allocate an empty active batch sequence slot. Returns seq_id in [0..qw_batch_max-1], or -1 if full. */
int qw_batch_alloc_seq(qw_engine *e);
/* Release an active batch sequence and its physical KV blocks. */
int qw_batch_free_seq(qw_engine *e, int seq_id);

/* Per-sequence state queries & fast-path transitions. */
int qw_batch_seq_pos(const qw_engine *e, int seq_id);
int qw_batch_seq_rope_delta(const qw_engine *e, int seq_id);
int qw_batch_seq_reset_presence(qw_engine *e, int seq_id);
int qw_batch_seq_logits(qw_engine *e, int seq_id, float *out, int n_vocab);
/* Returns 1 iff seq_id==0 is the sole active seq, identity-mapped, and MTP-aligned (ready for B=1 qw_spec_step). */
int qw_batch_can_use_b1_fast(const qw_engine *e, int seq_id);
/* Release batch-mode bookkeeping on seq_id==0 to resume B=1 fast path (requires qw_batch_can_use_b1_fast == 1). */
int qw_batch_release_to_b1_fast(qw_engine *e);
/*
 * Promote a lone surviving batch sequence (batch_active_cnt == 1, any seq_id in 0..max_batch-1) back to
 * the B=1 MTP fast path. Zero-copy when seq_id==0 && can_use_b1_fast; otherwise migrates via slot_id while
 * preserving d_presence & RNG state (returns -1 non-destructively if incompatible or outside RAM budget).
 */
int qw_batch_promote_seq_to_b1_fast(qw_engine *e, int seq_id, int slot_id);

/*
 * Warm-start an empty batch seq_id from a parked prefix-cache slot at the highest valid restorable
 * position <= max_pos (pass INT_MAX for full slot pos) without disturbing any other active seq.
 * Returns restored token count >= 0 on success, or -1 on error.
 */
int qw_batch_load_slot(qw_engine *e, int seq_id, int slot_id, int max_pos);
/* Park an active batch seq_id's full state into prefix-cache slot `slot_id` under the host-RAM budget. */
int qw_batch_save_to_slot(qw_engine *e, int seq_id, int slot_id);

/* Interleaved chunked prefill (1 <= n <= 1024) for one active sequence, cancellable between calls. */
int qw_batch_prefill_chunk(
    qw_engine *e,
    int seq_id,
    const int32_t *tokens,
    int n,
    int compute_logits,
    const volatile int *cancel_flag
);
int qw_batch_prefill_multimodal_chunk(
    qw_engine *e,
    int seq_id,
    const int32_t *tokens,
    int n,
    const uint16_t *vis_embeds,
    int n_vis_tokens,
    const int32_t *pos3d,
    int update_rope_delta,
    int next_rope_delta,
    int compute_logits,
    const volatile int *cancel_flag
);

/* Sample 1 token from seq_id's current valid logits (e.g. after final prefill chunk or force_tokens). */
int qw_batch_sample_seq(
    qw_engine *e,
    int seq_id,
    const qw_sampling *s,
    const uint32_t *allowed_mask,
    int32_t *out_token
);
int qw_batch_sample_seq_cached(
    qw_engine *e,
    int seq_id,
    const qw_sampling *s,
    const uint32_t *allowed_mask,
    uint64_t mask_id,
    int32_t *out_token
);
int qw_batch_sample_seq_ext_cached(
    qw_engine *e,
    int seq_id,
    const qw_sampling *s,
    const qw_sampling_ext *ext,
    const uint32_t *allowed_mask,
    uint64_t mask_id,
    int top_logprobs,
    int32_t *out_token,
    qw_token_logprobs *out_lp
);

/* Force/inject n_tokens (>=1) into seq_id (e.g. </think>\n on thinking-budget hit) and compute valid logits. */
int qw_batch_force_tokens(
    qw_engine *e,
    int seq_id,
    const int32_t *tokens,
    int n_tokens
);

/*
 * Run ONE shared dense+MoE trunk pass + per-seq GDN/PLE/paged-QSA + single-sync batched sampling
 * for n_items in [1 .. QW_MAX_BATCH] active sequences simultaneously.
 */
int qw_batch_decode_step(
    qw_engine *e,
    const qw_batch_step_item *items,
    int n_items,
    int32_t *out_tokens
);
int qw_batch_decode_step_cached(
    qw_engine *e,
    const qw_batch_step_item *items,
    const uint64_t *mask_ids,
    int n_items,
    int32_t *out_tokens
);

/* Per-sequence item for batched speculative decode (B=1..4 active sequences, D=1 draft/seq -> M <= 8 verify). */
typedef struct {
    int seq_id;                    /* active seq_id in [0 .. QW_MAX_BATCH - 1] */
    int32_t token;                 /* verified input token to feed at seq's current pos */
    int max_new;                   /* max tokens to emit for this seq on this step (1 = no draft, >=2 = allow D=1 spec) */
    qw_sampling sampling;          /* per-seq sampling params */
    const uint32_t *mask_row0;     /* optional host bitmask at seq's current state (row 0); NULL = unconstrained */
    uint64_t mask_id_row0;         /* optional cache ID for mask_row0 (0 = uncached) */
} qw_batch_spec_item;

/* Optional callback invoked on host while GPU verify runs to supply row-1 grammar masks for drafted tokens. */
typedef int (*qw_batch_spec_mask_cb)(
    void *ctx,
    int n_items,
    const int32_t *draft_tokens,   /* [n_items]: draft token for item b, or -1 if item b did not draft */
    const uint32_t **out_masks_r1, /* [n_items]: fill with row-1 host bitmask ptr for item b (or NULL) */
    uint64_t *out_mask_ids_r1      /* [n_items]: fill with row-1 mask cache ID for item b (or 0) */
);

/*
 * Lossless Batched Speculative Decode Step for n_items in [1 .. QW_MAX_BATCH]:
 *   - Drafts up to 1 continuation token per eligible sequence (fast backward suffix prompt-lookup + batched MTP D=1),
 *   - Verifies all M <= 2*n_items <= 8 tokens in one batched trunk pass,
 *   - Performs exact greedy or rejection-sampled stochastic verification (with row-0 & row-1 grammar masks + stop_ids),
 *   - Commits 1 or 2 tokens per sequence and writes emitted tokens into out_tokens[b * 2 + 0 .. out_counts[b] - 1].
 */
int qw_batch_spec_step_cached(
    qw_engine *e,
    const qw_batch_spec_item *items,
    int n_items,
    const int32_t *stop_ids,
    int n_stop_ids,
    qw_batch_spec_mask_cb mask_cb,
    void *mask_ctx,
    int32_t *out_tokens,
    int *out_counts
);

#ifdef __cplusplus
}
#endif

#endif
