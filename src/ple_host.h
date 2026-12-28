#ifndef QWEN_PLE_HOST_H
#define QWEN_PLE_HOST_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QW_PLE_HEADS 16
#define QW_PLE_HEAD_DIM 128
#define QW_PLE_EMBED_DIM 2048
#define QW_PLE_STAGE_SLOTS 2

typedef struct {
    uint64_t d;      /* divisor (>= 1) */
    uint64_t mult;   /* exact Granlund-Montgomery reciprocal ceil(2^(63 + l) / d) for d >= 2 */
    uint32_t shift;  /* l - 1 in [0..62] */
    uint32_t pad;
} qw_ple_div_magic;

typedef struct {
    int64_t eos_token_id;
    int64_t prev[2]; /* prev[0] = t-2, prev[1] = t-1 */
} qw_ple_state;

void qw_ple_init(qw_ple_state *st, int64_t eos_token_id);

/* Precompute exact 63-bit unsigned Granlund-Montgomery reciprocal magic for all 16 PLE head moduli. */
void qw_ple_div_init(const int64_t vocab_sizes[QW_PLE_HEADS], qw_ple_div_magic out[QW_PLE_HEADS]);

/*
 * O(1) advance of qw_ple_state across n_tokens without computing row hashes
 * (enables submitting async chunk c+1 before chunk c finishes hashing/gathering).
 */
void qw_ple_state_advance(qw_ple_state *st, const int32_t *tokens, int n_tokens);

/*
 * Exact port of Qwen4MoeTextNGramEmbedding.forward (modeling_qwen4_moe.py:830-909).
 * Computes 16 table row indices per token and advances st->prev in place.
 * out_rows must hold n_tokens * 16 int64_t entries.
 */
void qw_ple_hash_tokens(
    qw_ple_state *st,
    const int32_t *tokens,
    int n_tokens,
    const int64_t multipliers[3],
    const int64_t vocab_sizes[16],
    const int64_t offsets[16],
    int64_t *out_rows
);

/* Fast division-free variant using precomputed qw_ple_div_magic[16] (bit-exact with qw_ple_hash_tokens). */
void qw_ple_hash_tokens_fast(
    qw_ple_state *st,
    const int32_t *tokens,
    int n_tokens,
    const int64_t multipliers[3],
    const qw_ple_div_magic div_magic[QW_PLE_HEADS],
    const int64_t offsets[QW_PLE_HEADS],
    int64_t *out_rows
);

/*
 * Gathers [n_tokens, 16] rows of 128 FP8-E4M3 bytes from host-mmap'd ple_table into
 * contiguous out_fp8 [n_tokens, 2048]. Returns 0 on success, -1 on out-of-bounds row.
 */
int qw_ple_gather_fp8(
    const uint8_t *ple_table,
    int64_t table_rows,
    const int64_t *rows_16,
    int n_tokens,
    uint8_t *out_fp8
);

/*
 * Persistent multi-threaded async host PLE FP8 gather + embed staging (double-buffered).
 * Pure C11 + pthreads (zero CUDA dependency); caller owns the 2 pinned staging slot buffers.
 */
typedef struct qw_ple_async qw_ple_async;

typedef struct {
    const int32_t *tokens;           /* [n_tokens] caller-owned until wait() returns */
    int n_tokens;                    /* 1..max_chunk */
    qw_ple_state ple_state_in;       /* PLE n-gram state at start of this chunk */
    /* Optional multimodal vision embed substitution (NULL / 0 for text-only). */
    const uint16_t *vis_embeds;      /* [n_vis_avail, 2048] bf16 on host, or NULL */
    int n_vis_avail;
    int vis_cursor_in;               /* index into vis_embeds at start of this chunk */
    int32_t img_tok_id;              /* image placeholder token ID */
    /* Optional 3D M-RoPE positions (NULL for 1D). */
    const int32_t *pos3d;            /* [n_tokens, 3] i32 on host, or NULL */
} qw_ple_stage_req;

typedef struct {
    int status;                      /* 0 = ok, -1 = error (OOB token / PLE row / vis_cursor) */
    int n_tokens;
    qw_ple_state ple_state_out;      /* advanced PLE state after this chunk */
    int vis_cursor_out;              /* advanced vision cursor after this chunk */
    uint16_t *h_embed;               /* pinned [max_chunk, 2048] bf16 (resolved text+vision embeds) */
    uint8_t *h_ple_fp8;              /* pinned [max_chunk, 2048] fp8 */
    int32_t *h_pos3d;                /* pinned [max_chunk, 3] i32 (populated if has_pos3d != 0) */
    int has_pos3d;
} qw_ple_stage_buf;

qw_ple_async *qw_ple_async_create(
    const uint16_t *host_embed_tokens,
    int vocab_size,
    const uint8_t *host_ple_table,
    int64_t ple_table_rows,
    const int64_t multipliers[3],
    const int64_t vocab_sizes[16],
    const int64_t offsets[16],
    int max_chunk,
    uint16_t *h_embed_slots[QW_PLE_STAGE_SLOTS],
    uint8_t *h_ple_fp8_slots[QW_PLE_STAGE_SLOTS],
    int32_t *h_pos3d_slots[QW_PLE_STAGE_SLOTS]   /* may be NULL or contain NULL entries */
);

void qw_ple_async_destroy(qw_ple_async *pa);

/* Submit async staging of a chunk into slot_idx (0 or 1). Non-blocking; returns 0 on submit, -1 on error. */
int qw_ple_async_submit(qw_ple_async *pa, int slot_idx, const qw_ple_stage_req *req);

/* Block until slot_idx finishes staging and return its buffer (or NULL on invalid slot). */
const qw_ple_stage_buf *qw_ple_async_wait(qw_ple_async *pa, int slot_idx);

/* Drain all in-flight staging slots (safe before cancel/rollback/shutdown). */
void qw_ple_async_drain(qw_ple_async *pa);

#ifdef __cplusplus
}
#endif

#endif
