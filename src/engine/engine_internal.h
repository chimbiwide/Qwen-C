#ifndef QWEN_ENGINE_PRIVATE_H
#define QWEN_ENGINE_PRIVATE_H

#include "../engine_internal.h"
#include "kv_tiered.h"
#include "prompt_lookup.h"
#include "kernels/batch_decode.h"
#include "kernels/mtp_fast.h"
#include "kernels/vision.h"

#include <cuda_runtime.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#if defined(__GNUC__) || defined(__clang__)
#define QW_INTERNAL __attribute__((visibility("hidden")))
#else
#define QW_INTERNAL
#endif

#define QW_DEFAULT_SLOT_RAM_BYTES ((size_t)16ULL << 30)
#define QW_MTP_MAX_SELF_DRAFT 3
#define QW_RADIX_MAX_NODES 128
#define QW_RADIX_POOL_CAP (QW_RADIX_MAX_NODES + 1)
#define QW_RADIX_MIN_TOKENS 16

typedef struct {
    int in_use;
    int parent;             /* parent pool index (-1 for virtual root 0) */
    int first_child;        /* first child pool index (-1 if leaf) */
    int next_sibling;       /* next sibling pool index (-1 if last) */
    int n_children;
    int depth;              /* total tokens from root to this node */
    int edge_len;           /* tokens along edge from parent -> this node */
    int32_t *edge_tokens;   /* [edge_len] */
    int full_start;         /* == parent->depth / 4 */
    int n_full_blks;        /* == (depth / 4) - (parent->depth / 4) */
    int32_t *full_phys_blks;/* [n_full_blks] physical blocks retained by this edge */
    int32_t tail_pb;        /* partial tail block for depth % 4 != 0 when has_state, or -1 */
    int has_state;          /* 1 if state holds a valid GDN+PLE+tail recurrent checkpoint */
    qw_snapshot state;      /* recurrent state at depth */
    uint64_t lru_clock;
    size_t ram_bytes;
} qw_radix_node;

typedef struct {
    qw_radix_node nodes[QW_RADIX_POOL_CAP];
    int n_nodes;            /* count of in-use non-root nodes */
    int cached_blocks;      /* sum of n_full_blks + (tail_pb >= 0) across in-use non-root nodes */
    size_t ram_bytes;       /* host RAM footprint of radix nodes */
    uint64_t lru_clock;
    uint64_t hits;
    uint64_t hit_tokens;
} qw_radix_cache;

typedef struct {
    int occupied;               /* 1 when parked session is valid (pos > 0) */
    int pos;                    /* parked token count */
    uint64_t lru_stamp;         /* monotonic LRU clock (higher = more recent) */
    size_t ram_bytes;           /* cached host RAM footprint of this parked slot */
    int32_t *token_history;     /* [token_cap] host copy of parked tokens */
    int token_cap;
    qw_snapshot active_state;   /* GDN/conv/PLE/QSA/MTP/final_hidden/rope_delta at pos */
    qw_kv_snapshot kv_snap;     /* INT8 KV blocks + pooled_k + tail_buf at pos */
    qw_snapshot_pool snapshots; /* parked session's snapshot pool (borrows e->snapshots.stage) */
} qw_parked_slot;

typedef struct {
    int active;                 /* 1 when allocated/in-use in batch mode */
    int pos;                    /* current logical token count */
    int rope_delta;             /* scalar M-RoPE delta */
    int has_vision;             /* 1 if vision embeddings were injected (skip text-keyed radix cache) */
    int logits_valid;           /* 1 when logits buffer holds valid logits at pos */
    int is_identity;            /* 1 iff blk_table[lb]==lb and canonical hot slots (for seq 0 B=1 fast path) */
    int mtp_kv_pos;             /* committed MTP KV tokens (invariant: max(0, pos-1) when mtp.enabled) */
    int blk_table_synced_blks;  /* logical blocks already uploaded to kv_i8.blk_tables_dev[seq_id] */
    int32_t *token_history;     /* [max_context] host (seq 0 aliases e->token_history) */
    qw_ple_state ple_host_state;
    uint64_t rng_state;
    uint64_t rng_seed_tag;
    int rng_seeded;

    /* GPU state pointers (seq 0 aliases engine primary state -> 0 extra VRAM for seq 0!) */
    uint16_t *ple_conv_state;                       /* [8192, 9] bf16 */
    float *gdn_states[QW_NUM_GDN_LAYERS];           /* [32, 128, 128] f32 */
    uint16_t *gdn_conv_states[QW_NUM_GDN_LAYERS];   /* [8192, 3] bf16 */
    uint16_t *qsa_tail[QW_KV_MAX_QSA_LAYERS];       /* [4, 128] bf16 */
    int32_t *d_qsa_tail_pos3d;                      /* [QW_KV_MAX_QSA_LAYERS, 3] i32 */
    uint16_t *last_res_hc;                          /* [8192] bf16 (when mtp.enabled) */
    uint16_t *final_hidden;                         /* [2048] bf16 */
    float *logits;                                  /* [vocab_size] f32 */
    float *live_logits;                             /* lazy live logits ptr (logits or batch.logits_work[b]) */
    uint8_t *d_presence;                            /* [vocab_size] u8 */
    uint16_t *d_tok_counts;                         /* [vocab_size] u16 */
} qw_batch_seq;

typedef struct {
    uint8_t *h_slab;                                /* coalesced pinned host slab */
    uint8_t *slab;                                  /* coalesced GPU slab for batch & seq[1..3] states */
    uint16_t *h_embed;                              /* [QW_MAX_BATCH, 2048] pinned */
    uint8_t *h_ple_fp8;                             /* [QW_MAX_BATCH, 2048] pinned */
    qw_batch_step_desc *h_desc;                     /* [1] pinned */
    qw_batch_spec_desc *h_spec_desc;                /* [1] pinned host (0 extra VRAM) */
    uint16_t *d_embed;                              /* [QW_MAX_BATCH, 2048] device */
    qw_batch_step_desc *d_desc;                     /* [1] device */
    uint16_t *d_prev_res_hc;                        /* [QW_MAX_BATCH, 8192] device */
    float *logits_work;                             /* [QW_MAX_BATCH, vocab_size] (aliases mtp.verify_logits if mtp) */
    int owns_logits_work;
    float *extra_seq_logits;                        /* [QW_MAX_BATCH - 1, vocab_size] for seq[1..3].logits */
    cudaGraphExec_t graph_l0[QW_MAX_BATCH + 1];     /* split L0 graphs overlapped with host PLE gather */
    cudaGraphExec_t graph_l1_39[QW_MAX_BATCH + 1];  /* split L1..39 + MTP KV graphs */
    cudaGraphExec_t mtp_draft_graph[QW_MAX_BATCH + 1];          /* batched MTP D=1 draft graphs (B=1..4) */
    cudaGraphExec_t spec_graph_l0[QW_MTP_MAX_VERIFY + 1];       /* split L0 batched spec verify graphs (M=1..8) */
    cudaGraphExec_t spec_graph_l1_39[QW_MTP_MAX_VERIFY + 1];    /* split L1..39 batched spec verify graphs (M=1..8) */
} qw_batch_state;

typedef struct {
    int enabled;
    int draft_steps;            /* D in [1..QW_MTP_MAX_VERIFY-1] */
    float adaptive_prob;        /* 0.0f = fixed D; (0..1) = draft j>=1 only if prev top1 conf >= adaptive_prob */
    int shortlist_v;            /* 0 = full vocab; >0 = shortlist [0..shortlist_v) U [shortlist_tail_start..V) */
    int shortlist_tail_start;   /* 248044 for Qwen4 specials (or vocab_size) */
    int kv_pos;                 /* committed MTP KV tokens (invariant: kv_pos == max(0, pos - 1)) */
    uint8_t *h_slab;            /* coalesced pinned host slab for MTP staging */
    uint8_t *slab;              /* coalesced GPU slab for MTP buffers */
    uint16_t *h_embed_batch;    /* [QW_MTP_MAX_VERIFY, 2048] pinned */
    uint8_t *h_ple_batch;       /* [QW_MTP_MAX_VERIFY, 2048] pinned */
    int *h_pos_vec;             /* [QW_MTP_MAX_VERIFY] pinned */
    int *h_mtp_pos;             /* [1] pinned */
    uint16_t *d_embed_batch;    /* [QW_MTP_MAX_VERIFY, 2048] */
    uint16_t *d_mtp_embed;      /* [2048] */
    int *d_pos_vec;             /* [QW_MTP_MAX_VERIFY] */
    int *d_mtp_pos;             /* [1] */
    uint16_t *last_res_hc;      /* [8192] last verified trunk res_hc */
    uint16_t *draft_in_hc;      /* [8192] MTP draft graph input prev_res_hc */
    uint16_t *draft_out_hc;     /* [8192] MTP draft graph output res_hc (for self-speculation) */
    uint16_t *verify_res_hc;    /* [QW_MTP_MAX_VERIFY, 8192] */
    float *verify_logits;       /* [QW_MTP_MAX_VERIFY, vocab_size] */
    float *draft_logits;        /* [vocab_size] */
    float *q_probs;             /* [QW_MTP_MAX_VERIFY - 1, vocab_size] */
    float *p_prob;              /* [vocab_size] */
    uint16_t *spec_gdn_qkv_in;  /* [30, QW_MTP_MAX_VERIFY - 1, 8192] */
    uint16_t *spec_gdn_qkv_conv;/* [30, QW_MTP_MAX_VERIFY - 1, 8192] */
    uint16_t *spec_gdn_a;       /* [30, QW_MTP_MAX_VERIFY - 1, 32] */
    uint16_t *spec_gdn_b;       /* [30, QW_MTP_MAX_VERIFY - 1, 32] */
    uint16_t *spec_ple_norm_conv;/* [QW_MTP_MAX_VERIFY - 1, 8192] */
    uint16_t *qsa_tail_bak;     /* [QW_KV_MAX_QSA_LAYERS, 4, 128] */
    uint16_t *qsa_idxk_bak;     /* [QW_KV_MAX_QSA_LAYERS, QW_MTP_MAX_VERIFY, 128] */
    int32_t *qsa_tail_pos3d_bak;/* [QW_KV_MAX_QSA_LAYERS, 3] */
    int gdn_bank;               /* active GDN bank in {0, 1} during speculative decode (0 outside spec!) */
    float *gdn_states_alt[QW_NUM_GDN_LAYERS];         /* [32, 128, 128] f32 alt bank (+60 MiB in mtp.slab) */
    uint16_t *gdn_conv_states_alt[QW_NUM_GDN_LAYERS]; /* [8192, 3] bf16 alt bank (+1.41 MiB in mtp.slab) */
    float **d_gdn_state_ptrs[2];    /* [2][30] device ptr tables for bank 0 & bank 1 */
    uint16_t **d_gdn_conv_ptrs[2];  /* [2][30] device ptr tables for bank 0 & bank 1 */
    const uint16_t **d_gdn_alog_ptrs; /* [30] */
    const uint16_t **d_gdn_dt_ptrs;   /* [30] */
    uint16_t **d_qsa_tail_ptrs; /* [QW_KV_MAX_QSA_LAYERS] */
    uint8_t *d_temp_presence;   /* [vocab_size] */
    cudaGraphExec_t mtp_draft_graph;
    cudaGraphExec_t verify_graph_l0[2][QW_MTP_MAX_VERIFY + 1];
    cudaGraphExec_t verify_graph_l1_39[2][QW_MTP_MAX_VERIFY + 1];
    cudaGraphExec_t commit_graph[2][QW_MTP_MAX_VERIFY];
    cudaGraphExec_t commit_graph_full[2][QW_MTP_MAX_VERIFY];
    cudaGraphExec_t commit_graph_flip[QW_MTP_MAX_VERIFY];
    cudaGraphExec_t commit_graph_full_flip[QW_MTP_MAX_VERIFY];
} qw_mtp_state;

struct qw_engine {
    qw_weights *w;
    qw_options opt;
    int max_context;
    int max_blocks;
    _Atomic int pos;
    int logits_valid;
    float *live_logits;                             /* lazy live logits ptr (sc.logits or mtp.verify_logits[k]) */
    int batch_pf_slot;                              /* double-buffered stage slot for qw_batch_prefill_multimodal_chunk */

    /* Session token history & host-RAM GDN/PLE/QSA snapshots */
    int32_t *token_history;
    qw_prompt_lookup lookup;
    int prompt_lookup_enabled;
    int prompt_lookup_3gram_max_k;
    int lookup_streak;
    qw_spec_stats spec_stats;
    qw_snapshot_pool snapshots;

    /* Dynamic N-Slot RAM-Budgeted Prefix Cache (up to QW_MAX_SLOTS=8 for QW_KV_INT8; 0 extra VRAM) */
    int n_slots;
    int active_slot;
    int slot_max_tokens;
    _Atomic size_t slot_ram_budget;
    _Atomic size_t slot_ram_used;
    uint64_t slot_lru_clock;
    qw_parked_slot slots[QW_MAX_SLOTS];

    /* Host pinned staging buffers (double-buffered for async overlapped PLE gather!) */
    qw_ple_state ple_host_state;
    int64_t *h_ple_rows;                            /* [QW_PREFILL_CHUNK * QW_PLE_HEADS] host heap */
    uint16_t *h_embed_stage[QW_PLE_STAGE_SLOTS];    /* [0]: [C, 8192], [1]: [C, 2048] pinned */
    uint8_t *h_ple_fp8_stage[QW_PLE_STAGE_SLOTS];   /* [C, 2048] pinned */
    int32_t *h_pos3d_stage[QW_PLE_STAGE_SLOTS];     /* [C, 3] pinned */
    cudaEvent_t h2d_stage_done[QW_PLE_STAGE_SLOTS];
    int h2d_stage_pending[QW_PLE_STAGE_SLOTS];
    cudaEvent_t chunk_done;                         /* inter-chunk sync event for mid-prefill cancel */
    qw_ple_async *ple_async;
    uint16_t *h_embed_hc;  /* alias to h_embed_stage[0] */
    uint8_t *h_ple_fp8;    /* alias to h_ple_fp8_stage[0] */
    uint8_t *h_small_slab; /* coalesced pinned host slab for small decode/mask buffers */
    uint8_t *state_slab;   /* coalesced GPU slab for primary recurrent/pos/presence/mask buffers */
    uint16_t *h_embed_one; /* [2048] pinned for fast decode graph */
    int *h_decode_pos;     /* [1] pinned for fast decode graph */
    int *d_decode_pos;     /* [1] device pos for CUDA-graph QSA */

    /* Stage 8 Vision & 3D Interleaved M-RoPE state */
    int rope_delta;                  /* scalar RoPE offset for 1D text/decode tokens after images */
    int has_vision;                  /* 1 if vision embeddings were injected into seq 0 */
    int *h_rope_delta;               /* [1] pinned */
    int *d_rope_delta;               /* [1] device */
    int32_t *h_pos3d;                /* alias to h_pos3d_stage[0] */
    int32_t *d_pos3d;                /* [QW_PREFILL_CHUNK, 3] device */
    int32_t *d_qsa_tail_pos3d;       /* [QW_KV_MAX_QSA_LAYERS, 3] device */
    uint16_t *h_mtp_vis_emb;         /* unused legacy pointer (kept NULL) */
    qw_vision_runtime vis_rt;
    int vision_enabled;

    /* Stage 4 CUDA graphs: graph_l0 (embed+pos H2D + L0) overlapped with host PLE gather + graph_l1_39 */
    cudaGraphExec_t graph_l0;
    cudaGraphExec_t graph_l1_39;
    int graphs_ready;
    int use_fast_decode;
    int use_fast_prefill;

    /* Recurrent & KV state on GPU (seq 0 primary bank) */
    uint16_t *ple_conv_state;                    /* [8192, 9] bf16 */
    float *gdn_states[QW_NUM_GDN_LAYERS];        /* [32, 128, 128] f32 */
    uint16_t *gdn_conv_states[QW_NUM_GDN_LAYERS];/* [8192, 3] bf16 */
    uint16_t *qsa_k_cache[QW_NUM_QSA_LAYERS];    /* [max_ctx, 2, 256] bf16 (when QW_KV_BF16) */
    uint16_t *qsa_v_cache[QW_NUM_QSA_LAYERS];    /* [max_ctx, 2, 256] bf16 (when QW_KV_BF16) */
    uint16_t *qsa_tail[QW_NUM_QSA_LAYERS];       /* [4, 128] bf16 (aliases kv_i8.tail_buf when QW_KV_INT8) */
    uint16_t *qsa_pooled_k[QW_NUM_QSA_LAYERS];   /* [max_blocks, 128] bf16 (when QW_KV_BF16) */
    qw_kv_tiered kv_i8;                          /* Stage 5 1M tiered INT8 KV + 1M INT8 VRAM indexer */
    qw_kv_host_prep *kv_prep;                    /* transient background host-tier prep handle during qw_open */
    int snapshot_interval;

    /* Constrained decoding logit bitmasks (per-row host pinned + device staging with mask_id cache) */
    size_t mask_words;
    uint32_t *h_allowed_mask[QW_SPEC_MAX_OUT];
    uint32_t *d_allowed_mask[QW_SPEC_MAX_OUT];
    uint64_t d_allowed_mask_id[QW_SPEC_MAX_OUT];

    /* Continuous Batching (B=1..4 concurrent active sequences on QW_KV_INT8) */
    int max_batch;
    int batch_mode;
    _Atomic int batch_active_cnt;
    qw_batch_seq seq[QW_MAX_BATCH];
    qw_batch_state batch;

    /* Stage 7 MTP speculative decoding state (allocated only when opt.use_mtp != 0) */
    qw_mtp_state mtp;

    /* Sampler state */
    qw_sample_scratch sample_sc;
    uint8_t *d_presence;                         /* [vocab_size] */
    uint16_t *d_tok_counts;                      /* [vocab_size] u16 */
    float *d_ext_logits;                         /* [vocab_size] f32 staging for ext penalties/bias */
    int32_t *d_bias_ids;                         /* [QW_MAX_LOGIT_BIAS] device */
    float *d_bias_vals;                          /* [QW_MAX_LOGIT_BIAS] device */
    int32_t *h_bias_ids;                         /* [QW_MAX_LOGIT_BIAS] pinned host */
    float *h_bias_vals;                          /* [QW_MAX_LOGIT_BIAS] pinned host */
    uint64_t rng_state;
    uint64_t rng_seed_tag;
    int rng_seeded;

    /* SGLang-inspired Copy-on-Write Radix Prefix Cache (QW_KV_INT8) */
    qw_radix_cache radix;

    qw_scratch sc;
    cudaStream_t stream;
    cudaEvent_t h2d_done;
    int h2d_pending;

    /* Optional dump hook */
    qw_dumper *dumper;
    int dump_from_pos;
    int dump_layers;
    int owns_dumper;
};

/* ======================= Shared Inline Helpers ======================= */

static inline int qw_eng_alloc_dev(void **ptr, size_t bytes) {
    cudaError_t err = cudaMalloc(ptr, bytes);
    if (err != cudaSuccess) {
        fprintf(stderr, "qw_engine: cudaMalloc(%zu) failed: %s\n", bytes, cudaGetErrorString(err));
        *ptr = NULL;
        return -1;
    }
    return 0;
}

static inline uint64_t qw_eng_splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline size_t qw_eng_align256_sz(size_t n) {
    return (n + (size_t)255u) & ~(size_t)255u;
}

static inline void *qw_eng_pool_take(uint8_t *base, size_t *off, size_t bytes) {
    size_t cur = qw_eng_align256_sz(*off);
    *off = cur + bytes;
    return base ? (void *)(base + cur) : NULL;
}

static inline int qw_eng_load_pos(const qw_engine *e) {
    return atomic_load_explicit(&e->pos, memory_order_relaxed);
}

static inline void qw_eng_store_pos(qw_engine *e, int v) {
    atomic_store_explicit(&e->pos, v, memory_order_relaxed);
}

static inline int qw_eng_mask_bit_allowed(const uint32_t *mask, int32_t tok) {
    if (!mask) return 1;
    if (tok < 0) return 0;
    return (int)((mask[(size_t)tok >> 5] >> ((unsigned)tok & 31u)) & 1u);
}

/* ======================= Cross-TU Internal Declarations ======================= */

/* lifecycle.c */
QW_INTERNAL int qw_eng_ensure_gdn_bank0(qw_engine *e);
QW_INTERNAL int qw_eng_zero_recurrent_states(qw_engine *e);
QW_INTERNAL void qw_eng_sync_seq0_from_primary(qw_engine *e);
QW_INTERNAL void qw_eng_sync_primary_from_seq0(qw_engine *e);

/* decode.c */
QW_INTERNAL int qw_eng_step_one_token_fast_graph(qw_engine *e, int32_t token);
QW_INTERNAL int qw_eng_step_one_token(qw_engine *e, int32_t token, int compute_logits);
QW_INTERNAL int qw_eng_recompute_logits_from_final_hidden(qw_engine *e);

/* prefill_chunk.c */
QW_INTERNAL int qw_eng_step_chunk_staged_ex(
    qw_engine *e,
    int seq_id,
    int paged,
    const int32_t *tokens,
    const qw_ple_stage_buf *sbuf,
    int stage_slot,
    const uint16_t *vis_embeds_in,
    int n_vis_avail,
    int *vis_cursor_io,
    const int32_t *h_pos3d_in,
    int T,
    int compute_last_logits
);

/* prefill.c */
QW_INTERNAL int qw_eng_prefill_internal_cancellable(
    qw_engine *e,
    const int32_t *tokens,
    int n,
    int auto_snap,
    const volatile int *cancel_flag
);

/* mtp_graph.c */
QW_INTERNAL int qw_eng_mtp_alloc(qw_engine *e);
QW_INTERNAL void qw_eng_mtp_free(qw_engine *e);
QW_INTERNAL int qw_eng_mtp_advance_kv_only_paged_ex(
    qw_engine *e,
    int seq_id,
    int paged,
    const int32_t *tokens,
    const uint16_t *pinned_embeds,
    const uint16_t *prev_res_hc,
    const int32_t *d_pos3d,
    int mtp_start_pos,
    int T
);
QW_INTERNAL int qw_eng_mtp_advance_kv_only(
    qw_engine *e,
    const int32_t *tokens,
    const uint16_t *prev_res_hc,
    int mtp_start_pos,
    int T
);
QW_INTERNAL int qw_eng_capture_mtp_draft_graph(qw_engine *e);
QW_INTERNAL int qw_eng_capture_verify_graph(qw_engine *e, int bank, int B);
QW_INTERNAL int qw_eng_capture_commit_graph_ex(qw_engine *e, int bank, int n_extra, int is_full, int is_flip);

/* batch_graph.c */
QW_INTERNAL int qw_eng_batch_alloc(qw_engine *e);
QW_INTERNAL void qw_eng_batch_free(qw_engine *e);
QW_INTERNAL int qw_eng_batch_collect_pinned_blks(const qw_engine *e, int exclude_seq, int32_t *out_blks, int max_out);
QW_INTERNAL int qw_eng_capture_batch_decode_graph(qw_engine *e, int B);

/* batch_spec_graph.c */
QW_INTERNAL qw_batch_spec_desc *qw_eng_batch_spec_desc_dev(qw_engine *e);
QW_INTERNAL uint16_t *qw_eng_batch_spec_qsa_tail_bak_dev(qw_engine *e);
QW_INTERNAL int32_t *qw_eng_batch_spec_qsa_tp3_bak_dev(qw_engine *e);
QW_INTERNAL float *qw_eng_batch_spec_q_probs_dev(qw_engine *e, int item_b);
QW_INTERNAL int qw_eng_capture_batch_mtp_draft_graph(qw_engine *e, int B_d);
QW_INTERNAL int qw_eng_capture_batch_spec_verify_graph(qw_engine *e, int M);
QW_INTERNAL int qw_eng_batch_spec_mtp_advance_kv(
    qw_engine *e,
    const qw_batch_spec_item *items,
    int n_items,
    const int *did_mtp_draft,
    const int *n_committed,
    const int32_t *draft,
    const int *seq_m0,
    cudaStream_t st
);

/* batch_spec_verify.c */
QW_INTERNAL int qw_eng_batch_spec_verify_phase_c(
    qw_engine *e,
    const qw_batch_spec_item *items,
    int n_items,
    const int *is_greedy,
    const int *use_pres,
    const int *has_draft,
    const int *pruned_stoch_draft,
    const int32_t *draft,
    const float *draft_q_prob,
    const int *draft_is_onehot,
    const int *seq_m0,
    int M,
    const int32_t *stop_ids,
    int n_stop_ids,
    qw_batch_spec_mask_cb mask_cb,
    void *mask_ctx,
    int32_t *out_tokens,
    int *out_counts,
    int *n_committed,
    int *accepted,
    cudaStream_t st
);

/* slots.c */
QW_INTERNAL void qw_eng_ensure_active_slot_unoccupied(qw_engine *e);

/* radix_tree.c */
QW_INTERNAL void qw_eng_radix_init(qw_radix_cache *rc);
QW_INTERNAL size_t qw_eng_radix_node_calc_ram(const qw_radix_node *nd);
QW_INTERNAL int qw_eng_radix_alloc_node_idx(qw_radix_cache *rc);
QW_INTERNAL int qw_eng_radix_count_free_nodes(const qw_radix_cache *rc);
QW_INTERNAL void qw_eng_radix_attach_child(qw_radix_cache *rc, int parent_idx, int child_idx);
QW_INTERNAL void qw_eng_radix_detach_child(qw_radix_cache *rc, int parent_idx, int child_idx);
QW_INTERNAL void qw_eng_radix_touch_path(qw_radix_cache *rc, int idx);
QW_INTERNAL void qw_eng_radix_compress_ancestor(qw_engine *e, int idx);
QW_INTERNAL void qw_eng_radix_evict_subtree(qw_engine *e, int idx);
QW_INTERNAL int qw_eng_radix_evict_lru_leaf_ex(qw_engine *e, int require_free_phys, int protect_node);
QW_INTERNAL int qw_eng_radix_evict_cb(void *ctx);
QW_INTERNAL void qw_eng_radix_enforce_ram_budget(qw_engine *e, size_t extra_need, int protect_node);
QW_INTERNAL void qw_eng_radix_prepare_b1_write(qw_engine *e, int lo_lb, int hi_lb);

/* radix.c */
QW_INTERNAL int qw_eng_radix_insert_seq(qw_engine *e, int seq_id, int is_batch);

/* sample.c */
QW_INTERNAL uint64_t qw_eng_default_entropy_seed(const void *ptr);
QW_INTERNAL const uint32_t *qw_eng_stage_allowed_mask_cached(
    qw_engine *e,
    const uint32_t *host_mask,
    uint64_t mask_id,
    int preferred_slot,
    unsigned int *used_slots_mask,
    cudaStream_t st,
    int *err_out
);

#endif
