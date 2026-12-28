#define _POSIX_C_SOURCE 200809L
#include "engine_internal.h"
#include "kv_tiered.h"
#include "prompt_lookup.h"
#include "kernels/batch_decode.h"
#include "kernels/dense_i8.h"
#include "kernels/dequant.h"
#include "kernels/gdn.h"
#include "kernels/gdn_fast.h"
#include "kernels/gdn_wy.h"
#include "kernels/gemm_naive.h"
#include "kernels/gemm_tc.h"
#include "kernels/gemv.h"
#include "kernels/gemv_fast.h"
#include "kernels/hc.h"
#include "kernels/hc_fast.h"
#include "kernels/moe.h"
#include "kernels/moe_chunk.h"
#include "kernels/moe_fast.h"
#include "kernels/moe_tc.h"
#include "kernels/mtp_fast.h"
#include "kernels/norm.h"
#include "kernels/ple.h"
#include "kernels/ple_fast.h"
#include "kernels/prefill_ops.h"
#include "kernels/qsa.h"
#include "kernels/qsa_fast.h"
#include "kernels/qsa_i8.h"
#include "kernels/qsa_prefill.h"
#include "kernels/vision.h"

#include <limits.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define QW_DEFAULT_SLOT_RAM_BYTES ((size_t)16ULL << 30)
#define QW_MTP_MAX_SELF_DRAFT 3
#define QW_RADIX_MAX_NODES 64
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
    struct {
        uint8_t *h_slab;                         /* coalesced pinned host slab */
        uint8_t *slab;                           /* coalesced GPU slab for batch & seq[1..3] states */
        uint16_t *h_embed;                       /* [QW_MAX_BATCH, 2048] pinned */
        uint8_t *h_ple_fp8;                      /* [QW_MAX_BATCH, 2048] pinned */
        qw_batch_step_desc *h_desc;              /* [1] pinned */
        uint16_t *d_embed;                       /* [QW_MAX_BATCH, 2048] device */
        qw_batch_step_desc *d_desc;              /* [1] device */
        uint16_t *d_prev_res_hc;                 /* [QW_MAX_BATCH, 8192] device */
        float *logits_work;                      /* [QW_MAX_BATCH, vocab_size] (aliases mtp.verify_logits if mtp) */
        int owns_logits_work;
        float *extra_seq_logits;                 /* [QW_MAX_BATCH - 1, vocab_size] for seq[1..3].logits */
        cudaGraphExec_t graph_l0[QW_MAX_BATCH + 1];    /* split L0 graphs overlapped with host PLE gather */
        cudaGraphExec_t graph_l1_39[QW_MAX_BATCH + 1]; /* split L1..39 + MTP KV graphs */
    } batch;

    /* Stage 7 MTP speculative decoding state (allocated only when opt.use_mtp != 0) */
    struct {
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
    } mtp;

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

static int alloc_dev(void **ptr, size_t bytes) {
    cudaError_t err = cudaMalloc(ptr, bytes);
    if (err != cudaSuccess) {
        fprintf(stderr, "qw_engine: cudaMalloc(%zu) failed: %s\n", bytes, cudaGetErrorString(err));
        *ptr = NULL;
        return -1;
    }
    return 0;
}

static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static uint64_t default_entropy_seed(const void *ptr) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ((uint64_t)ts.tv_sec << 32) ^ (uint64_t)ts.tv_nsec ^ (uint64_t)(uintptr_t)ptr;
}

static size_t align256_sz(size_t n) {
    return (n + (size_t)255u) & ~(size_t)255u;
}

static void *pool_take(uint8_t *base, size_t *off, size_t bytes) {
    size_t cur = align256_sz(*off);
    *off = cur + bytes;
    return base ? (void *)(base + cur) : NULL;
}

int qw_scratch_alloc(qw_scratch *s, int max_chunk, int max_blocks, int vocab_size) {
    if (!s || max_chunk <= 0 || max_blocks <= 0 || vocab_size <= 0) return -1;
    memset(s, 0, sizeof(*s));
    s->max_chunk = max_chunk;
    size_t c = (size_t)max_chunk;
    size_t idx_batch = (c < (size_t)QW_KV_IDX_BATCH_MAX) ? c : (size_t)QW_KV_IDX_BATCH_MAX;

    /* Compute required size of the aliased branch_pool across the 4 mutually-exclusive branch phases. */
    size_t off_ple = 0, off_gdn = 0, off_qsa = 0, off_moe = 0;
    pool_take(NULL, &off_ple, c * 2048u * sizeof(uint16_t));
    pool_take(NULL, &off_ple, c * 8192u * sizeof(uint16_t));
    pool_take(NULL, &off_ple, c * 8192u * sizeof(uint16_t));
    pool_take(NULL, &off_ple, c * 8192u * sizeof(uint16_t));
    pool_take(NULL, &off_ple, c * 2048u * sizeof(uint16_t));
    pool_take(NULL, &off_ple, c * 8192u * sizeof(uint16_t));
    pool_take(NULL, &off_ple, c * 8192u * sizeof(uint16_t));

    pool_take(NULL, &off_gdn, c * 8192u * sizeof(uint16_t));
    pool_take(NULL, &off_gdn, c * 8192u * sizeof(uint16_t));
    pool_take(NULL, &off_gdn, c * 4096u * sizeof(uint16_t));
    pool_take(NULL, &off_gdn, c * 32u * sizeof(uint16_t));
    pool_take(NULL, &off_gdn, c * 32u * sizeof(uint16_t));
    pool_take(NULL, &off_gdn, c * 4096u * sizeof(uint16_t));
    pool_take(NULL, &off_gdn, c * 4096u * sizeof(uint16_t));
    pool_take(NULL, &off_gdn, qw_gdn_wy_workspace_bytes(max_chunk));

    pool_take(NULL, &off_qsa, c * 640u * sizeof(uint16_t));
    pool_take(NULL, &off_qsa, c * 512u * sizeof(uint16_t));
    pool_take(NULL, &off_qsa, c * (size_t)QW_QSA_TOPK_LEN * sizeof(int32_t));
    pool_take(NULL, &off_qsa, c * 8192u * sizeof(uint16_t));
    pool_take(NULL, &off_qsa, c * 4096u * sizeof(uint16_t));
    pool_take(NULL, &off_qsa, c * 4096u * sizeof(uint16_t));
    pool_take(NULL, &off_qsa, c * 512u * sizeof(uint16_t));
    pool_take(NULL, &off_qsa, c * 512u * sizeof(uint16_t));
    pool_take(NULL, &off_qsa, c * 4096u * sizeof(uint16_t));
    pool_take(NULL, &off_qsa, (size_t)QW_MTP_MAX_VERIFY * 16u * QW_QSA_ATTN_SPLITS * sizeof(float));
    pool_take(NULL, &off_qsa, (size_t)QW_MTP_MAX_VERIFY * 16u * QW_QSA_ATTN_SPLITS * sizeof(float));
    pool_take(NULL, &off_qsa, (size_t)QW_MTP_MAX_VERIFY * 16u * QW_QSA_ATTN_SPLITS * 256u * sizeof(float));

    size_t max_work = (size_t)QW_MOE_TC_MAX_WORK(max_chunk);
    pool_take(NULL, &off_moe, c * 256u * sizeof(uint16_t));
    pool_take(NULL, &off_moe, c * 8u * sizeof(int32_t));
    pool_take(NULL, &off_moe, c * 8u * sizeof(uint16_t));
    pool_take(NULL, &off_moe, 256u * sizeof(int32_t));
    pool_take(NULL, &off_moe, 257u * sizeof(int32_t));
    pool_take(NULL, &off_moe, c * 8u * sizeof(int32_t));
    pool_take(NULL, &off_moe, c * 8u * sizeof(int32_t));
    pool_take(NULL, &off_moe, 2u * max_work * sizeof(int32_t));
    pool_take(NULL, &off_moe, c * 8u * 512u * sizeof(uint16_t));
    pool_take(NULL, &off_moe, c * 8u * 2048u * sizeof(uint16_t));
    pool_take(NULL, &off_moe, c * 2048u * sizeof(uint16_t));
    pool_take(NULL, &off_moe, c * 512u * sizeof(uint16_t));
    pool_take(NULL, &off_moe, c * 512u * sizeof(uint16_t));
    pool_take(NULL, &off_moe, c * 2048u * sizeof(uint16_t));
    pool_take(NULL, &off_moe, c * sizeof(uint16_t));

    size_t pool_bytes = off_ple;
    if (off_gdn > pool_bytes) pool_bytes = off_gdn;
    if (off_qsa > pool_bytes) pool_bytes = off_qsa;
    if (off_moe > pool_bytes) pool_bytes = off_moe;
    pool_bytes = align256_sz(pool_bytes);
    s->branch_pool_bytes = pool_bytes;

    size_t fixed_bytes = 0;
    pool_take(NULL, &fixed_bytes, c * 8192u * sizeof(uint16_t));
    pool_take(NULL, &fixed_bytes, c * 2048u * sizeof(uint16_t));
    pool_take(NULL, &fixed_bytes, c * 4u * sizeof(uint16_t));
    pool_take(NULL, &fixed_bytes, c * 8192u * sizeof(uint16_t));
    pool_take(NULL, &fixed_bytes, c * 256u * sizeof(uint16_t));
    pool_take(NULL, &fixed_bytes, c * 8192u * sizeof(uint16_t));
    pool_take(NULL, &fixed_bytes, c * 2048u);
    pool_take(NULL, &fixed_bytes, idx_batch * (size_t)max_blocks * sizeof(float));
    pool_take(NULL, &fixed_bytes, 2048u * sizeof(uint16_t));
    pool_take(NULL, &fixed_bytes, c * 2048u * sizeof(uint16_t));
    pool_take(NULL, &fixed_bytes, 2048u * sizeof(uint16_t));
    pool_take(NULL, &fixed_bytes, (size_t)vocab_size * sizeof(float));
    fixed_bytes = align256_sz(fixed_bytes);

    if (alloc_dev((void **)&s->branch_pool, pool_bytes) != 0 ||
        alloc_dev((void **)&s->fixed_pool, fixed_bytes) != 0) {
        qw_scratch_free(s);
        return -1;
    }

    size_t off_fix = 0;
    s->res_hc       = (uint16_t *)pool_take(s->fixed_pool, &off_fix, c * 8192u * sizeof(uint16_t));
    s->cur          = (uint16_t *)pool_take(s->fixed_pool, &off_fix, c * 2048u * sizeof(uint16_t));
    s->inject       = (uint16_t *)pool_take(s->fixed_pool, &off_fix, c * 4u * sizeof(uint16_t));
    s->hc_xn        = (uint16_t *)pool_take(s->fixed_pool, &off_fix, c * 8192u * sizeof(uint16_t));
    s->hc_lo        = (uint16_t *)pool_take(s->fixed_pool, &off_fix, c * 256u * sizeof(uint16_t));
    s->hc_up        = (uint16_t *)pool_take(s->fixed_pool, &off_fix, c * 8192u * sizeof(uint16_t));
    s->ple_fp8      = (uint8_t *)pool_take(s->fixed_pool, &off_fix, c * 2048u);
    s->idx_scores   = (float *)pool_take(s->fixed_pool, &off_fix, idx_batch * (size_t)max_blocks * sizeof(float));
    s->embed_one    = (uint16_t *)pool_take(s->fixed_pool, &off_fix, 2048u * sizeof(uint16_t));
    s->branch_out   = (uint16_t *)pool_take(s->fixed_pool, &off_fix, c * 2048u * sizeof(uint16_t));
    s->final_hidden = (uint16_t *)pool_take(s->fixed_pool, &off_fix, 2048u * sizeof(uint16_t));
    s->logits       = (float *)pool_take(s->fixed_pool, &off_fix, (size_t)vocab_size * sizeof(float));

    off_ple = 0;
    s->ple_emb       = (uint16_t *)pool_take(s->branch_pool, &off_ple, c * 2048u * sizeof(uint16_t));
    s->ple_out       = (uint16_t *)pool_take(s->branch_pool, &off_ple, c * 8192u * sizeof(uint16_t));
    s->ple_key       = (uint16_t *)pool_take(s->branch_pool, &off_ple, c * 8192u * sizeof(uint16_t));
    s->ple_query     = (uint16_t *)pool_take(s->branch_pool, &off_ple, c * 8192u * sizeof(uint16_t));
    s->ple_val       = (uint16_t *)pool_take(s->branch_pool, &off_ple, c * 2048u * sizeof(uint16_t));
    s->ple_gated     = (uint16_t *)pool_take(s->branch_pool, &off_ple, c * 8192u * sizeof(uint16_t));
    s->ple_norm_conv = (uint16_t *)pool_take(s->branch_pool, &off_ple, c * 8192u * sizeof(uint16_t));

    off_gdn = 0;
    s->qkv        = (uint16_t *)pool_take(s->branch_pool, &off_gdn, c * 8192u * sizeof(uint16_t));
    s->qkv_conv   = (uint16_t *)pool_take(s->branch_pool, &off_gdn, c * 8192u * sizeof(uint16_t));
    s->z          = (uint16_t *)pool_take(s->branch_pool, &off_gdn, c * 4096u * sizeof(uint16_t));
    s->a          = (uint16_t *)pool_take(s->branch_pool, &off_gdn, c * 32u * sizeof(uint16_t));
    s->b          = (uint16_t *)pool_take(s->branch_pool, &off_gdn, c * 32u * sizeof(uint16_t));
    s->gdn_core   = (uint16_t *)pool_take(s->branch_pool, &off_gdn, c * 4096u * sizeof(uint16_t));
    s->gdn_normed = (uint16_t *)pool_take(s->branch_pool, &off_gdn, c * 4096u * sizeof(uint16_t));
    s->gdn_wy_ws  = pool_take(s->branch_pool, &off_gdn, qw_gdn_wy_workspace_bytes(max_chunk));

    off_qsa = 0;
    s->idx_qk     = (uint16_t *)pool_take(s->branch_pool, &off_qsa, c * 640u * sizeof(uint16_t));
    s->iq         = (uint16_t *)pool_take(s->branch_pool, &off_qsa, c * 512u * sizeof(uint16_t));
    s->topk_idx   = (int32_t *)pool_take(s->branch_pool, &off_qsa, c * (size_t)QW_QSA_TOPK_LEN * sizeof(int32_t));
    s->qg         = (uint16_t *)pool_take(s->branch_pool, &off_qsa, c * 8192u * sizeof(uint16_t));
    s->q          = (uint16_t *)pool_take(s->branch_pool, &off_qsa, c * 4096u * sizeof(uint16_t));
    s->gate       = (uint16_t *)pool_take(s->branch_pool, &off_qsa, c * 4096u * sizeof(uint16_t));
    s->k_raw      = (uint16_t *)pool_take(s->branch_pool, &off_qsa, c * 512u * sizeof(uint16_t));
    s->v_raw      = (uint16_t *)pool_take(s->branch_pool, &off_qsa, c * 512u * sizeof(uint16_t));
    s->attn_gated = (uint16_t *)pool_take(s->branch_pool, &off_qsa, c * 4096u * sizeof(uint16_t));
    s->qsa_m_part = (float *)pool_take(s->branch_pool, &off_qsa, (size_t)QW_MTP_MAX_VERIFY * 16u * QW_QSA_ATTN_SPLITS * sizeof(float));
    s->qsa_l_part = (float *)pool_take(s->branch_pool, &off_qsa, (size_t)QW_MTP_MAX_VERIFY * 16u * QW_QSA_ATTN_SPLITS * sizeof(float));
    s->qsa_o_part = (float *)pool_take(s->branch_pool, &off_qsa, (size_t)QW_MTP_MAX_VERIFY * 16u * QW_QSA_ATTN_SPLITS * 256u * sizeof(float));

    off_moe = 0;
    s->router_logits = (uint16_t *)pool_take(s->branch_pool, &off_moe, c * 256u * sizeof(uint16_t));
    s->top_idx       = (int32_t *)pool_take(s->branch_pool, &off_moe, c * 8u * sizeof(int32_t));
    s->top_w         = (uint16_t *)pool_take(s->branch_pool, &off_moe, c * 8u * sizeof(uint16_t));
    s->exp_counts    = (int32_t *)pool_take(s->branch_pool, &off_moe, 256u * sizeof(int32_t));
    s->exp_offsets   = (int32_t *)pool_take(s->branch_pool, &off_moe, 257u * sizeof(int32_t));
    s->sorted_tok    = (int32_t *)pool_take(s->branch_pool, &off_moe, c * 8u * sizeof(int32_t));
    s->sorted_slot   = (int32_t *)pool_take(s->branch_pool, &off_moe, c * 8u * sizeof(int32_t));
    s->work_items    = (int32_t *)pool_take(s->branch_pool, &off_moe, 2u * max_work * sizeof(int32_t));
    s->exp_act       = (uint16_t *)pool_take(s->branch_pool, &off_moe, c * 8u * 512u * sizeof(uint16_t));
    s->exp_out       = (uint16_t *)pool_take(s->branch_pool, &off_moe, c * 8u * 2048u * sizeof(uint16_t));
    s->moe_out       = (uint16_t *)pool_take(s->branch_pool, &off_moe, c * 2048u * sizeof(uint16_t));
    s->sh_gate       = (uint16_t *)pool_take(s->branch_pool, &off_moe, c * 512u * sizeof(uint16_t));
    s->sh_up         = (uint16_t *)pool_take(s->branch_pool, &off_moe, c * 512u * sizeof(uint16_t));
    s->sh_down       = (uint16_t *)pool_take(s->branch_pool, &off_moe, c * 2048u * sizeof(uint16_t));
    s->sh_scalar     = (uint16_t *)pool_take(s->branch_pool, &off_moe, c * sizeof(uint16_t));
    return 0;
}

void qw_scratch_free(qw_scratch *s) {
    if (!s) return;
    cudaFree(s->branch_pool);
    cudaFree(s->fixed_pool);
    memset(s, 0, sizeof(*s));
}

static inline int load_pos(const qw_engine *e) {
    return atomic_load_explicit(&e->pos, memory_order_relaxed);
}

static inline void store_pos(qw_engine *e, int v) {
    atomic_store_explicit(&e->pos, v, memory_order_relaxed);
}

/* Ensure active GDN recurrent & conv states reside in primary bank 0 before non-spec paths touch e->gdn_states. */
static int ensure_gdn_bank0(qw_engine *e) {
    if (!e || !e->mtp.enabled || e->mtp.gdn_bank == 0) return 0;
    if (cudaMemcpyAsync(e->gdn_states[0], e->mtp.gdn_states_alt[0],
                        (size_t)QW_NUM_GDN_LAYERS * 32u * 128u * 128u * sizeof(float),
                        cudaMemcpyDeviceToDevice, e->stream) != cudaSuccess ||
        cudaMemcpyAsync(e->gdn_conv_states[0], e->mtp.gdn_conv_states_alt[0],
                        (size_t)QW_NUM_GDN_LAYERS * 8192u * 3u * sizeof(uint16_t),
                        cudaMemcpyDeviceToDevice, e->stream) != cudaSuccess) {
        return -1;
    }
    e->mtp.gdn_bank = 0;
    return 0;
}

static int zero_recurrent_states(qw_engine *e) {
    int old_pos = load_pos(e);
    if (e->opt.kv_dtype == QW_KV_INT8 && old_pos > 0) {
        int old_blks = (old_pos + QW_KV_BLOCK_TOKENS - 1) / QW_KV_BLOCK_TOKENS;
        qw_kv_paged_free_seq_blocks(&e->kv_i8, 0, old_blks);
    }
    store_pos(e, 0);
    e->logits_valid = 0;
    e->live_logits = e->sc.logits;
    e->mtp.kv_pos = 0;
    e->mtp.gdn_bank = 0;
    e->rope_delta = 0;
    e->has_vision = 0;
    e->seq[0].has_vision = 0;
    e->lookup_streak = 0;
    qw_prompt_lookup_reset(&e->lookup);
    qw_ple_init(&e->ple_host_state, e->w->cfg.eos_token_id);

    if (cudaMemsetAsync(e->d_rope_delta, 0, sizeof(int), e->stream) != cudaSuccess ||
        cudaMemsetAsync(e->d_qsa_tail_pos3d, 0, (size_t)QW_KV_MAX_QSA_LAYERS * 3u * sizeof(int32_t),
                        e->stream) != cudaSuccess ||
        cudaMemsetAsync(e->ple_conv_state, 0, 8192u * 9u * sizeof(uint16_t), e->stream) != cudaSuccess ||
        cudaMemsetAsync(e->gdn_states[0], 0, (size_t)QW_NUM_GDN_LAYERS * 32u * 128u * 128u * sizeof(float),
                        e->stream) != cudaSuccess ||
        cudaMemsetAsync(e->gdn_conv_states[0], 0, (size_t)QW_NUM_GDN_LAYERS * 8192u * 3u * sizeof(uint16_t),
                        e->stream) != cudaSuccess) {
        return -1;
    }
    if (e->mtp.enabled &&
        cudaMemsetAsync(e->mtp.last_res_hc, 0, 8192u * sizeof(uint16_t), e->stream) != cudaSuccess) {
        return -1;
    }
    if (e->opt.kv_dtype == QW_KV_INT8) {
        if (e->radix.n_nodes == 0 && e->kv_i8.n_phys_used == 0) {
            if (qw_kv_tiered_reset(&e->kv_i8, e->stream) != 0) return -1;
        } else {
            if (qw_kv_tiered_reset_scratch(&e->kv_i8, e->stream) != 0) return -1;
        }
    } else {
        for (int i = 0; i < QW_NUM_QSA_LAYERS; i++) {
            if (cudaMemsetAsync(e->qsa_tail[i], 0, 4u * 128u * sizeof(uint16_t), e->stream) != cudaSuccess) {
                return -1;
            }
        }
    }
    if (cudaStreamSynchronize(e->stream) != cudaSuccess) return -1;
    e->h2d_pending = 0;
    for (int st_i = 0; st_i < QW_PLE_STAGE_SLOTS; st_i++) e->h2d_stage_pending[st_i] = 0;
    return 0;
}

static void sync_seq0_from_primary(qw_engine *e) {
    qw_batch_seq *s0 = &e->seq[0];
    s0->pos = load_pos(e);
    s0->rope_delta = e->rope_delta;
    s0->has_vision = e->has_vision;
    s0->logits_valid = e->logits_valid;
    s0->live_logits = e->live_logits ? e->live_logits : e->sc.logits;
    s0->mtp_kv_pos = e->mtp.enabled ? e->mtp.kv_pos : 0;
    s0->ple_host_state = e->ple_host_state;
    s0->rng_state = e->rng_state;
    s0->rng_seed_tag = e->rng_seed_tag;
    s0->rng_seeded = e->rng_seeded;
}

static void sync_primary_from_seq0(qw_engine *e) {
    const qw_batch_seq *s0 = &e->seq[0];
    store_pos(e, s0->pos);
    e->rope_delta = s0->rope_delta;
    e->has_vision = s0->has_vision;
    e->logits_valid = s0->logits_valid;
    e->live_logits = s0->live_logits ? s0->live_logits : e->sc.logits;
    if (e->mtp.enabled) e->mtp.kv_pos = s0->mtp_kv_pos;
    e->ple_host_state = s0->ple_host_state;
    e->rng_state = s0->rng_state;
    e->rng_seed_tag = s0->rng_seed_tag;
    e->rng_seeded = s0->rng_seeded;
}

int qw_reset_presence(qw_engine *e) {
    if (!e) return -1;
    e->rng_seeded = 0;
    size_t v = (size_t)e->w->cfg.vocab_size;
    if (cudaMemsetAsync(e->d_presence, 0, v, e->stream) != cudaSuccess ||
        cudaMemsetAsync(e->d_tok_counts, 0, v * sizeof(uint16_t), e->stream) != cudaSuccess) {
        return -1;
    }
    return 0;
}

/* Forward declarations for Radix Prefix Cache helpers. */
static void radix_init(qw_radix_cache *rc);
static int radix_evict_cb(void *ctx);
static void radix_prepare_b1_write(qw_engine *e, int lo_lb, int hi_lb);
static int radix_insert_seq(qw_engine *e, int seq_id, int is_batch);
static void radix_enforce_ram_budget(qw_engine *e, size_t extra_need, int protect_node);

int qw_engine_reset(qw_engine *e) {
    if (!e) return -1;
    qw_snapshot_pool_clear(&e->snapshots);
    if (zero_recurrent_states(e) != 0) return -1;
    return qw_reset_presence(e);
}

qw_engine *qw_open(const char *weights_dir, const qw_options *opt) {
    qw_engine *e = (qw_engine *)calloc(1, sizeof(qw_engine));
    if (!e) return NULL;

    if (opt) {
        e->opt = *opt;
    } else {
        e->opt.max_context = 16384;
        e->opt.kv_dtype = QW_KV_BF16;
    }
    if (e->opt.max_context <= 0) e->opt.max_context = 16384;
    if (e->opt.kv_dtype != QW_KV_BF16 && e->opt.kv_dtype != QW_KV_INT8) {
        fprintf(stderr, "qw_open: unsupported kv_dtype=%d\n", e->opt.kv_dtype);
        free(e);
        return NULL;
    }
    if (e->opt.use_mtp != 0) {
        e->opt.use_mtp = 1;
        e->opt.kv_dtype = QW_KV_INT8;
    }

    int use_int8_dense = (e->opt.kv_dtype == QW_KV_INT8) ? 1 : 0;
    const char *env_i8 = getenv("QWEN_DENSE_INT8");
    if (env_i8 != NULL && !e->opt.use_mtp) {
        use_int8_dense = (atoi(env_i8) != 0);
    }

    /* Overlap 1M cold-KV mmap + MADV_POPULATE_WRITE with weight uploads when cold tier is likely needed. */
    if (e->opt.kv_dtype == QW_KV_INT8 && e->opt.max_context > 327680 && e->opt.max_context <= 1048576) {
        int prep_layers = e->opt.use_mtp ? QW_KV_MAX_QSA_LAYERS : QW_KV_NUM_QSA_LAYERS;
        e->kv_prep = qw_kv_host_prep_start(e->opt.max_context, prep_layers);
    }

    e->w = qw_weights_open_dense(weights_dir, 1, use_int8_dense);
    if (!e->w) {
        qw_close(e);
        return NULL;
    }
    if (e->opt.use_mtp) {
        if (qw_weights_load_mtp(e->w, weights_dir) != 0) {
            qw_close(e);
            return NULL;
        }
        e->mtp.enabled = 1;
        e->mtp.draft_steps = 2;
        e->mtp.adaptive_prob = 0.85f;
        e->mtp.shortlist_tail_start = (e->w->cfg.vocab_size > 248044) ? 248044 : e->w->cfg.vocab_size;
        e->mtp.shortlist_v = 65536;
        if (e->mtp.shortlist_v >= e->mtp.shortlist_tail_start) e->mtp.shortlist_v = 0;
        const char *env_sl = getenv("QWEN_MTP_SHORTLIST");
        if (env_sl != NULL) {
            int sl = atoi(env_sl);
            e->mtp.shortlist_v = (sl > 0 && sl < e->mtp.shortlist_tail_start) ? sl : 0;
        }
        const char *env_d = getenv("QWEN_MTP_DRAFT_STEPS");
        if (env_d != NULL) {
            int d = atoi(env_d);
            if (d >= 1 && d <= QW_MTP_MAX_SELF_DRAFT) e->mtp.draft_steps = d;
        }
        const char *env_ap = getenv("QWEN_MTP_ADAPTIVE");
        if (env_ap != NULL) {
            float ap = strtof(env_ap, NULL);
            if (isfinite(ap) && ap >= 0.0f && ap < 1.0f) e->mtp.adaptive_prob = ap;
        }
    }
    e->prompt_lookup_enabled = 1;
    const char *env_pl = getenv("QWEN_PROMPT_LOOKUP");
    if (env_pl != NULL) {
        e->prompt_lookup_enabled = (atoi(env_pl) != 0);
    }
    e->prompt_lookup_3gram_max_k = 0;
    const char *env_pl3 = getenv("QWEN_PROMPT_LOOKUP_3GRAM");
    if (env_pl3 != NULL) {
        int v3 = atoi(env_pl3);
        if (v3 < 0) v3 = 0;
        if (v3 > QW_MTP_MAX_VERIFY - 1) v3 = QW_MTP_MAX_VERIFY - 1;
        e->prompt_lookup_3gram_max_k = v3;
    }
    qw_weights_release_upload_ring();
    if (e->opt.max_context > e->w->cfg.max_position_embeddings || e->opt.max_context > INT_MAX - 3) {
        fprintf(stderr, "qw_open: max_context=%d exceeds model limit %d\n",
                e->opt.max_context, e->w->cfg.max_position_embeddings);
        qw_close(e);
        return NULL;
    }
    e->max_context = e->opt.max_context;
    e->max_blocks = (e->max_context + 3) / 4;
    e->snapshot_interval = (e->max_context >= 131072) ? 32768 : QW_SNAPSHOT_INTERVAL;
    atomic_init(&e->pos, 0);

    e->token_history = (int32_t *)malloc((size_t)e->max_context * sizeof(int32_t));
    e->h_ple_rows = (int64_t *)malloc((size_t)QW_PREFILL_CHUNK * (size_t)QW_PLE_HEADS * sizeof(int64_t));
    if (!e->token_history || !e->h_ple_rows ||
        qw_prompt_lookup_init(&e->lookup, e->max_context) != 0 ||
        qw_snapshot_pool_init(&e->snapshots, QW_DEFAULT_MAX_SNAPSHOTS) != 0) {
        qw_close(e);
        return NULL;
    }

    e->active_slot = 0;
    atomic_init(&e->slot_ram_used, 0);
    atomic_init(&e->batch_active_cnt, 0);
    if (e->opt.kv_dtype == QW_KV_INT8) {
        e->n_slots = QW_MAX_SLOTS;
        size_t ram_budget = QW_DEFAULT_SLOT_RAM_BYTES;
        const char *env_ram = getenv("QWEN_SLOT_RAM_MIB");
        if (env_ram != NULL) {
            long long mib = atoll(env_ram);
            if (mib < 0) mib = 0;
            ram_budget = (size_t)mib * (1024u * 1024u);
        }
        atomic_init(&e->slot_ram_budget, ram_budget);

        int smax = e->max_context;
        const char *env_smax = getenv("QWEN_SLOT_MAX_TOKENS");
        if (env_smax != NULL) {
            smax = atoi(env_smax);
            if (smax < 0) smax = 0;
        }
        if (smax > e->max_context) smax = e->max_context;
        e->slot_max_tokens = smax;
        for (int si = 0; si < QW_MAX_SLOTS; si++) {
            qw_kv_snapshot_init(&e->slots[si].kv_snap);
            if (qw_snapshot_pool_init_shared(&e->slots[si].snapshots, QW_DEFAULT_MAX_SNAPSHOTS,
                                             e->snapshots.stage) != 0) {
                qw_close(e);
                return NULL;
            }
        }
    } else {
        e->n_slots = 1;
        e->slot_max_tokens = 0;
        atomic_init(&e->slot_ram_budget, 0);
    }

    e->max_batch = (e->opt.kv_dtype == QW_KV_INT8 && e->w->dense_is_int8) ? QW_MAX_BATCH : 1;
    e->mask_words = ((size_t)e->w->cfg.vocab_size + 31u) / 32u;

    /* Coalesced small pinned host slab: decode staging + 8 constrained mask slots + logit bias mirror. */
    size_t h_small_bytes = 0;
    pool_take(NULL, &h_small_bytes, 2048u * sizeof(uint16_t));
    pool_take(NULL, &h_small_bytes, sizeof(int));
    pool_take(NULL, &h_small_bytes, sizeof(int));
    for (int b = 0; b < QW_SPEC_MAX_OUT; b++) {
        pool_take(NULL, &h_small_bytes, e->mask_words * sizeof(uint32_t));
    }
    pool_take(NULL, &h_small_bytes, (size_t)QW_MAX_LOGIT_BIAS * sizeof(int32_t));
    pool_take(NULL, &h_small_bytes, (size_t)QW_MAX_LOGIT_BIAS * sizeof(float));
    h_small_bytes = align256_sz(h_small_bytes);

    /* Coalesced primary GPU state slab: pos/rope/masks/presence/counts/ext_logits/bias/PLE conv + contiguous GDN. */
    size_t state_bytes = 0;
    pool_take(NULL, &state_bytes, sizeof(int));
    pool_take(NULL, &state_bytes, sizeof(int));
    pool_take(NULL, &state_bytes, (size_t)QW_PREFILL_CHUNK * 3u * sizeof(int32_t));
    pool_take(NULL, &state_bytes, (size_t)QW_KV_MAX_QSA_LAYERS * 3u * sizeof(int32_t));
    for (int b = 0; b < QW_SPEC_MAX_OUT; b++) {
        pool_take(NULL, &state_bytes, e->mask_words * sizeof(uint32_t));
    }
    pool_take(NULL, &state_bytes, (size_t)e->w->cfg.vocab_size);
    pool_take(NULL, &state_bytes, (size_t)e->w->cfg.vocab_size * sizeof(uint16_t));
    pool_take(NULL, &state_bytes, (size_t)e->w->cfg.vocab_size * sizeof(float));
    pool_take(NULL, &state_bytes, (size_t)QW_MAX_LOGIT_BIAS * sizeof(int32_t));
    pool_take(NULL, &state_bytes, (size_t)QW_MAX_LOGIT_BIAS * sizeof(float));
    pool_take(NULL, &state_bytes, 8192u * 9u * sizeof(uint16_t));
    pool_take(NULL, &state_bytes, (size_t)QW_NUM_GDN_LAYERS * 32u * 128u * 128u * sizeof(float));
    pool_take(NULL, &state_bytes, (size_t)QW_NUM_GDN_LAYERS * 8192u * 3u * sizeof(uint16_t));
    state_bytes = align256_sz(state_bytes);

    radix_init(&e->radix);

    if (cudaStreamCreate(&e->stream) != cudaSuccess ||
        cudaEventCreateWithFlags(&e->h2d_done, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&e->chunk_done, cudaEventDisableTiming) != cudaSuccess ||
        cudaHostAlloc((void **)&e->h_embed_stage[0], (size_t)QW_PREFILL_CHUNK * 8192u * sizeof(uint16_t),
                      cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void **)&e->h_embed_stage[1], (size_t)QW_PREFILL_CHUNK * 2048u * sizeof(uint16_t),
                      cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void **)&e->h_small_slab, h_small_bytes, cudaHostAllocDefault) != cudaSuccess ||
        alloc_dev((void **)&e->state_slab, state_bytes) != 0) {
        qw_close(e);
        return NULL;
    }
    size_t hs_off = 0;
    e->h_embed_one  = (uint16_t *)pool_take(e->h_small_slab, &hs_off, 2048u * sizeof(uint16_t));
    e->h_decode_pos = (int *)pool_take(e->h_small_slab, &hs_off, sizeof(int));
    e->h_rope_delta = (int *)pool_take(e->h_small_slab, &hs_off, sizeof(int));
    for (int b = 0; b < QW_SPEC_MAX_OUT; b++) {
        e->h_allowed_mask[b] = (uint32_t *)pool_take(e->h_small_slab, &hs_off, e->mask_words * sizeof(uint32_t));
    }
    e->h_bias_ids  = (int32_t *)pool_take(e->h_small_slab, &hs_off, (size_t)QW_MAX_LOGIT_BIAS * sizeof(int32_t));
    e->h_bias_vals = (float *)pool_take(e->h_small_slab, &hs_off, (size_t)QW_MAX_LOGIT_BIAS * sizeof(float));

    size_t st_off = 0;
    e->d_decode_pos     = (int *)pool_take(e->state_slab, &st_off, sizeof(int));
    e->d_rope_delta     = (int *)pool_take(e->state_slab, &st_off, sizeof(int));
    e->d_pos3d          = (int32_t *)pool_take(e->state_slab, &st_off, (size_t)QW_PREFILL_CHUNK * 3u * sizeof(int32_t));
    e->d_qsa_tail_pos3d = (int32_t *)pool_take(e->state_slab, &st_off, (size_t)QW_KV_MAX_QSA_LAYERS * 3u * sizeof(int32_t));
    for (int b = 0; b < QW_SPEC_MAX_OUT; b++) {
        e->d_allowed_mask[b] = (uint32_t *)pool_take(e->state_slab, &st_off, e->mask_words * sizeof(uint32_t));
        e->d_allowed_mask_id[b] = 0ULL;
    }
    e->d_presence     = (uint8_t *)pool_take(e->state_slab, &st_off, (size_t)e->w->cfg.vocab_size);
    e->d_tok_counts   = (uint16_t *)pool_take(e->state_slab, &st_off, (size_t)e->w->cfg.vocab_size * sizeof(uint16_t));
    e->d_ext_logits   = (float *)pool_take(e->state_slab, &st_off, (size_t)e->w->cfg.vocab_size * sizeof(float));
    e->d_bias_ids     = (int32_t *)pool_take(e->state_slab, &st_off, (size_t)QW_MAX_LOGIT_BIAS * sizeof(int32_t));
    e->d_bias_vals    = (float *)pool_take(e->state_slab, &st_off, (size_t)QW_MAX_LOGIT_BIAS * sizeof(float));
    e->ple_conv_state = (uint16_t *)pool_take(e->state_slab, &st_off, 8192u * 9u * sizeof(uint16_t));
    float *gdn_s_base = (float *)pool_take(e->state_slab, &st_off, (size_t)QW_NUM_GDN_LAYERS * 32u * 128u * 128u * sizeof(float));
    uint16_t *gdn_c_base = (uint16_t *)pool_take(e->state_slab, &st_off, (size_t)QW_NUM_GDN_LAYERS * 8192u * 3u * sizeof(uint16_t));
    for (int i = 0; i < QW_NUM_GDN_LAYERS; i++) {
        e->gdn_states[i] = gdn_s_base + (size_t)i * (32u * 128u * 128u);
        e->gdn_conv_states[i] = gdn_c_base + (size_t)i * (8192u * 3u);
    }

    for (int st_i = 0; st_i < QW_PLE_STAGE_SLOTS; st_i++) {
        if (cudaHostAlloc((void **)&e->h_ple_fp8_stage[st_i], (size_t)QW_PREFILL_CHUNK * 2048u,
                          cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc((void **)&e->h_pos3d_stage[st_i], (size_t)QW_PREFILL_CHUNK * 3u * sizeof(int32_t),
                          cudaHostAllocDefault) != cudaSuccess ||
            cudaEventCreateWithFlags(&e->h2d_stage_done[st_i], cudaEventDisableTiming) != cudaSuccess) {
            qw_close(e);
            return NULL;
        }
    }
    e->h_embed_hc = e->h_embed_stage[0];
    e->h_ple_fp8 = e->h_ple_fp8_stage[0];
    e->h_pos3d = e->h_pos3d_stage[0];

    e->ple_async = qw_ple_async_create(
        e->w->host_embed_tokens, e->w->cfg.vocab_size,
        e->w->host_ple_table, e->w->ple_table_rows,
        e->w->ple_multipliers, e->w->ple_head_vocab_sizes, e->w->ple_head_offsets,
        QW_PREFILL_CHUNK,
        e->h_embed_stage, e->h_ple_fp8_stage, e->h_pos3d_stage);
    if (!e->ple_async) {
        qw_close(e);
        return NULL;
    }

    e->use_fast_decode = 1;
    e->use_fast_prefill = 1;

    if (qw_scratch_alloc(&e->sc, QW_PREFILL_CHUNK, e->max_blocks, e->w->cfg.vocab_size) != 0 ||
        qw_sample_scratch_alloc(&e->sample_sc, e->w->cfg.vocab_size) != 0) {
        qw_close(e);
        return NULL;
    }
    e->live_logits = e->sc.logits;

    if (e->mtp.enabled) {
        size_t v = (size_t)e->w->cfg.vocab_size;
        size_t max_ext = (size_t)(QW_MTP_MAX_VERIFY - 1);
        size_t mh_bytes = 0;
        pool_take(NULL, &mh_bytes, (size_t)QW_MTP_MAX_VERIFY * 2048u * 2u);
        pool_take(NULL, &mh_bytes, (size_t)QW_MTP_MAX_VERIFY * 2048u);
        pool_take(NULL, &mh_bytes, (size_t)QW_MTP_MAX_VERIFY * sizeof(int));
        pool_take(NULL, &mh_bytes, sizeof(int));
        mh_bytes = align256_sz(mh_bytes);

        size_t md_bytes = 0;
        pool_take(NULL, &md_bytes, (size_t)QW_MTP_MAX_VERIFY * 2048u * 2u);
        pool_take(NULL, &md_bytes, 2048u * 2u);
        pool_take(NULL, &md_bytes, (size_t)QW_MTP_MAX_VERIFY * sizeof(int));
        pool_take(NULL, &md_bytes, sizeof(int));
        pool_take(NULL, &md_bytes, 8192u * 2u);
        pool_take(NULL, &md_bytes, 8192u * 2u);
        pool_take(NULL, &md_bytes, 8192u * 2u);
        pool_take(NULL, &md_bytes, (size_t)QW_MTP_MAX_VERIFY * 8192u * 2u);
        pool_take(NULL, &md_bytes, (size_t)QW_MTP_MAX_VERIFY * v * sizeof(float));
        pool_take(NULL, &md_bytes, v * sizeof(float));
        pool_take(NULL, &md_bytes, (size_t)QW_MTP_MAX_SELF_DRAFT * v * sizeof(float));
        pool_take(NULL, &md_bytes, v * sizeof(float));
        pool_take(NULL, &md_bytes, (size_t)QW_NUM_GDN_LAYERS * max_ext * 8192u * 2u);
        pool_take(NULL, &md_bytes, (size_t)QW_NUM_GDN_LAYERS * max_ext * 8192u * 2u);
        pool_take(NULL, &md_bytes, (size_t)QW_NUM_GDN_LAYERS * max_ext * 32u * 2u);
        pool_take(NULL, &md_bytes, (size_t)QW_NUM_GDN_LAYERS * max_ext * 32u * 2u);
        pool_take(NULL, &md_bytes, max_ext * 8192u * 2u);
        pool_take(NULL, &md_bytes, (size_t)QW_KV_MAX_QSA_LAYERS * 4u * 128u * 2u);
        pool_take(NULL, &md_bytes, (size_t)QW_KV_MAX_QSA_LAYERS * (size_t)QW_MTP_MAX_VERIFY * 128u * 2u);
        pool_take(NULL, &md_bytes, (size_t)QW_KV_MAX_QSA_LAYERS * 3u * sizeof(int32_t));
        pool_take(NULL, &md_bytes, (size_t)QW_NUM_GDN_LAYERS * 32u * 128u * 128u * sizeof(float));
        pool_take(NULL, &md_bytes, (size_t)QW_NUM_GDN_LAYERS * 8192u * 3u * sizeof(uint16_t));
        pool_take(NULL, &md_bytes, 2u * (size_t)QW_NUM_GDN_LAYERS * sizeof(float *));
        pool_take(NULL, &md_bytes, 2u * (size_t)QW_NUM_GDN_LAYERS * sizeof(uint16_t *));
        pool_take(NULL, &md_bytes, (size_t)QW_NUM_GDN_LAYERS * sizeof(const uint16_t *));
        pool_take(NULL, &md_bytes, (size_t)QW_NUM_GDN_LAYERS * sizeof(const uint16_t *));
        pool_take(NULL, &md_bytes, (size_t)QW_KV_MAX_QSA_LAYERS * sizeof(uint16_t *));
        pool_take(NULL, &md_bytes, v);
        md_bytes = align256_sz(md_bytes);

        if (cudaHostAlloc((void **)&e->mtp.h_slab, mh_bytes, cudaHostAllocDefault) != cudaSuccess ||
            alloc_dev((void **)&e->mtp.slab, md_bytes) != 0) {
            qw_close(e);
            return NULL;
        }
        size_t mho = 0;
        e->mtp.h_embed_batch = (uint16_t *)pool_take(e->mtp.h_slab, &mho, (size_t)QW_MTP_MAX_VERIFY * 2048u * 2u);
        e->mtp.h_ple_batch   = (uint8_t *)pool_take(e->mtp.h_slab, &mho, (size_t)QW_MTP_MAX_VERIFY * 2048u);
        e->mtp.h_pos_vec     = (int *)pool_take(e->mtp.h_slab, &mho, (size_t)QW_MTP_MAX_VERIFY * sizeof(int));
        e->mtp.h_mtp_pos     = (int *)pool_take(e->mtp.h_slab, &mho, sizeof(int));

        size_t mdo = 0;
        e->mtp.d_embed_batch      = (uint16_t *)pool_take(e->mtp.slab, &mdo, (size_t)QW_MTP_MAX_VERIFY * 2048u * 2u);
        e->mtp.d_mtp_embed        = (uint16_t *)pool_take(e->mtp.slab, &mdo, 2048u * 2u);
        e->mtp.d_pos_vec          = (int *)pool_take(e->mtp.slab, &mdo, (size_t)QW_MTP_MAX_VERIFY * sizeof(int));
        e->mtp.d_mtp_pos          = (int *)pool_take(e->mtp.slab, &mdo, sizeof(int));
        e->mtp.last_res_hc        = (uint16_t *)pool_take(e->mtp.slab, &mdo, 8192u * 2u);
        e->mtp.draft_in_hc        = (uint16_t *)pool_take(e->mtp.slab, &mdo, 8192u * 2u);
        e->mtp.draft_out_hc       = (uint16_t *)pool_take(e->mtp.slab, &mdo, 8192u * 2u);
        e->mtp.verify_res_hc      = (uint16_t *)pool_take(e->mtp.slab, &mdo, (size_t)QW_MTP_MAX_VERIFY * 8192u * 2u);
        e->mtp.verify_logits      = (float *)pool_take(e->mtp.slab, &mdo, (size_t)QW_MTP_MAX_VERIFY * v * sizeof(float));
        e->mtp.draft_logits       = (float *)pool_take(e->mtp.slab, &mdo, v * sizeof(float));
        e->mtp.q_probs            = (float *)pool_take(e->mtp.slab, &mdo, (size_t)QW_MTP_MAX_SELF_DRAFT * v * sizeof(float));
        e->mtp.p_prob             = (float *)pool_take(e->mtp.slab, &mdo, v * sizeof(float));
        e->mtp.spec_gdn_qkv_in    = (uint16_t *)pool_take(e->mtp.slab, &mdo, (size_t)QW_NUM_GDN_LAYERS * max_ext * 8192u * 2u);
        e->mtp.spec_gdn_qkv_conv  = (uint16_t *)pool_take(e->mtp.slab, &mdo, (size_t)QW_NUM_GDN_LAYERS * max_ext * 8192u * 2u);
        e->mtp.spec_gdn_a         = (uint16_t *)pool_take(e->mtp.slab, &mdo, (size_t)QW_NUM_GDN_LAYERS * max_ext * 32u * 2u);
        e->mtp.spec_gdn_b         = (uint16_t *)pool_take(e->mtp.slab, &mdo, (size_t)QW_NUM_GDN_LAYERS * max_ext * 32u * 2u);
        e->mtp.spec_ple_norm_conv = (uint16_t *)pool_take(e->mtp.slab, &mdo, max_ext * 8192u * 2u);
        e->mtp.qsa_tail_bak       = (uint16_t *)pool_take(e->mtp.slab, &mdo, (size_t)QW_KV_MAX_QSA_LAYERS * 4u * 128u * 2u);
        e->mtp.qsa_idxk_bak       = (uint16_t *)pool_take(e->mtp.slab, &mdo, (size_t)QW_KV_MAX_QSA_LAYERS * (size_t)QW_MTP_MAX_VERIFY * 128u * 2u);
        e->mtp.qsa_tail_pos3d_bak = (int32_t *)pool_take(e->mtp.slab, &mdo, (size_t)QW_KV_MAX_QSA_LAYERS * 3u * sizeof(int32_t));
        float *gdn_alt_s_base     = (float *)pool_take(e->mtp.slab, &mdo, (size_t)QW_NUM_GDN_LAYERS * 32u * 128u * 128u * sizeof(float));
        uint16_t *gdn_alt_c_base  = (uint16_t *)pool_take(e->mtp.slab, &mdo, (size_t)QW_NUM_GDN_LAYERS * 8192u * 3u * sizeof(uint16_t));
        for (int i = 0; i < QW_NUM_GDN_LAYERS; i++) {
            e->mtp.gdn_states_alt[i] = gdn_alt_s_base + (size_t)i * (32u * 128u * 128u);
            e->mtp.gdn_conv_states_alt[i] = gdn_alt_c_base + (size_t)i * (8192u * 3u);
        }
        float **d_gsp_base        = (float **)pool_take(e->mtp.slab, &mdo, 2u * (size_t)QW_NUM_GDN_LAYERS * sizeof(float *));
        uint16_t **d_gcp_base     = (uint16_t **)pool_take(e->mtp.slab, &mdo, 2u * (size_t)QW_NUM_GDN_LAYERS * sizeof(uint16_t *));
        e->mtp.d_gdn_state_ptrs[0]= d_gsp_base;
        e->mtp.d_gdn_state_ptrs[1]= d_gsp_base + QW_NUM_GDN_LAYERS;
        e->mtp.d_gdn_conv_ptrs[0] = d_gcp_base;
        e->mtp.d_gdn_conv_ptrs[1] = d_gcp_base + QW_NUM_GDN_LAYERS;
        e->mtp.d_gdn_alog_ptrs    = (const uint16_t **)pool_take(e->mtp.slab, &mdo, (size_t)QW_NUM_GDN_LAYERS * sizeof(const uint16_t *));
        e->mtp.d_gdn_dt_ptrs      = (const uint16_t **)pool_take(e->mtp.slab, &mdo, (size_t)QW_NUM_GDN_LAYERS * sizeof(const uint16_t *));
        e->mtp.d_qsa_tail_ptrs    = (uint16_t **)pool_take(e->mtp.slab, &mdo, (size_t)QW_KV_MAX_QSA_LAYERS * sizeof(uint16_t *));
        e->mtp.d_temp_presence    = (uint8_t *)pool_take(e->mtp.slab, &mdo, v);

        const uint16_t *h_alog[QW_NUM_GDN_LAYERS];
        const uint16_t *h_dt[QW_NUM_GDN_LAYERS];
        int gi = 0;
        for (int l = 0; l < QW_MAX_LAYERS; l++) {
            if (!e->w->layers[l].is_qsa) {
                h_alog[gi] = e->w->layers[l].gdn.a_log;
                h_dt[gi] = e->w->layers[l].gdn.dt_bias;
                gi++;
            }
        }
        if (cudaMemcpy(e->mtp.d_gdn_state_ptrs[0], e->gdn_states, sizeof(e->gdn_states), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(e->mtp.d_gdn_state_ptrs[1], e->mtp.gdn_states_alt, sizeof(e->mtp.gdn_states_alt), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(e->mtp.d_gdn_conv_ptrs[0], e->gdn_conv_states, sizeof(e->gdn_conv_states), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(e->mtp.d_gdn_conv_ptrs[1], e->mtp.gdn_conv_states_alt, sizeof(e->mtp.gdn_conv_states_alt), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(e->mtp.d_gdn_alog_ptrs, h_alog, sizeof(h_alog), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(e->mtp.d_gdn_dt_ptrs, h_dt, sizeof(h_dt), cudaMemcpyHostToDevice) != cudaSuccess) {
            qw_close(e);
            return NULL;
        }
    }

    /*
     * Allocate extra live GPU recurrent states for batch seqs 1..max_batch-1 in ONE coalesced slab
     * BEFORE qw_kv_tiered_alloc so hot_blocks automatically sizes inside the 23.50 GiB VRAM cap!
     */
    if (e->max_batch > 1) {
        size_t v = (size_t)e->w->cfg.vocab_size;
        int n_qsa_l = e->mtp.enabled ? QW_KV_MAX_QSA_LAYERS : QW_KV_NUM_QSA_LAYERS;

        size_t bh_bytes = 0;
        pool_take(NULL, &bh_bytes, (size_t)QW_MAX_BATCH * 2048u * sizeof(uint16_t));
        pool_take(NULL, &bh_bytes, (size_t)QW_MAX_BATCH * 2048u);
        pool_take(NULL, &bh_bytes, sizeof(qw_batch_step_desc));
        bh_bytes = align256_sz(bh_bytes);

        size_t bd_bytes = 0;
        pool_take(NULL, &bd_bytes, (size_t)QW_MAX_BATCH * 2048u * sizeof(uint16_t));
        pool_take(NULL, &bd_bytes, sizeof(qw_batch_step_desc));
        pool_take(NULL, &bd_bytes, (size_t)QW_MAX_BATCH * 8192u * sizeof(uint16_t));
        pool_take(NULL, &bd_bytes, (size_t)(QW_MAX_BATCH - 1) * v * sizeof(float));
        if (!e->mtp.enabled) {
            pool_take(NULL, &bd_bytes, (size_t)QW_MAX_BATCH * v * sizeof(float));
        }
        for (int sid = 1; sid < e->max_batch; sid++) {
            pool_take(NULL, &bd_bytes, 8192u * 9u * sizeof(uint16_t));
            pool_take(NULL, &bd_bytes, (size_t)QW_KV_MAX_QSA_LAYERS * 3u * sizeof(int32_t));
            pool_take(NULL, &bd_bytes, 2048u * sizeof(uint16_t));
            pool_take(NULL, &bd_bytes, v);
            pool_take(NULL, &bd_bytes, v * sizeof(uint16_t));
            if (e->mtp.enabled) pool_take(NULL, &bd_bytes, 8192u * sizeof(uint16_t));
            pool_take(NULL, &bd_bytes, (size_t)QW_NUM_GDN_LAYERS * 32u * 128u * 128u * sizeof(float));
            pool_take(NULL, &bd_bytes, (size_t)QW_NUM_GDN_LAYERS * 8192u * 3u * sizeof(uint16_t));
            pool_take(NULL, &bd_bytes, (size_t)n_qsa_l * 4u * 128u * sizeof(uint16_t));
        }
        bd_bytes = align256_sz(bd_bytes);

        if (cudaHostAlloc((void **)&e->batch.h_slab, bh_bytes, cudaHostAllocDefault) != cudaSuccess ||
            alloc_dev((void **)&e->batch.slab, bd_bytes) != 0) {
            qw_close(e);
            return NULL;
        }
        size_t bho = 0;
        e->batch.h_embed   = (uint16_t *)pool_take(e->batch.h_slab, &bho, (size_t)QW_MAX_BATCH * 2048u * sizeof(uint16_t));
        e->batch.h_ple_fp8 = (uint8_t *)pool_take(e->batch.h_slab, &bho, (size_t)QW_MAX_BATCH * 2048u);
        e->batch.h_desc    = (qw_batch_step_desc *)pool_take(e->batch.h_slab, &bho, sizeof(qw_batch_step_desc));

        size_t bdo = 0;
        e->batch.d_embed          = (uint16_t *)pool_take(e->batch.slab, &bdo, (size_t)QW_MAX_BATCH * 2048u * sizeof(uint16_t));
        e->batch.d_desc           = (qw_batch_step_desc *)pool_take(e->batch.slab, &bdo, sizeof(qw_batch_step_desc));
        e->batch.d_prev_res_hc    = (uint16_t *)pool_take(e->batch.slab, &bdo, (size_t)QW_MAX_BATCH * 8192u * sizeof(uint16_t));
        e->batch.extra_seq_logits = (float *)pool_take(e->batch.slab, &bdo, (size_t)(QW_MAX_BATCH - 1) * v * sizeof(float));
        if (e->mtp.enabled) {
            e->batch.logits_work = e->mtp.verify_logits;
            e->batch.owns_logits_work = 0;
        } else {
            e->batch.logits_work = (float *)pool_take(e->batch.slab, &bdo, (size_t)QW_MAX_BATCH * v * sizeof(float));
            e->batch.owns_logits_work = 0;
        }

        for (int sid = 1; sid < e->max_batch; sid++) {
            qw_batch_seq *sq = &e->seq[sid];
            sq->token_history = (int32_t *)malloc((size_t)e->max_context * sizeof(int32_t));
            if (!sq->token_history) {
                qw_close(e);
                return NULL;
            }
            sq->ple_conv_state   = (uint16_t *)pool_take(e->batch.slab, &bdo, 8192u * 9u * sizeof(uint16_t));
            sq->d_qsa_tail_pos3d = (int32_t *)pool_take(e->batch.slab, &bdo, (size_t)QW_KV_MAX_QSA_LAYERS * 3u * sizeof(int32_t));
            sq->final_hidden     = (uint16_t *)pool_take(e->batch.slab, &bdo, 2048u * sizeof(uint16_t));
            sq->d_presence       = (uint8_t *)pool_take(e->batch.slab, &bdo, v);
            sq->d_tok_counts     = (uint16_t *)pool_take(e->batch.slab, &bdo, v * sizeof(uint16_t));
            sq->last_res_hc      = e->mtp.enabled ? (uint16_t *)pool_take(e->batch.slab, &bdo, 8192u * sizeof(uint16_t)) : NULL;
            float *sg_base       = (float *)pool_take(e->batch.slab, &bdo, (size_t)QW_NUM_GDN_LAYERS * 32u * 128u * 128u * sizeof(float));
            uint16_t *sc_base    = (uint16_t *)pool_take(e->batch.slab, &bdo, (size_t)QW_NUM_GDN_LAYERS * 8192u * 3u * sizeof(uint16_t));
            uint16_t *st_base    = (uint16_t *)pool_take(e->batch.slab, &bdo, (size_t)n_qsa_l * 4u * 128u * sizeof(uint16_t));
            for (int i = 0; i < QW_NUM_GDN_LAYERS; i++) {
                sq->gdn_states[i] = sg_base + (size_t)i * (32u * 128u * 128u);
                sq->gdn_conv_states[i] = sc_base + (size_t)i * (8192u * 3u);
            }
            for (int l = 0; l < n_qsa_l; l++) {
                sq->qsa_tail[l] = st_base + (size_t)l * (4u * 128u);
            }
            sq->logits = e->batch.extra_seq_logits + (size_t)(sid - 1) * v;
            sq->live_logits = sq->logits;
            qw_ple_init(&sq->ple_host_state, e->w->cfg.eos_token_id);
        }
    }

    if (e->opt.kv_dtype == QW_KV_INT8) {
        int n_qsa_layers = e->mtp.enabled ? QW_KV_MAX_QSA_LAYERS : QW_KV_NUM_QSA_LAYERS;
        qw_kv_host_prep *prep = e->kv_prep;
        e->kv_prep = NULL;
        if (qw_kv_tiered_alloc_with_prep(&e->kv_i8, e->max_context, n_qsa_layers,
                                         e->opt.vram_reserve_bytes, prep) != 0) {
            qw_close(e);
            return NULL;
        }
        e->kv_i8.evict_cb = radix_evict_cb;
        e->kv_i8.evict_ctx = e;
        for (int i = 0; i < QW_NUM_QSA_LAYERS; i++) {
            e->qsa_tail[i] = e->kv_i8.tail_buf[i];
        }
        if (e->mtp.enabled &&
            cudaMemcpy(e->mtp.d_qsa_tail_ptrs, e->kv_i8.tail_buf,
                       (size_t)QW_KV_MAX_QSA_LAYERS * sizeof(uint16_t *), cudaMemcpyHostToDevice) != cudaSuccess) {
            qw_close(e);
            return NULL;
        }
    } else {
        size_t kv_layer_bytes = (size_t)e->max_context * 2u * 256u * sizeof(uint16_t);
        size_t pool_layer_bytes = (size_t)e->max_blocks * 128u * sizeof(uint16_t);
        for (int i = 0; i < QW_NUM_QSA_LAYERS; i++) {
            if (alloc_dev((void **)&e->qsa_k_cache[i], kv_layer_bytes) != 0 ||
                alloc_dev((void **)&e->qsa_v_cache[i], kv_layer_bytes) != 0 ||
                alloc_dev((void **)&e->qsa_tail[i], 4u * 128u * sizeof(uint16_t)) != 0 ||
                alloc_dev((void **)&e->qsa_pooled_k[i], pool_layer_bytes) != 0) {
                qw_close(e);
                return NULL;
            }
        }
    }

    /* Wire seq[0] to alias the primary engine state (0 extra VRAM, zero-copy B=1 <-> B=2..4!). */
    e->seq[0].token_history = e->token_history;
    e->seq[0].ple_conv_state = e->ple_conv_state;
    for (int i = 0; i < QW_NUM_GDN_LAYERS; i++) {
        e->seq[0].gdn_states[i] = e->gdn_states[i];
        e->seq[0].gdn_conv_states[i] = e->gdn_conv_states[i];
    }
    for (int l = 0; l < QW_NUM_QSA_LAYERS; l++) {
        e->seq[0].qsa_tail[l] = e->qsa_tail[l];
    }
    if (e->opt.kv_dtype == QW_KV_INT8 && e->mtp.enabled) {
        e->seq[0].qsa_tail[QW_NUM_QSA_LAYERS] = e->kv_i8.tail_buf[QW_NUM_QSA_LAYERS];
    }
    e->seq[0].d_qsa_tail_pos3d = e->d_qsa_tail_pos3d;
    e->seq[0].last_res_hc = e->mtp.enabled ? e->mtp.last_res_hc : NULL;
    e->seq[0].final_hidden = e->sc.final_hidden;
    e->seq[0].logits = e->sc.logits;
    e->seq[0].live_logits = e->sc.logits;
    e->seq[0].d_presence = e->d_presence;
    e->seq[0].d_tok_counts = e->d_tok_counts;
    e->seq[0].is_identity = 1;

    if (qw_engine_reset(e) != 0) {
        qw_close(e);
        return NULL;
    }
    /* Start non-blocking cancellable background prefault of embed_tokens + ple_fp8 after boot finishes. */
    qw_weights_start_bg_prefault(e->w);
    return e;
}

void qw_close(qw_engine *e) {
    if (!e) return;
    if (e->ple_async) {
        qw_ple_async_destroy(e->ple_async);
        e->ple_async = NULL;
    }
    if (e->kv_prep) {
        qw_kv_host_prep_discard(e->kv_prep);
        e->kv_prep = NULL;
    }
    if (e->stream) {
        cudaStreamSynchronize(e->stream);
    }
    if (e->graph_l0) cudaGraphExecDestroy(e->graph_l0);
    if (e->graph_l1_39) cudaGraphExecDestroy(e->graph_l1_39);
    for (int b = 0; b <= QW_MAX_BATCH; b++) {
        if (e->batch.graph_l0[b]) cudaGraphExecDestroy(e->batch.graph_l0[b]);
        if (e->batch.graph_l1_39[b]) cudaGraphExecDestroy(e->batch.graph_l1_39[b]);
    }
    if (e->mtp.mtp_draft_graph) cudaGraphExecDestroy(e->mtp.mtp_draft_graph);
    for (int bk = 0; bk < 2; bk++) {
        for (int b = 0; b <= QW_MTP_MAX_VERIFY; b++) {
            if (e->mtp.verify_graph_l0[bk][b]) cudaGraphExecDestroy(e->mtp.verify_graph_l0[bk][b]);
            if (e->mtp.verify_graph_l1_39[bk][b]) cudaGraphExecDestroy(e->mtp.verify_graph_l1_39[bk][b]);
        }
        for (int k = 0; k < QW_MTP_MAX_VERIFY; k++) {
            if (e->mtp.commit_graph[bk][k]) cudaGraphExecDestroy(e->mtp.commit_graph[bk][k]);
            if (e->mtp.commit_graph_full[bk][k]) cudaGraphExecDestroy(e->mtp.commit_graph_full[bk][k]);
        }
    }
    for (int k = 0; k < QW_MTP_MAX_VERIFY; k++) {
        if (e->mtp.commit_graph_flip[k]) cudaGraphExecDestroy(e->mtp.commit_graph_flip[k]);
        if (e->mtp.commit_graph_full_flip[k]) cudaGraphExecDestroy(e->mtp.commit_graph_full_flip[k]);
    }
    if (e->batch.h_slab) cudaFreeHost(e->batch.h_slab);
    cudaFree(e->batch.slab);
    for (int sid = 1; sid < QW_MAX_BATCH; sid++) {
        free(e->seq[sid].token_history);
    }
    if (e->mtp.h_slab) cudaFreeHost(e->mtp.h_slab);
    cudaFree(e->mtp.slab);
    qw_vision_runtime_free(&e->vis_rt);
    if (e->owns_dumper && e->dumper) qw_dumper_close(e->dumper);
    (void)qw_radix_clear(e);
    if (e->opt.kv_dtype == QW_KV_INT8) {
        qw_kv_tiered_free(&e->kv_i8);
        for (int i = 0; i < QW_NUM_QSA_LAYERS; i++) e->qsa_tail[i] = NULL;
    } else {
        for (int i = 0; i < QW_NUM_QSA_LAYERS; i++) {
            cudaFree(e->qsa_k_cache[i]);
            cudaFree(e->qsa_v_cache[i]);
            cudaFree(e->qsa_tail[i]);
            cudaFree(e->qsa_pooled_k[i]);
        }
    }
    cudaFree(e->state_slab);
    qw_sample_scratch_free(&e->sample_sc);
    qw_scratch_free(&e->sc);
    for (int st_i = 0; st_i < QW_PLE_STAGE_SLOTS; st_i++) {
        if (e->h_embed_stage[st_i]) cudaFreeHost(e->h_embed_stage[st_i]);
        if (e->h_ple_fp8_stage[st_i]) cudaFreeHost(e->h_ple_fp8_stage[st_i]);
        if (e->h_pos3d_stage[st_i]) cudaFreeHost(e->h_pos3d_stage[st_i]);
        if (e->h2d_stage_done[st_i]) cudaEventDestroy(e->h2d_stage_done[st_i]);
    }
    if (e->h_small_slab) cudaFreeHost(e->h_small_slab);
    free(e->h_mtp_vis_emb);
    if (e->chunk_done) cudaEventDestroy(e->chunk_done);
    if (e->h2d_done) cudaEventDestroy(e->h2d_done);
    if (e->stream) cudaStreamDestroy(e->stream);
    /* Free parked slots strictly BEFORE e->snapshots (which owns the shared pinned stage buffer). */
    for (int si = 0; si < QW_MAX_SLOTS; si++) {
        qw_snapshot_pool_free(&e->slots[si].snapshots);
        qw_snapshot_item_free(&e->slots[si].active_state);
        qw_kv_snapshot_free(&e->slots[si].kv_snap);
        free(e->slots[si].token_history);
        e->slots[si].token_history = NULL;
        e->slots[si].token_cap = 0;
        e->slots[si].occupied = 0;
        e->slots[si].pos = 0;
    }
    qw_snapshot_pool_free(&e->snapshots);
    qw_prompt_lookup_free(&e->lookup);
    free(e->h_ple_rows);
    free(e->token_history);
    qw_weights_close(e->w);
    free(e);
}

void qw_engine_set_dumper(qw_engine *e, qw_dumper *d, int dump_from_pos, int dump_layers) {
    if (!e) return;
    if (e->owns_dumper && e->dumper) {
        qw_dumper_close(e->dumper);
    }
    e->dumper = d;
    e->dump_from_pos = dump_from_pos;
    e->dump_layers = dump_layers;
    e->owns_dumper = 0;
}

int qw_set_dump_dir(qw_engine *e, const char *dir) {
    if (!e) return -1;
    if (e->owns_dumper && e->dumper) {
        qw_dumper_close(e->dumper);
    }
    e->dumper = NULL;
    e->owns_dumper = 0;
    if (!dir) return 0;
    e->dumper = qw_dumper_open(dir);
    if (!e->dumper) return -1;
    e->dump_from_pos = 0;
    e->dump_layers = 1;
    e->owns_dumper = 1;
    return 0;
}

int qw_engine_pos(const qw_engine *e) {
    return e ? load_pos(e) : -1;
}

void qw_engine_set_fast_decode(qw_engine *e, int enable) {
    if (e) e->use_fast_decode = (enable != 0);
}

void qw_engine_set_fast_prefill(qw_engine *e, int enable) {
    if (e) e->use_fast_prefill = (enable != 0);
}

int qw_vocab_size(const qw_engine *e) {
    return (e && e->w) ? e->w->cfg.vocab_size : -1;
}

int qw_pos(const qw_engine *e) {
    return qw_engine_pos(e);
}

int qw_history(const qw_engine *e, int32_t *out, int max_n) {
    if (!e || (!out && max_n > 0) || max_n < 0) return -1;
    int pos = load_pos(e);
    int n = (pos < max_n) ? pos : max_n;
    if (n > 0) {
        memcpy(out, e->token_history, (size_t)n * sizeof(int32_t));
    }
    return pos;
}

int qw_save_snapshot(qw_engine *e) {
    int pos = e ? load_pos(e) : 0;
    if (!e || pos <= 0) return -1;
    if (ensure_gdn_bank0(e) != 0) return -1;
    const uint16_t *d_fh = e->logits_valid ? e->sc.final_hidden : NULL;
    const uint16_t *d_mr = e->mtp.enabled ? e->mtp.last_res_hc : NULL;
    const uint16_t *d_mt = e->mtp.enabled ? e->kv_i8.tail_buf[QW_NUM_QSA_LAYERS] : NULL;
    int rc = qw_snapshot_save_mrope(
        &e->snapshots, pos, e->rope_delta, e->d_qsa_tail_pos3d,
        &e->ple_host_state, d_fh, d_mr, d_mt,
        e->ple_conv_state, e->gdn_states, e->gdn_conv_states, e->qsa_tail, e->stream);
    if (rc == 0) {
        e->h2d_pending = 0;
        if (e->opt.kv_dtype == QW_KV_INT8 && !e->batch_mode) {
            (void)radix_insert_seq(e, 0, 0);
        }
    }
    return rc;
}

static size_t read_self_vmrss_bytes(void) {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return 0;
    char line[256];
    size_t rss = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmRSS:", 6) == 0) {
            unsigned long kb = 0;
            if (sscanf(line + 6, "%lu", &kb) == 1) {
                rss = (size_t)kb * 1024u;
            }
            break;
        }
    }
    fclose(f);
    return rss;
}

int qw_mem_info(
    const qw_engine *e,
    size_t *vram_used,
    size_t *vram_total,
    size_t *host_rss,
    int *n_snapshots
) {
    if (!e) return -1;
    size_t vfree = 0, vtot = 0;
    if (cudaMemGetInfo(&vfree, &vtot) != cudaSuccess) return -1;
    if (vram_used) *vram_used = vtot - vfree;
    if (vram_total) *vram_total = vtot;
    if (host_rss) *host_rss = read_self_vmrss_bytes();
    if (n_snapshots) *n_snapshots = qw_snapshot_pool_count(&e->snapshots);
    return 0;
}

static int enqueue_decode_layer_fast(
    qw_engine *e,
    int l,
    int gdn_i,
    int qsa_i,
    cudaStream_t st
) {
    const qw_weights *w = e->w;
    const qw_layer_weights *lw = &w->layers[l];
    qw_scratch *s = &e->sc;
    const float eps = w->cfg.rms_norm_eps;
    const float theta = w->cfg.rope_theta;
    const int i8d = w->dense_is_int8;
    const int i8kv = (e->opt.kv_dtype == QW_KV_INT8);

    cudaError_t err = i8d
        ? qw_hc_mix_from_xn_i8_fast(
              s->hc_xn,
              lw->attn_hc.mix_down_i8.q, lw->attn_hc.mix_down_i8.scale,
              lw->attn_hc.mix_up_i8.q, lw->attn_hc.mix_up_i8.scale,
              lw->attn_hc.block_inject_i8.q, lw->attn_hc.block_inject_i8.scale,
              s->cur, s->inject, s->hc_lo, st)
        : qw_hc_mix_from_xn_fast(
              s->hc_xn, lw->attn_hc.mix_down, lw->attn_hc.mix_up, lw->attn_hc.block_inject,
              s->cur, s->inject, s->hc_lo, st);
    if (err != cudaSuccess) return -1;

    if (!lw->is_qsa) {
        if (i8d) {
            err = qw_gemv4_i8_gdn_conv1d_fast(
                lw->gdn.in_proj_qkv_i8.q, lw->gdn.in_proj_qkv_i8.scale, s->qkv_conv, 8192,
                lw->gdn.in_proj_z_i8.q, lw->gdn.in_proj_z_i8.scale, s->z, 4096,
                lw->gdn.in_proj_b_i8.q, lw->gdn.in_proj_b_i8.scale, s->b, 32,
                lw->gdn.in_proj_a_i8.q, lw->gdn.in_proj_a_i8.scale, s->a, 32,
                s->cur, 2048, lw->gdn.conv1d, e->gdn_conv_states[gdn_i], st);
            if (err != cudaSuccess ||
                qw_gdn_recurrent_step_fast(
                    s->qkv_conv, s->b, s->a, lw->gdn.a_log, lw->gdn.dt_bias,
                    e->gdn_states[gdn_i], s->gdn_core, st) != cudaSuccess ||
                qw_rmsnorm_gated_bf16_fast(s->gdn_core, s->z, lw->gdn.norm, s->gdn_normed, 32, 128, eps, st) != cudaSuccess ||
                qw_gemv_i8_fast(lw->gdn.out_proj_i8.q, lw->gdn.out_proj_i8.scale, s->gdn_normed, s->branch_out, 2048, 4096, st) != cudaSuccess) {
                return -1;
            }
        } else {
            err = qw_gemv4_bf16_fast(
                lw->gdn.in_proj_qkv, s->qkv, 8192,
                lw->gdn.in_proj_z, s->z, 4096,
                lw->gdn.in_proj_b, s->b, 32,
                lw->gdn.in_proj_a, s->a, 32,
                s->cur, 2048, st);
            if (err != cudaSuccess ||
                qw_gdn_conv1d_step_fast(s->qkv, lw->gdn.conv1d, e->gdn_conv_states[gdn_i], s->qkv_conv, st) != cudaSuccess ||
                qw_gdn_recurrent_step_fast(
                    s->qkv_conv, s->b, s->a, lw->gdn.a_log, lw->gdn.dt_bias,
                    e->gdn_states[gdn_i], s->gdn_core, st) != cudaSuccess ||
                qw_rmsnorm_gated_bf16_fast(s->gdn_core, s->z, lw->gdn.norm, s->gdn_normed, 32, 128, eps, st) != cudaSuccess ||
                qw_gemv_bf16_fast(lw->gdn.out_proj, s->gdn_normed, s->branch_out, 2048, 4096, st) != cudaSuccess) {
                return -1;
            }
        }
    } else {
        err = i8d
            ? qw_gemv4_i8_fast(
                  lw->qsa.q_proj_i8.q, lw->qsa.q_proj_i8.scale, s->qg, 8192,
                  lw->qsa.k_proj_i8.q, lw->qsa.k_proj_i8.scale, s->k_raw, 512,
                  lw->qsa.v_proj_i8.q, lw->qsa.v_proj_i8.scale, s->v_raw, 512,
                  lw->qsa.idx_qk_proj_i8.q, lw->qsa.idx_qk_proj_i8.scale, s->idx_qk, 640,
                  s->cur, 2048, st)
            : qw_gemv4_bf16_fast(
                  lw->qsa.q_proj, s->qg, 8192,
                  lw->qsa.k_proj, s->k_raw, 512,
                  lw->qsa.v_proj, s->v_raw, 512,
                  lw->qsa.idx_qk_proj, s->idx_qk, 640,
                  s->cur, 2048, st);
        if (err != cudaSuccess) return -1;

        if (i8kv) {
            if (qw_qsa_prep_all_i8_fast_delta(
                    s->qg, s->k_raw, s->v_raw, s->idx_qk,
                    lw->qsa.q_norm, lw->qsa.k_norm, lw->qsa.idx_q_norm, lw->qsa.idx_k_norm,
                    e->d_decode_pos, e->d_rope_delta, 0, e->kv_i8.hot_blocks, eps, theta,
                    s->q, s->gate,
                    e->kv_i8.vram_kv[qsa_i], e->kv_i8.host_kv_dev[qsa_i], e->kv_i8.vram_slot[qsa_i],
                    s->iq, e->kv_i8.tail_buf[qsa_i], e->d_qsa_tail_pos3d + (size_t)qsa_i * 3u,
                    e->kv_i8.pooled_k_q[qsa_i], e->kv_i8.pooled_k_s[qsa_i],
                    st) != cudaSuccess ||
                qw_qsa_indexer_score_and_topk_i8_fast(
                    s->iq, e->kv_i8.pooled_k_q[qsa_i], e->kv_i8.pooled_k_s[qsa_i],
                    e->d_decode_pos, s->idx_scores,
                    e->kv_i8.idx_hist11, e->kv_i8.idx_meta,
                    e->kv_i8.idx_strict_blk, e->kv_i8.idx_eq_blk, e->kv_i8.idx_eq_key,
                    s->topk_idx, st) != cudaSuccess ||
                qw_qsa_attn_step_i8_fast(
                    s->q, s->gate,
                    e->kv_i8.vram_kv[qsa_i], e->kv_i8.host_kv_dev[qsa_i], e->kv_i8.vram_slot[qsa_i],
                    s->topk_idx, s->qsa_m_part, s->qsa_l_part, s->qsa_o_part,
                    s->attn_gated, st) != cudaSuccess) {
                return -1;
            }
        } else {
            if (qw_qsa_prep_all_fast(
                    s->qg, s->k_raw, s->v_raw, s->idx_qk,
                    lw->qsa.q_norm, lw->qsa.k_norm, lw->qsa.idx_q_norm, lw->qsa.idx_k_norm,
                    e->d_decode_pos, eps, theta,
                    s->q, s->gate, e->qsa_k_cache[qsa_i], e->qsa_v_cache[qsa_i],
                    s->iq, e->qsa_tail[qsa_i], e->qsa_pooled_k[qsa_i], st) != cudaSuccess ||
                qw_qsa_indexer_score_and_topk_fast(
                    s->iq, e->qsa_pooled_k[qsa_i], e->d_decode_pos,
                    s->idx_scores, s->topk_idx, st) != cudaSuccess ||
                qw_qsa_attn_step_fast(
                    s->q, s->gate, e->qsa_k_cache[qsa_i], e->qsa_v_cache[qsa_i],
                    s->topk_idx, s->qsa_m_part, s->qsa_l_part, s->qsa_o_part,
                    s->attn_gated, st) != cudaSuccess) {
                return -1;
            }
        }
        err = i8d
            ? qw_gemv_i8_fast(lw->qsa.o_proj_i8.q, lw->qsa.o_proj_i8.scale, s->attn_gated, s->branch_out, 2048, 4096, st)
            : qw_gemv_bf16_fast(lw->qsa.o_proj, s->attn_gated, s->branch_out, 2048, 4096, st);
        if (err != cudaSuccess) return -1;
    }

    if (qw_hc_scatter_add_and_norm_fast(
            s->res_hc, s->branch_out, s->inject, lw->mlp_hc.hc_norm, s->hc_xn, eps, st) != cudaSuccess) {
        return -1;
    }
    err = i8d
        ? qw_hc_mix_from_xn_i8_fast(
              s->hc_xn,
              lw->mlp_hc.mix_down_i8.q, lw->mlp_hc.mix_down_i8.scale,
              lw->mlp_hc.mix_up_i8.q, lw->mlp_hc.mix_up_i8.scale,
              lw->mlp_hc.block_inject_i8.q, lw->mlp_hc.block_inject_i8.scale,
              s->cur, s->inject, s->hc_lo, st)
        : qw_hc_mix_from_xn_fast(
              s->hc_xn, lw->mlp_hc.mix_down, lw->mlp_hc.mix_up, lw->mlp_hc.block_inject,
              s->cur, s->inject, s->hc_lo, st);
    if (err != cudaSuccess) return -1;

    err = i8d
        ? qw_moe_router_and_shared_gate_up_i8_fast(
              s->cur,
              lw->moe.router_gate_i8.q, lw->moe.router_gate_i8.scale,
              lw->moe.shared_gate_i8.q, lw->moe.shared_gate_i8.scale,
              lw->moe.shared_up_i8.q, lw->moe.shared_up_i8.scale,
              lw->moe.shared_gate_inp_i8.q, lw->moe.shared_gate_inp_i8.scale,
              s->router_logits, s->sh_gate, s->sh_scalar, st)
        : qw_moe_router_and_shared_gate_up_fast(
              s->cur, lw->moe.router_gate, lw->moe.shared_gate, lw->moe.shared_up, lw->moe.shared_gate_inp,
              s->router_logits, s->sh_gate, s->sh_scalar, st);
    if (err != cudaSuccess ||
        qw_moe_topk_and_gate_up_nvfp4_fast(
            s->cur, s->router_logits,
            lw->moe.gate_up.qdata, lw->moe.gate_up.scales, lw->moe.gate_up.tensor_scale,
            s->top_idx, s->top_w, s->exp_act, st) != cudaSuccess) {
        return -1;
    }
    if (i8d && l + 1 == w->cfg.ple_layer_idx) {
        /* Layer 0 MLP right before Layer 1 PLE: fuse scatter directly into MoE down (-1 standalone scatter launch). */
        err = qw_moe_down_shared_i8_combine_hc_scatter_fast(
            s->exp_act, s->top_idx, s->top_w,
            lw->moe.down.qdata, lw->moe.down.scales, lw->moe.down.tensor_scale,
            s->sh_gate, lw->moe.shared_down_i8.q, lw->moe.shared_down_i8.scale,
            s->sh_scalar, s->inject, s->res_hc, st);
        if (err != cudaSuccess) return -1;
        return 0;
    }
    err = i8d
        ? qw_moe_down_shared_i8_combine_fast(
              s->exp_act, s->top_idx, s->top_w,
              lw->moe.down.qdata, lw->moe.down.scales, lw->moe.down.tensor_scale,
              s->sh_gate, lw->moe.shared_down_i8.q, lw->moe.shared_down_i8.scale,
              s->sh_scalar, s->branch_out, st)
        : qw_moe_down_shared_combine_fast(
              s->exp_act, s->top_idx, s->top_w,
              lw->moe.down.qdata, lw->moe.down.scales, lw->moe.down.tensor_scale,
              s->sh_gate, lw->moe.shared_down, s->sh_scalar, s->branch_out, st);
    if (err != cudaSuccess) return -1;

    if (l + 1 == w->cfg.ple_layer_idx) {
        if (qw_hc_scatter_add_naive(s->res_hc, s->branch_out, s->inject, st) != cudaSuccess) {
            return -1;
        }
    } else {
        const uint16_t *next_norm = (l + 1 < QW_MAX_LAYERS)
            ? w->layers[l + 1].attn_hc.hc_norm
            : w->final_hc.hc_norm;
        if (qw_hc_scatter_add_and_norm_fast(
                s->res_hc, s->branch_out, s->inject, next_norm, s->hc_xn, eps, st) != cudaSuccess) {
            return -1;
        }
    }
    return 0;
}

static int capture_decode_graphs(qw_engine *e) {
    if (e->graphs_ready) return 0;
    const qw_weights *w = e->w;
    qw_scratch *s = &e->sc;
    cudaStream_t st = e->stream;
    const float eps = w->cfg.rms_norm_eps;
    const int i8d = w->dense_is_int8;

    if (w->cfg.ple_layer_idx != 1 || w->layers[0].is_qsa) {
        return -1;
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) return -1;

    /* Graph 1: embed_one + decode_pos H2D -> broadcast -> Layer 0. */
    cudaGraph_t g0 = NULL;
    if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return -1;
    int rc0 = 0;
    if (cudaMemcpyAsync(s->embed_one, e->h_embed_one, 2048u * sizeof(uint16_t),
                        cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(e->d_decode_pos, e->h_decode_pos, sizeof(int),
                        cudaMemcpyHostToDevice, st) != cudaSuccess ||
        qw_broadcast_embed_fast(s->embed_one, s->res_hc, st) != cudaSuccess ||
        qw_hc_norm_fast(s->res_hc, w->layers[0].attn_hc.hc_norm, s->hc_xn, eps, st) != cudaSuccess ||
        enqueue_decode_layer_fast(e, 0, 0, 0, st) != 0) {
        rc0 = -1;
    }
    if (cudaStreamEndCapture(st, &g0) != cudaSuccess || rc0 != 0 || !g0) {
        if (g0) cudaGraphDestroy(g0);
        return -1;
    }
    if (cudaGraphInstantiate(&e->graph_l0, g0, 0) != cudaSuccess) {
        cudaGraphDestroy(g0);
        e->graph_l0 = NULL;
        return -1;
    }
    cudaGraphDestroy(g0);

    /* Graph 2: ple_fp8 H2D -> Layer 1 PLE -> Layers 1..39 -> final HC -> lm_head. */
    cudaGraph_t g1 = NULL;
    if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        cudaGraphExecDestroy(e->graph_l0);
        e->graph_l0 = NULL;
        return -1;
    }
    int rc1 = 0;
    if (cudaMemcpyAsync(s->ple_fp8, e->h_ple_fp8, 2048u, cudaMemcpyHostToDevice, st) != cudaSuccess) {
        rc1 = -1;
    }
    if (rc1 == 0) {
        cudaError_t ple_err = i8d
            ? qw_ple_step_i8_fast(
                  s->ple_fp8, s->res_hc,
                  w->ple.key_proj_i8.q, w->ple.key_proj_i8.scale,
                  w->ple.value_proj_i8.q, w->ple.value_proj_i8.scale,
                  w->ple.norm_key, w->ple.norm_query, w->ple.norm_conv, w->ple.conv1d,
                  e->ple_conv_state, NULL,
                  s->ple_emb, s->ple_key, s->ple_query, s->ple_val, s->ple_gated, s->ple_norm_conv,
                  1, eps, st)
            : qw_ple_step_fast(
                  s->ple_fp8, s->res_hc,
                  w->ple.key_proj, w->ple.value_proj,
                  w->ple.norm_key, w->ple.norm_query, w->ple.norm_conv, w->ple.conv1d,
                  e->ple_conv_state, NULL,
                  s->ple_emb, s->ple_key, s->ple_query, s->ple_val, s->ple_gated, s->ple_norm_conv,
                  1, eps, st);
        if (ple_err != cudaSuccess ||
            qw_hc_norm_fast(s->res_hc, w->layers[1].attn_hc.hc_norm, s->hc_xn, eps, st) != cudaSuccess) {
            rc1 = -1;
        }
    }
    int gdn_i = 1;
    int qsa_i = 0;
    for (int l = 1; l < QW_MAX_LAYERS && rc1 == 0; l++) {
        if (enqueue_decode_layer_fast(e, l, gdn_i, qsa_i, st) != 0) {
            rc1 = -1;
            break;
        }
        if (w->layers[l].is_qsa) qsa_i++;
        else gdn_i++;
    }
    if (rc1 == 0) {
        cudaError_t fh_err = i8d
            ? qw_hc_mix_from_xn_i8_fast(
                  s->hc_xn,
                  w->final_hc.mix_down_i8.q, w->final_hc.mix_down_i8.scale,
                  w->final_hc.mix_up_i8.q, w->final_hc.mix_up_i8.scale,
                  NULL, NULL, s->final_hidden, NULL, s->hc_lo, st)
            : qw_hc_mix_from_xn_fast(
                  s->hc_xn, w->final_hc.mix_down, w->final_hc.mix_up, NULL,
                  s->final_hidden, NULL, s->hc_lo, st);
        cudaError_t lm_err = (fh_err == cudaSuccess)
            ? (i8d
                ? qw_gemv_i8_to_f32_fast(
                      w->lm_head_i8.q, w->lm_head_i8.scale, s->final_hidden, s->logits, w->cfg.vocab_size, 2048, st)
                : qw_gemv_bf16_to_f32_fast(
                      w->lm_head, s->final_hidden, s->logits, w->cfg.vocab_size, 2048, st))
            : fh_err;
        if (lm_err != cudaSuccess) {
            rc1 = -1;
        }
    }
    if (cudaStreamEndCapture(st, &g1) != cudaSuccess || rc1 != 0 || !g1) {
        if (g1) cudaGraphDestroy(g1);
        cudaGraphExecDestroy(e->graph_l0);
        e->graph_l0 = NULL;
        return -1;
    }
    if (cudaGraphInstantiate(&e->graph_l1_39, g1, 0) != cudaSuccess) {
        cudaGraphDestroy(g1);
        cudaGraphExecDestroy(e->graph_l0);
        e->graph_l0 = NULL;
        e->graph_l1_39 = NULL;
        return -1;
    }
    cudaGraphDestroy(g1);

    e->graphs_ready = 1;
    return 0;
}

/* ======================= STAGE 7 MTP HELPERS & CUDA GRAPHS ======================= */

static int mtp_advance_kv_only_paged_ex(
    qw_engine *e,
    int seq_id,                      /* 0..max_batch-1 */
    int paged,                       /* 0 = legacy B=1 identity, 1 = paged blk_table[seq_id] */
    const int32_t *tokens,           /* optional if pinned_embeds != NULL */
    const uint16_t *pinned_embeds,   /* optional pinned [T, 2048] bf16 on host (zero-copy H2D!) */
    const uint16_t *prev_res_hc,     /* [T, 8192] bf16 on GPU */
    const int32_t *d_pos3d,          /* optional [T, 3] device M-RoPE positions */
    int mtp_start_pos,
    int T
) {
    if (!e->mtp.enabled || T <= 0) return 0;
    const qw_weights *w = e->w;
    const qw_mtp_weights *m = &w->mtp;
    const qw_layer_weights *mlw = &m->layer;
    qw_scratch *s = &e->sc;
    cudaStream_t st = e->stream;
    const float eps = w->cfg.rms_norm_eps;
    const float theta = m->rope_theta;
    const int qsa_i = QW_NUM_QSA_LAYERS; /* layer 10 */
    qw_batch_seq *sq = &e->seq[seq_id];
    uint16_t *tail_buf = paged ? sq->qsa_tail[qsa_i] : e->kv_i8.tail_buf[qsa_i];
    int32_t *d_tp3 = (paged ? sq->d_qsa_tail_pos3d : e->d_qsa_tail_pos3d) + (size_t)qsa_i * 3u;
    const int32_t *d_blk_table = paged ? e->kv_i8.blk_tables_dev[seq_id] : NULL;
    int seq_rope_delta = paged ? sq->rope_delta : e->rope_delta;

    uint16_t *d_emb = NULL;
    int use_small_unpaged = (!paged && T <= QW_MTP_MAX_VERIFY && d_pos3d == NULL && pinned_embeds == NULL);
    if (use_small_unpaged) {
        if (e->h2d_pending) {
            if (cudaEventSynchronize(e->h2d_done) != cudaSuccess) return -1;
            e->h2d_pending = 0;
        }
        for (int t = 0; t < T; t++) {
            const uint16_t *src = w->host_embed_tokens + (size_t)tokens[t] * 2048u;
            memcpy(e->mtp.h_embed_batch + (size_t)t * 2048u, src, 2048u * sizeof(uint16_t));
            e->mtp.h_pos_vec[t] = mtp_start_pos + t;
        }
        if (cudaMemcpyAsync(e->mtp.d_embed_batch, e->mtp.h_embed_batch,
                            (size_t)T * 2048u * sizeof(uint16_t), cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaMemcpyAsync(e->mtp.d_pos_vec, e->mtp.h_pos_vec,
                            (size_t)T * sizeof(int), cudaMemcpyHostToDevice, st) != cudaSuccess) {
            return -1;
        }
        d_emb = e->mtp.d_embed_batch;
    } else if (pinned_embeds != NULL) {
        /* Caller holds pinned_embeds valid until its staging slot's h2d event fires -> zero CPU copy & zero stall! */
        if (cudaMemcpyAsync(s->cur, pinned_embeds,
                            (size_t)T * 2048u * sizeof(uint16_t), cudaMemcpyHostToDevice, st) != cudaSuccess) {
            return -1;
        }
        d_emb = s->cur;
    } else {
        if (e->h2d_stage_pending[0]) {
            if (cudaEventSynchronize(e->h2d_stage_done[0]) != cudaSuccess) return -1;
            e->h2d_stage_pending[0] = 0;
        }
        if (e->h2d_pending) {
            if (cudaEventSynchronize(e->h2d_done) != cudaSuccess) return -1;
            e->h2d_pending = 0;
        }
        for (int t = 0; t < T; t++) {
            const uint16_t *src = w->host_embed_tokens + (size_t)tokens[t] * 2048u;
            memcpy(e->h_embed_hc + (size_t)t * 2048u, src, 2048u * sizeof(uint16_t));
        }
        if (cudaMemcpyAsync(s->cur, e->h_embed_hc,
                            (size_t)T * 2048u * sizeof(uint16_t), cudaMemcpyHostToDevice, st) != cudaSuccess) {
            return -1;
        }
        d_emb = s->cur;
    }

    /* 1. MtpLayerHC input fusion -> s->res_hc [T, 8192] */
    if (qw_mtp_prep_input_i8_fast(
            d_emb, prev_res_hc,
            m->pre_fc_norm_embed, m->pre_fc_norm_hidden,
            m->fc_embedding_i8.q, m->fc_embedding_i8.scale,
            m->fc_hidden_i8.q, m->fc_hidden_i8.scale,
            s->res_hc, s->ple_emb, s->ple_key, s->ple_val,
            T, eps, st) != cudaSuccess) {
        return -1;
    }

    /* 2. mtp.layers.0 attn_hc -> s->cur [T, 2048] + K/V/idx_qk -> update MTP KV & pool (rope_offset = 1!) */
    if (use_small_unpaged) {
        if (qw_hc_mix_i8_batch_fast(
                s->res_hc, mlw->attn_hc.hc_norm,
                mlw->attn_hc.mix_down_i8.q, mlw->attn_hc.mix_down_i8.scale,
                mlw->attn_hc.mix_up_i8.q, mlw->attn_hc.mix_up_i8.scale,
                mlw->attn_hc.block_inject_i8.q, mlw->attn_hc.block_inject_i8.scale,
                s->cur, s->inject, s->hc_xn, s->hc_lo, T, eps, st) != cudaSuccess ||
            qw_gemv4_i8_batch_fast(
                mlw->qsa.k_proj_i8.q, mlw->qsa.k_proj_i8.scale, s->k_raw, 512,
                mlw->qsa.v_proj_i8.q, mlw->qsa.v_proj_i8.scale, s->v_raw, 512,
                mlw->qsa.idx_qk_proj_i8.q, mlw->qsa.idx_qk_proj_i8.scale, s->idx_qk, 640,
                NULL, NULL, NULL, 0,
                s->cur, T, 2048, st) != cudaSuccess) {
            return -1;
        }
        if (qw_qsa_prep_all_i8_batch_fast(
                NULL, s->k_raw, s->v_raw, s->idx_qk,
                NULL, mlw->qsa.k_norm, NULL, mlw->qsa.idx_k_norm,
                e->mtp.d_pos_vec, e->d_rope_delta, 1, e->kv_i8.hot_blocks, eps, theta,
                NULL, NULL,
                e->kv_i8.vram_kv[qsa_i], e->kv_i8.host_kv_dev[qsa_i], e->kv_i8.vram_slot[qsa_i],
                NULL, tail_buf, d_tp3,
                e->kv_i8.pooled_k_q[qsa_i], e->kv_i8.pooled_k_s[qsa_i], T, st) != cudaSuccess) {
            return -1;
        }
    } else {
        int roff = 1 + seq_rope_delta;
        if (qw_hc_mix_chunk_i8_fast(
                s->res_hc, mlw->attn_hc.hc_norm,
                mlw->attn_hc.mix_down_i8.q, mlw->attn_hc.mix_down_i8.scale,
                mlw->attn_hc.mix_up_i8.q, mlw->attn_hc.mix_up_i8.scale,
                mlw->attn_hc.block_inject_i8.q, mlw->attn_hc.block_inject_i8.scale,
                s->cur, s->inject, s->hc_xn, s->hc_lo, s->hc_up, T, eps, st) != cudaSuccess ||
            qw_gemm_i8_tc(mlw->qsa.k_proj_i8.q, mlw->qsa.k_proj_i8.scale, s->cur, s->k_raw, T, 512, 2048, st) != cudaSuccess ||
            qw_gemm_i8_tc(mlw->qsa.v_proj_i8.q, mlw->qsa.v_proj_i8.scale, s->cur, s->v_raw, T, 512, 2048, st) != cudaSuccess ||
            qw_gemm_i8_tc(mlw->qsa.idx_qk_proj_i8.q, mlw->qsa.idx_qk_proj_i8.scale, s->cur, s->idx_qk, T, 640, 2048, st) != cudaSuccess) {
            return -1;
        }
        if (paged) {
            if (qw_qsa_pool_only_chunk_i8_paged_mrope(
                    s->idx_qk, mlw->qsa.idx_k_norm, mtp_start_pos, roff, d_pos3d, d_tp3, d_blk_table,
                    T, e->max_blocks, eps, theta,
                    tail_buf, e->kv_i8.pooled_k_q[qsa_i], e->kv_i8.pooled_k_s[qsa_i], st) != cudaSuccess ||
                qw_qsa_prep_kv_chunk_i8_paged_mrope(
                    NULL, s->k_raw, s->v_raw, NULL, mlw->qsa.k_norm,
                    mtp_start_pos, roff, d_pos3d, d_blk_table, T, e->kv_i8.hot_blocks, eps, theta,
                    NULL, NULL, e->kv_i8.vram_kv[qsa_i], e->kv_i8.host_kv_dev[qsa_i], e->kv_i8.vram_slot[qsa_i],
                    st) != cudaSuccess) {
                return -1;
            }
        } else {
            if (qw_qsa_pool_only_chunk_i8_fast_mrope(
                    s->idx_qk, mlw->qsa.idx_k_norm, mtp_start_pos, roff, d_pos3d, d_tp3,
                    T, e->max_blocks, eps, theta,
                    tail_buf, e->kv_i8.pooled_k_q[qsa_i], e->kv_i8.pooled_k_s[qsa_i], st) != cudaSuccess ||
                qw_qsa_prep_kv_chunk_i8_fast_mrope(
                    NULL, s->k_raw, s->v_raw, NULL, mlw->qsa.k_norm,
                    mtp_start_pos, roff, d_pos3d, T, e->kv_i8.hot_blocks, eps, theta,
                    NULL, NULL, e->kv_i8.vram_kv[qsa_i], e->kv_i8.host_kv_dev[qsa_i], e->kv_i8.vram_slot[qsa_i],
                    st) != cudaSuccess) {
                return -1;
            }
        }
    }

    if (pinned_embeds == NULL) {
        if (cudaEventRecord(e->h2d_done, st) != cudaSuccess) return -1;
        e->h2d_pending = 1;
    }
    if (!paged) {
        e->mtp.kv_pos = mtp_start_pos + T;
    } else {
        sq->mtp_kv_pos = mtp_start_pos + T;
        if (seq_id == 0) e->mtp.kv_pos = sq->mtp_kv_pos;
    }
    return 0;
}

static int mtp_advance_kv_only(
    qw_engine *e,
    const int32_t *tokens,
    const uint16_t *prev_res_hc,
    int mtp_start_pos,
    int T
) {
    return mtp_advance_kv_only_paged_ex(e, 0, 0, tokens, NULL, prev_res_hc, NULL, mtp_start_pos, T);
}

static int capture_mtp_draft_graph(qw_engine *e) {
    if (e->mtp.mtp_draft_graph) return 0;
    const qw_weights *w = e->w;
    const qw_mtp_weights *m = &w->mtp;
    const qw_layer_weights *mlw = &m->layer;
    qw_scratch *s = &e->sc;
    cudaStream_t st = e->stream;
    const float eps = w->cfg.rms_norm_eps;
    const float theta = m->rope_theta;
    const int qsa_i = QW_NUM_QSA_LAYERS;

    if (cudaStreamSynchronize(st) != cudaSuccess) return -1;
    e->h2d_pending = 0;

    cudaGraph_t g = NULL;
    if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return -1;

    int rc = 0;
    if (cudaMemcpyAsync(e->mtp.d_mtp_embed, e->h_embed_one, 2048u * sizeof(uint16_t),
                        cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(e->mtp.d_mtp_pos, e->mtp.h_mtp_pos, sizeof(int),
                        cudaMemcpyHostToDevice, st) != cudaSuccess ||
        qw_mtp_prep_input_i8_fast(
            e->mtp.d_mtp_embed, e->mtp.draft_in_hc,
            m->pre_fc_norm_embed, m->pre_fc_norm_hidden,
            m->fc_embedding_i8.q, m->fc_embedding_i8.scale,
            m->fc_hidden_i8.q, m->fc_hidden_i8.scale,
            s->res_hc, s->ple_emb, s->ple_key, s->ple_val,
            1, eps, st) != cudaSuccess ||
        qw_hc_mix_i8_fast(
            s->res_hc, mlw->attn_hc.hc_norm,
            mlw->attn_hc.mix_down_i8.q, mlw->attn_hc.mix_down_i8.scale,
            mlw->attn_hc.mix_up_i8.q, mlw->attn_hc.mix_up_i8.scale,
            mlw->attn_hc.block_inject_i8.q, mlw->attn_hc.block_inject_i8.scale,
            s->cur, s->inject, s->hc_xn, s->hc_lo, eps, st) != cudaSuccess ||
        qw_gemv4_i8_fast(
            mlw->qsa.q_proj_i8.q, mlw->qsa.q_proj_i8.scale, s->qg, 8192,
            mlw->qsa.k_proj_i8.q, mlw->qsa.k_proj_i8.scale, s->k_raw, 512,
            mlw->qsa.v_proj_i8.q, mlw->qsa.v_proj_i8.scale, s->v_raw, 512,
            mlw->qsa.idx_qk_proj_i8.q, mlw->qsa.idx_qk_proj_i8.scale, s->idx_qk, 640,
            s->cur, 2048, st) != cudaSuccess ||
        qw_qsa_prep_all_i8_fast_delta(
            s->qg, s->k_raw, s->v_raw, s->idx_qk,
            mlw->qsa.q_norm, mlw->qsa.k_norm, mlw->qsa.idx_q_norm, mlw->qsa.idx_k_norm,
            e->mtp.d_mtp_pos, e->d_rope_delta, 1, e->kv_i8.hot_blocks, eps, theta,
            s->q, s->gate,
            e->kv_i8.vram_kv[qsa_i], e->kv_i8.host_kv_dev[qsa_i], e->kv_i8.vram_slot[qsa_i],
            s->iq, e->kv_i8.tail_buf[qsa_i], e->d_qsa_tail_pos3d + (size_t)qsa_i * 3u,
            e->kv_i8.pooled_k_q[qsa_i], e->kv_i8.pooled_k_s[qsa_i],
            st) != cudaSuccess ||
        qw_qsa_indexer_score_and_topk_i8_fast(
            s->iq, e->kv_i8.pooled_k_q[qsa_i], e->kv_i8.pooled_k_s[qsa_i],
            e->mtp.d_mtp_pos, s->idx_scores,
            e->kv_i8.idx_hist11, e->kv_i8.idx_meta,
            e->kv_i8.idx_strict_blk, e->kv_i8.idx_eq_blk, e->kv_i8.idx_eq_key,
            s->topk_idx, st) != cudaSuccess ||
        qw_qsa_attn_step_i8_fast(
            s->q, s->gate,
            e->kv_i8.vram_kv[qsa_i], e->kv_i8.host_kv_dev[qsa_i], e->kv_i8.vram_slot[qsa_i],
            s->topk_idx, s->qsa_m_part, s->qsa_l_part, s->qsa_o_part,
            s->attn_gated, st) != cudaSuccess ||
        qw_gemv_i8_fast(
            mlw->qsa.o_proj_i8.q, mlw->qsa.o_proj_i8.scale, s->attn_gated,
            s->branch_out, 2048, 4096, st) != cudaSuccess ||
        qw_hc_scatter_add_and_norm_fast(
            s->res_hc, s->branch_out, s->inject, mlw->mlp_hc.hc_norm, s->hc_xn, eps, st) != cudaSuccess ||
        qw_hc_mix_from_xn_i8_fast(
            s->hc_xn,
            mlw->mlp_hc.mix_down_i8.q, mlw->mlp_hc.mix_down_i8.scale,
            mlw->mlp_hc.mix_up_i8.q, mlw->mlp_hc.mix_up_i8.scale,
            mlw->mlp_hc.block_inject_i8.q, mlw->mlp_hc.block_inject_i8.scale,
            s->cur, s->inject, s->hc_lo, st) != cudaSuccess ||
        qw_moe_router_and_shared_gate_up_i8_fast(
            s->cur,
            mlw->moe.router_gate_i8.q, mlw->moe.router_gate_i8.scale,
            mlw->moe.shared_gate_i8.q, mlw->moe.shared_gate_i8.scale,
            mlw->moe.shared_up_i8.q, mlw->moe.shared_up_i8.scale,
            mlw->moe.shared_gate_inp_i8.q, mlw->moe.shared_gate_inp_i8.scale,
            s->router_logits, s->sh_gate, s->sh_scalar, st) != cudaSuccess ||
        qw_moe_topk_and_gate_up_nvfp4_fast(
            s->cur, s->router_logits,
            mlw->moe.gate_up.qdata, mlw->moe.gate_up.scales, mlw->moe.gate_up.tensor_scale,
            s->top_idx, s->top_w, s->exp_act, st) != cudaSuccess ||
        qw_moe_down_shared_i8_combine_fast(
            s->exp_act, s->top_idx, s->top_w,
            mlw->moe.down.qdata, mlw->moe.down.scales, mlw->moe.down.tensor_scale,
            s->sh_gate, mlw->moe.shared_down_i8.q, mlw->moe.shared_down_i8.scale,
            s->sh_scalar, s->branch_out, st) != cudaSuccess ||
        qw_hc_scatter_add_and_norm_fast(
            s->res_hc, s->branch_out, s->inject, m->final_hc.hc_norm, s->hc_xn, eps, st) != cudaSuccess ||
        cudaMemcpyAsync(e->mtp.draft_out_hc, s->res_hc, 8192u * sizeof(uint16_t),
                        cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
        qw_hc_mix_from_xn_i8_fast(
            s->hc_xn,
            m->final_hc.mix_down_i8.q, m->final_hc.mix_down_i8.scale,
            m->final_hc.mix_up_i8.q, m->final_hc.mix_up_i8.scale,
            NULL, NULL, s->cur, NULL, s->hc_lo, st) != cudaSuccess ||
        (m->has_draft_lmhead
            ? qw_gemv_nvfp4_shortlist_to_f32_fast(
                  m->lm_head_draft.qdata, m->lm_head_draft.scales, m->lm_head_draft.tensor_scale,
                  s->cur, e->mtp.draft_logits,
                  e->mtp.shortlist_v, e->mtp.shortlist_tail_start, w->cfg.vocab_size, 2048, st)
            : qw_gemv_i8_shortlist_to_f32_fast(
                  w->lm_head_i8.q, w->lm_head_i8.scale, s->cur, e->mtp.draft_logits,
                  e->mtp.shortlist_v, e->mtp.shortlist_tail_start, w->cfg.vocab_size, 2048, st)) != cudaSuccess) {
        rc = -1;
    }

    if (cudaStreamEndCapture(st, &g) != cudaSuccess || rc != 0 || !g) {
        if (g) cudaGraphDestroy(g);
        return -1;
    }
    if (cudaGraphInstantiate(&e->mtp.mtp_draft_graph, g, 0) != cudaSuccess) {
        cudaGraphDestroy(g);
        e->mtp.mtp_draft_graph = NULL;
        return -1;
    }
    cudaGraphDestroy(g);
    return 0;
}

static int enqueue_verify_layer_fast(
    qw_engine *e,
    int bank,
    int l,
    int gdn_i,
    int qsa_i,
    int B,
    cudaStream_t st
) {
    const qw_weights *w = e->w;
    const qw_layer_weights *lw = &w->layers[l];
    qw_scratch *s = &e->sc;
    const float eps = w->cfg.rms_norm_eps;
    const float theta = w->cfg.rope_theta;
    const size_t max_ext = (size_t)(QW_MTP_MAX_VERIFY - 1);
    const int alt = bank ^ 1;

    if (qw_hc_mix_from_xn_i8_batch_fast(
            s->hc_xn,
            lw->attn_hc.mix_down_i8.q, lw->attn_hc.mix_down_i8.scale,
            lw->attn_hc.mix_up_i8.q, lw->attn_hc.mix_up_i8.scale,
            lw->attn_hc.block_inject_i8.q, lw->attn_hc.block_inject_i8.scale,
            s->cur, s->inject, s->hc_lo, B, st) != cudaSuccess) {
        return -1;
    }

    if (!lw->is_qsa) {
        uint16_t *sp_in = e->mtp.spec_gdn_qkv_in + (size_t)gdn_i * max_ext * 8192u;
        uint16_t *sp_cv = e->mtp.spec_gdn_qkv_conv + (size_t)gdn_i * max_ext * 8192u;
        uint16_t *sp_a  = e->mtp.spec_gdn_a + (size_t)gdn_i * max_ext * 32u;
        uint16_t *sp_b  = e->mtp.spec_gdn_b + (size_t)gdn_i * max_ext * 32u;
        const uint16_t *conv_in = (bank == 0) ? e->gdn_conv_states[gdn_i] : e->mtp.gdn_conv_states_alt[gdn_i];
        uint16_t *conv_out      = (alt  == 0) ? e->gdn_conv_states[gdn_i] : e->mtp.gdn_conv_states_alt[gdn_i];
        const float *st_in      = (bank == 0) ? e->gdn_states[gdn_i]      : e->mtp.gdn_states_alt[gdn_i];
        float *st_out           = (alt  == 0) ? e->gdn_states[gdn_i]      : e->mtp.gdn_states_alt[gdn_i];
        if (qw_gemv4_i8_gdn_conv1d_verify_pingpong_fast(
                lw->gdn.in_proj_qkv_i8.q, lw->gdn.in_proj_qkv_i8.scale, s->qkv_conv, 8192,
                lw->gdn.in_proj_z_i8.q, lw->gdn.in_proj_z_i8.scale, s->z, 4096,
                lw->gdn.in_proj_b_i8.q, lw->gdn.in_proj_b_i8.scale, s->b, 32,
                lw->gdn.in_proj_a_i8.q, lw->gdn.in_proj_a_i8.scale, s->a, 32,
                s->cur, B, 2048, lw->gdn.conv1d, conv_in, conv_out, sp_in, st) != cudaSuccess ||
            qw_gdn_recurrent_verify_pingpong_fast(
                s->qkv_conv, s->b, s->a, lw->gdn.a_log, lw->gdn.dt_bias,
                st_in, st_out, s->gdn_core, sp_cv, sp_a, sp_b, B, st) != cudaSuccess ||
            qw_gdn_rmsnorm_gated_d128_batch_fast(
                s->gdn_core, s->z, lw->gdn.norm, s->gdn_normed, B, eps, st) != cudaSuccess ||
            qw_gemv_i8_batch_fast(
                lw->gdn.out_proj_i8.q, lw->gdn.out_proj_i8.scale, s->gdn_normed,
                s->branch_out, B, 2048, 4096, st) != cudaSuccess) {
            return -1;
        }
    } else {
        if (qw_gemv4_i8_batch_fast(
                lw->qsa.q_proj_i8.q, lw->qsa.q_proj_i8.scale, s->qg, 8192,
                lw->qsa.k_proj_i8.q, lw->qsa.k_proj_i8.scale, s->k_raw, 512,
                lw->qsa.v_proj_i8.q, lw->qsa.v_proj_i8.scale, s->v_raw, 512,
                lw->qsa.idx_qk_proj_i8.q, lw->qsa.idx_qk_proj_i8.scale, s->idx_qk, 640,
                s->cur, B, 2048, st) != cudaSuccess ||
            qw_qsa_tail_save_batch_ex(
                e->kv_i8.tail_buf[qsa_i], s->idx_qk,
                e->d_qsa_tail_pos3d + (size_t)qsa_i * 3u,
                e->mtp.qsa_tail_bak + (size_t)qsa_i * (4u * 128u),
                e->mtp.qsa_idxk_bak + (size_t)qsa_i * ((size_t)QW_MTP_MAX_VERIFY * 128u),
                e->mtp.qsa_tail_pos3d_bak + (size_t)qsa_i * 3u,
                B, st) != cudaSuccess) {
            return -1;
        }
        if (qw_qsa_prep_all_i8_batch_fast(
                s->qg, s->k_raw, s->v_raw, s->idx_qk,
                lw->qsa.q_norm, lw->qsa.k_norm, lw->qsa.idx_q_norm, lw->qsa.idx_k_norm,
                e->mtp.d_pos_vec, e->d_rope_delta, 0, e->kv_i8.hot_blocks, eps, theta,
                s->q, s->gate,
                e->kv_i8.vram_kv[qsa_i], e->kv_i8.host_kv_dev[qsa_i], e->kv_i8.vram_slot[qsa_i],
                s->iq, e->kv_i8.tail_buf[qsa_i],
                e->d_qsa_tail_pos3d + (size_t)qsa_i * 3u,
                e->kv_i8.pooled_k_q[qsa_i], e->kv_i8.pooled_k_s[qsa_i], B, st) != cudaSuccess ||
            qw_qsa_indexer_score_and_topk_i8_batch_fast(
                s->iq, e->kv_i8.pooled_k_q[qsa_i], e->kv_i8.pooled_k_s[qsa_i],
                e->mtp.d_pos_vec, e->max_blocks, s->idx_scores,
                e->kv_i8.idx_hist_batch, e->kv_i8.idx_meta,
                e->kv_i8.idx_strict_blk, e->kv_i8.idx_eq_blk, e->kv_i8.idx_eq_key,
                s->topk_idx, B, st) != cudaSuccess ||
            qw_qsa_attn_step_i8_batch_fast(
                s->q, s->gate,
                e->kv_i8.vram_kv[qsa_i], e->kv_i8.host_kv_dev[qsa_i], e->kv_i8.vram_slot[qsa_i],
                s->topk_idx,
                s->qsa_m_part, s->qsa_l_part, s->qsa_o_part,
                s->attn_gated, B, st) != cudaSuccess ||
            qw_gemv_i8_batch_fast(
                lw->qsa.o_proj_i8.q, lw->qsa.o_proj_i8.scale, s->attn_gated,
                s->branch_out, B, 2048, 4096, st) != cudaSuccess) {
            return -1;
        }
    }

    if (qw_hc_norm_scatter_batch_fast(
            s->res_hc, s->branch_out, s->inject, lw->mlp_hc.hc_norm, s->hc_xn, B, 1, eps, st) != cudaSuccess ||
        qw_hc_mix_from_xn_i8_batch_fast(
            s->hc_xn,
            lw->mlp_hc.mix_down_i8.q, lw->mlp_hc.mix_down_i8.scale,
            lw->mlp_hc.mix_up_i8.q, lw->mlp_hc.mix_up_i8.scale,
            lw->mlp_hc.block_inject_i8.q, lw->mlp_hc.block_inject_i8.scale,
            s->cur, s->inject, s->hc_lo, B, st) != cudaSuccess ||
        qw_moe_router_and_shared_gate_up_i8_batch_fast(
            s->cur,
            lw->moe.router_gate_i8.q, lw->moe.router_gate_i8.scale,
            lw->moe.shared_gate_i8.q, lw->moe.shared_gate_i8.scale,
            lw->moe.shared_up_i8.q, lw->moe.shared_up_i8.scale,
            lw->moe.shared_gate_inp_i8.q, lw->moe.shared_gate_inp_i8.scale,
            s->router_logits, s->sh_gate, s->sh_scalar, B, st) != cudaSuccess ||
        qw_moe_topk_and_gate_up_nvfp4_batch_fast(
            s->cur, s->router_logits,
            lw->moe.gate_up.qdata, lw->moe.gate_up.scales, lw->moe.gate_up.tensor_scale,
            s->top_idx, s->top_w, s->exp_act, B, st) != cudaSuccess) {
        return -1;
    }

    if (l + 1 == w->cfg.ple_layer_idx) {
        /* Layer 0 MLP right before Layer 1 PLE: fuse scatter into MoE down (-1 standalone scatter launch). */
        if (qw_moe_down_shared_i8_combine_hc_scatter_batch_fast(
                s->exp_act, s->top_idx, s->top_w,
                lw->moe.down.qdata, lw->moe.down.scales, lw->moe.down.tensor_scale,
                s->sh_gate, lw->moe.shared_down_i8.q, lw->moe.shared_down_i8.scale,
                s->sh_scalar, s->res_hc, s->inject, B, st) != cudaSuccess) {
            return -1;
        }
    } else {
        const uint16_t *next_norm = (l + 1 < QW_MAX_LAYERS)
            ? w->layers[l + 1].attn_hc.hc_norm
            : w->final_hc.hc_norm;
        if (qw_moe_down_shared_i8_combine_batch_fast(
                s->exp_act, s->top_idx, s->top_w,
                lw->moe.down.qdata, lw->moe.down.scales, lw->moe.down.tensor_scale,
                s->sh_gate, lw->moe.shared_down_i8.q, lw->moe.shared_down_i8.scale,
                s->sh_scalar, s->branch_out, B, st) != cudaSuccess ||
            qw_hc_norm_scatter_batch_fast(
                s->res_hc, s->branch_out, s->inject, next_norm, s->hc_xn, B, 1, eps, st) != cudaSuccess) {
            return -1;
        }
    }
    return 0;
}

static int capture_verify_graph(qw_engine *e, int bank, int B) {
    if (bank < 0 || bank > 1 || B < 2 || B > QW_MTP_MAX_VERIFY) return -1;
    if (e->mtp.verify_graph_l0[bank][B] && e->mtp.verify_graph_l1_39[bank][B]) return 0;

    const qw_weights *w = e->w;
    qw_scratch *s = &e->sc;
    cudaStream_t st = e->stream;
    const float eps = w->cfg.rms_norm_eps;

    if (w->cfg.ple_layer_idx != 1 || w->layers[0].is_qsa) return -1;
    if (cudaStreamSynchronize(st) != cudaSuccess) return -1;
    e->h2d_pending = 0;

    /* Split Graph 1 (L0): embed + pos_vec H2D -> L0 so host PLE gathers overlap behind Layer 0! */
    cudaGraph_t g0 = NULL;
    if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return -1;
    int rc0 = 0;
    if (cudaMemcpyAsync(e->mtp.d_embed_batch, e->mtp.h_embed_batch,
                        (size_t)B * 2048u * sizeof(uint16_t), cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(e->mtp.d_pos_vec, e->mtp.h_pos_vec,
                        (size_t)B * sizeof(int), cudaMemcpyHostToDevice, st) != cudaSuccess ||
        qw_embed_repeat_hc_batch_fast(e->mtp.d_embed_batch, s->res_hc, B, st) != cudaSuccess ||
        qw_hc_norm_scatter_batch_fast(s->res_hc, NULL, NULL, w->layers[0].attn_hc.hc_norm, s->hc_xn, B, 0, eps, st) != cudaSuccess ||
        enqueue_verify_layer_fast(e, bank, 0, 0, 0, B, st) != 0) {
        rc0 = -1;
    }
    if (cudaStreamEndCapture(st, &g0) != cudaSuccess || rc0 != 0 || !g0) {
        if (g0) cudaGraphDestroy(g0);
        return -1;
    }
    if (cudaGraphInstantiate(&e->mtp.verify_graph_l0[bank][B], g0, 0) != cudaSuccess) {
        cudaGraphDestroy(g0);
        e->mtp.verify_graph_l0[bank][B] = NULL;
        return -1;
    }
    cudaGraphDestroy(g0);

    /* Split Graph 2 (L1..39): ple_fp8 H2D -> L1 PLE -> L1..39 -> final HC -> lm_head. */
    cudaGraph_t g1 = NULL;
    if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        cudaGraphExecDestroy(e->mtp.verify_graph_l0[bank][B]);
        e->mtp.verify_graph_l0[bank][B] = NULL;
        return -1;
    }
    int rc1 = 0;
    if (cudaMemcpyAsync(s->ple_fp8, e->mtp.h_ple_batch,
                        (size_t)B * 2048u, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        qw_ple_verify_i8_batch_fast(
            s->ple_fp8, s->res_hc,
            w->ple.key_proj_i8.q, w->ple.key_proj_i8.scale,
            w->ple.value_proj_i8.q, w->ple.value_proj_i8.scale,
            w->ple.norm_key, w->ple.norm_query, w->ple.norm_conv, w->ple.conv1d,
            e->ple_conv_state, e->mtp.spec_ple_norm_conv,
            s->ple_emb, s->ple_key, s->ple_query, s->ple_val, s->ple_gated, s->ple_norm_conv,
            B, eps, st) != cudaSuccess ||
        qw_hc_norm_scatter_batch_fast(s->res_hc, NULL, NULL, w->layers[1].attn_hc.hc_norm, s->hc_xn, B, 0, eps, st) != cudaSuccess) {
        rc1 = -1;
    }
    int gdn_i = 1;
    int qsa_i = 0;
    for (int l = 1; l < QW_MAX_LAYERS && rc1 == 0; l++) {
        if (enqueue_verify_layer_fast(e, bank, l, gdn_i, qsa_i, B, st) != 0) {
            rc1 = -1;
            break;
        }
        if (w->layers[l].is_qsa) qsa_i++;
        else gdn_i++;
    }
    if (rc1 == 0) {
        if (cudaMemcpyAsync(e->mtp.verify_res_hc, s->res_hc, (size_t)B * 8192u * sizeof(uint16_t),
                            cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
            qw_hc_mix_from_xn_i8_batch_fast(
                s->hc_xn,
                w->final_hc.mix_down_i8.q, w->final_hc.mix_down_i8.scale,
                w->final_hc.mix_up_i8.q, w->final_hc.mix_up_i8.scale,
                NULL, NULL, s->cur, NULL, s->hc_lo, B, st) != cudaSuccess ||
            qw_gemv_i8_to_f32_batch_fast(
                w->lm_head_i8.q, w->lm_head_i8.scale, s->cur, e->mtp.verify_logits,
                B, w->cfg.vocab_size, 2048, st) != cudaSuccess) {
            rc1 = -1;
        }
    }
    if (cudaStreamEndCapture(st, &g1) != cudaSuccess || rc1 != 0 || !g1) {
        if (g1) cudaGraphDestroy(g1);
        cudaGraphExecDestroy(e->mtp.verify_graph_l0[bank][B]);
        e->mtp.verify_graph_l0[bank][B] = NULL;
        return -1;
    }
    if (cudaGraphInstantiate(&e->mtp.verify_graph_l1_39[bank][B], g1, 0) != cudaSuccess) {
        cudaGraphDestroy(g1);
        cudaGraphExecDestroy(e->mtp.verify_graph_l0[bank][B]);
        e->mtp.verify_graph_l0[bank][B] = NULL;
        e->mtp.verify_graph_l1_39[bank][B] = NULL;
        return -1;
    }
    cudaGraphDestroy(g1);
    return 0;
}

/*
 * Zero-copy captured Phase-D commit graph (supporting ping-pong GDN bank flip on full accept!):
 * - is_flip == 1 (full accept, n_commit_extra == D_eff >= 1): skips 126 MB GDN commit completely (0-byte bank flip!).
 * - is_flip == 0 (non-full accept, n_commit_extra < D_eff): commits n_gdn = 1 + n_extra tokens from S_0 on `bank`.
 * - is_full == 0: MTP KV already advanced for base_token in Phase A -> advances n_extra tokens.
 * - is_full == 1: Prompt-Lookup skipped Phase A MTP draft -> advances 1 + n_extra tokens.
 */
static int capture_commit_graph_ex(qw_engine *e, int bank, int n_extra, int is_full, int is_flip) {
    if (bank < 0 || bank > 1 || n_extra < 0 || n_extra >= QW_MTP_MAX_VERIFY) return -1;
    if (!is_flip && n_extra >= QW_MTP_MAX_VERIFY - 1) return -1;
    if (is_flip && n_extra <= 0) return -1;

    cudaGraphExec_t *dst = is_flip
        ? (is_full ? &e->mtp.commit_graph_full_flip[n_extra] : &e->mtp.commit_graph_flip[n_extra])
        : (is_full ? &e->mtp.commit_graph_full[bank][n_extra] : &e->mtp.commit_graph[bank][n_extra]);
    if (*dst) return 0;

    const qw_weights *w = e->w;
    const qw_mtp_weights *m = &w->mtp;
    const qw_layer_weights *mlw = &m->layer;
    qw_scratch *s = &e->sc;
    cudaStream_t st = e->stream;
    const float eps = w->cfg.rms_norm_eps;
    const float theta = m->rope_theta;
    const int qsa_i = QW_NUM_QSA_LAYERS;

    if (cudaStreamSynchronize(st) != cudaSuccess) return -1;
    e->h2d_pending = 0;

    cudaGraph_t g = NULL;
    if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return -1;

    int rc = 0;
    if (!is_flip) {
        /* Ping-pong bank[cur] holds S_0 -> commit all n_committed = 1 + n_extra tokens on bank[cur]. */
        if (qw_gdn_commit_all_layers_fast(
                e->mtp.d_gdn_state_ptrs[bank], e->mtp.d_gdn_conv_ptrs[bank],
                e->mtp.spec_gdn_qkv_in, e->mtp.spec_gdn_qkv_conv,
                e->mtp.spec_gdn_a, e->mtp.spec_gdn_b,
                e->mtp.d_gdn_alog_ptrs, e->mtp.d_gdn_dt_ptrs,
                1 + n_extra, st) != cudaSuccess) {
            rc = -1;
        }
    }
    if (rc == 0 && n_extra > 0) {
        if (qw_ple_commit_conv_fast(e->mtp.spec_ple_norm_conv, e->ple_conv_state, n_extra, st) != cudaSuccess) {
            rc = -1;
        }
    }

    /* Preserve committed trunk final_hidden BEFORE MTP KV advance reuses s->cur! */
    if (rc == 0 &&
        cudaMemcpyAsync(s->final_hidden, s->cur + (size_t)n_extra * 2048u,
                        2048u * sizeof(uint16_t), cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        rc = -1;
    }

    if (rc == 0 && !is_full && n_extra > 0) {
        if (qw_mtp_prep_input_i8_fast(
                e->mtp.d_embed_batch + 2048u, e->mtp.verify_res_hc,
                m->pre_fc_norm_embed, m->pre_fc_norm_hidden,
                m->fc_embedding_i8.q, m->fc_embedding_i8.scale,
                m->fc_hidden_i8.q, m->fc_hidden_i8.scale,
                s->res_hc, s->ple_emb, s->ple_key, s->ple_val,
                n_extra, eps, st) != cudaSuccess ||
            qw_hc_mix_i8_batch_fast(
                s->res_hc, mlw->attn_hc.hc_norm,
                mlw->attn_hc.mix_down_i8.q, mlw->attn_hc.mix_down_i8.scale,
                mlw->attn_hc.mix_up_i8.q, mlw->attn_hc.mix_up_i8.scale,
                mlw->attn_hc.block_inject_i8.q, mlw->attn_hc.block_inject_i8.scale,
                s->cur, s->inject, s->hc_xn, s->hc_lo, n_extra, eps, st) != cudaSuccess ||
            qw_gemv4_i8_batch_fast(
                mlw->qsa.k_proj_i8.q, mlw->qsa.k_proj_i8.scale, s->k_raw, 512,
                mlw->qsa.v_proj_i8.q, mlw->qsa.v_proj_i8.scale, s->v_raw, 512,
                mlw->qsa.idx_qk_proj_i8.q, mlw->qsa.idx_qk_proj_i8.scale, s->idx_qk, 640,
                NULL, NULL, NULL, 0,
                s->cur, n_extra, 2048, st) != cudaSuccess) {
            rc = -1;
        }
        int32_t *d_tp3 = e->d_qsa_tail_pos3d + (size_t)qsa_i * 3u;
        if (rc == 0 &&
            qw_qsa_prep_all_i8_batch_fast(
                NULL, s->k_raw, s->v_raw, s->idx_qk,
                NULL, mlw->qsa.k_norm, NULL, mlw->qsa.idx_k_norm,
                e->mtp.d_pos_vec, e->d_rope_delta, 1, e->kv_i8.hot_blocks, eps, theta,
                NULL, NULL,
                e->kv_i8.vram_kv[qsa_i], e->kv_i8.host_kv_dev[qsa_i], e->kv_i8.vram_slot[qsa_i],
                NULL, e->kv_i8.tail_buf[qsa_i], d_tp3,
                e->kv_i8.pooled_k_q[qsa_i], e->kv_i8.pooled_k_s[qsa_i], n_extra, st) != cudaSuccess) {
            rc = -1;
        }
    } else if (rc == 0 && is_full) {
        const int n_tot = 1 + n_extra;
        /* Stage prev_res_hc[0..n_tot-1] = [last_res_hc, verify_res_hc[0..n_extra-1]] into dead s->hc_xn. */
        if (cudaMemcpyAsync(s->hc_xn, e->mtp.last_res_hc,
                            8192u * sizeof(uint16_t), cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
            rc = -1;
        }
        if (rc == 0 && n_extra > 0 &&
            cudaMemcpyAsync(s->hc_xn + 8192u, e->mtp.verify_res_hc,
                            (size_t)n_extra * 8192u * sizeof(uint16_t), cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
            rc = -1;
        }
        if (rc == 0 &&
            (qw_mtp_prep_input_i8_fast(
                 e->mtp.d_embed_batch, s->hc_xn,
                 m->pre_fc_norm_embed, m->pre_fc_norm_hidden,
                 m->fc_embedding_i8.q, m->fc_embedding_i8.scale,
                 m->fc_hidden_i8.q, m->fc_hidden_i8.scale,
                 s->res_hc, s->ple_emb, s->ple_key, s->ple_val,
                 n_tot, eps, st) != cudaSuccess ||
             qw_hc_mix_i8_batch_fast(
                 s->res_hc, mlw->attn_hc.hc_norm,
                 mlw->attn_hc.mix_down_i8.q, mlw->attn_hc.mix_down_i8.scale,
                 mlw->attn_hc.mix_up_i8.q, mlw->attn_hc.mix_up_i8.scale,
                 mlw->attn_hc.block_inject_i8.q, mlw->attn_hc.block_inject_i8.scale,
                 s->cur, s->inject, s->hc_xn, s->hc_lo, n_tot, eps, st) != cudaSuccess ||
             qw_gemv4_i8_batch_fast(
                 mlw->qsa.k_proj_i8.q, mlw->qsa.k_proj_i8.scale, s->k_raw, 512,
                 mlw->qsa.v_proj_i8.q, mlw->qsa.v_proj_i8.scale, s->v_raw, 512,
                 mlw->qsa.idx_qk_proj_i8.q, mlw->qsa.idx_qk_proj_i8.scale, s->idx_qk, 640,
                 NULL, NULL, NULL, 0,
                 s->cur, n_tot, 2048, st) != cudaSuccess)) {
            rc = -1;
        }
        int32_t *d_tp3 = e->d_qsa_tail_pos3d + (size_t)qsa_i * 3u;
        if (rc == 0 &&
            qw_qsa_prep_all_i8_batch_fast(
                NULL, s->k_raw, s->v_raw, s->idx_qk,
                NULL, mlw->qsa.k_norm, NULL, mlw->qsa.idx_k_norm,
                e->mtp.d_mtp_pos, e->d_rope_delta, 1, e->kv_i8.hot_blocks, eps, theta,
                NULL, NULL,
                e->kv_i8.vram_kv[qsa_i], e->kv_i8.host_kv_dev[qsa_i], e->kv_i8.vram_slot[qsa_i],
                NULL, e->kv_i8.tail_buf[qsa_i], d_tp3,
                e->kv_i8.pooled_k_q[qsa_i], e->kv_i8.pooled_k_s[qsa_i], n_tot, st) != cudaSuccess) {
            rc = -1;
        }
    }

    /* Live logits stay in-place at e->mtp.verify_logits[n_extra] (zero 1 MB D2D copy!). */
    if (rc == 0 &&
        cudaMemcpyAsync(e->mtp.last_res_hc, e->mtp.verify_res_hc + (size_t)n_extra * 8192u,
                        8192u * sizeof(uint16_t), cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        rc = -1;
    }

    if (cudaStreamEndCapture(st, &g) != cudaSuccess || rc != 0 || !g) {
        if (g) cudaGraphDestroy(g);
        return -1;
    }
    if (cudaGraphInstantiate(dst, g, 0) != cudaSuccess) {
        cudaGraphDestroy(g);
        *dst = NULL;
        return -1;
    }
    cudaGraphDestroy(g);
    return 0;
}

static int step_one_token_fast_graph(qw_engine *e, int32_t token) {
    int pos = load_pos(e);
    if (token < 0 || token >= e->w->cfg.vocab_size || pos >= e->max_context) {
        return -1;
    }
    if (ensure_gdn_bank0(e) != 0) return -1;
    const qw_weights *w = e->w;

    if (e->h2d_stage_pending[0]) {
        if (cudaEventSynchronize(e->h2d_stage_done[0]) != cudaSuccess) return -1;
        e->h2d_stage_pending[0] = 0;
    }
    if (e->h2d_pending) {
        if (cudaEventSynchronize(e->h2d_done) != cudaSuccess) return -1;
        e->h2d_pending = 0;
    }
    if (!e->graphs_ready && capture_decode_graphs(e) != 0) {
        return -1;
    }

    /* Validate PLE row indices BEFORE mutating Layer 0 GPU state, keeping the gather overlapped. */
    qw_ple_state next_ple = e->ple_host_state;
    int64_t ple_rows[QW_PLE_HEADS];
    qw_ple_hash_tokens(
        &next_ple, &token, 1,
        w->ple_multipliers, w->ple_head_vocab_sizes, w->ple_head_offsets, ple_rows);
    for (int h = 0; h < QW_PLE_HEADS; h++) {
        if (ple_rows[h] < 0 || ple_rows[h] >= w->ple_table_rows) {
            return -1;
        }
    }

    /* Prepare Layer 0 inputs and launch graph_l0 immediately so GPU runs Layer 0 while CPU gathers PLE. */
    if (e->opt.kv_dtype == QW_KV_INT8 && !e->batch_mode) {
        int lo_lb = (e->mtp.enabled && pos > 0) ? ((pos - 1) >> 2) : (pos >> 2);
        radix_prepare_b1_write(e, lo_lb, (pos >> 2) + 1);
    }
    memcpy(e->h_embed_one, w->host_embed_tokens + (size_t)token * 2048u, 2048u * sizeof(uint16_t));
    *e->h_decode_pos = pos;

    if (cudaGraphLaunch(e->graph_l0, e->stream) != cudaSuccess) {
        e->logits_valid = 0;
        return -1;
    }

    /* Overlapped 2 KB host PLE gather while GPU executes Layer 0. */
    if (qw_ple_gather_fp8(w->host_ple_table, w->ple_table_rows, ple_rows, 1, e->h_ple_fp8) != 0) {
        cudaStreamSynchronize(e->stream);
        e->h2d_pending = 0;
        e->logits_valid = 0;
        return -1;
    }

    if (cudaGraphLaunch(e->graph_l1_39, e->stream) != cudaSuccess) {
        cudaStreamSynchronize(e->stream);
        e->h2d_pending = 0;
        e->logits_valid = 0;
        return -1;
    }

    if (e->mtp.enabled) {
        if (pos > 0) {
            /*
             * graph_l0/graph_l1_39 only read h_embed_one/h_decode_pos/h_ple_fp8, while
             * mtp_advance_kv_only(T=1) uses disjoint h_embed_batch/h_pos_vec (idle since line 1480),
             * so keep h2d_pending=0 across the call to avoid stalling the CPU before MTP KV catch-up.
             */
            if (cudaMemcpyAsync(e->mtp.verify_res_hc, e->sc.res_hc, 8192u * sizeof(uint16_t),
                                cudaMemcpyDeviceToDevice, e->stream) != cudaSuccess ||
                mtp_advance_kv_only(e, &token, e->mtp.last_res_hc, pos - 1, 1) != 0 ||
                cudaMemcpyAsync(e->mtp.last_res_hc, e->mtp.verify_res_hc, 8192u * sizeof(uint16_t),
                                cudaMemcpyDeviceToDevice, e->stream) != cudaSuccess) {
                cudaStreamSynchronize(e->stream);
                e->h2d_pending = 0;
                e->logits_valid = 0;
                return -1;
            }
        } else {
            if (cudaMemcpyAsync(e->mtp.last_res_hc, e->sc.res_hc, 8192u * sizeof(uint16_t),
                                cudaMemcpyDeviceToDevice, e->stream) != cudaSuccess ||
                cudaEventRecord(e->h2d_done, e->stream) != cudaSuccess) {
                cudaStreamSynchronize(e->stream);
                e->h2d_pending = 0;
                e->logits_valid = 0;
                return -1;
            }
            e->h2d_pending = 1;
            e->mtp.kv_pos = 0;
        }
    } else {
        if (cudaEventRecord(e->h2d_done, e->stream) != cudaSuccess) {
            cudaStreamSynchronize(e->stream);
            e->h2d_pending = 0;
            e->logits_valid = 0;
            return -1;
        }
        e->h2d_pending = 1;
    }
    e->ple_host_state = next_ple;
    e->token_history[pos] = token;
    qw_prompt_lookup_advance(&e->lookup, e->token_history, pos + 1);
    if (e->opt.kv_dtype == QW_KV_INT8) {
        qw_kv_paged_sync_identity_seq0(&e->kv_i8, pos, pos + 1);
    }
    store_pos(e, pos + 1);
    e->live_logits = e->sc.logits;
    e->logits_valid = 1;
    return 0;
}

static int step_one_token(qw_engine *e, int32_t token, int compute_logits) {
    int pos = load_pos(e);
    if (token < 0 || token >= e->w->cfg.vocab_size || pos >= e->max_context) {
        return -1;
    }
    if (ensure_gdn_bank0(e) != 0) return -1;
    const qw_weights *w = e->w;
    qw_scratch *s = &e->sc;
    cudaStream_t st = e->stream;
    const float eps = w->cfg.rms_norm_eps;
    const float theta = w->cfg.rope_theta;
    const int do_dump = (e->dumper != NULL && pos >= e->dump_from_pos);
    const int do_dump_layers = (do_dump && e->dump_layers);

    if (e->h2d_stage_pending[0]) {
        if (cudaEventSynchronize(e->h2d_stage_done[0]) != cudaSuccess) return -1;
        e->h2d_stage_pending[0] = 0;
    }
    if (e->h2d_pending) {
        if (cudaEventSynchronize(e->h2d_done) != cudaSuccess) return -1;
        e->h2d_pending = 0;
    }

    /* Prepare both host staging buffers before launching any H2D copy. */
    if (e->opt.kv_dtype == QW_KV_INT8 && !e->batch_mode) {
        int lo_lb = (e->mtp.enabled && pos > 0) ? ((pos - 1) >> 2) : (pos >> 2);
        radix_prepare_b1_write(e, lo_lb, (pos >> 2) + 1);
    }
    const uint16_t *emb = w->host_embed_tokens + (size_t)token * 2048u;
    for (int stream_i = 0; stream_i < 4; stream_i++) {
        memcpy(e->h_embed_hc + (size_t)stream_i * 2048u, emb, 2048u * sizeof(uint16_t));
    }
    qw_ple_state next_ple = e->ple_host_state;
    int64_t ple_rows[QW_PLE_HEADS];
    qw_ple_hash_tokens(
        &next_ple, &token, 1,
        w->ple_multipliers, w->ple_head_vocab_sizes, w->ple_head_offsets, ple_rows);
    if (qw_ple_gather_fp8(w->host_ple_table, w->ple_table_rows, ple_rows, 1, e->h_ple_fp8) != 0) {
        return -1;
    }

    if (cudaMemcpyAsync(s->res_hc, e->h_embed_hc, 8192u * sizeof(uint16_t),
                        cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(s->ple_fp8, e->h_ple_fp8, 2048u, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaEventRecord(e->h2d_done, st) != cudaSuccess) {
        cudaStreamSynchronize(st);
        return -1;
    }
    e->h2d_pending = 1;
    e->ple_host_state = next_ple;

    if (do_dump_layers) {
        if (cudaStreamSynchronize(st) != cudaSuccess) return -1;
        if (qw_dumper_append_bf16_gpu(e->dumper, "L00.in", "in", 0, s->res_hc, 8192, pos) != 0) return -1;
    }

    int gdn_i = 0;
    int qsa_i = 0;
    char tname[48];
    const int i8d = w->dense_is_int8;
    const int i8kv = (e->opt.kv_dtype == QW_KV_INT8);

    for (int l = 0; l < QW_MAX_LAYERS; l++) {
        const qw_layer_weights *lw = &w->layers[l];

        if (l == w->cfg.ple_layer_idx) {
            cudaError_t perr = qw_dequant_fp8_to_bf16_naive(s->ple_fp8, s->ple_emb, 2048u, st);
            if (perr == cudaSuccess) {
                perr = i8d
                    ? qw_ple_chunk_i8_naive(
                          s->ple_emb, s->res_hc,
                          w->ple.key_proj_i8.q, w->ple.key_proj_i8.scale,
                          w->ple.value_proj_i8.q, w->ple.value_proj_i8.scale,
                          w->ple.norm_key, w->ple.norm_query, w->ple.norm_conv, w->ple.conv1d,
                          e->ple_conv_state, s->ple_out,
                          s->ple_key, s->ple_query, s->ple_val, s->ple_gated, s->ple_norm_conv,
                          1, eps, st)
                    : qw_ple_step_naive(
                          s->ple_emb, s->res_hc,
                          w->ple.key_proj, w->ple.value_proj,
                          w->ple.norm_key, w->ple.norm_query, w->ple.norm_conv, w->ple.conv1d,
                          e->ple_conv_state, s->ple_out,
                          s->ple_key, s->ple_query, s->ple_val, s->ple_gated, s->ple_norm_conv,
                          eps, st);
            }
            if (perr != cudaSuccess) return -1;
            if (do_dump_layers) {
                if (cudaStreamSynchronize(st) != cudaSuccess) return -1;
                if (qw_dumper_append_bf16_gpu(e->dumper, "L01.ple", "ple", 1, s->ple_out, 8192, pos) != 0) return -1;
            }
            if (qw_add_bf16_inplace_naive(s->res_hc, s->ple_out, 8192, st) != cudaSuccess) return -1;
        }

        cudaError_t err = i8d
            ? qw_hc_mix_chunk_i8_naive(
                  s->res_hc, lw->attn_hc.hc_norm,
                  lw->attn_hc.mix_down_i8.q, lw->attn_hc.mix_down_i8.scale,
                  lw->attn_hc.mix_up_i8.q, lw->attn_hc.mix_up_i8.scale,
                  lw->attn_hc.block_inject_i8.q, lw->attn_hc.block_inject_i8.scale,
                  s->cur, s->inject, s->hc_xn, s->hc_lo, s->hc_up, 1, eps, st)
            : qw_hc_mix_naive(
                  s->res_hc, lw->attn_hc.hc_norm, lw->attn_hc.mix_down,
                  lw->attn_hc.mix_up, lw->attn_hc.block_inject,
                  s->cur, s->inject, s->hc_xn, s->hc_lo, s->hc_up, eps, st);
        if (err != cudaSuccess) return -1;

        if (!lw->is_qsa) {
            if (i8d) {
                if (qw_gemv_i8_naive(lw->gdn.in_proj_qkv_i8.q, lw->gdn.in_proj_qkv_i8.scale, s->cur, s->qkv, 8192, 2048, st) != cudaSuccess ||
                    qw_gemv_i8_naive(lw->gdn.in_proj_z_i8.q, lw->gdn.in_proj_z_i8.scale, s->cur, s->z, 4096, 2048, st) != cudaSuccess ||
                    qw_gemv_i8_naive(lw->gdn.in_proj_b_i8.q, lw->gdn.in_proj_b_i8.scale, s->cur, s->b, 32, 2048, st) != cudaSuccess ||
                    qw_gemv_i8_naive(lw->gdn.in_proj_a_i8.q, lw->gdn.in_proj_a_i8.scale, s->cur, s->a, 32, 2048, st) != cudaSuccess) {
                    return -1;
                }
            } else {
                if (qw_gemv_bf16_naive(lw->gdn.in_proj_qkv, s->cur, s->qkv, 8192, 2048, st) != cudaSuccess ||
                    qw_gemv_bf16_naive(lw->gdn.in_proj_z, s->cur, s->z, 4096, 2048, st) != cudaSuccess ||
                    qw_gemv_bf16_naive(lw->gdn.in_proj_b, s->cur, s->b, 32, 2048, st) != cudaSuccess ||
                    qw_gemv_bf16_naive(lw->gdn.in_proj_a, s->cur, s->a, 32, 2048, st) != cudaSuccess) {
                    return -1;
                }
            }
            if (qw_gdn_conv1d_step_naive(s->qkv, lw->gdn.conv1d, e->gdn_conv_states[gdn_i], s->qkv_conv, st) != cudaSuccess ||
                qw_gdn_recurrent_step_naive(
                    s->qkv_conv, s->b, s->a, lw->gdn.a_log, lw->gdn.dt_bias,
                    e->gdn_states[gdn_i], s->gdn_core, st) != cudaSuccess ||
                qw_rmsnorm_gated_bf16_naive(s->gdn_core, s->z, lw->gdn.norm, s->gdn_normed, 32, 128, eps, st) != cudaSuccess) {
                return -1;
            }
            err = i8d
                ? qw_gemv_i8_naive(lw->gdn.out_proj_i8.q, lw->gdn.out_proj_i8.scale, s->gdn_normed, s->branch_out, 2048, 4096, st)
                : qw_gemv_bf16_naive(lw->gdn.out_proj, s->gdn_normed, s->branch_out, 2048, 4096, st);
            if (err != cudaSuccess) return -1;
            gdn_i++;
        } else {
            err = i8d
                ? qw_gemv_i8_naive(lw->qsa.idx_qk_proj_i8.q, lw->qsa.idx_qk_proj_i8.scale, s->cur, s->idx_qk, 640, 2048, st)
                : qw_gemv_bf16_naive(lw->qsa.idx_qk_proj, s->cur, s->idx_qk, 640, 2048, st);
            if (err != cudaSuccess) return -1;
            err = i8kv
                ? qw_qsa_indexer_chunk_i8_naive_ex(
                      s->idx_qk, lw->qsa.idx_q_norm, lw->qsa.idx_k_norm,
                      pos, e->rope_delta, 1, e->max_blocks, eps, theta,
                      e->kv_i8.tail_buf[qsa_i], e->d_qsa_tail_pos3d + (size_t)qsa_i * 3u,
                      e->kv_i8.pooled_k_q[qsa_i], e->kv_i8.pooled_k_s[qsa_i],
                      s->iq, s->idx_scores, s->topk_idx, st)
                : qw_qsa_indexer_step_naive(
                      s->idx_qk, lw->qsa.idx_q_norm, lw->qsa.idx_k_norm,
                      pos, e->max_blocks, eps, theta,
                      e->qsa_tail[qsa_i], e->qsa_pooled_k[qsa_i],
                      s->iq, s->idx_scores, s->topk_idx, st);
            if (err != cudaSuccess) return -1;
            if (do_dump_layers) {
                if (cudaStreamSynchronize(st) != cudaSuccess) return -1;
                snprintf(tname, sizeof(tname), "L%02d.qsa_idx", l);
                if (qw_dumper_append_i32_gpu(e->dumper, tname, "qsa_idx", l, s->topk_idx, QW_QSA_TOPK_LEN, pos) != 0) return -1;
            }
            if (i8d) {
                if (qw_gemv_i8_naive(lw->qsa.q_proj_i8.q, lw->qsa.q_proj_i8.scale, s->cur, s->qg, 8192, 2048, st) != cudaSuccess ||
                    qw_gemv_i8_naive(lw->qsa.k_proj_i8.q, lw->qsa.k_proj_i8.scale, s->cur, s->k_raw, 512, 2048, st) != cudaSuccess ||
                    qw_gemv_i8_naive(lw->qsa.v_proj_i8.q, lw->qsa.v_proj_i8.scale, s->cur, s->v_raw, 512, 2048, st) != cudaSuccess) {
                    return -1;
                }
            } else {
                if (qw_gemv_bf16_naive(lw->qsa.q_proj, s->cur, s->qg, 8192, 2048, st) != cudaSuccess ||
                    qw_gemv_bf16_naive(lw->qsa.k_proj, s->cur, s->k_raw, 512, 2048, st) != cudaSuccess ||
                    qw_gemv_bf16_naive(lw->qsa.v_proj, s->cur, s->v_raw, 512, 2048, st) != cudaSuccess) {
                    return -1;
                }
            }
            if (i8kv) {
                if (qw_qsa_prep_kv_chunk_i8_naive_ex(
                        s->qg, s->k_raw, s->v_raw, lw->qsa.q_norm, lw->qsa.k_norm,
                        pos, e->rope_delta, 1, e->kv_i8.hot_blocks, eps, theta, s->q, s->gate,
                        e->kv_i8.vram_kv[qsa_i], e->kv_i8.host_kv_dev[qsa_i], e->kv_i8.vram_slot[qsa_i], st) != cudaSuccess ||
                    qw_qsa_attn_chunk_i8_naive(
                        s->q, s->gate,
                        e->kv_i8.vram_kv[qsa_i], e->kv_i8.host_kv_dev[qsa_i], e->kv_i8.vram_slot[qsa_i],
                        s->topk_idx, s->attn_gated, 1, st) != cudaSuccess) {
                    return -1;
                }
            } else {
                if (qw_qsa_prep_kv_step_naive(
                        s->qg, s->k_raw, s->v_raw, lw->qsa.q_norm, lw->qsa.k_norm,
                        pos, eps, theta, s->q, s->gate,
                        e->qsa_k_cache[qsa_i], e->qsa_v_cache[qsa_i], st) != cudaSuccess ||
                    qw_qsa_attn_step_naive(
                        s->q, s->gate, e->qsa_k_cache[qsa_i], e->qsa_v_cache[qsa_i],
                        s->topk_idx, s->attn_gated, st) != cudaSuccess) {
                    return -1;
                }
            }
            err = i8d
                ? qw_gemv_i8_naive(lw->qsa.o_proj_i8.q, lw->qsa.o_proj_i8.scale, s->attn_gated, s->branch_out, 2048, 4096, st)
                : qw_gemv_bf16_naive(lw->qsa.o_proj, s->attn_gated, s->branch_out, 2048, 4096, st);
            if (err != cudaSuccess) return -1;
            qsa_i++;
        }

        if (do_dump_layers) {
            if (cudaStreamSynchronize(st) != cudaSuccess) return -1;
            snprintf(tname, sizeof(tname), "L%02d.attn", l);
            if (qw_dumper_append_bf16_gpu(e->dumper, tname, "attn", l, s->branch_out, 2048, pos) != 0) return -1;
        }

        if (qw_hc_scatter_add_naive(s->res_hc, s->branch_out, s->inject, st) != cudaSuccess) return -1;

        err = i8d
            ? qw_hc_mix_chunk_i8_naive(
                  s->res_hc, lw->mlp_hc.hc_norm,
                  lw->mlp_hc.mix_down_i8.q, lw->mlp_hc.mix_down_i8.scale,
                  lw->mlp_hc.mix_up_i8.q, lw->mlp_hc.mix_up_i8.scale,
                  lw->mlp_hc.block_inject_i8.q, lw->mlp_hc.block_inject_i8.scale,
                  s->cur, s->inject, s->hc_xn, s->hc_lo, s->hc_up, 1, eps, st)
            : qw_hc_mix_naive(
                  s->res_hc, lw->mlp_hc.hc_norm, lw->mlp_hc.mix_down,
                  lw->mlp_hc.mix_up, lw->mlp_hc.block_inject,
                  s->cur, s->inject, s->hc_xn, s->hc_lo, s->hc_up, eps, st);
        if (err != cudaSuccess) return -1;

        err = i8d
            ? qw_gemv_i8_naive(lw->moe.router_gate_i8.q, lw->moe.router_gate_i8.scale, s->cur, s->router_logits, 256, 2048, st)
            : qw_gemv_bf16_naive(lw->moe.router_gate, s->cur, s->router_logits, 256, 2048, st);
        if (err != cudaSuccess || qw_moe_router_topk_naive(s->router_logits, s->top_idx, s->top_w, st) != cudaSuccess) {
            return -1;
        }
        if (do_dump_layers) {
            if (cudaStreamSynchronize(st) != cudaSuccess) return -1;
            snprintf(tname, sizeof(tname), "L%02d.router", l);
            if (qw_dumper_append_bf16_gpu(e->dumper, tname, "router", l, s->router_logits, 256, pos) != 0) return -1;
        }
        if (qw_moe_experts_nvfp4_naive(
                s->cur, s->top_idx, s->top_w,
                lw->moe.gate_up.qdata, lw->moe.gate_up.scales, lw->moe.gate_up.tensor_scale,
                lw->moe.down.qdata, lw->moe.down.scales, lw->moe.down.tensor_scale,
                s->exp_act, s->exp_out, s->moe_out, st) != cudaSuccess) {
            return -1;
        }
        err = i8d
            ? qw_moe_shared_and_add_chunk_i8_naive(
                  s->cur, s->moe_out,
                  lw->moe.shared_gate_i8.q, lw->moe.shared_gate_i8.scale,
                  lw->moe.shared_up_i8.q, lw->moe.shared_up_i8.scale,
                  lw->moe.shared_down_i8.q, lw->moe.shared_down_i8.scale,
                  lw->moe.shared_gate_inp_i8.q, lw->moe.shared_gate_inp_i8.scale,
                  s->sh_gate, s->sh_up, s->sh_down, s->sh_scalar, s->branch_out, 1, st)
            : qw_moe_shared_and_add_naive(
                  s->cur, s->moe_out,
                  lw->moe.shared_gate, lw->moe.shared_up, lw->moe.shared_down, lw->moe.shared_gate_inp,
                  s->sh_gate, s->sh_up, s->sh_down, s->sh_scalar, s->branch_out, st);
        if (err != cudaSuccess) return -1;
        if (do_dump_layers) {
            if (cudaStreamSynchronize(st) != cudaSuccess) return -1;
            snprintf(tname, sizeof(tname), "L%02d.mlp", l);
            if (qw_dumper_append_bf16_gpu(e->dumper, tname, "mlp", l, s->branch_out, 2048, pos) != 0) return -1;
        }

        if (qw_hc_scatter_add_naive(s->res_hc, s->branch_out, s->inject, st) != cudaSuccess) return -1;

        if (do_dump_layers) {
            if (cudaStreamSynchronize(st) != cudaSuccess) return -1;
            snprintf(tname, sizeof(tname), "L%02d.out", l);
            if (qw_dumper_append_bf16_gpu(e->dumper, tname, "out", l, s->res_hc, 8192, pos) != 0) return -1;
        }
    }

    if (compute_logits || do_dump) {
        cudaError_t err = i8d
            ? qw_hc_mix_chunk_i8_naive(
                  s->res_hc, w->final_hc.hc_norm,
                  w->final_hc.mix_down_i8.q, w->final_hc.mix_down_i8.scale,
                  w->final_hc.mix_up_i8.q, w->final_hc.mix_up_i8.scale,
                  NULL, NULL, s->final_hidden, NULL, s->hc_xn, s->hc_lo, s->hc_up, 1, eps, st)
            : qw_hc_mix_naive(
                  s->res_hc, w->final_hc.hc_norm, w->final_hc.mix_down, w->final_hc.mix_up, NULL,
                  s->final_hidden, NULL, s->hc_xn, s->hc_lo, s->hc_up, eps, st);
        if (err == cudaSuccess) {
            err = i8d
                ? qw_gemv_i8_to_f32_naive(w->lm_head_i8.q, w->lm_head_i8.scale, s->final_hidden, s->logits, w->cfg.vocab_size, 2048, st)
                : qw_gemv_bf16_to_f32_naive(w->lm_head, s->final_hidden, s->logits, w->cfg.vocab_size, 2048, st);
        }
        if (err != cudaSuccess) return -1;
        e->live_logits = s->logits;
        e->logits_valid = 1;
        if (do_dump) {
            if (cudaStreamSynchronize(st) != cudaSuccess) return -1;
            if (qw_dumper_append_bf16_gpu(e->dumper, "final_hidden", "final_hidden", QW_MAX_LAYERS,
                                          s->final_hidden, 2048, pos) != 0 ||
                qw_dumper_append_f32_gpu(e->dumper, "logits", "logits", QW_MAX_LAYERS + 1,
                                         s->logits, w->cfg.vocab_size, pos) != 0) {
                return -1;
            }
        }
    } else {
        e->logits_valid = 0;
    }

    if (e->mtp.enabled) {
        if (pos > 0) {
            if (cudaMemcpyAsync(e->mtp.verify_res_hc, s->res_hc, 8192u * sizeof(uint16_t),
                                cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
                mtp_advance_kv_only(e, &token, e->mtp.last_res_hc, pos - 1, 1) != 0 ||
                cudaMemcpyAsync(e->mtp.last_res_hc, e->mtp.verify_res_hc, 8192u * sizeof(uint16_t),
                                cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                return -1;
            }
        } else {
            if (cudaMemcpyAsync(e->mtp.last_res_hc, s->res_hc, 8192u * sizeof(uint16_t),
                                cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                return -1;
            }
            e->mtp.kv_pos = 0;
        }
    }

    e->token_history[pos] = token;
    qw_prompt_lookup_advance(&e->lookup, e->token_history, pos + 1);
    if (e->opt.kv_dtype == QW_KV_INT8) {
        qw_kv_paged_sync_identity_seq0(&e->kv_i8, pos, pos + 1);
    }
    store_pos(e, pos + 1);
    return 0;
}

/* Collect currently open tail blocks (last 2 logical blocks) of all active batch seqs to protect from hot eviction. */
static int batch_collect_pinned_blks(const qw_engine *e, int exclude_seq, int32_t *out_blks, int max_out) {
    int n = 0;
    for (int s = 0; s < e->max_batch; s++) {
        if (s == exclude_seq || !e->seq[s].active || e->seq[s].pos <= 0) continue;
        int cur_lb = (e->seq[s].pos - 1) >> 2;
        for (int lb = (cur_lb > 0 ? cur_lb - 1 : 0); lb <= cur_lb && n < max_out; lb++) {
            int32_t pb = e->kv_i8.blk_tables_host[s] ? e->kv_i8.blk_tables_host[s][lb] : -1;
            if (pb >= 0) out_blks[n++] = pb;
        }
    }
    return n;
}

/*
 * Unified chunked prefill execution for 1 <= T <= QW_PREFILL_CHUNK tokens:
 * - paged == 0: legacy B=1 identity-mapped path (seq_id == 0, supports both INT8 & BF16 KV and fast/naive).
 * - paged == 1: continuous-batching paged path for any active seq_id in 0..3 on QW_KV_INT8!
 * - sbuf != NULL: consumes pre-staged pinned buffers from qw_ple_async slot `stage_slot` (zero CPU stall!).
 * - sbuf == NULL: stages synchronously into stage_slot 0.
 */
static int step_chunk_staged_ex(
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
) {
    qw_batch_seq *sq = &e->seq[seq_id];
    int start_pos = paged ? sq->pos : load_pos(e);
    if (T <= 0 || T > e->sc.max_chunk || T > e->max_context - start_pos) return -1;
    const qw_weights *w = e->w;
    qw_scratch *s = &e->sc;
    cudaStream_t st = e->stream;
    const float eps = w->cfg.rms_norm_eps;
    const float theta = w->cfg.rope_theta;
    const int img_tok_id = w->vision.loaded ? w->vision.cfg.image_token_id : 248056;

    const uint16_t *pinned_embed = NULL;
    const uint8_t *pinned_ple = NULL;
    const int32_t *pinned_pos3d = NULL;
    qw_ple_state next_ple = paged ? sq->ple_host_state : e->ple_host_state;
    int next_vis_cur = vis_cursor_io ? *vis_cursor_io : 0;

    if (sbuf != NULL) {
        if (sbuf->status != 0 || sbuf->n_tokens != T) return -1;
        pinned_embed = sbuf->h_embed;
        pinned_ple = sbuf->h_ple_fp8;
        pinned_pos3d = sbuf->has_pos3d ? sbuf->h_pos3d : NULL;
        next_ple = sbuf->ple_state_out;
        next_vis_cur = sbuf->vis_cursor_out;
    } else {
        if (stage_slot < 0 || stage_slot >= QW_PLE_STAGE_SLOTS) stage_slot = 0;
        for (int t = 0; t < T; t++) {
            if (tokens[t] < 0 || tokens[t] >= w->cfg.vocab_size) return -1;
        }
        if (e->h2d_stage_pending[stage_slot]) {
            if (cudaEventSynchronize(e->h2d_stage_done[stage_slot]) != cudaSuccess) return -1;
            e->h2d_stage_pending[stage_slot] = 0;
        }
        if (stage_slot == 0 && e->h2d_pending) {
            if (cudaEventSynchronize(e->h2d_done) != cudaSuccess) return -1;
            e->h2d_pending = 0;
        }
        for (int t = 0; t < T; t++) {
            const uint16_t *emb;
            if (vis_embeds_in != NULL && tokens[t] == img_tok_id) {
                if (next_vis_cur >= n_vis_avail) return -1;
                emb = vis_embeds_in + (size_t)next_vis_cur * 2048u;
                next_vis_cur++;
            } else {
                emb = w->host_embed_tokens + (size_t)tokens[t] * 2048u;
            }
            memcpy(e->h_embed_stage[stage_slot] + (size_t)t * 2048u, emb, 2048u * sizeof(uint16_t));
        }
        qw_ple_hash_tokens(
            &next_ple, tokens, T,
            w->ple_multipliers, w->ple_head_vocab_sizes, w->ple_head_offsets, e->h_ple_rows);
        if (qw_ple_gather_fp8(w->host_ple_table, w->ple_table_rows, e->h_ple_rows, T, e->h_ple_fp8_stage[stage_slot]) != 0) {
            return -1;
        }
        if (h_pos3d_in != NULL) {
            memcpy(e->h_pos3d_stage[stage_slot], h_pos3d_in, (size_t)T * 3u * sizeof(int32_t));
            pinned_pos3d = e->h_pos3d_stage[stage_slot];
        }
        pinned_embed = e->h_embed_stage[stage_slot];
        pinned_ple = e->h_ple_fp8_stage[stage_slot];
    }

    const int32_t *d_blk_table = NULL;
    int force_cold = 0;
    if (paged) {
        int start_lb = start_pos >> 2;
        int end_lb = (start_pos + T + 3) >> 2;
        int32_t pinned_blks[QW_MAX_BATCH * 4 + 4];
        int n_pinned = batch_collect_pinned_blks(e, -1, pinned_blks, QW_MAX_BATCH * 4);

        /* Defensive CoW before mutating a shared partial trunk block or MTP layer-10 tail block. */
        if ((start_pos & 3) != 0) {
            int32_t cur_pb = e->kv_i8.blk_tables_host[seq_id][start_lb];
            if (cur_pb >= 0 && e->kv_i8.phys_refcnt[cur_pb] > 1u) {
                if (qw_kv_paged_cow_block(&e->kv_i8, seq_id, start_lb, pinned_blks, n_pinned, st) != 0) {
                    return -1;
                }
                if (seq_id == 0) sq->is_identity = 0;
                pinned_blks[n_pinned++] = e->kv_i8.blk_tables_host[seq_id][start_lb];
            }
        } else if (e->mtp.enabled && start_pos > 0) {
            int mtp_lb = (start_pos - 1) >> 2;
            int32_t mpb = e->kv_i8.blk_tables_host[seq_id][mtp_lb];
            if (mpb >= 0 && e->kv_i8.phys_refcnt[mpb] > 1u) {
                if (qw_kv_paged_cow_block(&e->kv_i8, seq_id, mtp_lb, pinned_blks, n_pinned, st) != 0) {
                    return -1;
                }
                if (seq_id == 0) sq->is_identity = 0;
                pinned_blks[n_pinned++] = e->kv_i8.blk_tables_host[seq_id][mtp_lb];
            }
        }

        int pref_id = (seq_id == 0 && sq->is_identity);
        if (qw_kv_paged_ensure_range(&e->kv_i8, seq_id, start_lb, end_lb, pref_id,
                                     pinned_blks, n_pinned, st) != 0) {
            return -1;
        }
        if (sq->blk_table_synced_blks < start_lb) {
            if (qw_kv_paged_upload_table(&e->kv_i8, seq_id, sq->blk_table_synced_blks, start_lb, st) != 0) {
                return -1;
            }
        }
        if (end_lb > sq->blk_table_synced_blks) sq->blk_table_synced_blks = end_lb;
        if (seq_id == 0 && sq->is_identity) {
            for (int lb = start_lb; lb < end_lb; lb++) {
                int32_t pb = e->kv_i8.blk_tables_host[0][lb];
                if (pb != lb || (e->kv_i8.phys_to_hot[pb] >= 0 && e->kv_i8.phys_to_hot[pb] != (lb % e->kv_i8.hot_blocks))) {
                    sq->is_identity = 0;
                    break;
                }
            }
        }
        d_blk_table = e->kv_i8.blk_tables_dev[seq_id];
        force_cold = qw_kv_paged_seq_has_cold(&e->kv_i8, seq_id, end_lb);
    } else if (e->opt.kv_dtype == QW_KV_INT8) {
        int lo_lb = (e->mtp.enabled && start_pos > 0) ? ((start_pos - 1) >> 2) : (start_pos >> 2);
        int hi_lb = (start_pos + T + 3) >> 2;
        radix_prepare_b1_write(e, lo_lb, hi_lb);
    }

    const int32_t *d_pos3d_arg = NULL;
    if (pinned_pos3d != NULL) {
        if (cudaMemcpyAsync(e->d_pos3d, pinned_pos3d, (size_t)T * 3u * sizeof(int32_t),
                            cudaMemcpyHostToDevice, st) != cudaSuccess) {
            return -1;
        }
        d_pos3d_arg = e->d_pos3d;
    }

    if (cudaMemcpyAsync(s->cur, pinned_embed, (size_t)T * 2048u * sizeof(uint16_t),
                        cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(s->ple_fp8, pinned_ple, (size_t)T * 2048u, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        qw_embed_repeat_hc_chunk_fast(s->cur, s->res_hc, T, st) != cudaSuccess) {
        cudaStreamSynchronize(st);
        return -1;
    }
    if (!e->mtp.enabled) {
        if (cudaEventRecord(e->h2d_stage_done[stage_slot], st) != cudaSuccess) {
            cudaStreamSynchronize(st);
            return -1;
        }
        e->h2d_stage_pending[stage_slot] = 1;
    }

    if (!paged || seq_id == 0) {
        if (ensure_gdn_bank0(e) != 0) return -1;
    }

    uint16_t *ple_conv = paged ? sq->ple_conv_state : e->ple_conv_state;
    float *const *gdn_states = paged ? sq->gdn_states : e->gdn_states;
    uint16_t *const *gdn_convs = paged ? sq->gdn_conv_states : e->gdn_conv_states;
    int32_t *d_tail_pos3d_base = paged ? sq->d_qsa_tail_pos3d : e->d_qsa_tail_pos3d;
    int seq_rope_delta = paged ? sq->rope_delta : e->rope_delta;

    int gdn_i = 0;
    int qsa_i = 0;
    const int i8d = w->dense_is_int8;
    const int i8kv = (e->opt.kv_dtype == QW_KV_INT8);
    const int fast_pf = paged ? 1 : e->use_fast_prefill;
    const int use_w8a8 = (fast_pf && i8d && T >= 64 && qw_gemm_i8_tc_use_w8a8());
    int8_t *cur_q_buf = (int8_t *)s->hc_up;
    float *cur_s_buf = (float *)((uint8_t *)s->hc_up + (((size_t)T * 2048u + 255u) & ~(size_t)255u));
    int8_t *out_q_buf = (int8_t *)s->hc_up;
    float *out_s_buf = (float *)((uint8_t *)s->hc_up + (((size_t)T * 4096u + 255u) & ~(size_t)255u));
    int pending_scatter = 0;

    for (int l = 0; l < QW_MAX_LAYERS; l++) {
        const qw_layer_weights *lw = &w->layers[l];

        if (l == w->cfg.ple_layer_idx) {
            if (pending_scatter) {
                if (qw_hc_scatter_add_chunk_fast(s->res_hc, s->branch_out, s->inject, T, st) != cudaSuccess) {
                    return -1;
                }
                pending_scatter = 0;
            }
            cudaError_t perr = qw_dequant_fp8_to_bf16_naive(s->ple_fp8, s->ple_emb, (size_t)T * 2048u, st);
            if (perr == cudaSuccess) {
                if (fast_pf) {
                    perr = i8d
                        ? qw_ple_chunk_i8_fast(
                              s->ple_emb, s->res_hc,
                              w->ple.key_proj_i8.q, w->ple.key_proj_i8.scale,
                              w->ple.value_proj_i8.q, w->ple.value_proj_i8.scale,
                              w->ple.norm_key, w->ple.norm_query, w->ple.norm_conv, w->ple.conv1d,
                              ple_conv, s->ple_out,
                              s->ple_key, s->ple_query, s->ple_val, s->ple_gated, s->ple_norm_conv,
                              T, eps, st)
                        : qw_ple_chunk_bf16_fast(
                              s->ple_emb, s->res_hc,
                              w->ple.key_proj, w->ple.value_proj,
                              w->ple.norm_key, w->ple.norm_query, w->ple.norm_conv, w->ple.conv1d,
                              ple_conv, s->ple_out,
                              s->ple_key, s->ple_query, s->ple_val, s->ple_gated, s->ple_norm_conv,
                              T, eps, st);
                } else {
                    perr = i8d
                        ? qw_ple_chunk_i8_naive(
                              s->ple_emb, s->res_hc,
                              w->ple.key_proj_i8.q, w->ple.key_proj_i8.scale,
                              w->ple.value_proj_i8.q, w->ple.value_proj_i8.scale,
                              w->ple.norm_key, w->ple.norm_query, w->ple.norm_conv, w->ple.conv1d,
                              ple_conv, s->ple_out,
                              s->ple_key, s->ple_query, s->ple_val, s->ple_gated, s->ple_norm_conv,
                              T, eps, st)
                        : qw_ple_chunk_naive(
                              s->ple_emb, s->res_hc,
                              w->ple.key_proj, w->ple.value_proj,
                              w->ple.norm_key, w->ple.norm_query, w->ple.norm_conv, w->ple.conv1d,
                              ple_conv, s->ple_out,
                              s->ple_key, s->ple_query, s->ple_val, s->ple_gated, s->ple_norm_conv,
                              T, eps, st);
                }
            }
            if (perr != cudaSuccess ||
                qw_add_bf16_inplace_naive(s->res_hc, s->ple_out, T * 8192, st) != cudaSuccess) {
                return -1;
            }
        }

        cudaError_t err;
        if (fast_pf) {
            if (i8d) {
                err = qw_hc_mix_chunk_i8_fused(
                    s->res_hc,
                    pending_scatter ? s->branch_out : NULL,
                    pending_scatter ? s->inject : NULL,
                    lw->attn_hc.hc_norm,
                    lw->attn_hc.mix_down_i8.q, lw->attn_hc.mix_down_i8.scale,
                    lw->attn_hc.mix_up_i8.q, lw->attn_hc.mix_up_i8.scale,
                    lw->attn_hc.block_inject_i8.q, lw->attn_hc.block_inject_i8.scale,
                    s->cur, s->inject, s->hc_xn, s->hc_lo, s->hc_up,
                    use_w8a8 ? cur_q_buf : NULL,
                    use_w8a8 ? cur_s_buf : NULL,
                    T, eps, st);
                pending_scatter = 0;
            } else {
                err = qw_hc_mix_chunk_bf16_fast(
                    s->res_hc, lw->attn_hc.hc_norm, lw->attn_hc.mix_down,
                    lw->attn_hc.mix_up, lw->attn_hc.block_inject,
                    s->cur, s->inject, s->hc_xn, s->hc_lo, s->hc_up, T, eps, st);
            }
        } else {
            err = i8d
                ? qw_hc_mix_chunk_i8_naive(
                      s->res_hc, lw->attn_hc.hc_norm,
                      lw->attn_hc.mix_down_i8.q, lw->attn_hc.mix_down_i8.scale,
                      lw->attn_hc.mix_up_i8.q, lw->attn_hc.mix_up_i8.scale,
                      lw->attn_hc.block_inject_i8.q, lw->attn_hc.block_inject_i8.scale,
                      s->cur, s->inject, s->hc_xn, s->hc_lo, s->hc_up, T, eps, st)
                : qw_hc_mix_chunk_naive(
                      s->res_hc, lw->attn_hc.hc_norm, lw->attn_hc.mix_down,
                      lw->attn_hc.mix_up, lw->attn_hc.block_inject,
                      s->cur, s->inject, s->hc_xn, s->hc_lo, s->hc_up, T, eps, st);
        }
        if (err != cudaSuccess) return -1;

        if (!lw->is_qsa) {
            if (fast_pf) {
                if (i8d) {
                    if (use_w8a8) {
                        if (qw_gemm_i8_tc_preq(lw->gdn.in_proj_qkv_i8.q, lw->gdn.in_proj_qkv_i8.scale, cur_q_buf, cur_s_buf, s->qkv, T, 8192, 2048, st) != cudaSuccess ||
                            qw_gemm_i8_tc_preq(lw->gdn.in_proj_z_i8.q, lw->gdn.in_proj_z_i8.scale, cur_q_buf, cur_s_buf, s->z, T, 4096, 2048, st) != cudaSuccess ||
                            qw_gemm_i8_tc(lw->gdn.in_proj_b_i8.q, lw->gdn.in_proj_b_i8.scale, s->cur, s->b, T, 32, 2048, st) != cudaSuccess ||
                            qw_gemm_i8_tc(lw->gdn.in_proj_a_i8.q, lw->gdn.in_proj_a_i8.scale, s->cur, s->a, T, 32, 2048, st) != cudaSuccess) {
                            return -1;
                        }
                    } else if (qw_gemm_i8_tc(lw->gdn.in_proj_qkv_i8.q, lw->gdn.in_proj_qkv_i8.scale, s->cur, s->qkv, T, 8192, 2048, st) != cudaSuccess ||
                               qw_gemm_i8_tc(lw->gdn.in_proj_z_i8.q, lw->gdn.in_proj_z_i8.scale, s->cur, s->z, T, 4096, 2048, st) != cudaSuccess ||
                               qw_gemm_i8_tc(lw->gdn.in_proj_b_i8.q, lw->gdn.in_proj_b_i8.scale, s->cur, s->b, T, 32, 2048, st) != cudaSuccess ||
                               qw_gemm_i8_tc(lw->gdn.in_proj_a_i8.q, lw->gdn.in_proj_a_i8.scale, s->cur, s->a, T, 32, 2048, st) != cudaSuccess) {
                        return -1;
                    }
                } else {
                    if (qw_gemm_bf16_tc(lw->gdn.in_proj_qkv, s->cur, s->qkv, T, 8192, 2048, st) != cudaSuccess ||
                        qw_gemm_bf16_tc(lw->gdn.in_proj_z, s->cur, s->z, T, 4096, 2048, st) != cudaSuccess ||
                        qw_gemm_bf16_tc(lw->gdn.in_proj_b, s->cur, s->b, T, 32, 2048, st) != cudaSuccess ||
                        qw_gemm_bf16_tc(lw->gdn.in_proj_a, s->cur, s->a, T, 32, 2048, st) != cudaSuccess) {
                        return -1;
                    }
                }
                if (qw_gdn_conv1d_chunk_fast(s->qkv, lw->gdn.conv1d, gdn_convs[gdn_i], s->qkv_conv, T, st) != cudaSuccess ||
                    qw_gdn_wy_chunk_tc(
                        s->qkv_conv, s->b, s->a, lw->gdn.a_log, lw->gdn.dt_bias,
                        gdn_states[gdn_i], s->gdn_core, s->gdn_wy_ws, T, st) != cudaSuccess) {
                    return -1;
                }
                if (use_w8a8) {
                    err = qw_rmsnorm_gated_quant_g128_chunk_fast(
                        s->gdn_core, s->z, lw->gdn.norm, NULL, out_q_buf, out_s_buf, T, eps, st);
                    if (err == cudaSuccess) {
                        err = qw_gemm_i8_tc_preq(
                            lw->gdn.out_proj_i8.q, lw->gdn.out_proj_i8.scale,
                            out_q_buf, out_s_buf, s->branch_out, T, 2048, 4096, st);
                    }
                } else {
                    if (qw_rmsnorm_gated_chunk_fast(s->gdn_core, s->z, lw->gdn.norm, s->gdn_normed, T, eps, st) != cudaSuccess) {
                        return -1;
                    }
                    err = i8d
                        ? qw_gemm_i8_tc(lw->gdn.out_proj_i8.q, lw->gdn.out_proj_i8.scale, s->gdn_normed, s->branch_out, T, 2048, 4096, st)
                        : qw_gemm_bf16_tc(lw->gdn.out_proj, s->gdn_normed, s->branch_out, T, 2048, 4096, st);
                }
            } else {
                if (i8d) {
                    if (qw_gemm_i8_naive(lw->gdn.in_proj_qkv_i8.q, lw->gdn.in_proj_qkv_i8.scale, s->cur, s->qkv, T, 8192, 2048, st) != cudaSuccess ||
                        qw_gemm_i8_naive(lw->gdn.in_proj_z_i8.q, lw->gdn.in_proj_z_i8.scale, s->cur, s->z, T, 4096, 2048, st) != cudaSuccess ||
                        qw_gemm_i8_naive(lw->gdn.in_proj_b_i8.q, lw->gdn.in_proj_b_i8.scale, s->cur, s->b, T, 32, 2048, st) != cudaSuccess ||
                        qw_gemm_i8_naive(lw->gdn.in_proj_a_i8.q, lw->gdn.in_proj_a_i8.scale, s->cur, s->a, T, 32, 2048, st) != cudaSuccess) {
                        return -1;
                    }
                } else {
                    if (qw_gemm_bf16_naive(lw->gdn.in_proj_qkv, s->cur, s->qkv, T, 8192, 2048, st) != cudaSuccess ||
                        qw_gemm_bf16_naive(lw->gdn.in_proj_z, s->cur, s->z, T, 4096, 2048, st) != cudaSuccess ||
                        qw_gemm_bf16_naive(lw->gdn.in_proj_b, s->cur, s->b, T, 32, 2048, st) != cudaSuccess ||
                        qw_gemm_bf16_naive(lw->gdn.in_proj_a, s->cur, s->a, T, 32, 2048, st) != cudaSuccess) {
                        return -1;
                    }
                }
                if (qw_gdn_conv1d_chunk_naive(s->qkv, lw->gdn.conv1d, gdn_convs[gdn_i], s->qkv_conv, T, st) != cudaSuccess ||
                    qw_gdn_recurrent_chunk_naive(
                        s->qkv_conv, s->b, s->a, lw->gdn.a_log, lw->gdn.dt_bias,
                        gdn_states[gdn_i], s->gdn_core, T, st) != cudaSuccess ||
                    qw_rmsnorm_gated_bf16_naive(s->gdn_core, s->z, lw->gdn.norm, s->gdn_normed, T * 32, 128, eps, st) != cudaSuccess) {
                    return -1;
                }
                err = i8d
                    ? qw_gemm_i8_naive(lw->gdn.out_proj_i8.q, lw->gdn.out_proj_i8.scale, s->gdn_normed, s->branch_out, T, 2048, 4096, st)
                    : qw_gemm_bf16_naive(lw->gdn.out_proj, s->gdn_normed, s->branch_out, T, 2048, 4096, st);
            }
            if (err != cudaSuccess) return -1;
            gdn_i++;
        } else {
            uint16_t *tail_l = paged ? sq->qsa_tail[qsa_i] : (i8kv ? e->kv_i8.tail_buf[qsa_i] : e->qsa_tail[qsa_i]);
            int32_t *tp3_l = d_tail_pos3d_base + (size_t)qsa_i * 3u;

            if (fast_pf) {
                err = i8d
                    ? qw_gemm_i8_tc(lw->qsa.idx_qk_proj_i8.q, lw->qsa.idx_qk_proj_i8.scale, s->cur, s->idx_qk, T, 640, 2048, st)
                    : qw_gemm_bf16_tc(lw->qsa.idx_qk_proj, s->cur, s->idx_qk, T, 640, 2048, st);
            } else {
                err = i8d
                    ? qw_gemm_i8_naive(lw->qsa.idx_qk_proj_i8.q, lw->qsa.idx_qk_proj_i8.scale, s->cur, s->idx_qk, T, 640, 2048, st)
                    : qw_gemm_bf16_naive(lw->qsa.idx_qk_proj, s->cur, s->idx_qk, T, 640, 2048, st);
            }
            if (err != cudaSuccess) return -1;

            if (paged) {
                err = qw_qsa_indexer_chunk_i8_paged_mrope(
                    s->idx_qk, lw->qsa.idx_q_norm, lw->qsa.idx_k_norm,
                    start_pos, seq_rope_delta, d_pos3d_arg, tp3_l, d_blk_table,
                    T, e->max_blocks, eps, theta,
                    tail_l, e->kv_i8.pooled_k_q[qsa_i], e->kv_i8.pooled_k_s[qsa_i],
                    s->iq, s->idx_scores, e->kv_i8.idx_hist_batch, s->topk_idx, st);
            } else if (i8kv && fast_pf) {
                err = qw_qsa_indexer_chunk_i8_fast_mrope(
                    s->idx_qk, lw->qsa.idx_q_norm, lw->qsa.idx_k_norm,
                    start_pos, seq_rope_delta, d_pos3d_arg, tp3_l,
                    T, e->max_blocks, eps, theta,
                    tail_l, e->kv_i8.pooled_k_q[qsa_i], e->kv_i8.pooled_k_s[qsa_i],
                    s->iq, s->idx_scores, e->kv_i8.idx_hist_batch, s->topk_idx, st);
            } else {
                for (int sub = 0; sub < T && err == cudaSuccess; sub += QW_KV_IDX_BATCH_MAX) {
                    int sn = (T - sub > QW_KV_IDX_BATCH_MAX) ? QW_KV_IDX_BATCH_MAX : (T - sub);
                    err = i8kv
                        ? qw_qsa_indexer_chunk_i8_naive_ex(
                              s->idx_qk + (size_t)sub * 640u, lw->qsa.idx_q_norm, lw->qsa.idx_k_norm,
                              start_pos + sub, seq_rope_delta, sn, e->max_blocks, eps, theta,
                              tail_l, tp3_l,
                              e->kv_i8.pooled_k_q[qsa_i], e->kv_i8.pooled_k_s[qsa_i],
                              s->iq + (size_t)sub * 512u, s->idx_scores,
                              s->topk_idx + (size_t)sub * (size_t)QW_QSA_TOPK_LEN, st)
                        : qw_qsa_indexer_chunk_naive(
                              s->idx_qk + (size_t)sub * 640u, lw->qsa.idx_q_norm, lw->qsa.idx_k_norm,
                              start_pos + sub, sn, e->max_blocks, eps, theta,
                              tail_l, e->qsa_pooled_k[qsa_i],
                              s->iq + (size_t)sub * 512u, s->idx_scores,
                              s->topk_idx + (size_t)sub * (size_t)QW_QSA_TOPK_LEN, st);
                }
            }
            if (err != cudaSuccess) return -1;

            if (fast_pf) {
                if (i8d) {
                    if (use_w8a8) {
                        if (qw_gemm_i8_tc_preq(lw->qsa.q_proj_i8.q, lw->qsa.q_proj_i8.scale, cur_q_buf, cur_s_buf, s->qg, T, 8192, 2048, st) != cudaSuccess ||
                            qw_gemm_i8_tc_preq(lw->qsa.k_proj_i8.q, lw->qsa.k_proj_i8.scale, cur_q_buf, cur_s_buf, s->k_raw, T, 512, 2048, st) != cudaSuccess ||
                            qw_gemm_i8_tc_preq(lw->qsa.v_proj_i8.q, lw->qsa.v_proj_i8.scale, cur_q_buf, cur_s_buf, s->v_raw, T, 512, 2048, st) != cudaSuccess) {
                            return -1;
                        }
                    } else if (qw_gemm_i8_tc(lw->qsa.q_proj_i8.q, lw->qsa.q_proj_i8.scale, s->cur, s->qg, T, 8192, 2048, st) != cudaSuccess ||
                               qw_gemm_i8_tc(lw->qsa.k_proj_i8.q, lw->qsa.k_proj_i8.scale, s->cur, s->k_raw, T, 512, 2048, st) != cudaSuccess ||
                               qw_gemm_i8_tc(lw->qsa.v_proj_i8.q, lw->qsa.v_proj_i8.scale, s->cur, s->v_raw, T, 512, 2048, st) != cudaSuccess) {
                        return -1;
                    }
                } else {
                    if (qw_gemm_bf16_tc(lw->qsa.q_proj, s->cur, s->qg, T, 8192, 2048, st) != cudaSuccess ||
                        qw_gemm_bf16_tc(lw->qsa.k_proj, s->cur, s->k_raw, T, 512, 2048, st) != cudaSuccess ||
                        qw_gemm_bf16_tc(lw->qsa.v_proj, s->cur, s->v_raw, T, 512, 2048, st) != cudaSuccess) {
                        return -1;
                    }
                }
            } else {
                if (i8d) {
                    if (qw_gemm_i8_naive(lw->qsa.q_proj_i8.q, lw->qsa.q_proj_i8.scale, s->cur, s->qg, T, 8192, 2048, st) != cudaSuccess ||
                        qw_gemm_i8_naive(lw->qsa.k_proj_i8.q, lw->qsa.k_proj_i8.scale, s->cur, s->k_raw, T, 512, 2048, st) != cudaSuccess ||
                        qw_gemm_i8_naive(lw->qsa.v_proj_i8.q, lw->qsa.v_proj_i8.scale, s->cur, s->v_raw, T, 512, 2048, st) != cudaSuccess) {
                        return -1;
                    }
                } else {
                    if (qw_gemm_bf16_naive(lw->qsa.q_proj, s->cur, s->qg, T, 8192, 2048, st) != cudaSuccess ||
                        qw_gemm_bf16_naive(lw->qsa.k_proj, s->cur, s->k_raw, T, 512, 2048, st) != cudaSuccess ||
                        qw_gemm_bf16_naive(lw->qsa.v_proj, s->cur, s->v_raw, T, 512, 2048, st) != cudaSuccess) {
                        return -1;
                    }
                }
            }

            int qsa_prequant = 0;
            if (paged) {
                if (qw_qsa_prep_kv_chunk_i8_paged_mrope(
                        s->qg, s->k_raw, s->v_raw, lw->qsa.q_norm, lw->qsa.k_norm,
                        start_pos, seq_rope_delta, d_pos3d_arg, d_blk_table, T, e->kv_i8.hot_blocks,
                        eps, theta, s->q, s->gate,
                        e->kv_i8.vram_kv[qsa_i], e->kv_i8.host_kv_dev[qsa_i], e->kv_i8.vram_slot[qsa_i], st) != cudaSuccess) {
                    return -1;
                }
                if (use_w8a8) {
                    if (qw_qsa_attn_chunk_i8_paged_quant(
                            s->q, s->gate, &e->kv_i8, qsa_i, s->topk_idx,
                            NULL, out_q_buf, out_s_buf, start_pos, T, force_cold, st) != cudaSuccess) {
                        return -1;
                    }
                    qsa_prequant = 1;
                } else if (qw_qsa_attn_chunk_i8_paged(
                        s->q, s->gate, &e->kv_i8, qsa_i,
                        s->topk_idx, s->attn_gated, start_pos, T, force_cold, st) != cudaSuccess) {
                    return -1;
                }
            } else if (i8kv) {
                if (fast_pf) {
                    if (qw_qsa_prep_kv_chunk_i8_fast_mrope(
                            s->qg, s->k_raw, s->v_raw, lw->qsa.q_norm, lw->qsa.k_norm,
                            start_pos, seq_rope_delta, d_pos3d_arg, T, e->kv_i8.hot_blocks, eps, theta, s->q, s->gate,
                            e->kv_i8.vram_kv[qsa_i], e->kv_i8.host_kv_dev[qsa_i], e->kv_i8.vram_slot[qsa_i], st) != cudaSuccess) {
                        return -1;
                    }
                    if (use_w8a8) {
                        if (qw_qsa_attn_chunk_i8_paged_quant(
                                s->q, s->gate, &e->kv_i8, qsa_i, s->topk_idx,
                                NULL, out_q_buf, out_s_buf, start_pos, T, 0, st) != cudaSuccess) {
                            return -1;
                        }
                        qsa_prequant = 1;
                    } else if (qw_qsa_attn_chunk_i8_fast(
                            s->q, s->gate, &e->kv_i8, qsa_i,
                            s->topk_idx, s->attn_gated, start_pos, T, st) != cudaSuccess) {
                        return -1;
                    }
                } else {
                    if (qw_qsa_prep_kv_chunk_i8_naive_ex(
                            s->qg, s->k_raw, s->v_raw, lw->qsa.q_norm, lw->qsa.k_norm,
                            start_pos, seq_rope_delta, T, e->kv_i8.hot_blocks, eps, theta, s->q, s->gate,
                            e->kv_i8.vram_kv[qsa_i], e->kv_i8.host_kv_dev[qsa_i], e->kv_i8.vram_slot[qsa_i], st) != cudaSuccess ||
                        qw_qsa_attn_chunk_i8_naive(
                            s->q, s->gate,
                            e->kv_i8.vram_kv[qsa_i], e->kv_i8.host_kv_dev[qsa_i], e->kv_i8.vram_slot[qsa_i],
                            s->topk_idx, s->attn_gated, T, st) != cudaSuccess) {
                        return -1;
                    }
                }
            } else {
                if (qw_qsa_prep_kv_chunk_naive(
                        s->qg, s->k_raw, s->v_raw, lw->qsa.q_norm, lw->qsa.k_norm,
                        start_pos, T, eps, theta, s->q, s->gate,
                        e->qsa_k_cache[qsa_i], e->qsa_v_cache[qsa_i], st) != cudaSuccess ||
                    qw_qsa_attn_chunk_naive(
                        s->q, s->gate, e->qsa_k_cache[qsa_i], e->qsa_v_cache[qsa_i],
                        s->topk_idx, s->attn_gated, T, st) != cudaSuccess) {
                    return -1;
                }
            }
            if (fast_pf) {
                if (qsa_prequant) {
                    err = qw_gemm_i8_tc_preq(
                        lw->qsa.o_proj_i8.q, lw->qsa.o_proj_i8.scale,
                        out_q_buf, out_s_buf, s->branch_out, T, 2048, 4096, st);
                } else if (use_w8a8) {
                    err = qw_quant_bf16_to_i8_g128(s->attn_gated, out_q_buf, out_s_buf, T, 4096, st);
                    if (err == cudaSuccess) {
                        err = qw_gemm_i8_tc_preq(
                            lw->qsa.o_proj_i8.q, lw->qsa.o_proj_i8.scale,
                            out_q_buf, out_s_buf, s->branch_out, T, 2048, 4096, st);
                    }
                } else {
                    err = i8d
                        ? qw_gemm_i8_tc(lw->qsa.o_proj_i8.q, lw->qsa.o_proj_i8.scale, s->attn_gated, s->branch_out, T, 2048, 4096, st)
                        : qw_gemm_bf16_tc(lw->qsa.o_proj, s->attn_gated, s->branch_out, T, 2048, 4096, st);
                }
            } else {
                err = i8d
                    ? qw_gemm_i8_naive(lw->qsa.o_proj_i8.q, lw->qsa.o_proj_i8.scale, s->attn_gated, s->branch_out, T, 2048, 4096, st)
                    : qw_gemm_bf16_naive(lw->qsa.o_proj, s->attn_gated, s->branch_out, T, 2048, 4096, st);
            }
            if (err != cudaSuccess) return -1;
            qsa_i++;
        }

        if (fast_pf) {
            if (i8d) {
                err = qw_hc_mix_chunk_i8_fused(
                    s->res_hc, s->branch_out, s->inject, lw->mlp_hc.hc_norm,
                    lw->mlp_hc.mix_down_i8.q, lw->mlp_hc.mix_down_i8.scale,
                    lw->mlp_hc.mix_up_i8.q, lw->mlp_hc.mix_up_i8.scale,
                    lw->mlp_hc.block_inject_i8.q, lw->mlp_hc.block_inject_i8.scale,
                    s->cur, s->inject, s->hc_xn, s->hc_lo, s->hc_up,
                    use_w8a8 ? cur_q_buf : NULL,
                    use_w8a8 ? cur_s_buf : NULL,
                    T, eps, st);
            } else {
                if (qw_hc_scatter_add_chunk_fast(s->res_hc, s->branch_out, s->inject, T, st) != cudaSuccess) return -1;
                err = qw_hc_mix_chunk_bf16_fast(
                    s->res_hc, lw->mlp_hc.hc_norm, lw->mlp_hc.mix_down,
                    lw->mlp_hc.mix_up, lw->mlp_hc.block_inject,
                    s->cur, s->inject, s->hc_xn, s->hc_lo, s->hc_up, T, eps, st);
            }
            if (err != cudaSuccess) return -1;
            err = i8d
                ? qw_gemm_i8_tc(lw->moe.router_gate_i8.q, lw->moe.router_gate_i8.scale, s->cur, s->router_logits, T, 256, 2048, st)
                : qw_gemm_bf16_tc(lw->moe.router_gate, s->cur, s->router_logits, T, 256, 2048, st);
            if (err != cudaSuccess ||
                qw_moe_router_topk_chunk_fast(s->router_logits, s->top_idx, s->top_w, T, st) != cudaSuccess ||
                qw_moe_experts_nvfp4_chunk_tc(
                    s->cur, s->top_idx, s->top_w,
                    lw->moe.gate_up.qdata, lw->moe.gate_up.scales, lw->moe.gate_up.tensor_scale,
                    lw->moe.down.qdata, lw->moe.down.scales, lw->moe.down.tensor_scale,
                    s->exp_counts, s->exp_offsets, s->sorted_tok, s->sorted_slot, s->work_items,
                    s->exp_act, s->exp_out, s->moe_out, T, st) != cudaSuccess) {
                return -1;
            }
            if (use_w8a8) {
                err = qw_moe_shared_and_add_chunk_i8_preq(
                    s->cur, cur_q_buf, cur_s_buf, s->moe_out,
                    lw->moe.shared_gate_i8.q, lw->moe.shared_gate_i8.scale,
                    lw->moe.shared_up_i8.q, lw->moe.shared_up_i8.scale,
                    lw->moe.shared_down_i8.q, lw->moe.shared_down_i8.scale,
                    lw->moe.shared_gate_inp_i8.q, lw->moe.shared_gate_inp_i8.scale,
                    s->sh_gate, s->sh_up, s->sh_down, s->sh_scalar, s->branch_out, T, st);
            } else {
                err = i8d
                    ? qw_moe_shared_and_add_chunk_i8_fast(
                          s->cur, s->moe_out,
                          lw->moe.shared_gate_i8.q, lw->moe.shared_gate_i8.scale,
                          lw->moe.shared_up_i8.q, lw->moe.shared_up_i8.scale,
                          lw->moe.shared_down_i8.q, lw->moe.shared_down_i8.scale,
                          lw->moe.shared_gate_inp_i8.q, lw->moe.shared_gate_inp_i8.scale,
                          s->sh_gate, s->sh_up, s->sh_down, s->sh_scalar, s->branch_out, T, st)
                    : qw_moe_shared_and_add_chunk_bf16_fast(
                          s->cur, s->moe_out,
                          lw->moe.shared_gate, lw->moe.shared_up, lw->moe.shared_down, lw->moe.shared_gate_inp,
                          s->sh_gate, s->sh_up, s->sh_down, s->sh_scalar, s->branch_out, T, st);
            }
            if (err != cudaSuccess) return -1;
            if (i8d) {
                pending_scatter = 1;
            } else if (qw_hc_scatter_add_chunk_fast(s->res_hc, s->branch_out, s->inject, T, st) != cudaSuccess) {
                return -1;
            }
        } else {
            if (qw_hc_scatter_add_chunk_naive(s->res_hc, s->branch_out, s->inject, T, st) != cudaSuccess) return -1;
            err = i8d
                ? qw_hc_mix_chunk_i8_naive(
                      s->res_hc, lw->mlp_hc.hc_norm,
                      lw->mlp_hc.mix_down_i8.q, lw->mlp_hc.mix_down_i8.scale,
                      lw->mlp_hc.mix_up_i8.q, lw->mlp_hc.mix_up_i8.scale,
                      lw->mlp_hc.block_inject_i8.q, lw->mlp_hc.block_inject_i8.scale,
                      s->cur, s->inject, s->hc_xn, s->hc_lo, s->hc_up, T, eps, st)
                : qw_hc_mix_chunk_naive(
                      s->res_hc, lw->mlp_hc.hc_norm, lw->mlp_hc.mix_down,
                      lw->mlp_hc.mix_up, lw->mlp_hc.block_inject,
                      s->cur, s->inject, s->hc_xn, s->hc_lo, s->hc_up, T, eps, st);
            if (err != cudaSuccess) return -1;
            err = i8d
                ? qw_gemm_i8_naive(lw->moe.router_gate_i8.q, lw->moe.router_gate_i8.scale, s->cur, s->router_logits, T, 256, 2048, st)
                : qw_gemm_bf16_naive(lw->moe.router_gate, s->cur, s->router_logits, T, 256, 2048, st);
            if (err != cudaSuccess ||
                qw_moe_router_topk_chunk_naive(s->router_logits, s->top_idx, s->top_w, T, st) != cudaSuccess ||
                qw_moe_experts_nvfp4_chunk_naive(
                    s->cur, s->top_idx, s->top_w,
                    lw->moe.gate_up.qdata, lw->moe.gate_up.scales, lw->moe.gate_up.tensor_scale,
                    lw->moe.down.qdata, lw->moe.down.scales, lw->moe.down.tensor_scale,
                    s->exp_counts, s->exp_offsets, s->sorted_tok, s->sorted_slot,
                    s->exp_act, s->exp_out, s->moe_out, T, st) != cudaSuccess) {
                return -1;
            }
            err = i8d
                ? qw_moe_shared_and_add_chunk_i8_naive(
                      s->cur, s->moe_out,
                      lw->moe.shared_gate_i8.q, lw->moe.shared_gate_i8.scale,
                      lw->moe.shared_up_i8.q, lw->moe.shared_up_i8.scale,
                      lw->moe.shared_down_i8.q, lw->moe.shared_down_i8.scale,
                      lw->moe.shared_gate_inp_i8.q, lw->moe.shared_gate_inp_i8.scale,
                      s->sh_gate, s->sh_up, s->sh_down, s->sh_scalar, s->branch_out, T, st)
                : qw_moe_shared_and_add_chunk_naive(
                      s->cur, s->moe_out,
                      lw->moe.shared_gate, lw->moe.shared_up, lw->moe.shared_down, lw->moe.shared_gate_inp,
                      s->sh_gate, s->sh_up, s->sh_down, s->sh_scalar, s->branch_out, T, st);
            if (err != cudaSuccess ||
                qw_hc_scatter_add_chunk_naive(s->res_hc, s->branch_out, s->inject, T, st) != cudaSuccess) {
                return -1;
            }
        }
    }

    if (pending_scatter &&
        qw_hc_scatter_add_chunk_fast(s->res_hc, s->branch_out, s->inject, T, st) != cudaSuccess) {
        return -1;
    }

    uint16_t *dst_fh = paged ? sq->final_hidden : s->final_hidden;
    float *dst_logits = paged ? sq->logits : s->logits;
    if (compute_last_logits) {
        const uint16_t *last_res = s->res_hc + (size_t)(T - 1) * 8192u;
        cudaError_t err;
        if (e->use_fast_decode || paged) {
            err = i8d
                ? qw_hc_mix_i8_fast(
                      last_res, w->final_hc.hc_norm,
                      w->final_hc.mix_down_i8.q, w->final_hc.mix_down_i8.scale,
                      w->final_hc.mix_up_i8.q, w->final_hc.mix_up_i8.scale,
                      NULL, NULL, dst_fh, NULL, s->hc_xn, s->hc_lo, eps, st)
                : qw_hc_mix_fast(
                      last_res, w->final_hc.hc_norm, w->final_hc.mix_down, w->final_hc.mix_up, NULL,
                      dst_fh, NULL, s->hc_xn, s->hc_lo, eps, st);
            if (err == cudaSuccess) {
                err = i8d
                    ? qw_gemv_i8_to_f32_fast(
                          w->lm_head_i8.q, w->lm_head_i8.scale, dst_fh, dst_logits, w->cfg.vocab_size, 2048, st)
                    : qw_gemv_bf16_to_f32_fast(
                          w->lm_head, dst_fh, dst_logits, w->cfg.vocab_size, 2048, st);
            }
        } else {
            err = i8d
                ? qw_hc_mix_chunk_i8_naive(
                      last_res, w->final_hc.hc_norm,
                      w->final_hc.mix_down_i8.q, w->final_hc.mix_down_i8.scale,
                      w->final_hc.mix_up_i8.q, w->final_hc.mix_up_i8.scale,
                      NULL, NULL, dst_fh, NULL, s->hc_xn, s->hc_lo, s->hc_up, 1, eps, st)
                : qw_hc_mix_naive(
                      last_res, w->final_hc.hc_norm, w->final_hc.mix_down, w->final_hc.mix_up, NULL,
                      dst_fh, NULL, s->hc_xn, s->hc_lo, s->hc_up, eps, st);
            if (err == cudaSuccess) {
                err = i8d
                    ? qw_gemv_i8_to_f32_naive(
                          w->lm_head_i8.q, w->lm_head_i8.scale, dst_fh, dst_logits, w->cfg.vocab_size, 2048, st)
                    : qw_gemv_bf16_to_f32_naive(
                          w->lm_head, dst_fh, dst_logits, w->cfg.vocab_size, 2048, st);
            }
        }
        if (err != cudaSuccess) return -1;
        if (paged) { sq->live_logits = dst_logits; sq->logits_valid = 1; }
        if (!paged || seq_id == 0) { e->live_logits = dst_logits; e->logits_valid = 1; }
    } else {
        if (paged) sq->logits_valid = 0;
        if (!paged || seq_id == 0) e->logits_valid = 0;
    }

    if (e->mtp.enabled) {
        uint16_t *dst_last_res = paged ? sq->last_res_hc : e->mtp.last_res_hc;
        /* Keep MTP KV cache aligned at kv_pos = start_pos + T - 1 and save last trunk res_hc. */
        if (cudaMemcpyAsync(e->mtp.draft_out_hc, s->res_hc + (size_t)(T - 1) * 8192u,
                            8192u * sizeof(uint16_t), cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
            return -1;
        }
        if (start_pos == 0) {
            if (T > 1 && mtp_advance_kv_only_paged_ex(
                    e, seq_id, paged, tokens + 1,
                    pinned_embed + 2048u,
                    s->res_hc,
                    d_pos3d_arg ? (d_pos3d_arg + 3u) : NULL,
                    0, T - 1) != 0) {
                return -1;
            }
        } else {
            if (cudaMemcpyAsync(s->hc_xn, dst_last_res,
                                8192u * sizeof(uint16_t), cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                return -1;
            }
            if (T > 1 &&
                cudaMemcpyAsync(s->hc_xn + 8192u, s->res_hc,
                                (size_t)(T - 1) * 8192u * sizeof(uint16_t),
                                cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                return -1;
            }
            if (mtp_advance_kv_only_paged_ex(
                    e, seq_id, paged, tokens, pinned_embed, s->hc_xn, d_pos3d_arg, start_pos - 1, T) != 0) {
                return -1;
            }
        }
        if (cudaMemcpyAsync(dst_last_res, e->mtp.draft_out_hc,
                            8192u * sizeof(uint16_t), cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
            cudaEventRecord(e->h2d_stage_done[stage_slot], st) != cudaSuccess) {
            return -1;
        }
        e->h2d_stage_pending[stage_slot] = 1;
        if (paged) {
            sq->mtp_kv_pos = start_pos + T - 1;
            if (seq_id == 0) e->mtp.kv_pos = sq->mtp_kv_pos;
        } else {
            e->mtp.kv_pos = start_pos + T - 1;
        }
    }

    if (vis_cursor_io) *vis_cursor_io = next_vis_cur;
    if (paged) {
        sq->ple_host_state = next_ple;
        memcpy(sq->token_history + start_pos, tokens, (size_t)T * sizeof(int32_t));
        sq->pos = start_pos + T;
        if (seq_id == 0) {
            e->ple_host_state = next_ple;
            qw_prompt_lookup_advance(&e->lookup, e->token_history, start_pos + T);
            store_pos(e, start_pos + T);
        }
    } else {
        e->ple_host_state = next_ple;
        memcpy(e->token_history + start_pos, tokens, (size_t)T * sizeof(int32_t));
        qw_prompt_lookup_advance(&e->lookup, e->token_history, start_pos + T);
        if (i8kv) {
            qw_kv_paged_sync_identity_seq0(&e->kv_i8, start_pos, start_pos + T);
        }
        store_pos(e, start_pos + T);
    }
    return 0;
}

static int prefill_chunk_size_at(const qw_engine *e, int cur_pos, int rem, int max_chunk, int auto_snap) {
    int chunk = (rem > max_chunk) ? max_chunk : rem;
    if (auto_snap) {
        int next_snap = ((cur_pos / e->snapshot_interval) + 1) * e->snapshot_interval;
        if (chunk > next_snap - cur_pos) {
            chunk = next_snap - cur_pos;
        }
    }
    return chunk;
}

static int rollback_cancelled_prefill(qw_engine *e, int pre_pos, int pre_rope_delta) {
    if (e->ple_async) qw_ple_async_drain(e->ple_async);
    (void)cudaStreamSynchronize(e->stream);
    e->h2d_pending = 0;
    for (int i = 0; i < QW_PLE_STAGE_SLOTS; i++) e->h2d_stage_pending[i] = 0;
    qw_snapshot_evict_after(&e->snapshots, pre_pos);
    int cur = load_pos(e);
    if (pre_pos == 0) {
        (void)qw_engine_reset(e);
    } else if (cur != pre_pos) {
        if (qw_truncate(e, pre_pos) != 0) {
            (void)qw_engine_reset(e);
        }
    }
    e->rope_delta = pre_rope_delta;
    *e->h_rope_delta = pre_rope_delta;
    (void)cudaMemcpyAsync(e->d_rope_delta, e->h_rope_delta, sizeof(int), cudaMemcpyHostToDevice, e->stream);
    (void)cudaStreamSynchronize(e->stream);
    return QW_ERR_CANCELLED;
}

static void ensure_active_slot_unoccupied(qw_engine *e);

static int prefill_internal_cancellable(
    qw_engine *e,
    const int32_t *tokens,
    int n,
    int auto_snap,
    const volatile int *cancel_flag
) {
    if (!e || (n > 0 && !tokens) || n < 0) return -1;
    if (n == 0) return 0;
    int pre_pos = load_pos(e);
    int pre_rope_delta = e->rope_delta;
    if (n > e->max_context - pre_pos) return -1;
    if (cancel_flag && *cancel_flag) return QW_ERR_CANCELLED;
    if (!e->batch_mode) ensure_active_slot_unoccupied(e);

    /* When a dumper is attached, fall back to token-by-token so every position is dumped cleanly. */
    if (e->dumper != NULL) {
        for (int i = 0; i < n; i++) {
            if (cancel_flag && *cancel_flag) {
                return rollback_cancelled_prefill(e, pre_pos, pre_rope_delta);
            }
            int is_last = (i + 1 == n);
            if (step_one_token(e, tokens[i], is_last) != 0) return -1;
        }
        return (cudaStreamSynchronize(e->stream) == cudaSuccess) ? 0 : -1;
    }

    /* Guarantee an O(1) rollback checkpoint at pre_pos before mutating state if cancellation is enabled. */
    if (cancel_flag != NULL && pre_pos > 0) {
        int snap_idx = qw_snapshot_find_valid_le(&e->snapshots, pre_pos, e->mtp.enabled, 1);
        if (snap_idx < 0 || e->snapshots.items[snap_idx].pos != pre_pos) {
            if (qw_save_snapshot(e) != 0) return -1;
        }
    }

    int use_async = (e->ple_async != NULL && n > 1);
    if (!use_async) {
        int done = 0;
        while (done < n) {
            if (cancel_flag && *cancel_flag) {
                return rollback_cancelled_prefill(e, pre_pos, pre_rope_delta);
            }
            int cur_pos = load_pos(e);
            int chunk = prefill_chunk_size_at(e, cur_pos, n - done, QW_PREFILL_CHUNK, auto_snap);
            int is_last_chunk = (done + chunk == n);
            if (chunk == 1) {
                if (is_last_chunk && e->use_fast_decode && e->dumper == NULL) {
                    if (step_one_token_fast_graph(e, tokens[done]) != 0) return -1;
                } else {
                    if (step_one_token(e, tokens[done], is_last_chunk) != 0) return -1;
                }
            } else {
                if (step_chunk_staged_ex(e, 0, 0, tokens + done, NULL, 0, NULL, 0, NULL, NULL,
                                         chunk, is_last_chunk) != 0) {
                    return -1;
                }
            }
            done += chunk;
            if (auto_snap && (load_pos(e) % e->snapshot_interval) == 0) {
                if (qw_save_snapshot(e) != 0) return -1;
            }
        }
        if (cudaStreamSynchronize(e->stream) != cudaSuccess) return -1;
        e->h2d_pending = 0;
        for (int st_i = 0; st_i < QW_PLE_STAGE_SLOTS; st_i++) e->h2d_stage_pending[st_i] = 0;
        if (auto_snap && !e->batch_mode && e->opt.kv_dtype == QW_KV_INT8) {
            (void)radix_insert_seq(e, 0, 0);
        }
        return 0;
    }

    /* Double-buffered async overlapped host PLE gather + embed staging! */
    int done = 0;
    int cur_slot = 0;
    int next_submitted = 0;
    int next_off = 0;
    int next_chunk = 0;
    int chunk_in_flight = 0;

    /* Kick off chunk 0 staging immediately on 4-thread worker pool! */
    int first_chunk = prefill_chunk_size_at(e, pre_pos, n, QW_PREFILL_CHUNK, auto_snap);
    if (first_chunk > 1) {
        if (e->h2d_stage_pending[0]) {
            if (cudaEventSynchronize(e->h2d_stage_done[0]) != cudaSuccess) return -1;
            e->h2d_stage_pending[0] = 0;
        }
        if (e->h2d_pending) {
            if (cudaEventSynchronize(e->h2d_done) != cudaSuccess) return -1;
            e->h2d_pending = 0;
        }
        qw_ple_stage_req req;
        memset(&req, 0, sizeof(req));
        req.tokens = tokens;
        req.n_tokens = first_chunk;
        req.ple_state_in = e->ple_host_state;
        if (qw_ple_async_submit(e->ple_async, 0, &req) != 0) return -1;
        next_submitted = 1;
        next_off = 0;
        next_chunk = first_chunk;
    }

    while (done < n) {
        if (cancel_flag != NULL) {
            /* Bound in-flight GPU work to at most 1 chunk (~180 ms) so cancel reacts fast with 0 bubble! */
            if (chunk_in_flight) {
                if (cudaEventSynchronize(e->chunk_done) != cudaSuccess) {
                    qw_ple_async_drain(e->ple_async);
                    return -1;
                }
                chunk_in_flight = 0;
            }
            if (*cancel_flag) {
                return rollback_cancelled_prefill(e, pre_pos, pre_rope_delta);
            }
        }

        int cur_pos = load_pos(e);
        int chunk = (next_submitted && next_off == done)
            ? next_chunk
            : prefill_chunk_size_at(e, cur_pos, n - done, QW_PREFILL_CHUNK, auto_snap);
        int is_last_chunk = (done + chunk == n);

        if (chunk == 1) {
            if (next_submitted) {
                qw_ple_async_drain(e->ple_async);
                next_submitted = 0;
            }
            if (is_last_chunk && e->use_fast_decode && e->dumper == NULL) {
                if (step_one_token_fast_graph(e, tokens[done]) != 0) return -1;
            } else {
                if (step_one_token(e, tokens[done], is_last_chunk) != 0) return -1;
            }
            done += 1;
            if (auto_snap && (load_pos(e) % e->snapshot_interval) == 0) {
                if (qw_save_snapshot(e) != 0) return -1;
            }
            continue;
        }

        const qw_ple_stage_buf *sbuf = NULL;
        if (next_submitted && next_off == done) {
            sbuf = qw_ple_async_wait(e->ple_async, cur_slot);
            next_submitted = 0;
        } else {
            if (e->h2d_stage_pending[cur_slot]) {
                if (cudaEventSynchronize(e->h2d_stage_done[cur_slot]) != cudaSuccess) return -1;
                e->h2d_stage_pending[cur_slot] = 0;
            }
            qw_ple_stage_req req;
            memset(&req, 0, sizeof(req));
            req.tokens = tokens + done;
            req.n_tokens = chunk;
            req.ple_state_in = e->ple_host_state;
            if (qw_ple_async_submit(e->ple_async, cur_slot, &req) != 0) return -1;
            sbuf = qw_ple_async_wait(e->ple_async, cur_slot);
        }
        if (!sbuf || sbuf->status != 0) {
            qw_ple_async_drain(e->ple_async);
            return -1;
        }

        /* Immediately overlap chunk c+1 host PLE+embed gather on slot ^ 1 while GPU runs chunk c! */
        int after_done = done + chunk;
        int after_pos = cur_pos + chunk;
        int nxt_slot = cur_slot ^ 1;
        if (after_done < n) {
            int nc = prefill_chunk_size_at(e, after_pos, n - after_done, QW_PREFILL_CHUNK, auto_snap);
            if (nc > 1) {
                if (e->h2d_stage_pending[nxt_slot]) {
                    if (cudaEventSynchronize(e->h2d_stage_done[nxt_slot]) != cudaSuccess) {
                        qw_ple_async_drain(e->ple_async);
                        return -1;
                    }
                    e->h2d_stage_pending[nxt_slot] = 0;
                }
                qw_ple_stage_req nreq;
                memset(&nreq, 0, sizeof(nreq));
                nreq.tokens = tokens + after_done;
                nreq.n_tokens = nc;
                nreq.ple_state_in = sbuf->ple_state_out;
                if (qw_ple_async_submit(e->ple_async, nxt_slot, &nreq) != 0) {
                    qw_ple_async_drain(e->ple_async);
                    return -1;
                }
                next_submitted = 1;
                next_off = after_done;
                next_chunk = nc;
            }
        }

        if (step_chunk_staged_ex(e, 0, 0, tokens + done, sbuf, cur_slot, NULL, 0, NULL, NULL,
                                 chunk, is_last_chunk) != 0) {
            qw_ple_async_drain(e->ple_async);
            return -1;
        }
        if (cancel_flag != NULL) {
            if (cudaEventRecord(e->chunk_done, e->stream) != cudaSuccess) {
                qw_ple_async_drain(e->ple_async);
                return -1;
            }
            chunk_in_flight = 1;
        }
        done = after_done;
        cur_slot = nxt_slot;

        if (auto_snap && (load_pos(e) % e->snapshot_interval) == 0) {
            if (qw_save_snapshot(e) != 0) {
                qw_ple_async_drain(e->ple_async);
                return -1;
            }
            chunk_in_flight = 0;
        }
    }

    qw_ple_async_drain(e->ple_async);
    if (cudaStreamSynchronize(e->stream) != cudaSuccess) return -1;
    e->h2d_pending = 0;
    for (int st_i = 0; st_i < QW_PLE_STAGE_SLOTS; st_i++) e->h2d_stage_pending[st_i] = 0;
    if (auto_snap && !e->batch_mode && e->opt.kv_dtype == QW_KV_INT8) {
        (void)radix_insert_seq(e, 0, 0);
    }
    return 0;
}

int qw_prefill_cancellable(
    qw_engine *e,
    const int32_t *tokens,
    int n,
    const volatile int *cancel_flag
) {
    return prefill_internal_cancellable(e, tokens, n, 1, cancel_flag);
}

int qw_prefill(qw_engine *e, const int32_t *tokens, int n) {
    return prefill_internal_cancellable(e, tokens, n, 1, NULL);
}

int qw_engine_prefill_token_by_token(qw_engine *e, const int32_t *tokens, int n) {
    if (!e || (n > 0 && !tokens) || n < 0 || n > e->max_context - load_pos(e)) return -1;
    for (int i = 0; i < n; i++) {
        int is_last = (i + 1 == n);
        if (step_one_token(e, tokens[i], is_last) != 0) return -1;
    }
    return (cudaStreamSynchronize(e->stream) == cudaSuccess) ? 0 : -1;
}

int qw_decode(qw_engine *e, int32_t token) {
    if (!e) return -1;
    if (!e->batch_mode) ensure_active_slot_unoccupied(e);
    int pos = load_pos(e);
    if (e->use_fast_decode && (e->dumper == NULL || !e->dump_layers)) {
        if (step_one_token_fast_graph(e, token) != 0) return -1;
        if (e->dumper != NULL && pos >= e->dump_from_pos) {
            if (cudaStreamSynchronize(e->stream) != cudaSuccess) return -1;
            e->h2d_pending = 0;
            if (qw_dumper_append_bf16_gpu(e->dumper, "final_hidden", "final_hidden", QW_MAX_LAYERS,
                                          e->sc.final_hidden, 2048, pos) != 0 ||
                qw_dumper_append_f32_gpu(e->dumper, "logits", "logits", QW_MAX_LAYERS + 1,
                                         e->sc.logits, e->w->cfg.vocab_size, pos) != 0) {
                return -1;
            }
        }
        return 0;
    }
    if (step_one_token(e, token, 1) != 0) return -1;
    return (cudaStreamSynchronize(e->stream) == cudaSuccess) ? 0 : -1;
}

static int recompute_logits_from_final_hidden(qw_engine *e) {
    cudaError_t err;
    if (e->w->dense_is_int8) {
        err = e->use_fast_decode
            ? qw_gemv_i8_to_f32_fast(e->w->lm_head_i8.q, e->w->lm_head_i8.scale, e->sc.final_hidden,
                                     e->sc.logits, e->w->cfg.vocab_size, 2048, e->stream)
            : qw_gemv_i8_to_f32_naive(e->w->lm_head_i8.q, e->w->lm_head_i8.scale, e->sc.final_hidden,
                                      e->sc.logits, e->w->cfg.vocab_size, 2048, e->stream);
    } else {
        err = e->use_fast_decode
            ? qw_gemv_bf16_to_f32_fast(e->w->lm_head, e->sc.final_hidden, e->sc.logits,
                                       e->w->cfg.vocab_size, 2048, e->stream)
            : qw_gemv_bf16_to_f32_naive(e->w->lm_head, e->sc.final_hidden, e->sc.logits,
                                        e->w->cfg.vocab_size, 2048, e->stream);
    }
    if (err != cudaSuccess) {
        e->logits_valid = 0;
        return -1;
    }
    e->live_logits = e->sc.logits;
    e->logits_valid = 1;
    return 0;
}

int qw_truncate(qw_engine *e, int n_tokens) {
    if (!e) return -1;
    int cur_pos = load_pos(e);
    if (n_tokens < 0 || n_tokens > cur_pos) {
        int aslot = e->active_slot;
        int parked = (aslot >= 0 && aslot < e->n_slots) ? e->slots[aslot].occupied : 0;
        int parked_pos = (parked) ? e->slots[aslot].pos : 0;
        fprintf(stderr, "qw_truncate(%d): out of range (cur_pos=%d, active_slot=%d, parked=%d, parked_pos=%d)\n",
                n_tokens, cur_pos, aslot, parked, parked_pos);
        return -1;
    }
    if (n_tokens == 0) {
        return qw_engine_reset(e);
    }

    qw_snapshot_evict_after(&e->snapshots, n_tokens);
    if (n_tokens == cur_pos && e->logits_valid) {
        return 0;
    }

    int snap_idx = qw_snapshot_find_le(&e->snapshots, n_tokens);
    /* Skip any snapshot missing MTP state when MTP is enabled, or missing final_hidden on exact hit. */
    while (snap_idx >= 0 &&
           ((e->mtp.enabled && !e->snapshots.items[snap_idx].has_mtp) ||
            (e->snapshots.items[snap_idx].pos == n_tokens && !e->snapshots.items[snap_idx].has_final_hidden))) {
        snap_idx--;
    }

    int snap_pos = 0;
    int has_fh = 0;
    int has_mtp = 0;
    if (snap_idx >= 0) {
        snap_pos = e->snapshots.items[snap_idx].pos;
        if (e->opt.kv_dtype == QW_KV_INT8) {
            int old_blocks = (cur_pos + QW_KV_BLOCK_TOKENS - 1) / QW_KV_BLOCK_TOKENS;
            if (old_blocks > e->kv_i8.max_blocks) old_blocks = e->kv_i8.max_blocks;
            int first_clear = (snap_pos > 0) ? ((snap_pos + QW_KV_BLOCK_TOKENS - 1) / QW_KV_BLOCK_TOKENS) : 0;
            int evict_lo = first_clear;
            if (e->mtp.enabled) {
                int mtp_new = (snap_pos > 0) ? (snap_pos - 1) : 0;
                int mtp_fc = (mtp_new > 0) ? ((mtp_new + QW_KV_BLOCK_TOKENS - 1) / QW_KV_BLOCK_TOKENS) : 0;
                if (mtp_fc < evict_lo) evict_lo = mtp_fc;
            }
            if (evict_lo < old_blocks) {
                radix_prepare_b1_write(e, evict_lo, old_blocks);
            }
            if (snap_pos > 0) {
                if (first_clear < old_blocks &&
                    qw_kv_vram_slot_clear_layers_fast(
                        e->kv_i8.d_vram_slot_ptrs, QW_NUM_QSA_LAYERS,
                        first_clear, old_blocks - first_clear, e->stream) != cudaSuccess) {
                    fprintf(stderr, "qw_truncate(%d): kv_vram_slot_clear_layers(cur=%d -> snap=%d) failed (%s)\n",
                            n_tokens, cur_pos, snap_pos, cudaGetErrorString(cudaGetLastError()));
                    return -1;
                }
            } else {
                for (int i = 0; i < QW_NUM_QSA_LAYERS; i++) {
                    if (qw_kv_tiered_truncate_layer(&e->kv_i8, i, cur_pos, snap_pos, e->stream) != 0) {
                        fprintf(stderr, "qw_truncate(%d): kv_tiered_truncate_layer(%d, cur=%d -> snap=%d) failed (%s)\n",
                                n_tokens, i, cur_pos, snap_pos, cudaGetErrorString(cudaGetLastError()));
                        return -1;
                    }
                }
            }
            if (e->mtp.enabled) {
                int mtp_new = (snap_pos > 0) ? (snap_pos - 1) : 0;
                if (qw_kv_tiered_truncate_layer(&e->kv_i8, QW_NUM_QSA_LAYERS, e->mtp.kv_pos, mtp_new, e->stream) != 0) {
                    fprintf(stderr, "qw_truncate(%d): mtp kv_tiered_truncate_layer(kv_pos=%d -> %d) failed (%s)\n",
                            n_tokens, e->mtp.kv_pos, mtp_new, cudaGetErrorString(cudaGetLastError()));
                    return -1;
                }
            }
        }
        if (qw_snapshot_restore_mrope(
                &e->snapshots, snap_idx, &e->rope_delta, e->d_qsa_tail_pos3d,
                &e->ple_host_state,
                e->sc.final_hidden, &has_fh,
                e->mtp.enabled ? e->mtp.last_res_hc : NULL,
                e->mtp.enabled ? e->kv_i8.tail_buf[QW_NUM_QSA_LAYERS] : NULL,
                &has_mtp,
                e->ple_conv_state, e->gdn_states, e->gdn_conv_states, e->qsa_tail, e->stream) != 0) {
            fprintf(stderr, "qw_truncate(%d): qw_snapshot_restore_mrope(idx=%d, snap_pos=%d) failed (%s)\n",
                    n_tokens, snap_idx, snap_pos, cudaGetErrorString(cudaGetLastError()));
            return -1;
        }
        *e->h_rope_delta = e->rope_delta;
        if (cudaMemcpyAsync(e->d_rope_delta, e->h_rope_delta, sizeof(int),
                            cudaMemcpyHostToDevice, e->stream) != cudaSuccess ||
            cudaStreamSynchronize(e->stream) != cudaSuccess) {
            fprintf(stderr, "qw_truncate(%d): rope_delta sync failed (%s)\n",
                    n_tokens, cudaGetErrorString(cudaGetLastError()));
            return -1;
        }
        if (e->mtp.enabled) {
            e->mtp.kv_pos = (snap_pos > 0) ? (snap_pos - 1) : 0;
            e->mtp.gdn_bank = 0;
            (void)has_mtp;
        }
        e->lookup_streak = 0;
        qw_prompt_lookup_truncate(&e->lookup, e->token_history, snap_pos);
        if (e->opt.kv_dtype == QW_KV_INT8) {
            qw_kv_paged_sync_identity_seq0(&e->kv_i8, cur_pos, snap_pos);
        }
        store_pos(e, snap_pos);
        e->logits_valid = 0;
        e->h2d_pending = 0;
    } else {
        if (zero_recurrent_states(e) != 0) {
            fprintf(stderr, "qw_truncate(%d): zero_recurrent_states failed (%s)\n",
                    n_tokens, cudaGetErrorString(cudaGetLastError()));
            return -1;
        }
    }

    int replay_n = n_tokens - snap_pos;
    if (replay_n > 0) {
        /* Copy suffix to a temp buffer since prefill writes into token_history. */
        int32_t *suffix = (int32_t *)malloc((size_t)replay_n * sizeof(int32_t));
        if (!suffix) {
            fprintf(stderr, "qw_truncate(%d): malloc(%d) failed\n", n_tokens, replay_n);
            return -1;
        }
        memcpy(suffix, e->token_history + snap_pos, (size_t)replay_n * sizeof(int32_t));
        int rc = prefill_internal_cancellable(e, suffix, replay_n, 0, NULL);
        free(suffix);
        if (rc != 0) {
            fprintf(stderr, "qw_truncate(%d): replay prefill(snap_pos=%d, replay_n=%d) failed (rc=%d, cuda=%s)\n",
                    n_tokens, snap_pos, replay_n, rc, cudaGetErrorString(cudaGetLastError()));
            return -1;
        }
    } else if (has_fh) {
        if (recompute_logits_from_final_hidden(e) != 0) {
            fprintf(stderr, "qw_truncate(%d): recompute_logits_from_final_hidden failed (%s)\n",
                    n_tokens, cudaGetErrorString(cudaGetLastError()));
            return -1;
        }
    }
    return 0;
}

int qw_logits(qw_engine *e, float *out, int n_vocab) {
    if (!e || !out || !e->logits_valid || n_vocab <= 0 || n_vocab > e->w->cfg.vocab_size) return -1;
    const float *src = e->live_logits ? e->live_logits : e->sc.logits;
    if (cudaMemcpyAsync(out, src, (size_t)n_vocab * sizeof(float),
                        cudaMemcpyDeviceToHost, e->stream) != cudaSuccess ||
        cudaStreamSynchronize(e->stream) != cudaSuccess) {
        return -1;
    }
    e->h2d_pending = 0;
    return 0;
}

int qw_engine_argmax_logit(qw_engine *e, int32_t *out_token) {
    if (!e || !out_token || !e->logits_valid) return -1;
    const float *src = e->live_logits ? e->live_logits : e->sc.logits;
    if (qw_sample_gpu(
            src, NULL, e->w->cfg.vocab_size,
            0.0f, 1.0f, 1, 0.0f, 0.0f, 0.0f,
            &e->sample_sc, out_token, e->stream) != cudaSuccess) {
        return -1;
    }
    e->h2d_pending = 0;
    return 0;
}

static inline int mask_bit_allowed(const uint32_t *mask, int32_t tok) {
    if (!mask) return 1;
    if (tok < 0) return 0;
    return (int)((mask[(size_t)tok >> 5] >> ((unsigned)tok & 31u)) & 1u);
}

static const uint32_t *stage_allowed_mask_cached(
    qw_engine *e,
    const uint32_t *host_mask,
    uint64_t mask_id,
    int preferred_slot,
    unsigned int *used_slots_mask,
    cudaStream_t st,
    int *err_out
) {
    if (err_out) *err_out = 0;
    if (!host_mask) return NULL;

    if (mask_id != 0ULL) {
        for (int k = 0; k < QW_SPEC_MAX_OUT; k++) {
            if (e->d_allowed_mask_id[k] == mask_id) {
                *used_slots_mask |= (1u << (unsigned)k);
                return e->d_allowed_mask[k];
            }
        }
    }

    int slot = -1;
    if (preferred_slot >= 0 && preferred_slot < QW_SPEC_MAX_OUT &&
        !(*used_slots_mask & (1u << (unsigned)preferred_slot)) &&
        e->d_allowed_mask_id[preferred_slot] == 0ULL) {
        slot = preferred_slot;
    }
    if (slot < 0) {
        for (int k = 0; k < QW_SPEC_MAX_OUT; k++) {
            if (!(*used_slots_mask & (1u << (unsigned)k)) && e->d_allowed_mask_id[k] == 0ULL) {
                slot = k;
                break;
            }
        }
    }
    if (slot < 0) {
        if (preferred_slot >= 0 && preferred_slot < QW_SPEC_MAX_OUT &&
            !(*used_slots_mask & (1u << (unsigned)preferred_slot))) {
            slot = preferred_slot;
        } else {
            for (int k = 0; k < QW_SPEC_MAX_OUT; k++) {
                if (!(*used_slots_mask & (1u << (unsigned)k))) {
                    slot = k;
                    break;
                }
            }
        }
    }
    if (slot < 0) {
        if (err_out) *err_out = -1;
        return NULL;
    }

    memcpy(e->h_allowed_mask[slot], host_mask, e->mask_words * sizeof(uint32_t));
    if (cudaMemcpyAsync(e->d_allowed_mask[slot], e->h_allowed_mask[slot],
                        e->mask_words * sizeof(uint32_t),
                        cudaMemcpyHostToDevice, st) != cudaSuccess) {
        if (err_out) *err_out = -1;
        return NULL;
    }
    e->d_allowed_mask_id[slot] = mask_id;
    *used_slots_mask |= (1u << (unsigned)slot);
    return e->d_allowed_mask[slot];
}

int qw_sample_masked_cached(
    qw_engine *e,
    const qw_sampling *s,
    const uint32_t *allowed_mask,
    uint64_t mask_id,
    int32_t *token
) {
    if (!e || !token || !e->logits_valid) return -1;

    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    float min_p = 0.0f;
    float presence_penalty = 0.0f;
    uint64_t seed = 0;

    if (s) {
        temperature = s->temperature;
        top_p = s->top_p;
        top_k = s->top_k;
        min_p = s->min_p;
        presence_penalty = s->presence_penalty;
        seed = s->seed;
    }

    if (!e->rng_seeded || (seed != 0 && seed != e->rng_seed_tag)) {
        e->rng_state = (seed != 0) ? seed : default_entropy_seed(e);
        e->rng_seed_tag = seed;
        e->rng_seeded = 1;
    }

    /* Uniform float in [0, 1) from top 24 bits of SplitMix64. */
    uint64_t r = splitmix64_next(&e->rng_state);
    float rand_u = (float)((r >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
    const float *src_logits = e->live_logits ? e->live_logits : e->sc.logits;

    cudaError_t serr;
    if (allowed_mask != NULL) {
        unsigned int used_slots = 0u;
        int merr = 0;
        const uint32_t *d_mask = stage_allowed_mask_cached(
            e, allowed_mask, mask_id, 0, &used_slots, e->stream, &merr);
        if (merr != 0) return -1;
        serr = qw_sample_masked_gpu(
            src_logits,
            (presence_penalty != 0.0f) ? e->d_presence : NULL,
            d_mask,
            e->w->cfg.vocab_size,
            temperature, top_p, top_k, min_p, presence_penalty, rand_u,
            &e->sample_sc, token, e->stream);
    } else {
        serr = qw_sample_gpu(
            src_logits,
            (presence_penalty != 0.0f) ? e->d_presence : NULL,
            e->w->cfg.vocab_size,
            temperature, top_p, top_k, min_p, presence_penalty, rand_u,
            &e->sample_sc, token, e->stream);
    }
    if (serr != cudaSuccess) {
        return -1;
    }
    e->h2d_pending = 0;

    if (*token >= 0 && *token < e->w->cfg.vocab_size) {
        if (cudaMemsetAsync(e->d_presence + *token, 1, 1u, e->stream) != cudaSuccess ||
            qw_inc_tok_count_gpu(e->d_tok_counts, *token, e->w->cfg.vocab_size, e->stream) != cudaSuccess) {
            return -1;
        }
    }
    return 0;
}

static int sample_ext_impl(
    qw_engine *e,
    const float *src_logits,
    uint8_t *d_presence,
    uint16_t *d_tok_counts,
    uint64_t *rng_state,
    uint64_t *rng_seed_tag,
    int *rng_seeded,
    const void *entropy_tag,
    int mask_pref_slot,
    const qw_sampling *s,
    const qw_sampling_ext *ext,
    const uint32_t *allowed_mask,
    uint64_t mask_id,
    int top_logprobs,
    int32_t *out_token,
    qw_token_logprobs *out_lp
) {
    if (ext != NULL &&
        (ext->n_bias < 0 || ext->n_bias > QW_MAX_LOGIT_BIAS ||
         (ext->n_bias > 0 && (!ext->bias_ids || !ext->bias_vals)))) {
        return -1;
    }
    if (out_lp != NULL) {
        if (top_logprobs < 0) return -1;
        if (top_logprobs > QW_MAX_TOP_LOGPROBS) top_logprobs = QW_MAX_TOP_LOGPROBS;
    }

    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    float min_p = 0.0f;
    float presence_penalty = 0.0f;
    uint64_t seed = 0;
    if (s) {
        temperature = s->temperature;
        top_p = s->top_p;
        top_k = s->top_k;
        min_p = s->min_p;
        presence_penalty = s->presence_penalty;
        seed = s->seed;
    }

    float freq_pen = (ext && isfinite(ext->frequency_penalty)) ? ext->frequency_penalty : 0.0f;
    float rep_pen = (ext && isfinite(ext->repetition_penalty) && ext->repetition_penalty > 0.0f)
        ? ext->repetition_penalty : 1.0f;
    int n_bias = ext ? ext->n_bias : 0;
    int ext_active = (freq_pen != 0.0f || rep_pen != 1.0f || n_bias > 0);

    if (!*rng_seeded || (seed != 0 && seed != *rng_seed_tag)) {
        *rng_state = (seed != 0) ? seed : default_entropy_seed(entropy_tag);
        *rng_seed_tag = seed;
        *rng_seeded = 1;
    }

    uint64_t r = splitmix64_next(rng_state);
    float rand_u = (float)((r >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
    int V = e->w->cfg.vocab_size;

    const uint32_t *d_mask = NULL;
    if (allowed_mask != NULL) {
        unsigned int used_slots = 0u;
        int merr = 0;
        d_mask = stage_allowed_mask_cached(
            e, allowed_mask, mask_id, mask_pref_slot, &used_slots, e->stream, &merr);
        if (merr != 0) return -1;
    }

    const float *sample_logits = src_logits;
    float sample_pres_pen = presence_penalty;
    int need_transform = ext_active || (out_lp != NULL && presence_penalty != 0.0f);
    if (need_transform) {
        const int32_t *d_bids = NULL;
        const float *d_bvals = NULL;
        if (n_bias > 0) {
            memcpy(e->h_bias_ids, ext->bias_ids, (size_t)n_bias * sizeof(int32_t));
            memcpy(e->h_bias_vals, ext->bias_vals, (size_t)n_bias * sizeof(float));
            if (cudaMemcpyAsync(e->d_bias_ids, e->h_bias_ids, (size_t)n_bias * sizeof(int32_t),
                                cudaMemcpyHostToDevice, e->stream) != cudaSuccess ||
                cudaMemcpyAsync(e->d_bias_vals, e->h_bias_vals, (size_t)n_bias * sizeof(float),
                                cudaMemcpyHostToDevice, e->stream) != cudaSuccess) {
                return -1;
            }
            d_bids = e->d_bias_ids;
            d_bvals = e->d_bias_vals;
        }
        if (qw_sample_transform_logits_gpu(
                src_logits, e->d_ext_logits, d_presence, d_tok_counts, V,
                presence_penalty, freq_pen, rep_pen, d_bids, d_bvals, n_bias, e->stream) != cudaSuccess) {
            return -1;
        }
        sample_logits = e->d_ext_logits;
        sample_pres_pen = 0.0f;
    }

    cudaError_t serr = (d_mask != NULL)
        ? qw_sample_masked_gpu(
              sample_logits, (sample_pres_pen != 0.0f) ? d_presence : NULL, d_mask, V,
              temperature, top_p, top_k, min_p, sample_pres_pen, rand_u,
              &e->sample_sc, out_token, e->stream)
        : qw_sample_gpu(
              sample_logits, (sample_pres_pen != 0.0f) ? d_presence : NULL, V,
              temperature, top_p, top_k, min_p, sample_pres_pen, rand_u,
              &e->sample_sc, out_token, e->stream);
    if (serr != cudaSuccess) return -1;
    e->h2d_pending = 0;

    if (out_lp != NULL) {
        memset(out_lp, 0, sizeof(*out_lp));
        out_lp->token_id = *out_token;
        int32_t top_ids[QW_MAX_TOP_LOGPROBS];
        float top_lps[QW_MAX_TOP_LOGPROBS];
        int n_top = 0;
        if (qw_sample_logprobs_gpu(
                sample_logits, d_mask, V, *out_token, top_logprobs, &e->sample_sc,
                &out_lp->logprob,
                (top_logprobs > 0) ? top_ids : NULL,
                (top_logprobs > 0) ? top_lps : NULL,
                &n_top, e->stream) != cudaSuccess) {
            return -1;
        }
        out_lp->n_top = n_top;
        for (int i = 0; i < n_top; i++) {
            out_lp->top[i].token_id = top_ids[i];
            out_lp->top[i].logprob = top_lps[i];
        }
    }

    if (*out_token >= 0 && *out_token < V) {
        if (cudaMemsetAsync(d_presence + *out_token, 1, 1u, e->stream) != cudaSuccess ||
            qw_inc_tok_count_gpu(d_tok_counts, *out_token, V, e->stream) != cudaSuccess) {
            return -1;
        }
    }
    return 0;
}

int qw_sample_ext_cached(
    qw_engine *e,
    const qw_sampling *s,
    const qw_sampling_ext *ext,
    const uint32_t *allowed_mask,
    uint64_t mask_id,
    int top_logprobs,
    int32_t *token,
    qw_token_logprobs *out_lp
) {
    if (!e || !token || !e->logits_valid) return -1;
    int ext_active = (ext != NULL) &&
        ((isfinite(ext->frequency_penalty) && ext->frequency_penalty != 0.0f) ||
         (isfinite(ext->repetition_penalty) && ext->repetition_penalty > 0.0f && ext->repetition_penalty != 1.0f) ||
         ext->n_bias > 0);
    if (!ext_active && out_lp == NULL &&
        (ext == NULL || (ext->n_bias == 0))) {
        return qw_sample_masked_cached(e, s, allowed_mask, mask_id, token);
    }
    const float *src_logits = e->live_logits ? e->live_logits : e->sc.logits;
    return sample_ext_impl(
        e, src_logits, e->d_presence, e->d_tok_counts,
        &e->rng_state, &e->rng_seed_tag, &e->rng_seeded, e, 0,
        s, ext, allowed_mask, mask_id, top_logprobs, token, out_lp);
}

int qw_compute_logprobs(
    qw_engine *e,
    int seq_id,
    const uint32_t *allowed_mask,
    uint64_t mask_id,
    int32_t chosen_token,
    int top_logprobs,
    qw_token_logprobs *out_lp
) {
    if (!e || !out_lp || seq_id < 0 || seq_id >= e->max_batch || top_logprobs < 0) return -1;
    if (top_logprobs > QW_MAX_TOP_LOGPROBS) top_logprobs = QW_MAX_TOP_LOGPROBS;

    const float *src_logits = NULL;
    if (!e->batch_mode && seq_id == 0) {
        if (!e->logits_valid) return -1;
        src_logits = e->live_logits ? e->live_logits : e->sc.logits;
    } else {
        const qw_batch_seq *sq = &e->seq[seq_id];
        if (!sq->active || !sq->logits_valid) return -1;
        src_logits = sq->live_logits ? sq->live_logits : sq->logits;
    }

    const uint32_t *d_mask = NULL;
    if (allowed_mask != NULL) {
        unsigned int used_slots = 0u;
        int merr = 0;
        d_mask = stage_allowed_mask_cached(
            e, allowed_mask, mask_id, seq_id, &used_slots, e->stream, &merr);
        if (merr != 0) return -1;
    }

    memset(out_lp, 0, sizeof(*out_lp));
    out_lp->token_id = chosen_token;
    int32_t top_ids[QW_MAX_TOP_LOGPROBS];
    float top_lps[QW_MAX_TOP_LOGPROBS];
    int n_top = 0;
    if (qw_sample_logprobs_gpu(
            src_logits, d_mask, e->w->cfg.vocab_size, chosen_token, top_logprobs, &e->sample_sc,
            &out_lp->logprob,
            (top_logprobs > 0) ? top_ids : NULL,
            (top_logprobs > 0) ? top_lps : NULL,
            &n_top, e->stream) != cudaSuccess) {
        return -1;
    }
    e->h2d_pending = 0;
    out_lp->n_top = n_top;
    for (int i = 0; i < n_top; i++) {
        out_lp->top[i].token_id = top_ids[i];
        out_lp->top[i].logprob = top_lps[i];
    }
    return 0;
}

int qw_sample_masked(
    qw_engine *e,
    const qw_sampling *s,
    const uint32_t *allowed_mask,
    int32_t *token
) {
    return qw_sample_masked_cached(e, s, allowed_mask, 0ULL, token);
}

int qw_sample(qw_engine *e, const qw_sampling *s, int32_t *token) {
    return qw_sample_masked(e, s, NULL, token);
}

static int is_stop_token_id(int32_t tok, const int32_t *stop_ids, int n_stop_ids) {
    for (int i = 0; i < n_stop_ids; i++) {
        if (stop_ids[i] == tok) return 1;
    }
    return 0;
}

static float engine_next_rand_u(qw_engine *e) {
    uint64_t r = splitmix64_next(&e->rng_state);
    return (float)((r >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

int qw_set_mtp_draft_steps(qw_engine *e, int n_draft_steps) {
    if (!e || n_draft_steps < 1 || n_draft_steps > QW_MTP_MAX_SELF_DRAFT) return -1;
    e->mtp.draft_steps = n_draft_steps;
    e->mtp.adaptive_prob = 0.0f;
    return 0;
}

int qw_set_mtp_adaptive(qw_engine *e, int max_draft_steps, float min_top1_prob) {
    if (!e || max_draft_steps < 1 || max_draft_steps > QW_MTP_MAX_SELF_DRAFT) return -1;
    if (!isfinite(min_top1_prob) || min_top1_prob < 0.0f || min_top1_prob >= 1.0f) return -1;
    e->mtp.draft_steps = max_draft_steps;
    e->mtp.adaptive_prob = min_top1_prob;
    return 0;
}

int qw_get_spec_stats(const qw_engine *e, qw_spec_stats *out) {
    if (!e || !out) return -1;
    *out = e->spec_stats;
    return 0;
}

int qw_reset_spec_stats(qw_engine *e) {
    if (!e) return -1;
    memset(&e->spec_stats, 0, sizeof(e->spec_stats));
    return 0;
}

int qw_set_prompt_lookup(qw_engine *e, int enable) {
    if (!e) return -1;
    e->prompt_lookup_enabled = (enable != 0) ? 1 : 0;
    return 0;
}

int qw_set_mtp_shortlist(qw_engine *e, int v_short) {
    if (!e || v_short < 0) return -1;
    if (!e->mtp.enabled) return 0;
    int new_v = (v_short > 0 && v_short < e->mtp.shortlist_tail_start) ? v_short : 0;
    if (new_v != e->mtp.shortlist_v) {
        if (e->mtp.mtp_draft_graph) {
            if (cudaStreamSynchronize(e->stream) != cudaSuccess) return -1;
            e->h2d_pending = 0;
            cudaGraphExecDestroy(e->mtp.mtp_draft_graph);
            e->mtp.mtp_draft_graph = NULL;
        }
        e->mtp.shortlist_v = new_v;
    }
    return 0;
}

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
) {
    if (!e || !out_tokens || !out_n_tokens || max_new <= 0 ||
        n_stop_ids < 0 || (n_stop_ids > 0 && !stop_ids)) {
        return -1;
    }
    int pos = load_pos(e);
    int V = e->w->cfg.vocab_size;
    if (base_token < 0 || base_token >= V || pos >= e->max_context) return -1;

    if (out_drafted) *out_drafted = 0;
    if (out_accepted) *out_accepted = 0;

    /* Fallback to single-token masked decode when MTP disabled, pos == 0, or only 1 token left. */
    int max_draft_cap = e->mtp.enabled ? (QW_MTP_MAX_VERIFY - 1) : 0;
    if (pos < 1 || max_new <= 1 || pos + 1 >= e->max_context) max_draft_cap = 0;
    if (max_draft_cap > max_new - 1) max_draft_cap = max_new - 1;
    if (pos + 1 + max_draft_cap > e->max_context) max_draft_cap = e->max_context - pos - 1;

    int D = e->mtp.enabled ? e->mtp.draft_steps : 0;
    if (e->mtp.adaptive_prob > 0.0f && pos >= 131072 && D > 1) D = 1;
    if (D > max_draft_cap) D = max_draft_cap;

    if (max_draft_cap <= 0 || D <= 0) {
        const uint32_t *row0_mask = static_mask;
        uint64_t row0_mask_id = static_mask_id;
        if (mask_cb != NULL) {
            row0_mask = NULL;
            row0_mask_id = 0ULL;
            if (mask_cb(mask_ctx, NULL, 0, &row0_mask, &row0_mask_id) != 0) return -1;
        }
        if (qw_decode(e, base_token) != 0) return -1;
        if (qw_sample_masked_cached(e, s, row0_mask, row0_mask_id, &out_tokens[0]) != 0) return -1;
        *out_n_tokens = 1;
        return 0;
    }

    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    float min_p = 0.0f;
    float presence_penalty = 0.0f;
    uint64_t seed = 0;
    if (s) {
        temperature = s->temperature;
        top_p = s->top_p;
        top_k = s->top_k;
        min_p = s->min_p;
        presence_penalty = s->presence_penalty;
        seed = s->seed;
    }

    if (!e->rng_seeded || (seed != 0 && seed != e->rng_seed_tag)) {
        e->rng_state = (seed != 0) ? seed : default_entropy_seed(e);
        e->rng_seed_tag = seed;
        e->rng_seeded = 1;
    }

    int is_greedy = !(temperature > 0.0f) || !isfinite(temperature) || top_k == 1
        || (isfinite(top_p) && top_p <= 0.0f);
    int use_pres = (presence_penalty != 0.0f);
    cudaStream_t st = e->stream;
    const qw_weights *w = e->w;
    const int v_short = e->mtp.shortlist_v;
    const int tail_start = e->mtp.shortlist_tail_start;

    if (e->h2d_pending) {
        if (cudaEventSynchronize(e->h2d_done) != cudaSuccess) return -1;
        e->h2d_pending = 0;
    }

    /* Evict any idle radix node whose identity blocks overlap this B=1 speculative burst. */
    if (e->opt.kv_dtype == QW_KV_INT8 && !e->batch_mode) {
        int lo_lb = (pos > 0) ? ((pos - 1) >> 2) : 0;
        int hi_lb = (pos + 1 + max_draft_cap + 3) >> 2;
        radix_prepare_b1_write(e, lo_lb, hi_lb);
    }

    /* ---------------- Phase A: Hybrid Prompt-Lookup + Fast Shortlist MTP Draft ---------------- */
    int32_t draft[QW_MTP_MAX_VERIFY - 1];
    float draft_q_prob[QW_MTP_MAX_VERIFY - 1];
    int draft_is_onehot[QW_MTP_MAX_VERIFY - 1];
    float adaptive_thresh = e->mtp.adaptive_prob;
    int want_adaptive = (D > 1 && adaptive_thresh > 0.0f);
    float last_conf = 1.0f;
    int D_eff = 0;
    int did_mtp_draft_0 = 0;
    int used_lookup_full = 0;
    int used_lookup_ext = 0;

    qw_ple_state ple_after[QW_MTP_MAX_VERIFY];
    qw_ple_state ple_cur = e->ple_host_state;
    int64_t ple_rows[QW_MTP_MAX_VERIFY * QW_PLE_HEADS];

    /* A.1: Try O(1) streak-aware prompt-lookup (up to 8-gram / K=7 drafts -> B=8 verify!) on suffix ending at base_token! */
    if (e->prompt_lookup_enabled && max_draft_cap >= 2 && pos >= 3) {
        int32_t sfx[8];
        int hist_take = (pos < 7) ? pos : 7;
        for (int k = 0; k < hist_take; k++) {
            sfx[k] = e->token_history[pos - hist_take + k];
        }
        sfx[hist_take] = base_token;
        int sfx_len = hist_take + 1;
        int match_n = 0;
        int k_pl = qw_prompt_lookup_match_streak(
            &e->lookup, e->token_history, pos,
            sfx, sfx_len, e->lookup_streak, 0,
            2, max_draft_cap, e->prompt_lookup_3gram_max_k,
            V, w->cfg.eos_token_id, stop_ids, n_stop_ids,
            draft, &match_n);
        if (k_pl >= 2 && static_mask != NULL) {
            if (mask_cb == NULL) {
                /* Uniform static mask across all rows (e.g. <think>): trim at first disallowed token. */
                int keep = 0;
                while (keep < k_pl && mask_bit_allowed(static_mask, draft[keep])) keep++;
                k_pl = keep;
            } else if (!mask_bit_allowed(static_mask, draft[0])) {
                /* Dynamic grammar: row-0 hint immediately rejects invalid prompt-lookup start. */
                k_pl = 0;
            }
        }
        if (k_pl >= 2) {
            for (int j = 0; j < k_pl; j++) {
                draft_q_prob[j] = 1.0f;
                draft_is_onehot[j] = 1;
            }
            D_eff = k_pl;
            used_lookup_full = 1;
        }
    }

    /* A.2: If prompt-lookup missed, run fast shortlist MTP draft_0, then try free prompt-lookup extension! */
    if (D_eff == 0) {
        if (!e->mtp.mtp_draft_graph && capture_mtp_draft_graph(e) != 0) return -1;

        /* Step 0: base_token is already verified -> permanently advances MTP KV from pos-1 to pos! */
        if (cudaMemcpyAsync(e->mtp.draft_in_hc, e->mtp.last_res_hc, 8192u * sizeof(uint16_t),
                            cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
            return -1;
        }
        memcpy(e->h_embed_one, w->host_embed_tokens + (size_t)base_token * 2048u, 2048u * sizeof(uint16_t));
        *e->mtp.h_mtp_pos = pos - 1;
        if (cudaGraphLaunch(e->mtp.mtp_draft_graph, st) != cudaSuccess) return -1;
        e->mtp.kv_pos = pos;
        did_mtp_draft_0 = 1;

        /* Overlap base_token embed copy + PLE hash/gather behind GPU mtp_draft_graph execution! */
        memcpy(e->mtp.h_embed_batch, e->h_embed_one, 2048u * sizeof(uint16_t));
        e->mtp.h_pos_vec[0] = pos;
        qw_ple_hash_tokens(
            &ple_cur, &base_token, 1,
            w->ple_multipliers, w->ple_head_vocab_sizes, w->ple_head_offsets,
            ple_rows);
        ple_after[0] = ple_cur;
        if (qw_ple_gather_fp8(w->host_ple_table, w->ple_table_rows, ple_rows, 1, e->mtp.h_ple_batch) != 0) {
            cudaStreamSynchronize(st);
            return -1;
        }

        if (is_greedy) {
            float margin = 0.0f;
            if (qw_sample_shortlist_greedy_gpu(
                    e->mtp.draft_logits, use_pres ? e->d_presence : NULL, -1, -1,
                    v_short, tail_start, V, presence_penalty, &e->sample_sc,
                    &draft[0], want_adaptive ? &margin : NULL, st) != cudaSuccess) {
                return -1;
            }
            if (want_adaptive) last_conf = 1.0f / (1.0f + expf(-margin));
            draft_q_prob[0] = 1.0f;
        } else {
            if (qw_sample_shortlist_dist_peek_gpu(
                    e->mtp.draft_logits, use_pres ? e->d_presence : NULL, -1, -1,
                    v_short, tail_start, V,
                    temperature, top_p, top_k, min_p, presence_penalty,
                    engine_next_rand_u(e), &e->sample_sc,
                    e->mtp.q_probs, &draft[0], &draft_q_prob[0],
                    want_adaptive ? &last_conf : NULL, st) != cudaSuccess) {
                return -1;
            }
        }
        draft_is_onehot[0] = 0;
        D_eff = 1;

        /* Lossless pruning: if draft[0] is disallowed by row-0 mask, keep D_eff=1 (never 1->0) and skip extra drafts. */
        int d0_allowed = mask_bit_allowed(static_mask, draft[0]);
        int d0_stop = is_stop_token_id(draft[0], stop_ids, n_stop_ids);
        if (e->prompt_lookup_enabled && d0_allowed && !d0_stop && max_draft_cap >= 2 && pos >= 2) {
            int32_t sfx[8];
            int hist_take = (pos < 6) ? pos : 6;
            for (int k = 0; k < hist_take; k++) {
                sfx[k] = e->token_history[pos - hist_take + k];
            }
            sfx[hist_take] = base_token;
            sfx[hist_take + 1] = draft[0];
            int sfx_len = hist_take + 2;
            int match_n = 0;
            int k_ext = qw_prompt_lookup_match_streak(
                &e->lookup, e->token_history, pos,
                sfx, sfx_len, e->lookup_streak, 1,
                1, max_draft_cap - 1, 0,
                V, w->cfg.eos_token_id, stop_ids, n_stop_ids,
                draft + 1, &match_n);
            if (k_ext >= 1 && static_mask != NULL && mask_cb == NULL) {
                int keep = 0;
                while (keep < k_ext && mask_bit_allowed(static_mask, draft[1 + keep])) keep++;
                k_ext = keep;
            }
            if (k_ext >= 1) {
                for (int j = 0; j < k_ext; j++) {
                    draft_q_prob[1 + j] = 1.0f;
                    draft_is_onehot[1 + j] = 1;
                }
                D_eff = 1 + k_ext;
                used_lookup_ext = 1;
            }
        }

        /* Steps 1..D-1: self-speculation chaining draft_out_hc; rollback MTP KV back to pos afterward. */
        if (!used_lookup_ext && D > 1 && d0_allowed && !d0_stop && (!want_adaptive || last_conf >= adaptive_thresh)) {
            uint16_t *mtp_tail_bak = e->mtp.qsa_tail_bak + (size_t)QW_NUM_QSA_LAYERS * (4u * 128u);
            int32_t *mtp_tp3_bak = e->mtp.qsa_tail_pos3d_bak + (size_t)QW_NUM_QSA_LAYERS * 3u;
            int32_t *mtp_tp3_cur = e->d_qsa_tail_pos3d + (size_t)QW_NUM_QSA_LAYERS * 3u;
            if (cudaMemcpyAsync(mtp_tail_bak, e->kv_i8.tail_buf[QW_NUM_QSA_LAYERS],
                                4u * 128u * sizeof(uint16_t), cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
                cudaMemcpyAsync(mtp_tp3_bak, mtp_tp3_cur, 3u * sizeof(int32_t),
                                cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                return -1;
            }
            for (int j = 1; j < D; j++) {
                int32_t prev_d = draft[j - 1];
                int32_t ex0 = use_pres ? draft[0] : -1;
                int32_t ex1 = (use_pres && j >= 2) ? draft[1] : -1;
                if (cudaMemcpyAsync(e->mtp.draft_in_hc, e->mtp.draft_out_hc, 8192u * sizeof(uint16_t),
                                    cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                    return -1;
                }
                memcpy(e->h_embed_one, w->host_embed_tokens + (size_t)prev_d * 2048u, 2048u * sizeof(uint16_t));
                *e->mtp.h_mtp_pos = pos - 1 + j;
                if (cudaGraphLaunch(e->mtp.mtp_draft_graph, st) != cudaSuccess) return -1;

                if (is_greedy) {
                    float margin = 0.0f;
                    int need_m = (want_adaptive && j + 1 < D);
                    if (qw_sample_shortlist_greedy_gpu(
                            e->mtp.draft_logits, use_pres ? e->d_presence : NULL, ex0, ex1,
                            v_short, tail_start, V, presence_penalty, &e->sample_sc,
                            &draft[j], need_m ? &margin : NULL, st) != cudaSuccess) {
                        return -1;
                    }
                    if (need_m) last_conf = 1.0f / (1.0f + expf(-margin));
                    draft_q_prob[j] = 1.0f;
                } else {
                    if (qw_sample_shortlist_dist_peek_gpu(
                            e->mtp.draft_logits, use_pres ? e->d_presence : NULL, ex0, ex1,
                            v_short, tail_start, V,
                            temperature, top_p, top_k, min_p, presence_penalty,
                            engine_next_rand_u(e), &e->sample_sc,
                            e->mtp.q_probs + (size_t)j * (size_t)V, &draft[j],
                            &draft_q_prob[j],
                            (want_adaptive && j + 1 < D) ? &last_conf : NULL, st) != cudaSuccess) {
                        return -1;
                    }
                }
                draft_is_onehot[j] = 0;
                D_eff = j + 1;
                if (is_stop_token_id(draft[j], stop_ids, n_stop_ids)) break;
                if (static_mask != NULL && mask_cb == NULL && !mask_bit_allowed(static_mask, draft[j])) break;
                if (want_adaptive && last_conf < adaptive_thresh) break;
            }
            if (cudaMemcpyAsync(e->kv_i8.tail_buf[QW_NUM_QSA_LAYERS], mtp_tail_bak,
                                4u * 128u * sizeof(uint16_t), cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
                cudaMemcpyAsync(mtp_tp3_cur, mtp_tp3_bak, 3u * sizeof(int32_t),
                                cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
                qw_kv_tiered_truncate_layer(&e->kv_i8, QW_NUM_QSA_LAYERS, pos - 1 + D_eff, pos, st) != 0) {
                return -1;
            }
        }
    }

    /* ---------------- Phase B: Split Bit-Exact Batched Trunk Verify (L0 overlapped with PLE!) ---------------- */
    int B = 1 + D_eff;
    int bank = e->mtp.gdn_bank;
    if ((!e->mtp.verify_graph_l0[bank][B] || !e->mtp.verify_graph_l1_39[bank][B]) &&
        capture_verify_graph(e, bank, B) != 0) {
        return -1;
    }

    int32_t batch_toks[QW_MTP_MAX_VERIFY];
    batch_toks[0] = base_token;
    for (int j = 0; j < D_eff; j++) batch_toks[1 + j] = draft[j];

    int b_start = did_mtp_draft_0 ? 1 : 0;
    for (int b = b_start; b < B; b++) {
        memcpy(e->mtp.h_embed_batch + (size_t)b * 2048u,
               w->host_embed_tokens + (size_t)batch_toks[b] * 2048u,
               2048u * sizeof(uint16_t));
        e->mtp.h_pos_vec[b] = pos + b;
        qw_ple_hash_tokens(
            &ple_cur, &batch_toks[b], 1,
            w->ple_multipliers, w->ple_head_vocab_sizes, w->ple_head_offsets,
            ple_rows + (size_t)b * QW_PLE_HEADS);
        ple_after[b] = ple_cur;
        for (int h = 0; h < QW_PLE_HEADS; h++) {
            int64_t r = ple_rows[(size_t)b * QW_PLE_HEADS + (size_t)h];
            if (r < 0 || r >= w->ple_table_rows) return -1;
        }
    }

    /* Launch Layer 0 immediately so host PLE gather for [b_start..B-1] overlaps behind GPU Layer 0! */
    if (cudaGraphLaunch(e->mtp.verify_graph_l0[bank][B], st) != cudaSuccess) {
        cudaStreamSynchronize(st);
        e->h2d_pending = 0;
        return -1;
    }

    if (B > b_start &&
        qw_ple_gather_fp8(w->host_ple_table, w->ple_table_rows,
                          ple_rows + (size_t)b_start * QW_PLE_HEADS, B - b_start,
                          e->mtp.h_ple_batch + (size_t)b_start * 2048u) != 0) {
        cudaStreamSynchronize(st);
        e->h2d_pending = 0;
        return -1;
    }

    if (cudaGraphLaunch(e->mtp.verify_graph_l1_39[bank][B], st) != cudaSuccess ||
        cudaEventRecord(e->h2d_done, st) != cudaSuccess) {
        cudaStreamSynchronize(st);
        e->h2d_pending = 0;
        return -1;
    }
    e->h2d_pending = 1;

    /* Overlapped behind GPU verify_graph_l1_39[B]: resolve & upload per-row constrained masks! */
    const uint32_t *d_masks[QW_MTP_MAX_VERIFY];
    for (int b = 0; b < QW_MTP_MAX_VERIFY; b++) d_masks[b] = NULL;
    int any_mask = 0;
    unsigned int used_mask_slots = 0u;
    if (mask_cb != NULL) {
        const uint32_t *h_masks[QW_MTP_MAX_VERIFY];
        uint64_t h_mids[QW_MTP_MAX_VERIFY];
        for (int b = 0; b < B; b++) {
            h_masks[b] = NULL;
            h_mids[b] = 0ULL;
        }
        if (mask_cb(mask_ctx, draft, D_eff, h_masks, h_mids) != 0) {
            cudaStreamSynchronize(st);
            e->h2d_pending = 0;
            return -1;
        }
        for (int b = 0; b < B; b++) {
            if (!h_masks[b]) continue;
            const uint32_t *reused = NULL;
            if (h_mids[b] == 0ULL) {
                for (int j = 0; j < b; j++) {
                    if (h_masks[j] == h_masks[b] && d_masks[j] != NULL) {
                        reused = d_masks[j];
                        break;
                    }
                }
            }
            if (reused != NULL) {
                d_masks[b] = reused;
            } else {
                int merr = 0;
                d_masks[b] = stage_allowed_mask_cached(
                    e, h_masks[b], h_mids[b], b, &used_mask_slots, st, &merr);
                if (merr != 0) {
                    cudaStreamSynchronize(st);
                    e->h2d_pending = 0;
                    return -1;
                }
            }
            any_mask = 1;
        }
    } else if (static_mask != NULL) {
        int merr = 0;
        const uint32_t *d_m0 = stage_allowed_mask_cached(
            e, static_mask, static_mask_id, 0, &used_mask_slots, st, &merr);
        if (merr != 0) {
            cudaStreamSynchronize(st);
            e->h2d_pending = 0;
            return -1;
        }
        for (int b = 0; b < B; b++) d_masks[b] = d_m0;
        any_mask = 1;
    }

    /* ---------------- Phase C: Exact Verification (Greedy or Single-Sync B=2..8 Stochastic, Masked) ---------------- */
    int n_acc_stat = 0;
    int n_commit_extra = 0;
    int n_out = 0;

    if (is_greedy) {
        int32_t argmax[QW_MTP_MAX_VERIFY];
        if (qw_sample_greedy_batch_masked_gpu(
                e->mtp.verify_logits, use_pres ? e->d_presence : NULL, draft,
                any_mask ? d_masks : NULL, B, V,
                presence_penalty, &e->sample_sc, argmax, st) != cudaSuccess) {
            return -1;
        }
        e->h2d_pending = 0;
        int hit_stop = 0;
        int hit_reject = 0;
        for (int j = 0; j < D_eff; j++) {
            if (argmax[j] == draft[j]) {
                out_tokens[j] = draft[j];
                n_acc_stat++;
                if (is_stop_token_id(draft[j], stop_ids, n_stop_ids)) {
                    n_out = j + 1;
                    n_commit_extra = j;
                    hit_stop = 1;
                    break;
                }
                n_commit_extra = j + 1;
            } else {
                out_tokens[j] = argmax[j];
                n_out = j + 1;
                n_commit_extra = j;
                hit_reject = 1;
                break;
            }
        }
        if (!hit_stop && !hit_reject) {
            out_tokens[D_eff] = argmax[D_eff];
            n_out = D_eff + 1;
            n_commit_extra = D_eff;
        }
    } else {
        int draft_is_stop[QW_MTP_MAX_VERIFY - 1];
        float rand_r[QW_MTP_MAX_VERIFY];
        uint64_t rng_after[QW_MTP_MAX_VERIFY];
        for (int j = 0; j < D_eff; j++) {
            draft_is_stop[j] = is_stop_token_id(draft[j], stop_ids, n_stop_ids);
        }
        for (int k = 0; k <= D_eff; k++) {
            rand_r[k] = engine_next_rand_u(e);
            rng_after[k] = e->rng_state;
        }
        int rng_consumed = 0;
        if (qw_sample_spec_verify_batch_masked_gpu(
                e->mtp.verify_logits,
                use_pres ? e->d_presence : NULL,
                use_pres ? e->mtp.d_temp_presence : NULL,
                any_mask ? d_masks : NULL,
                D_eff, V,
                temperature, top_p, top_k, min_p, presence_penalty,
                draft, draft_q_prob, draft_is_onehot, draft_is_stop,
                e->mtp.q_probs, (size_t)V,
                v_short, tail_start,
                rand_r, &e->sample_sc, e->mtp.p_prob,
                out_tokens, &n_out, &n_acc_stat, &n_commit_extra, &rng_consumed,
                st) != cudaSuccess) {
            return -1;
        }
        e->h2d_pending = 0;
        if (rng_consumed >= 1 && rng_consumed <= D_eff + 1) {
            e->rng_state = rng_after[rng_consumed - 1];
        }
    }

    /* Record speculative decoding telemetry (MTP vs prompt-lookup) and update lookup streak. */
    e->spec_stats.spec_steps++;
    if (used_lookup_full) e->spec_stats.lookup_full_hits++;
    if (used_lookup_ext) e->spec_stats.lookup_ext_hits++;
    int step_lookup_acc = 0;
    for (int j = 0; j < D_eff; j++) {
        if (draft_is_onehot[j]) {
            e->spec_stats.lookup_drafted++;
            if (j < n_acc_stat) {
                e->spec_stats.lookup_accepted++;
                step_lookup_acc++;
            }
        } else {
            e->spec_stats.mtp_drafted++;
            if (j < n_acc_stat) e->spec_stats.mtp_accepted++;
        }
    }
    if (step_lookup_acc > 0) {
        int next_st = e->lookup_streak + 1;
        e->lookup_streak = (next_st > 16) ? 16 : next_st;
    } else {
        e->lookup_streak = 0;
    }

    /* Single-launch GPU presence scatter for all emitted non-stop tokens (replaces up to 8x 1-byte memsets). */
    int32_t pres_toks[QW_MTP_MAX_VERIFY];
    int n_pres = 0;
    for (int k = 0; k < n_out; k++) {
        int32_t tok = out_tokens[k];
        if (!is_stop_token_id(tok, stop_ids, n_stop_ids) && tok >= 0 && tok < V) {
            pres_toks[n_pres++] = tok;
        }
    }
    if (n_pres > 0) {
        uint16_t *cnt_ptrs[QW_MTP_MAX_VERIFY];
        for (int k = 0; k < n_pres; k++) cnt_ptrs[k] = e->d_tok_counts;
        if (qw_set_presence_batch_fast(e->d_presence, pres_toks, n_pres, V, st) != cudaSuccess ||
            qw_inc_tok_counts_batch_gpu(cnt_ptrs, pres_toks, n_pres, V, st) != cudaSuccess) {
            return -1;
        }
    }

    /* ---------------- Phase D: Commit 1 + n_commit_extra Verified Tokens ---------------- */
    int n_committed = 1 + n_commit_extra;
    for (int k = 0; k < n_committed; k++) {
        e->token_history[pos + k] = batch_toks[k];
    }
    qw_prompt_lookup_advance(&e->lookup, e->token_history, pos + n_committed);
    e->ple_host_state = ple_after[n_committed - 1];

    if (n_committed < B) {
        if (qw_qsa_tail_restore_layers_ex(
                e->mtp.d_qsa_tail_ptrs, e->mtp.qsa_tail_bak, e->mtp.qsa_idxk_bak,
                e->d_qsa_tail_pos3d, e->mtp.qsa_tail_pos3d_bak,
                pos, e->rope_delta, n_committed, QW_NUM_QSA_LAYERS, st) != cudaSuccess) {
            return -1;
        }
        int first_clear = (pos + n_committed + QW_KV_BLOCK_TOKENS - 1) / QW_KV_BLOCK_TOKENS;
        int old_blocks = (pos + B + QW_KV_BLOCK_TOKENS - 1) / QW_KV_BLOCK_TOKENS;
        if (old_blocks > e->kv_i8.max_blocks) old_blocks = e->kv_i8.max_blocks;
        if (first_clear < old_blocks &&
            qw_kv_vram_slot_clear_layers_fast(
                e->kv_i8.d_vram_slot_ptrs, QW_NUM_QSA_LAYERS,
                first_clear, old_blocks - first_clear, st) != cudaSuccess) {
            return -1;
        }
    }

    int is_full_accept = (n_commit_extra == D_eff);
    if (did_mtp_draft_0) {
        cudaGraphExec_t cg = is_full_accept
            ? e->mtp.commit_graph_flip[n_commit_extra]
            : e->mtp.commit_graph[bank][n_commit_extra];
        if (!cg) {
            if (capture_commit_graph_ex(e, bank, n_commit_extra, 0, is_full_accept) != 0) {
                return -1;
            }
            cg = is_full_accept
                ? e->mtp.commit_graph_flip[n_commit_extra]
                : e->mtp.commit_graph[bank][n_commit_extra];
        }
        if (cudaGraphLaunch(cg, st) != cudaSuccess) {
            return -1;
        }
        if (n_commit_extra > 0) {
            e->mtp.kv_pos = pos + n_commit_extra;
        }
    } else {
        /* Prompt-lookup skipped Phase A MTP draft -> advance MTP KV for base_token + accepted drafts! */
        cudaGraphExec_t cg = is_full_accept
            ? e->mtp.commit_graph_full_flip[n_commit_extra]
            : e->mtp.commit_graph_full[bank][n_commit_extra];
        if (!cg) {
            if (capture_commit_graph_ex(e, bank, n_commit_extra, 1, is_full_accept) != 0) {
                return -1;
            }
            cg = is_full_accept
                ? e->mtp.commit_graph_full_flip[n_commit_extra]
                : e->mtp.commit_graph_full[bank][n_commit_extra];
        }
        *e->mtp.h_mtp_pos = pos - 1;
        if (cudaMemcpyAsync(e->mtp.d_mtp_pos, e->mtp.h_mtp_pos, sizeof(int),
                            cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaEventRecord(e->h2d_done, st) != cudaSuccess ||
            cudaGraphLaunch(cg, st) != cudaSuccess) {
            cudaStreamSynchronize(st);
            e->h2d_pending = 0;
            return -1;
        }
        e->h2d_pending = 1;
        e->mtp.kv_pos = pos + n_commit_extra;
    }
    if (is_full_accept) {
        e->mtp.gdn_bank = bank ^ 1;
    }

    if (e->opt.kv_dtype == QW_KV_INT8) {
        qw_kv_paged_sync_identity_seq0(&e->kv_i8, pos, pos + n_committed);
    }
    store_pos(e, pos + n_committed);
    e->live_logits = e->mtp.verify_logits + (size_t)n_commit_extra * (size_t)V;
    e->logits_valid = 1;
    *out_n_tokens = n_out;
    if (out_drafted) *out_drafted = D_eff;
    if (out_accepted) *out_accepted = n_acc_stat;
    return 0;
}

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
) {
    return qw_spec_step_masked(
        e, base_token, s, max_new, stop_ids, n_stop_ids,
        NULL, 0ULL, NULL, NULL,
        out_tokens, out_n_tokens, out_drafted, out_accepted);
}

/* ======================= STAGE 8 VISION & MULTIMODAL API ======================= */

int qw_enable_vision(qw_engine *e, const char *weights_dir) {
    if (!e || !weights_dir) return -1;
    if (e->vision_enabled) return 0;
    if (qw_weights_load_vision(e->w, weights_dir) != 0) return -1;
    if (qw_vision_runtime_init(&e->vis_rt, &e->w->vision) != 0) {
        qw_weights_free_vision(e->w);
        return -1;
    }
    e->vision_enabled = 1;
    return 0;
}

int qw_vision_enabled(const qw_engine *e) {
    return (e && e->vision_enabled) ? 1 : 0;
}

int qw_rope_delta(const qw_engine *e) {
    return e ? e->rope_delta : 0;
}

int qw_snapshot_pos_le(const qw_engine *e, int pos) {
    if (!e || pos <= 0) return 0;
    int r = qw_slot_snapshot_pos_le(e, e->active_slot, pos);
    return (r > 0) ? r : 0;
}

/* ======================= DYNAMIC N-SLOT RAM-BUDGETED PREFIX CACHE API ======================= */

static inline int slot_is_live_active(const qw_engine *e, int slot_id) {
    return (slot_id == e->active_slot && !e->slots[slot_id].occupied);
}

static size_t parked_slot_calc_ram(const qw_parked_slot *s) {
    if (!s) return 0;
    return qw_snapshot_item_ram_bytes(&s->active_state)
         + qw_kv_snapshot_ram_bytes(&s->kv_snap)
         + qw_snapshot_pool_ram_bytes(&s->snapshots)
         + (size_t)s->token_cap * sizeof(int32_t);
}

static size_t slot_recompute_ram(qw_engine *e) {
    size_t total = 0;
    for (int i = 0; i < e->n_slots; i++) {
        e->slots[i].ram_bytes = parked_slot_calc_ram(&e->slots[i]);
        total += e->slots[i].ram_bytes;
    }
    atomic_store_explicit(&e->slot_ram_used, total, memory_order_relaxed);
    return total;
}

static void parked_slot_clear(qw_parked_slot *s, int release_mem) {
    if (!s) return;
    s->occupied = 0;
    s->pos = 0;
    s->lru_stamp = 0;
    if (release_mem) {
        qw_snapshot_pool_release_mem(&s->snapshots);
    } else {
        qw_snapshot_pool_clear(&s->snapshots);
    }
    qw_snapshot_item_clear(&s->active_state, release_mem);
    qw_kv_snapshot_clear(&s->kv_snap, release_mem);
    if (release_mem) {
        free(s->token_history);
        s->token_history = NULL;
        s->token_cap = 0;
    }
    s->ram_bytes = parked_slot_calc_ram(s);
}

static void slot_enforce_ram_budget(qw_engine *e, size_t extra_need, int protect_a, int protect_b) {
    size_t budget = atomic_load_explicit(&e->slot_ram_budget, memory_order_relaxed);
    size_t used = slot_recompute_ram(e);
    if (used + extra_need <= budget) return;

    /* Pass 1: release recycled host buffers in unoccupied slots first. */
    for (int i = 0; i < e->n_slots && used + extra_need > budget; i++) {
        if (i == protect_a || i == protect_b) continue;
        if (!e->slots[i].occupied && e->slots[i].ram_bytes > 0) {
            parked_slot_clear(&e->slots[i], 1);
            used = slot_recompute_ram(e);
        }
    }

    /* Pass 2: trim intermediate periodic snapshots from oldest LRU occupied slots (preserving tip state!). */
    while (used + extra_need > budget) {
        int victim = -1;
        uint64_t best_lru = UINT64_MAX;
        for (int i = 0; i < e->n_slots; i++) {
            if (i == protect_a || i == protect_b) continue;
            if (e->slots[i].occupied && qw_snapshot_pool_ram_bytes(&e->slots[i].snapshots) > 0) {
                if (e->slots[i].lru_stamp < best_lru) {
                    best_lru = e->slots[i].lru_stamp;
                    victim = i;
                }
            }
        }
        if (victim < 0) break;
        qw_snapshot_pool_release_mem(&e->slots[victim].snapshots);
        used = slot_recompute_ram(e);
    }

    /* Pass 3: evict oldest LRU occupied parked slots completely until within RAM budget. */
    while (used + extra_need > budget) {
        int victim = -1;
        uint64_t best_lru = UINT64_MAX;
        for (int i = 0; i < e->n_slots; i++) {
            if (i == protect_a || i == protect_b) continue;
            if (e->slots[i].occupied) {
                if (e->slots[i].lru_stamp < best_lru) {
                    best_lru = e->slots[i].lru_stamp;
                    victim = i;
                }
            }
        }
        if (victim < 0) break;
        parked_slot_clear(&e->slots[victim], 1);
        used = slot_recompute_ram(e);
    }
}

static void ensure_active_slot_unoccupied(qw_engine *e) {
    if (!e || e->n_slots <= 0) return;
    if (e->active_slot >= 0 && e->active_slot < e->n_slots && !e->slots[e->active_slot].occupied) {
        return;
    }
    for (int i = 0; i < e->n_slots; i++) {
        if (!e->slots[i].occupied) {
            e->active_slot = i;
            return;
        }
    }
    int victim = 0;
    uint64_t best_lru = UINT64_MAX;
    for (int i = 0; i < e->n_slots; i++) {
        if (e->slots[i].lru_stamp < best_lru) {
            best_lru = e->slots[i].lru_stamp;
            victim = i;
        }
    }
    parked_slot_clear(&e->slots[victim], 1);
    e->active_slot = victim;
    slot_recompute_ram(e);
}

static int parked_slot_ensure_tokens(qw_parked_slot *s, int n) {
    if (n <= s->token_cap) return 0;
    int new_cap = (s->token_cap > 0) ? s->token_cap : 4096;
    while (new_cap < n) {
        if (new_cap > INT_MAX / 2) {
            new_cap = n;
            break;
        }
        new_cap *= 2;
    }
    int32_t *buf = (int32_t *)realloc(s->token_history, (size_t)new_cap * sizeof(int32_t));
    if (!buf) return -1;
    s->token_history = buf;
    s->token_cap = new_cap;
    return 0;
}

int qw_slot_count(const qw_engine *e) {
    return e ? e->n_slots : 0;
}

int qw_slot_active(const qw_engine *e) {
    return e ? e->active_slot : -1;
}

int qw_slot_pos(const qw_engine *e, int slot_id) {
    if (!e || slot_id < 0 || slot_id >= e->n_slots) return -1;
    if (slot_is_live_active(e, slot_id)) return load_pos(e);
    return e->slots[slot_id].occupied ? e->slots[slot_id].pos : 0;
}

int qw_slot_history(const qw_engine *e, int slot_id, int32_t *out, int max_n) {
    if (!e || slot_id < 0 || slot_id >= e->n_slots || (!out && max_n > 0) || max_n < 0) return -1;
    if (slot_is_live_active(e, slot_id)) return qw_history(e, out, max_n);
    const qw_parked_slot *s = &e->slots[slot_id];
    int pos = s->occupied ? s->pos : 0;
    int n = (pos < max_n) ? pos : max_n;
    if (n > 0 && s->token_history) {
        memcpy(out, s->token_history, (size_t)n * sizeof(int32_t));
    }
    return pos;
}

int qw_slot_prefix_match(const qw_engine *e, int slot_id, const int32_t *tokens, int n) {
    if (!e || slot_id < 0 || slot_id >= e->n_slots || n < 0 || (n > 0 && !tokens)) return -1;
    const int32_t *hist = NULL;
    int hist_len = 0;
    if (slot_is_live_active(e, slot_id)) {
        hist = e->token_history;
        hist_len = load_pos(e);
    } else {
        const qw_parked_slot *s = &e->slots[slot_id];
        hist = s->token_history;
        hist_len = s->occupied ? s->pos : 0;
    }
    if (!hist || hist_len <= 0 || n == 0) return 0;
    int lim = (hist_len < n) ? hist_len : n;
    int lcp = 0;
    while (lcp < lim && hist[lcp] == tokens[lcp]) lcp++;
    return lcp;
}

int qw_slot_snapshot_pos_le(const qw_engine *e, int slot_id, int pos) {
    if (!e || slot_id < 0 || slot_id >= e->n_slots) return -1;
    if (pos <= 0) return 0;
    if (slot_is_live_active(e, slot_id)) {
        int cur_pos = load_pos(e);
        if (pos >= cur_pos && cur_pos > 0 && e->logits_valid) {
            return cur_pos;
        }
        int idx = qw_snapshot_find_valid_le(&e->snapshots, pos, e->mtp.enabled, 1);
        return (idx >= 0) ? e->snapshots.items[idx].pos : 0;
    }
    const qw_parked_slot *s = &e->slots[slot_id];
    if (!s->occupied || s->pos <= 0) return 0;
    if (pos >= s->pos && s->active_state.pos == s->pos &&
        (!e->mtp.enabled || s->active_state.has_mtp) &&
        (pos > s->pos || s->active_state.has_final_hidden)) {
        return s->pos;
    }
    int idx = qw_snapshot_find_valid_le(&s->snapshots, pos, e->mtp.enabled, 1);
    return (idx >= 0) ? s->snapshots.items[idx].pos : 0;
}

int qw_slot_set_ram_budget(qw_engine *e, size_t max_bytes) {
    if (!e) return -1;
    atomic_store_explicit(&e->slot_ram_budget, max_bytes, memory_order_relaxed);
    slot_enforce_ram_budget(e, 0, -1, -1);
    radix_enforce_ram_budget(e, 0, -1);
    return 0;
}

int qw_slot_ram_info(const qw_engine *e, size_t *used_bytes, size_t *budget_bytes) {
    if (!e) return -1;
    if (used_bytes) *used_bytes = atomic_load_explicit(&e->slot_ram_used, memory_order_relaxed);
    if (budget_bytes) *budget_bytes = atomic_load_explicit(&e->slot_ram_budget, memory_order_relaxed);
    return 0;
}

int qw_slot_info(
    const qw_engine *e,
    int slot_id,
    int *out_occupied,
    int *out_pos,
    int *out_is_active,
    uint64_t *out_lru,
    size_t *out_ram_bytes
) {
    if (!e || slot_id < 0 || slot_id >= e->n_slots) return -1;
    int is_act = slot_is_live_active(e, slot_id);
    const qw_parked_slot *s = &e->slots[slot_id];
    int pos = is_act ? load_pos(e) : (s->occupied ? s->pos : 0);
    if (out_occupied) *out_occupied = is_act ? (pos > 0 ? 1 : 0) : s->occupied;
    if (out_pos) *out_pos = pos;
    if (out_is_active) *out_is_active = is_act;
    if (out_lru) *out_lru = s->lru_stamp;
    if (out_ram_bytes) {
        *out_ram_bytes = is_act ? qw_snapshot_pool_ram_bytes(&e->snapshots) : s->ram_bytes;
    }
    return 0;
}

int qw_slot_clear(qw_engine *e, int slot_id) {
    if (!e || slot_id < 0 || slot_id >= e->n_slots) return -1;
    int was_live = slot_is_live_active(e, slot_id);
    parked_slot_clear(&e->slots[slot_id], 1);
    slot_recompute_ram(e);
    if (was_live) {
        return qw_engine_reset(e);
    }
    return 0;
}

int qw_slot_switch(qw_engine *e, int slot_id) {
    if (!e || slot_id < 0 || slot_id >= e->n_slots) return -1;
    if (e->batch_mode && atomic_load_explicit(&e->batch_active_cnt, memory_order_relaxed) > 0) {
        return -1;
    }
    if (slot_id == e->active_slot && !e->slots[slot_id].occupied) {
        e->slots[slot_id].lru_stamp = ++e->slot_lru_clock;
        return 0;
    }
    if (e->opt.kv_dtype != QW_KV_INT8) return -1;

    if (ensure_gdn_bank0(e) != 0 || cudaStreamSynchronize(e->stream) != cudaSuccess) return -1;
    e->h2d_pending = 0;
    for (int i = 0; i < QW_PLE_STAGE_SLOTS; i++) e->h2d_stage_pending[i] = 0;

    int old_slot = e->active_slot;
    qw_parked_slot *out_s = &e->slots[old_slot];
    qw_parked_slot *in_s = &e->slots[slot_id];
    size_t stage_bytes = e->snapshots.stage ? qw_snapshot_blob_bytes() : 0;
    size_t budget = atomic_load_explicit(&e->slot_ram_budget, memory_order_relaxed);

    /* ---- Phase 1: Park outgoing active slot into host RAM (bounded by RAM budget + slot_max_tokens) ---- */
    int cur_pos = load_pos(e);
    if (old_slot == slot_id && in_s->occupied) {
        /* Same slot already parked from batch mode while live GPU is empty -> skip Phase 1 and restore! */
        qw_snapshot_pool_clear(&e->snapshots);
    } else if (cur_pos <= 0 && out_s->occupied) {
        /* Outgoing slot was already parked by qw_batch_save_to_slot + qw_batch_free_seq -> keep it intact! */
        qw_snapshot_pool_clear(&e->snapshots);
    } else if (cur_pos <= 0 || budget == 0) {
        parked_slot_clear(out_s, 1);
        qw_snapshot_pool_clear(&e->snapshots);
    } else {
        int mtp_pos = e->mtp.enabled ? e->mtp.kv_pos : 0;
        size_t base_need = qw_snapshot_blob_bytes()
                         + qw_kv_snapshot_bytes_needed(cur_pos, mtp_pos, e->kv_i8.num_layers)
                         + (size_t)cur_pos * sizeof(int32_t);
        if (cur_pos <= e->slot_max_tokens && base_need <= budget) {
            size_t snap_budget = budget - base_need;
            if (qw_snapshot_pool_ram_bytes(&e->snapshots) > snap_budget) {
                qw_snapshot_pool_trim_to_budget(&e->snapshots, snap_budget);
            }
            size_t total_need = base_need + qw_snapshot_pool_ram_bytes(&e->snapshots);
            slot_enforce_ram_budget(e, total_need, old_slot, slot_id);

            const uint16_t *d_fh = e->logits_valid ? e->sc.final_hidden : NULL;
            const uint16_t *d_mr = e->mtp.enabled ? e->mtp.last_res_hc : NULL;
            const uint16_t *d_mt = e->mtp.enabled ? e->kv_i8.tail_buf[QW_NUM_QSA_LAYERS] : NULL;
            if (parked_slot_ensure_tokens(out_s, cur_pos) != 0 ||
                qw_snapshot_item_save_mrope(
                    &out_s->active_state, e->snapshots.stage, cur_pos, e->rope_delta,
                    e->d_qsa_tail_pos3d, &e->ple_host_state, d_fh, d_mr, d_mt,
                    e->ple_conv_state, e->gdn_states, e->gdn_conv_states, e->qsa_tail, e->stream) != 0 ||
                qw_kv_snapshot_save(
                    &e->kv_i8, cur_pos, mtp_pos, &out_s->kv_snap,
                    e->snapshots.stage, stage_bytes, e->stream) != 0) {
                /* Atomic failure: outgoing slot stays active and untouched on GPU. */
                parked_slot_clear(out_s, 1);
                slot_recompute_ram(e);
                return -1;
            }
            memcpy(out_s->token_history, e->token_history, (size_t)cur_pos * sizeof(int32_t));
            qw_snapshot_pool_release_mem(&out_s->snapshots);
            qw_snapshot_pool_swap(&e->snapshots, &out_s->snapshots);
            out_s->pos = cur_pos;
            out_s->occupied = 1;
            out_s->lru_stamp = ++e->slot_lru_clock;
        } else {
            /* Oversized session: preserve highest restorable prefix snapshot fitting budget & slot_max_tokens. */
            int snap_idx = (e->slot_max_tokens > 0)
                ? qw_snapshot_find_valid_le(&e->snapshots, e->slot_max_tokens, e->mtp.enabled, 0) : -1;
            while (snap_idx >= 0) {
                int sp = e->snapshots.items[snap_idx].pos;
                int sp_mtp = (e->mtp.enabled && sp > 0) ? (sp - 1) : 0;
                size_t need = qw_snapshot_blob_bytes()
                            + qw_kv_snapshot_bytes_needed(sp, sp_mtp, e->kv_i8.num_layers)
                            + (size_t)sp * sizeof(int32_t);
                if (need <= budget) break;
                snap_idx--;
            }
            int saved_partial = 0;
            if (snap_idx >= 0) {
                int sp = e->snapshots.items[snap_idx].pos;
                int sp_mtp = (e->mtp.enabled && sp > 0) ? (sp - 1) : 0;
                size_t need = qw_snapshot_blob_bytes()
                            + qw_kv_snapshot_bytes_needed(sp, sp_mtp, e->kv_i8.num_layers)
                            + (size_t)sp * sizeof(int32_t);
                slot_enforce_ram_budget(e, need, old_slot, slot_id);
                if (parked_slot_ensure_tokens(out_s, sp) == 0 &&
                    qw_snapshot_item_clone(&out_s->active_state, &e->snapshots.items[snap_idx]) == 0 &&
                    qw_kv_snapshot_save(
                        &e->kv_i8, sp, sp_mtp, &out_s->kv_snap,
                        e->snapshots.stage, stage_bytes, e->stream) == 0) {
                    memcpy(out_s->token_history, e->token_history, (size_t)sp * sizeof(int32_t));
                    qw_snapshot_evict_after(&e->snapshots, sp);
                    qw_snapshot_pool_release_mem(&out_s->snapshots);
                    qw_snapshot_pool_swap(&e->snapshots, &out_s->snapshots);
                    size_t remain = (budget > need) ? (budget - need) : 0;
                    qw_snapshot_pool_trim_to_budget(&out_s->snapshots, remain);
                    out_s->pos = sp;
                    out_s->occupied = 1;
                    out_s->lru_stamp = ++e->slot_lru_clock;
                    saved_partial = 1;
                }
            }
            if (!saved_partial) {
                parked_slot_clear(out_s, 1);
                qw_snapshot_pool_clear(&e->snapshots);
            }
        }
    }

    /* ---- Phase 2: Restore incoming slot (or reset cleanly if empty) ---- */
    qw_snapshot_pool_clear(&e->snapshots);
    if (!in_s->occupied || in_s->pos <= 0) {
        parked_slot_clear(in_s, 1);
        if (zero_recurrent_states(e) != 0 || qw_reset_presence(e) != 0) {
            e->active_slot = slot_id;
            slot_recompute_ram(e);
            return -1;
        }
        e->active_slot = slot_id;
        in_s->lru_stamp = ++e->slot_lru_clock;
        sync_seq0_from_primary(e);
        e->seq[0].is_identity = 1;
        e->seq[0].blk_table_synced_blks = 0;
        slot_recompute_ram(e);
        return 0;
    }

    int new_pos = in_s->pos;
    int has_fh = 0;
    int has_mtp = 0;
    (void)qw_radix_clear(e);
    if (qw_kv_snapshot_restore(
            &e->kv_i8, &in_s->kv_snap, e->snapshots.stage, stage_bytes, e->stream) != 0 ||
        qw_snapshot_item_restore_mrope(
            &in_s->active_state, e->snapshots.stage,
            &e->rope_delta, e->d_qsa_tail_pos3d, &e->ple_host_state,
            e->sc.final_hidden, &has_fh,
            e->mtp.enabled ? e->mtp.last_res_hc : NULL,
            e->mtp.enabled ? e->kv_i8.tail_buf[QW_NUM_QSA_LAYERS] : NULL,
            &has_mtp,
            e->ple_conv_state, e->gdn_states, e->gdn_conv_states, e->qsa_tail, e->stream) != 0) {
        parked_slot_clear(in_s, 1);
        (void)qw_engine_reset(e);
        e->active_slot = slot_id;
        slot_recompute_ram(e);
        return -1;
    }

    *e->h_rope_delta = e->rope_delta;
    if (cudaMemcpyAsync(e->d_rope_delta, e->h_rope_delta, sizeof(int),
                        cudaMemcpyHostToDevice, e->stream) != cudaSuccess ||
        qw_reset_presence(e) != 0) {
        parked_slot_clear(in_s, 1);
        (void)qw_engine_reset(e);
        e->active_slot = slot_id;
        slot_recompute_ram(e);
        return -1;
    }

    e->logits_valid = 0;
    if (has_fh && recompute_logits_from_final_hidden(e) != 0) {
        parked_slot_clear(in_s, 1);
        (void)qw_engine_reset(e);
        e->active_slot = slot_id;
        slot_recompute_ram(e);
        return -1;
    }

    if (cudaStreamSynchronize(e->stream) != cudaSuccess) {
        parked_slot_clear(in_s, 1);
        (void)qw_engine_reset(e);
        e->active_slot = slot_id;
        slot_recompute_ram(e);
        return -1;
    }
    e->h2d_pending = 0;

    memcpy(e->token_history, in_s->token_history, (size_t)new_pos * sizeof(int32_t));
    e->mtp.kv_pos = (e->mtp.enabled && new_pos > 0) ? (new_pos - 1) : 0;
    e->mtp.gdn_bank = 0;
    (void)has_mtp;
    qw_prompt_lookup_rebuild(&e->lookup, e->token_history, new_pos);
    e->lookup_streak = 0;
    qw_snapshot_pool_swap(&e->snapshots, &in_s->snapshots);
    store_pos(e, new_pos);

    /* Recycle incoming slot's host staging buffers (avoiding mmap/munmap churn); RAM budget trims if tight. */
    parked_slot_clear(in_s, 0);
    in_s->lru_stamp = ++e->slot_lru_clock;
    e->active_slot = slot_id;
    sync_seq0_from_primary(e);
    e->seq[0].is_identity = 1;
    e->seq[0].blk_table_synced_blks = 0;
    slot_enforce_ram_budget(e, 0, -1, -1);
    return 0;
}

int qw_encode_image(
    qw_engine *e,
    const uint16_t *patches_bf16,
    int grid_h,
    int grid_w,
    uint16_t *out_embeds_bf16
) {
    if (!e || !e->vision_enabled || !e->w->vision.loaded) return -1;
    if (!patches_bf16 || !out_embeds_bf16) return -1;
    return qw_vision_encode_bf16(
        &e->vis_rt, &e->w->vision, patches_bf16, grid_h, grid_w,
        out_embeds_bf16, NULL, e->stream);
}

int qw_prefill_multimodal_cancellable(
    qw_engine *e,
    const int32_t *tokens,
    int n,
    const uint16_t *vis_embeds,
    int n_vis_tokens,
    const int32_t *pos3d,
    int next_rope_delta,
    const volatile int *cancel_flag
) {
    if (!e || (n > 0 && !tokens) || n < 0 || n_vis_tokens < 0) return -1;
    if (n == 0) return 0;
    int pre_pos = load_pos(e);
    int pre_rope_delta = e->rope_delta;
    if (n > e->max_context - pre_pos) return -1;
    if (e->opt.kv_dtype != QW_KV_INT8 || !e->use_fast_prefill) {
        fprintf(stderr, "qw_prefill_multimodal: requires QW_KV_INT8 and fast prefill\n");
        return -1;
    }
    if (n_vis_tokens > 0 && !vis_embeds) return -1;
    if (cancel_flag && *cancel_flag) return QW_ERR_CANCELLED;
    if (!e->batch_mode) ensure_active_slot_unoccupied(e);

    /* Validate vision placeholder count up front before mutating any state. */
    const int img_tok_id = e->w->vision.loaded ? e->w->vision.cfg.image_token_id : 248056;
    int img_count = 0;
    for (int i = 0; i < n; i++) {
        if (tokens[i] < 0 || tokens[i] >= e->w->cfg.vocab_size) return -1;
        if (tokens[i] == img_tok_id) img_count++;
    }
    if (img_count != n_vis_tokens) {
        fprintf(stderr, "qw_prefill_multimodal: image token count %d != n_vis_tokens %d\n",
                img_count, n_vis_tokens);
        return -1;
    }

    if (cancel_flag != NULL && pre_pos > 0) {
        int snap_idx = qw_snapshot_find_valid_le(&e->snapshots, pre_pos, e->mtp.enabled, 1);
        if (snap_idx < 0 || e->snapshots.items[snap_idx].pos != pre_pos) {
            if (qw_save_snapshot(e) != 0) return -1;
        }
    }

    int max_chunk = QW_PREFILL_CHUNK;
    if (e->kv_i8.hot_blocks > 0 && e->kv_i8.hot_blocks < max_chunk / 4) {
        max_chunk = e->kv_i8.hot_blocks * 4;
        if (max_chunk < 1) max_chunk = 1;
    }

    int done = 0;
    int cur_slot = 0;
    int next_submitted = 0;
    int next_off = 0;
    int next_chunk = 0;
    int chunk_in_flight = 0;

    if (e->ple_async != NULL) {
        int first_chunk = (n > max_chunk) ? max_chunk : n;
        if (e->h2d_stage_pending[0]) {
            if (cudaEventSynchronize(e->h2d_stage_done[0]) != cudaSuccess) return -1;
            e->h2d_stage_pending[0] = 0;
        }
        if (e->h2d_pending) {
            if (cudaEventSynchronize(e->h2d_done) != cudaSuccess) return -1;
            e->h2d_pending = 0;
        }
        qw_ple_stage_req req;
        memset(&req, 0, sizeof(req));
        req.tokens = tokens;
        req.n_tokens = first_chunk;
        req.ple_state_in = e->ple_host_state;
        req.vis_embeds = vis_embeds;
        req.n_vis_avail = n_vis_tokens;
        req.vis_cursor_in = 0;
        req.img_tok_id = img_tok_id;
        req.pos3d = pos3d;
        if (qw_ple_async_submit(e->ple_async, 0, &req) != 0) return -1;
        next_submitted = 1;
        next_off = 0;
        next_chunk = first_chunk;

        while (done < n) {
            if (cancel_flag != NULL) {
                if (chunk_in_flight) {
                    if (cudaEventSynchronize(e->chunk_done) != cudaSuccess) {
                        qw_ple_async_drain(e->ple_async);
                        return -1;
                    }
                    chunk_in_flight = 0;
                }
                if (*cancel_flag) {
                    return rollback_cancelled_prefill(e, pre_pos, pre_rope_delta);
                }
            }

            int chunk = (next_submitted && next_off == done)
                ? next_chunk
                : (((n - done) > max_chunk) ? max_chunk : (n - done));
            int is_last = (done + chunk == n);
            const qw_ple_stage_buf *sbuf = qw_ple_async_wait(e->ple_async, cur_slot);
            next_submitted = 0;
            if (!sbuf || sbuf->status != 0) {
                qw_ple_async_drain(e->ple_async);
                return -1;
            }

            int after_done = done + chunk;
            int nxt_slot = cur_slot ^ 1;
            if (after_done < n) {
                int nc = ((n - after_done) > max_chunk) ? max_chunk : (n - after_done);
                if (e->h2d_stage_pending[nxt_slot]) {
                    if (cudaEventSynchronize(e->h2d_stage_done[nxt_slot]) != cudaSuccess) {
                        qw_ple_async_drain(e->ple_async);
                        return -1;
                    }
                    e->h2d_stage_pending[nxt_slot] = 0;
                }
                qw_ple_stage_req nreq;
                memset(&nreq, 0, sizeof(nreq));
                nreq.tokens = tokens + after_done;
                nreq.n_tokens = nc;
                nreq.ple_state_in = sbuf->ple_state_out;
                nreq.vis_embeds = vis_embeds;
                nreq.n_vis_avail = n_vis_tokens;
                nreq.vis_cursor_in = sbuf->vis_cursor_out;
                nreq.img_tok_id = img_tok_id;
                nreq.pos3d = pos3d ? (pos3d + (size_t)after_done * 3u) : NULL;
                if (qw_ple_async_submit(e->ple_async, nxt_slot, &nreq) != 0) {
                    qw_ple_async_drain(e->ple_async);
                    return -1;
                }
                next_submitted = 1;
                next_off = after_done;
                next_chunk = nc;
            }

            if (step_chunk_staged_ex(e, 0, 0, tokens + done, sbuf, cur_slot, NULL, 0, NULL, NULL,
                                     chunk, is_last) != 0) {
                qw_ple_async_drain(e->ple_async);
                return -1;
            }
            if (cancel_flag != NULL) {
                if (cudaEventRecord(e->chunk_done, e->stream) != cudaSuccess) {
                    qw_ple_async_drain(e->ple_async);
                    return -1;
                }
                chunk_in_flight = 1;
            }
            done = after_done;
            cur_slot = nxt_slot;
        }
        qw_ple_async_drain(e->ple_async);
    } else {
        int vis_cursor = 0;
        while (done < n) {
            if (cancel_flag && *cancel_flag) {
                return rollback_cancelled_prefill(e, pre_pos, pre_rope_delta);
            }
            int rem = n - done;
            int chunk = (rem > max_chunk) ? max_chunk : rem;
            int is_last = (done + chunk == n);
            const int32_t *pos_chunk = pos3d ? (pos3d + (size_t)done * 3u) : NULL;
            if (step_chunk_staged_ex(e, 0, 0, tokens + done, NULL, 0, vis_embeds, n_vis_tokens, &vis_cursor,
                                     pos_chunk, chunk, is_last) != 0) {
                return -1;
            }
            done += chunk;
        }
    }

    e->rope_delta = next_rope_delta;
    if (n_vis_tokens > 0 || next_rope_delta != 0) {
        e->has_vision = 1;
        e->seq[0].has_vision = 1;
    }
    *e->h_rope_delta = next_rope_delta;
    if (cudaMemcpyAsync(e->d_rope_delta, e->h_rope_delta, sizeof(int),
                        cudaMemcpyHostToDevice, e->stream) != cudaSuccess ||
        cudaStreamSynchronize(e->stream) != cudaSuccess) {
        return -1;
    }
    e->h2d_pending = 0;
    for (int st_i = 0; st_i < QW_PLE_STAGE_SLOTS; st_i++) e->h2d_stage_pending[st_i] = 0;
    return 0;
}

int qw_prefill_multimodal(
    qw_engine *e,
    const int32_t *tokens,
    int n,
    const uint16_t *vis_embeds,
    int n_vis_tokens,
    const int32_t *pos3d,
    int next_rope_delta
) {
    return qw_prefill_multimodal_cancellable(e, tokens, n, vis_embeds, n_vis_tokens, pos3d, next_rope_delta, NULL);
}

/* ======================= CONTINUOUS BATCHING API (B = 1..4) ======================= */

static int batch_reset_seq_gpu(qw_engine *e, int seq_id) {
    qw_batch_seq *sq = &e->seq[seq_id];
    cudaStream_t st = e->stream;
    int n_qsa_l = e->mtp.enabled ? QW_KV_MAX_QSA_LAYERS : QW_KV_NUM_QSA_LAYERS;

    if (cudaMemsetAsync(sq->ple_conv_state, 0, 8192u * 9u * sizeof(uint16_t), st) != cudaSuccess ||
        cudaMemsetAsync(sq->d_qsa_tail_pos3d, 0, (size_t)QW_KV_MAX_QSA_LAYERS * 3u * sizeof(int32_t), st) != cudaSuccess ||
        cudaMemsetAsync(sq->d_presence, 0, (size_t)e->w->cfg.vocab_size, st) != cudaSuccess ||
        cudaMemsetAsync(sq->d_tok_counts, 0, (size_t)e->w->cfg.vocab_size * sizeof(uint16_t), st) != cudaSuccess ||
        cudaMemsetAsync(sq->gdn_states[0], 0, (size_t)QW_NUM_GDN_LAYERS * 32u * 128u * 128u * sizeof(float), st) != cudaSuccess ||
        cudaMemsetAsync(sq->gdn_conv_states[0], 0, (size_t)QW_NUM_GDN_LAYERS * 8192u * 3u * sizeof(uint16_t), st) != cudaSuccess) {
        return -1;
    }
    if (e->mtp.enabled && sq->last_res_hc &&
        cudaMemsetAsync(sq->last_res_hc, 0, 8192u * sizeof(uint16_t), st) != cudaSuccess) {
        return -1;
    }
    for (int l = 0; l < n_qsa_l; l++) {
        if (sq->qsa_tail[l] &&
            cudaMemsetAsync(sq->qsa_tail[l], 0, 4u * 128u * sizeof(uint16_t), st) != cudaSuccess) {
            return -1;
        }
    }
    sq->pos = 0;
    sq->rope_delta = 0;
    sq->has_vision = 0;
    sq->logits_valid = 0;
    sq->live_logits = sq->logits;
    sq->is_identity = (seq_id == 0) ? 1 : 0;
    sq->mtp_kv_pos = 0;
    sq->blk_table_synced_blks = 0;
    sq->rng_seeded = 0;
    qw_ple_init(&sq->ple_host_state, e->w->cfg.eos_token_id);
    return (cudaStreamSynchronize(st) == cudaSuccess) ? 0 : -1;
}

static int enqueue_batch_decode_layer_fast(
    qw_engine *e,
    int l,
    int gdn_i,
    int qsa_i,
    int B,
    cudaStream_t st
) {
    const qw_weights *w = e->w;
    const qw_layer_weights *lw = &w->layers[l];
    qw_scratch *s = &e->sc;
    const float eps = w->cfg.rms_norm_eps;
    const float theta = w->cfg.rope_theta;
    const int *d_seq_slots = (const int *)((const uint8_t *)e->batch.d_desc + offsetof(qw_batch_step_desc, seq_slot));

    if (qw_batch_hc_mix_from_xn_i8(
            s->hc_xn,
            lw->attn_hc.mix_down_i8.q, lw->attn_hc.mix_down_i8.scale,
            lw->attn_hc.mix_up_i8.q, lw->attn_hc.mix_up_i8.scale,
            lw->attn_hc.block_inject_i8.q, lw->attn_hc.block_inject_i8.scale,
            s->cur, s->inject, s->hc_lo, B, st) != cudaSuccess) {
        return -1;
    }

    if (!lw->is_qsa) {
        uint16_t *gdn_conv_slots[QW_BATCH_MAX];
        float *gdn_state_slots[QW_BATCH_MAX];
        for (int s_i = 0; s_i < QW_BATCH_MAX; s_i++) {
            gdn_conv_slots[s_i] = e->seq[s_i].gdn_conv_states[gdn_i];
            gdn_state_slots[s_i] = e->seq[s_i].gdn_states[gdn_i];
        }
        if (qw_gemv4_i8_gdn_conv1d_batch_desc_fast(
                lw->gdn.in_proj_qkv_i8.q, lw->gdn.in_proj_qkv_i8.scale, s->qkv_conv, 8192,
                lw->gdn.in_proj_z_i8.q, lw->gdn.in_proj_z_i8.scale, s->z, 4096,
                lw->gdn.in_proj_b_i8.q, lw->gdn.in_proj_b_i8.scale, s->b, 32,
                lw->gdn.in_proj_a_i8.q, lw->gdn.in_proj_a_i8.scale, s->a, 32,
                s->cur, B, 2048, lw->gdn.conv1d, gdn_conv_slots, d_seq_slots, st) != cudaSuccess ||
            qw_batch_gdn_recurrent_step(
                s->qkv_conv, s->b, s->a, lw->gdn.a_log, lw->gdn.dt_bias,
                gdn_state_slots, e->batch.d_desc, s->gdn_core, B, st) != cudaSuccess ||
            qw_batch_gdn_rmsnorm_gated(
                s->gdn_core, s->z, lw->gdn.norm, s->gdn_normed, B, eps, st) != cudaSuccess ||
            qw_batch_gemv_i8(
                lw->gdn.out_proj_i8.q, lw->gdn.out_proj_i8.scale, s->gdn_normed,
                s->branch_out, B, 2048, 4096, st) != cudaSuccess) {
            return -1;
        }
    } else {
        uint16_t *tail_slots[QW_BATCH_MAX];
        int32_t *tp3_slots[QW_BATCH_MAX];
        for (int s_i = 0; s_i < QW_BATCH_MAX; s_i++) {
            tail_slots[s_i] = e->seq[s_i].qsa_tail[qsa_i];
            tp3_slots[s_i] = e->seq[s_i].d_qsa_tail_pos3d + (size_t)qsa_i * 3u;
        }
        if (qw_batch_gemv4_i8(
                lw->qsa.q_proj_i8.q, lw->qsa.q_proj_i8.scale, s->qg, 8192,
                lw->qsa.k_proj_i8.q, lw->qsa.k_proj_i8.scale, s->k_raw, 512,
                lw->qsa.v_proj_i8.q, lw->qsa.v_proj_i8.scale, s->v_raw, 512,
                lw->qsa.idx_qk_proj_i8.q, lw->qsa.idx_qk_proj_i8.scale, s->idx_qk, 640,
                s->cur, B, 2048, st) != cudaSuccess ||
            qw_batch_qsa_prep_all_i8(
                s->qg, s->k_raw, s->v_raw, s->idx_qk,
                lw->qsa.q_norm, lw->qsa.k_norm, lw->qsa.idx_q_norm, lw->qsa.idx_k_norm,
                e->batch.d_desc, 0, e->kv_i8.hot_blocks, eps, theta,
                s->q, s->gate,
                e->kv_i8.vram_kv[qsa_i], e->kv_i8.host_kv_dev[qsa_i], e->kv_i8.vram_slot[qsa_i],
                s->iq, tail_slots, tp3_slots,
                e->kv_i8.pooled_k_q[qsa_i], e->kv_i8.pooled_k_s[qsa_i],
                B, st) != cudaSuccess ||
            qw_batch_qsa_indexer_score_and_topk_i8(
                s->iq, e->kv_i8.pooled_k_q[qsa_i], e->kv_i8.pooled_k_s[qsa_i],
                e->batch.d_desc, e->max_blocks, s->idx_scores,
                e->kv_i8.idx_hist_batch, e->kv_i8.idx_meta,
                e->kv_i8.idx_eq_blk, e->kv_i8.idx_eq_key,
                s->topk_idx, B, st) != cudaSuccess ||
            qw_qsa_attn_step_i8_batch_fast(
                s->q, s->gate,
                e->kv_i8.vram_kv[qsa_i], e->kv_i8.host_kv_dev[qsa_i], e->kv_i8.vram_slot[qsa_i],
                s->topk_idx, s->qsa_m_part, s->qsa_l_part, s->qsa_o_part,
                s->attn_gated, B, st) != cudaSuccess ||
            qw_batch_gemv_i8(
                lw->qsa.o_proj_i8.q, lw->qsa.o_proj_i8.scale, s->attn_gated,
                s->branch_out, B, 2048, 4096, st) != cudaSuccess) {
            return -1;
        }
    }

    if (qw_batch_hc_norm_scatter(
            s->res_hc, s->branch_out, s->inject, lw->mlp_hc.hc_norm, s->hc_xn, B, 1, eps, st) != cudaSuccess ||
        qw_batch_hc_mix_from_xn_i8(
            s->hc_xn,
            lw->mlp_hc.mix_down_i8.q, lw->mlp_hc.mix_down_i8.scale,
            lw->mlp_hc.mix_up_i8.q, lw->mlp_hc.mix_up_i8.scale,
            lw->mlp_hc.block_inject_i8.q, lw->mlp_hc.block_inject_i8.scale,
            s->cur, s->inject, s->hc_lo, B, st) != cudaSuccess ||
        qw_batch_moe_router_and_shared_gate_up_i8(
            s->cur,
            lw->moe.router_gate_i8.q, lw->moe.router_gate_i8.scale,
            lw->moe.shared_gate_i8.q, lw->moe.shared_gate_i8.scale,
            lw->moe.shared_up_i8.q, lw->moe.shared_up_i8.scale,
            lw->moe.shared_gate_inp_i8.q, lw->moe.shared_gate_inp_i8.scale,
            s->router_logits, s->sh_gate, s->sh_scalar, B, st) != cudaSuccess ||
        qw_batch_moe_topk_and_gate_up_nvfp4(
            s->cur, s->router_logits,
            lw->moe.gate_up.qdata, lw->moe.gate_up.scales, lw->moe.gate_up.tensor_scale,
            s->top_idx, s->top_w, s->exp_act, B, st) != cudaSuccess) {
        return -1;
    }

    if (l + 1 == w->cfg.ple_layer_idx) {
        /* Layer 0 MLP right before Layer 1 PLE: fuse scatter into MoE down (-1 standalone scatter launch). */
        if (qw_batch_moe_down_shared_i8_combine_hc_scatter(
                s->exp_act, s->top_idx, s->top_w,
                lw->moe.down.qdata, lw->moe.down.scales, lw->moe.down.tensor_scale,
                s->sh_gate, lw->moe.shared_down_i8.q, lw->moe.shared_down_i8.scale,
                s->sh_scalar, s->res_hc, s->inject, B, st) != cudaSuccess) {
            return -1;
        }
    } else {
        const uint16_t *next_norm = (l + 1 < QW_MAX_LAYERS)
            ? w->layers[l + 1].attn_hc.hc_norm
            : w->final_hc.hc_norm;
        if (qw_batch_moe_down_shared_i8_combine(
                s->exp_act, s->top_idx, s->top_w,
                lw->moe.down.qdata, lw->moe.down.scales, lw->moe.down.tensor_scale,
                s->sh_gate, lw->moe.shared_down_i8.q, lw->moe.shared_down_i8.scale,
                s->sh_scalar, s->branch_out, B, st) != cudaSuccess ||
            qw_batch_hc_norm_scatter(
                s->res_hc, s->branch_out, s->inject, next_norm, s->hc_xn, B, 1, eps, st) != cudaSuccess) {
            return -1;
        }
    }
    return 0;
}

static int capture_batch_decode_graph(qw_engine *e, int B) {
    if (B < 1 || B > e->max_batch || e->max_batch <= 1) return -1;
    if (e->batch.graph_l0[B] && e->batch.graph_l1_39[B]) return 0;

    const qw_weights *w = e->w;
    qw_scratch *s = &e->sc;
    cudaStream_t st = e->stream;
    const float eps = w->cfg.rms_norm_eps;
    const int V = w->cfg.vocab_size;

    if (w->cfg.ple_layer_idx != 1 || w->layers[0].is_qsa) return -1;

    uint16_t *ple_conv_slots[QW_BATCH_MAX];
    uint16_t *final_hidden_slots[QW_BATCH_MAX];
    uint16_t *last_res_hc_slots[QW_BATCH_MAX];
    for (int s_i = 0; s_i < QW_BATCH_MAX; s_i++) {
        ple_conv_slots[s_i] = e->seq[s_i].ple_conv_state;
        final_hidden_slots[s_i] = e->seq[s_i].final_hidden;
        last_res_hc_slots[s_i] = e->seq[s_i].last_res_hc;
    }

    if (cudaStreamSynchronize(st) != cudaSuccess) return -1;
    e->h2d_pending = 0;
    for (int i = 0; i < QW_PLE_STAGE_SLOTS; i++) e->h2d_stage_pending[i] = 0;

    /* Split Graph 1 (L0): embed + desc H2D -> L0 so host PLE gathers overlap behind GPU Layer 0! */
    cudaGraph_t g0 = NULL;
    if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return -1;
    int rc0 = 0;
    if (cudaMemcpyAsync(e->batch.d_embed, e->batch.h_embed,
                        (size_t)B * 2048u * sizeof(uint16_t), cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(e->batch.d_desc, e->batch.h_desc,
                        sizeof(qw_batch_step_desc), cudaMemcpyHostToDevice, st) != cudaSuccess ||
        qw_batch_embed_repeat_hc(e->batch.d_embed, s->res_hc, B, st) != cudaSuccess ||
        qw_batch_hc_norm_scatter(s->res_hc, NULL, NULL, w->layers[0].attn_hc.hc_norm, s->hc_xn, B, 0, eps, st) != cudaSuccess ||
        enqueue_batch_decode_layer_fast(e, 0, 0, 0, B, st) != 0) {
        rc0 = -1;
    }
    if (cudaStreamEndCapture(st, &g0) != cudaSuccess || rc0 != 0 || !g0) {
        if (g0) cudaGraphDestroy(g0);
        return -1;
    }
    if (cudaGraphInstantiate(&e->batch.graph_l0[B], g0, 0) != cudaSuccess) {
        cudaGraphDestroy(g0);
        e->batch.graph_l0[B] = NULL;
        return -1;
    }
    cudaGraphDestroy(g0);

    /* Split Graph 2 (L1..39): ple_fp8 H2D -> L1 PLE -> L1..39 -> final HC -> lm_head -> MTP KV. */
    cudaGraph_t g1 = NULL;
    if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        cudaGraphExecDestroy(e->batch.graph_l0[B]);
        e->batch.graph_l0[B] = NULL;
        return -1;
    }
    int rc1 = 0;
    if (cudaMemcpyAsync(s->ple_fp8, e->batch.h_ple_fp8,
                        (size_t)B * 2048u, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        qw_batch_ple_step_i8(
            s->ple_fp8, s->res_hc,
            w->ple.key_proj_i8.q, w->ple.key_proj_i8.scale,
            w->ple.value_proj_i8.q, w->ple.value_proj_i8.scale,
            w->ple.norm_key, w->ple.norm_query, w->ple.norm_conv, w->ple.conv1d,
            ple_conv_slots, e->batch.d_desc, NULL,
            s->ple_emb, s->ple_key, s->ple_query, s->ple_val, s->ple_gated, s->ple_norm_conv,
            1, B, eps, st) != cudaSuccess ||
        qw_batch_hc_norm_scatter(s->res_hc, NULL, NULL, w->layers[1].attn_hc.hc_norm, s->hc_xn, B, 0, eps, st) != cudaSuccess) {
        rc1 = -1;
    }

    int gdn_i = 1;
    int qsa_i = 0;
    for (int l = 1; l < QW_MAX_LAYERS && rc1 == 0; l++) {
        if (enqueue_batch_decode_layer_fast(e, l, gdn_i, qsa_i, B, st) != 0) {
            rc1 = -1;
            break;
        }
        if (w->layers[l].is_qsa) qsa_i++;
        else gdn_i++;
    }

    if (rc1 == 0) {
        if (qw_batch_hc_mix_from_xn_i8(
                s->hc_xn,
                w->final_hc.mix_down_i8.q, w->final_hc.mix_down_i8.scale,
                w->final_hc.mix_up_i8.q, w->final_hc.mix_up_i8.scale,
                NULL, NULL, s->cur, NULL, s->hc_lo, B, st) != cudaSuccess ||
            qw_batch_scatter_final_hidden(s->cur, final_hidden_slots, e->batch.d_desc, B, st) != cudaSuccess ||
            qw_batch_gemv_i8_to_f32(
                w->lm_head_i8.q, w->lm_head_i8.scale, s->cur, e->batch.logits_work,
                B, V, 2048, st) != cudaSuccess) {
            rc1 = -1;
        }
    }

    /* Keep MTP layer-10 KV + last_res_hc warm for ALL B sequences so B=2..4 -> B=1 MTP resume is instant! */
    if (rc1 == 0 && e->mtp.enabled) {
        const qw_mtp_weights *m = &w->mtp;
        const qw_layer_weights *mlw = &m->layer;
        const int mq = QW_NUM_QSA_LAYERS;
        uint16_t *mtp_tail_slots[QW_BATCH_MAX];
        int32_t *mtp_tp3_slots[QW_BATCH_MAX];
        for (int s_i = 0; s_i < QW_BATCH_MAX; s_i++) {
            mtp_tail_slots[s_i] = e->seq[s_i].qsa_tail[mq];
            mtp_tp3_slots[s_i] = e->seq[s_i].d_qsa_tail_pos3d + (size_t)mq * 3u;
        }
        if (qw_batch_gather_res_hc(last_res_hc_slots, e->batch.d_desc, e->batch.d_prev_res_hc, B, st) != cudaSuccess ||
            qw_batch_scatter_res_hc(s->res_hc, last_res_hc_slots, e->batch.d_desc, B, st) != cudaSuccess ||
            qw_mtp_prep_input_i8_fast(
                e->batch.d_embed, e->batch.d_prev_res_hc,
                m->pre_fc_norm_embed, m->pre_fc_norm_hidden,
                m->fc_embedding_i8.q, m->fc_embedding_i8.scale,
                m->fc_hidden_i8.q, m->fc_hidden_i8.scale,
                s->res_hc, s->ple_emb, s->ple_key, s->ple_val,
                B, eps, st) != cudaSuccess ||
            qw_batch_hc_mix_i8(
                s->res_hc, mlw->attn_hc.hc_norm,
                mlw->attn_hc.mix_down_i8.q, mlw->attn_hc.mix_down_i8.scale,
                mlw->attn_hc.mix_up_i8.q, mlw->attn_hc.mix_up_i8.scale,
                mlw->attn_hc.block_inject_i8.q, mlw->attn_hc.block_inject_i8.scale,
                s->cur, s->inject, s->hc_xn, s->hc_lo, B, eps, st) != cudaSuccess ||
            qw_batch_gemv4_i8(
                mlw->qsa.k_proj_i8.q, mlw->qsa.k_proj_i8.scale, s->k_raw, 512,
                mlw->qsa.v_proj_i8.q, mlw->qsa.v_proj_i8.scale, s->v_raw, 512,
                mlw->qsa.idx_qk_proj_i8.q, mlw->qsa.idx_qk_proj_i8.scale, s->idx_qk, 640,
                NULL, NULL, NULL, 0,
                s->cur, B, 2048, st) != cudaSuccess ||
            qw_batch_qsa_prep_all_i8(
                NULL, s->k_raw, s->v_raw, s->idx_qk,
                NULL, mlw->qsa.k_norm, NULL, mlw->qsa.idx_k_norm,
                e->batch.d_desc, 1, e->kv_i8.hot_blocks, eps, m->rope_theta,
                NULL, NULL,
                e->kv_i8.vram_kv[mq], e->kv_i8.host_kv_dev[mq], e->kv_i8.vram_slot[mq],
                NULL, mtp_tail_slots, mtp_tp3_slots,
                e->kv_i8.pooled_k_q[mq], e->kv_i8.pooled_k_s[mq],
                B, st) != cudaSuccess) {
            rc1 = -1;
        }
    }

    if (cudaStreamEndCapture(st, &g1) != cudaSuccess || rc1 != 0 || !g1) {
        if (g1) cudaGraphDestroy(g1);
        cudaGraphExecDestroy(e->batch.graph_l0[B]);
        e->batch.graph_l0[B] = NULL;
        return -1;
    }
    if (cudaGraphInstantiate(&e->batch.graph_l1_39[B], g1, 0) != cudaSuccess) {
        cudaGraphDestroy(g1);
        cudaGraphExecDestroy(e->batch.graph_l0[B]);
        e->batch.graph_l0[B] = NULL;
        e->batch.graph_l1_39[B] = NULL;
        return -1;
    }
    cudaGraphDestroy(g1);
    return 0;
}

int qw_batch_max(const qw_engine *e) {
    return e ? e->max_batch : 0;
}

int qw_batch_active_count(const qw_engine *e) {
    if (!e) return 0;
    return atomic_load_explicit(&e->batch_active_cnt, memory_order_relaxed);
}

int qw_batch_adopt_active(qw_engine *e) {
    if (!e || e->opt.kv_dtype != QW_KV_INT8 || e->max_batch <= 0) return -1;
    if (e->seq[0].active) return 0;
    if (ensure_gdn_bank0(e) != 0 || cudaStreamSynchronize(e->stream) != cudaSuccess) return -1;
    e->h2d_pending = 0;
    for (int i = 0; i < QW_PLE_STAGE_SLOTS; i++) e->h2d_stage_pending[i] = 0;

    sync_seq0_from_primary(e);
    e->seq[0].is_identity = 1;
    e->seq[0].active = 1;

    int n_blks = (e->seq[0].pos > 0) ? ((e->seq[0].pos + QW_KV_BLOCK_TOKENS - 1) / QW_KV_BLOCK_TOKENS) : 0;
    if (n_blks > 0) {
        qw_kv_paged_sync_identity_seq0(&e->kv_i8, 0, e->seq[0].pos);
        if (qw_kv_paged_upload_table(&e->kv_i8, 0, 0, n_blks, e->stream) != 0 ||
            cudaStreamSynchronize(e->stream) != cudaSuccess) {
            e->seq[0].active = 0;
            return -1;
        }
    }
    e->seq[0].blk_table_synced_blks = n_blks;
    e->batch_mode = 1;
    atomic_fetch_add_explicit(&e->batch_active_cnt, 1, memory_order_relaxed);
    return 0;
}

int qw_batch_alloc_seq(qw_engine *e) {
    if (!e || e->opt.kv_dtype != QW_KV_INT8 || e->max_batch <= 0) return -1;
    int sid = -1;
    for (int i = 0; i < e->max_batch; i++) {
        if (!e->seq[i].active) {
            sid = i;
            break;
        }
    }
    if (sid < 0) return -1;

    if (cudaStreamSynchronize(e->stream) != cudaSuccess) return -1;
    e->h2d_pending = 0;
    for (int i = 0; i < QW_PLE_STAGE_SLOTS; i++) e->h2d_stage_pending[i] = 0;

    if (sid == 0 && atomic_load_explicit(&e->batch_active_cnt, memory_order_relaxed) == 0 && load_pos(e) > 0) {
        if (qw_engine_reset(e) != 0) return -1;
    } else if (batch_reset_seq_gpu(e, sid) != 0) {
        return -1;
    }

    if (sid == 0) {
        store_pos(e, 0);
        e->rope_delta = 0;
        e->logits_valid = 0;
        e->mtp.kv_pos = 0;
        e->mtp.gdn_bank = 0;
        e->lookup_streak = 0;
        qw_prompt_lookup_reset(&e->lookup);
        qw_snapshot_pool_clear(&e->snapshots);
        qw_ple_init(&e->ple_host_state, e->w->cfg.eos_token_id);
        e->seq[0].is_identity = 1;
        e->seq[0].blk_table_synced_blks = 0;
    }

    e->seq[sid].active = 1;
    e->batch_mode = 1;
    atomic_fetch_add_explicit(&e->batch_active_cnt, 1, memory_order_relaxed);
    return sid;
}

int qw_batch_free_seq(qw_engine *e, int seq_id) {
    if (!e || seq_id < 0 || seq_id >= e->max_batch || !e->seq[seq_id].active) return -1;
    if (cudaStreamSynchronize(e->stream) != cudaSuccess) return -1;
    e->h2d_pending = 0;
    for (int i = 0; i < QW_PLE_STAGE_SLOTS; i++) e->h2d_stage_pending[i] = 0;

    qw_batch_seq *sq = &e->seq[seq_id];
    int n_blks = (sq->pos > 0) ? ((sq->pos + QW_KV_BLOCK_TOKENS - 1) / QW_KV_BLOCK_TOKENS) : 0;
    if (n_blks > 0) {
        qw_kv_paged_free_seq_blocks(&e->kv_i8, seq_id, n_blks);
    }
    sq->active = 0;
    sq->pos = 0;
    sq->rope_delta = 0;
    sq->has_vision = 0;
    sq->logits_valid = 0;
    sq->live_logits = sq->logits;
    sq->mtp_kv_pos = 0;
    sq->blk_table_synced_blks = 0;
    sq->rng_seeded = 0;

    int prev = atomic_fetch_sub_explicit(&e->batch_active_cnt, 1, memory_order_relaxed);
    int remain = (prev > 0) ? (prev - 1) : 0;

    if (seq_id == 0) {
        store_pos(e, 0);
        e->rope_delta = 0;
        e->has_vision = 0;
        e->logits_valid = 0;
        e->mtp.kv_pos = 0;
        e->mtp.gdn_bank = 0;
        e->lookup_streak = 0;
        qw_prompt_lookup_reset(&e->lookup);
        qw_snapshot_pool_clear(&e->snapshots);
        qw_ple_init(&e->ple_host_state, e->w->cfg.eos_token_id);
        sq->is_identity = 1;
    }

    if (remain == 0) {
        e->batch_mode = 0;
        int rrc = (e->radix.n_nodes == 0 && e->kv_i8.n_phys_used == 0)
            ? qw_kv_tiered_reset(&e->kv_i8, e->stream)
            : qw_kv_tiered_reset_scratch(&e->kv_i8, e->stream);
        if (rrc != 0 || cudaStreamSynchronize(e->stream) != cudaSuccess) {
            return -1;
        }
    }
    return 0;
}

int qw_batch_seq_pos(const qw_engine *e, int seq_id) {
    if (!e || seq_id < 0 || seq_id >= e->max_batch) return -1;
    if (!e->batch_mode && seq_id == 0) return load_pos(e);
    return e->seq[seq_id].active ? e->seq[seq_id].pos : -1;
}

int qw_batch_seq_rope_delta(const qw_engine *e, int seq_id) {
    if (!e || seq_id < 0 || seq_id >= e->max_batch) return 0;
    if (!e->batch_mode && seq_id == 0) return e->rope_delta;
    return e->seq[seq_id].active ? e->seq[seq_id].rope_delta : 0;
}

int qw_batch_seq_reset_presence(qw_engine *e, int seq_id) {
    if (!e || seq_id < 0 || seq_id >= e->max_batch) return -1;
    if (!e->batch_mode && seq_id == 0) return qw_reset_presence(e);
    if (!e->seq[seq_id].active) return -1;
    e->seq[seq_id].rng_seeded = 0;
    if (seq_id == 0) e->rng_seeded = 0;
    size_t v = (size_t)e->w->cfg.vocab_size;
    return (cudaMemsetAsync(e->seq[seq_id].d_presence, 0, v, e->stream) == cudaSuccess &&
            cudaMemsetAsync(e->seq[seq_id].d_tok_counts, 0, v * sizeof(uint16_t), e->stream) == cudaSuccess)
        ? 0 : -1;
}

int qw_batch_seq_logits(qw_engine *e, int seq_id, float *out, int n_vocab) {
    if (!e || !out || seq_id < 0 || seq_id >= e->max_batch || n_vocab <= 0 || n_vocab > e->w->cfg.vocab_size) {
        return -1;
    }
    if (!e->batch_mode && seq_id == 0) return qw_logits(e, out, n_vocab);
    if (!e->seq[seq_id].active || !e->seq[seq_id].logits_valid) return -1;
    const float *src = e->seq[seq_id].live_logits ? e->seq[seq_id].live_logits : e->seq[seq_id].logits;
    if (cudaMemcpyAsync(out, src, (size_t)n_vocab * sizeof(float),
                        cudaMemcpyDeviceToHost, e->stream) != cudaSuccess ||
        cudaStreamSynchronize(e->stream) != cudaSuccess) {
        return -1;
    }
    e->h2d_pending = 0;
    return 0;
}

int qw_batch_can_use_b1_fast(const qw_engine *e, int seq_id) {
    if (!e || seq_id != 0) return 0;
    if (!e->batch_mode) return 1;
    if (!e->seq[0].active) return 0;
    if (atomic_load_explicit(&e->batch_active_cnt, memory_order_relaxed) != 1) return 0;
    if (!e->seq[0].is_identity) return 0;
    if (e->mtp.enabled && e->seq[0].pos > 0 && e->seq[0].mtp_kv_pos != e->seq[0].pos - 1) return 0;
    int n_blks = (e->seq[0].pos > 0) ? ((e->seq[0].pos + QW_KV_BLOCK_TOKENS - 1) / QW_KV_BLOCK_TOKENS) : 0;
    if (n_blks > 0 && e->kv_i8.hot_blocks > 0 && e->kv_i8.phys_to_hot && e->kv_i8.blk_tables_host[0]) {
        int hot = e->kv_i8.hot_blocks;
        int first_hot = (n_blks > hot) ? (n_blks - hot) : 0;
        for (int lb = first_hot; lb < n_blks; lb++) {
            if (e->kv_i8.blk_tables_host[0][lb] != lb || e->kv_i8.phys_to_hot[lb] != (lb % hot)) {
                return 0;
            }
        }
    }
    return 1;
}

int qw_batch_release_to_b1_fast(qw_engine *e) {
    if (!e || !qw_batch_can_use_b1_fast(e, 0)) return -1;
    if (!e->batch_mode) return 0;
    if (cudaStreamSynchronize(e->stream) != cudaSuccess) return -1;
    e->h2d_pending = 0;
    for (int i = 0; i < QW_PLE_STAGE_SLOTS; i++) e->h2d_stage_pending[i] = 0;

    sync_primary_from_seq0(e);
    *e->h_rope_delta = e->rope_delta;
    if (cudaMemcpyAsync(e->d_rope_delta, e->h_rope_delta, sizeof(int),
                        cudaMemcpyHostToDevice, e->stream) != cudaSuccess ||
        cudaStreamSynchronize(e->stream) != cudaSuccess) {
        return -1;
    }
    qw_prompt_lookup_rebuild(&e->lookup, e->token_history, e->seq[0].pos);
    e->seq[0].active = 0;
    e->batch_mode = 0;
    atomic_store_explicit(&e->batch_active_cnt, 0, memory_order_relaxed);
    ensure_active_slot_unoccupied(e);
    return 0;
}

int qw_batch_promote_seq_to_b1_fast(qw_engine *e, int seq_id, int slot_id) {
    if (!e || seq_id < 0 || seq_id >= e->max_batch || slot_id < 0 || slot_id >= e->n_slots) {
        return -1;
    }
    if (!e->batch_mode) {
        return (seq_id == 0) ? 0 : -1;
    }
    if (atomic_load_explicit(&e->batch_active_cnt, memory_order_relaxed) != 1 || !e->seq[seq_id].active) {
        return -1;
    }
    if (seq_id == 0 && qw_batch_can_use_b1_fast(e, 0)) {
        return qw_batch_release_to_b1_fast(e);
    }
    if (e->opt.kv_dtype != QW_KV_INT8) return -1;

    qw_batch_seq *sq = &e->seq[seq_id];
    if (e->mtp.enabled && sq->pos > 0 && sq->mtp_kv_pos != sq->pos - 1) {
        return -1;
    }

    size_t V = (size_t)e->w->cfg.vocab_size;
    uint64_t saved_rng_state = sq->rng_state;
    uint64_t saved_rng_tag = sq->rng_seed_tag;
    int saved_rng_seeded = sq->rng_seeded;

    if (sq->pos <= 0) {
        if (cudaStreamSynchronize(e->stream) != cudaSuccess) return -1;
        e->h2d_pending = 0;
        for (int i = 0; i < QW_PLE_STAGE_SLOTS; i++) e->h2d_stage_pending[i] = 0;
        if (seq_id != 0 &&
            (cudaMemcpyAsync(e->d_presence, sq->d_presence, V, cudaMemcpyDeviceToDevice, e->stream) != cudaSuccess ||
             cudaMemcpyAsync(e->d_tok_counts, sq->d_tok_counts, V * sizeof(uint16_t), cudaMemcpyDeviceToDevice, e->stream) != cudaSuccess)) {
            return -1;
        }
        if (qw_batch_free_seq(e, seq_id) != 0) return -1;
        if (zero_recurrent_states(e) != 0) return -1;
        e->rng_state = saved_rng_state;
        e->rng_seed_tag = saved_rng_tag;
        e->rng_seeded = saved_rng_seeded;
        ensure_active_slot_unoccupied(e);
        return 0;
    }

    /* Non-destructive budget check before mutating any state. */
    size_t budget = atomic_load_explicit(&e->slot_ram_budget, memory_order_relaxed);
    int mtp_pos = e->mtp.enabled ? sq->mtp_kv_pos : 0;
    size_t base_need = qw_snapshot_blob_bytes()
                     + qw_kv_snapshot_bytes_needed(sq->pos, mtp_pos, e->kv_i8.num_layers)
                     + (size_t)sq->pos * sizeof(int32_t);
    if (budget == 0 || sq->pos > e->slot_max_tokens || base_need > budget) {
        return -1;
    }

    /* Preserve d_presence & d_tok_counts safely across qw_slot_switch (which clears both). */
    uint8_t *pres_backup = (seq_id != 0) ? sq->d_presence : e->seq[1].d_presence;
    uint16_t *cnt_backup = (seq_id != 0) ? sq->d_tok_counts : e->seq[1].d_tok_counts;
    if (seq_id == 0) {
        if (!pres_backup || !cnt_backup) return -1;
        if (cudaMemcpyAsync(pres_backup, e->d_presence, V, cudaMemcpyDeviceToDevice, e->stream) != cudaSuccess ||
            cudaMemcpyAsync(cnt_backup, e->d_tok_counts, V * sizeof(uint16_t), cudaMemcpyDeviceToDevice, e->stream) != cudaSuccess) {
            return -1;
        }
    }

    if (qw_batch_save_to_slot(e, seq_id, slot_id) != 0 || !e->slots[slot_id].occupied) {
        return -1;
    }
    if (qw_batch_free_seq(e, seq_id) != 0) {
        return -1;
    }
    if (qw_slot_switch(e, slot_id) != 0) {
        return -1;
    }
    if (cudaMemcpyAsync(e->d_presence, pres_backup, V, cudaMemcpyDeviceToDevice, e->stream) != cudaSuccess ||
        cudaMemcpyAsync(e->d_tok_counts, cnt_backup, V * sizeof(uint16_t), cudaMemcpyDeviceToDevice, e->stream) != cudaSuccess ||
        cudaStreamSynchronize(e->stream) != cudaSuccess) {
        return -1;
    }
    e->rng_state = saved_rng_state;
    e->rng_seed_tag = saved_rng_tag;
    e->rng_seeded = saved_rng_seeded;
    e->h2d_pending = 0;
    return 0;
}

int qw_batch_load_slot(qw_engine *e, int seq_id, int slot_id, int max_pos) {
    if (!e || seq_id < 0 || seq_id >= e->max_batch || !e->seq[seq_id].active ||
        slot_id < 0 || slot_id >= e->n_slots || max_pos < 0) {
        return -1;
    }
    qw_batch_seq *sq = &e->seq[seq_id];
    if (sq->pos != 0) return -1;

    qw_parked_slot *s = &e->slots[slot_id];
    if (!s->occupied || s->pos <= 0 || max_pos == 0) {
        return 0;
    }

    const qw_snapshot *snap_src = NULL;
    int target_pos = 0;
    if (max_pos >= s->pos && s->active_state.pos == s->pos &&
        (!e->mtp.enabled || s->active_state.has_mtp) &&
        (max_pos > s->pos || s->active_state.has_final_hidden)) {
        snap_src = &s->active_state;
        target_pos = s->pos;
    } else {
        int idx = qw_snapshot_find_valid_le(&s->snapshots, max_pos, e->mtp.enabled, 1);
        if (idx < 0) return 0;
        snap_src = &s->snapshots.items[idx];
        target_pos = snap_src->pos;
    }
    if (target_pos <= 0 || target_pos > e->max_context) return 0;

    int target_mtp = (e->mtp.enabled && target_pos > 0) ? (target_pos - 1) : 0;
    size_t stage_bytes = e->snapshots.stage ? qw_snapshot_blob_bytes() : 0;
    int32_t pinned[QW_MAX_BATCH * 4];
    int n_pinned = batch_collect_pinned_blks(e, seq_id, pinned, QW_MAX_BATCH * 4);
    int pref_id = (seq_id == 0 && sq->is_identity);

    if (cudaStreamSynchronize(e->stream) != cudaSuccess) return -1;
    e->h2d_pending = 0;

    if (qw_kv_snapshot_restore_paged(
            &e->kv_i8, &s->kv_snap, target_pos, target_mtp,
            seq_id, pref_id, pinned, n_pinned, sq->qsa_tail,
            e->snapshots.stage, stage_bytes,
            e->sc.branch_pool, e->sc.branch_pool_bytes, e->stream) != 0) {
        return -1;
    }

    int has_fh = 0;
    int has_mtp = 0;
    if (qw_snapshot_item_restore_mrope(
            snap_src, e->snapshots.stage,
            &sq->rope_delta, sq->d_qsa_tail_pos3d, &sq->ple_host_state,
            sq->final_hidden, &has_fh,
            e->mtp.enabled ? sq->last_res_hc : NULL,
            e->mtp.enabled ? sq->qsa_tail[QW_NUM_QSA_LAYERS] : NULL,
            &has_mtp,
            sq->ple_conv_state, sq->gdn_states, sq->gdn_conv_states, sq->qsa_tail, e->stream) != 0) {
        int n_blks = (target_pos + QW_KV_BLOCK_TOKENS - 1) / QW_KV_BLOCK_TOKENS;
        qw_kv_paged_free_seq_blocks(&e->kv_i8, seq_id, n_blks);
        return -1;
    }
    (void)has_mtp;

    sq->logits_valid = 0;
    if (has_fh) {
        if (qw_gemv_i8_to_f32_fast(
                e->w->lm_head_i8.q, e->w->lm_head_i8.scale, sq->final_hidden, sq->logits,
                e->w->cfg.vocab_size, 2048, e->stream) != cudaSuccess) {
            int n_blks = (target_pos + QW_KV_BLOCK_TOKENS - 1) / QW_KV_BLOCK_TOKENS;
            qw_kv_paged_free_seq_blocks(&e->kv_i8, seq_id, n_blks);
            return -1;
        }
        sq->live_logits = sq->logits;
        sq->logits_valid = 1;
    }
    if (cudaMemsetAsync(sq->d_presence, 0, (size_t)e->w->cfg.vocab_size, e->stream) != cudaSuccess ||
        cudaMemsetAsync(sq->d_tok_counts, 0, (size_t)e->w->cfg.vocab_size * sizeof(uint16_t), e->stream) != cudaSuccess ||
        cudaStreamSynchronize(e->stream) != cudaSuccess) {
        int n_blks = (target_pos + QW_KV_BLOCK_TOKENS - 1) / QW_KV_BLOCK_TOKENS;
        qw_kv_paged_free_seq_blocks(&e->kv_i8, seq_id, n_blks);
        return -1;
    }
    for (int i = 0; i < QW_PLE_STAGE_SLOTS; i++) e->h2d_stage_pending[i] = 0;

    int n_blks = (target_pos + QW_KV_BLOCK_TOKENS - 1) / QW_KV_BLOCK_TOKENS;
    memcpy(sq->token_history, s->token_history, (size_t)target_pos * sizeof(int32_t));
    sq->pos = target_pos;
    sq->has_vision = (sq->rope_delta != 0) ? 1 : 0;
    sq->mtp_kv_pos = target_mtp;
    sq->blk_table_synced_blks = n_blks;
    sq->rng_seeded = 0;
    if (seq_id == 0) {
        e->mtp.gdn_bank = 0;
        sq->is_identity = 1;
        for (int lb = 0; lb < n_blks; lb++) {
            int32_t pb = e->kv_i8.blk_tables_host[0][lb];
            if (pb != lb || (e->kv_i8.phys_to_hot[pb] >= 0 && e->kv_i8.phys_to_hot[pb] != (lb % e->kv_i8.hot_blocks))) {
                sq->is_identity = 0;
                break;
            }
        }
        sync_primary_from_seq0(e);
        qw_prompt_lookup_rebuild(&e->lookup, e->token_history, target_pos);
        e->lookup_streak = 0;
    }
    s->lru_stamp = ++e->slot_lru_clock;
    return target_pos;
}

int qw_batch_save_to_slot(qw_engine *e, int seq_id, int slot_id) {
    if (!e || seq_id < 0 || seq_id >= e->max_batch || !e->seq[seq_id].active ||
        slot_id < 0 || slot_id >= e->n_slots || e->opt.kv_dtype != QW_KV_INT8) {
        return -1;
    }
    qw_batch_seq *sq = &e->seq[seq_id];
    qw_parked_slot *dst = &e->slots[slot_id];

    if (seq_id == 0 && ensure_gdn_bank0(e) != 0) return -1;
    if (cudaStreamSynchronize(e->stream) != cudaSuccess) return -1;
    e->h2d_pending = 0;

    if (sq->pos <= 0) {
        parked_slot_clear(dst, 1);
        slot_recompute_ram(e);
        return 0;
    }

    size_t budget = atomic_load_explicit(&e->slot_ram_budget, memory_order_relaxed);
    int mtp_pos = e->mtp.enabled ? sq->mtp_kv_pos : 0;
    size_t base_need = qw_snapshot_blob_bytes()
                     + qw_kv_snapshot_bytes_needed(sq->pos, mtp_pos, e->kv_i8.num_layers)
                     + (size_t)sq->pos * sizeof(int32_t);
    if (budget == 0 || sq->pos > e->slot_max_tokens || base_need > budget) {
        parked_slot_clear(dst, 1);
        slot_recompute_ram(e);
        return 0;
    }

    slot_enforce_ram_budget(e, base_need, slot_id, -1);

    size_t stage_bytes = e->snapshots.stage ? qw_snapshot_blob_bytes() : 0;
    const uint16_t *d_fh = sq->logits_valid ? sq->final_hidden : NULL;
    const uint16_t *d_mr = e->mtp.enabled ? sq->last_res_hc : NULL;
    const uint16_t *d_mt = e->mtp.enabled ? sq->qsa_tail[QW_NUM_QSA_LAYERS] : NULL;

    if (parked_slot_ensure_tokens(dst, sq->pos) != 0 ||
        qw_snapshot_item_save_mrope(
            &dst->active_state, e->snapshots.stage, sq->pos, sq->rope_delta,
            sq->d_qsa_tail_pos3d, &sq->ple_host_state, d_fh, d_mr, d_mt,
            sq->ple_conv_state, sq->gdn_states, sq->gdn_conv_states, sq->qsa_tail, e->stream) != 0 ||
        qw_kv_snapshot_save_paged(
            &e->kv_i8, sq->pos, mtp_pos,
            e->kv_i8.blk_tables_host[seq_id], e->kv_i8.blk_tables_dev[seq_id], sq->qsa_tail,
            &dst->kv_snap, e->snapshots.stage, stage_bytes,
            e->sc.branch_pool, e->sc.branch_pool_bytes, e->stream) != 0) {
        parked_slot_clear(dst, 1);
        slot_recompute_ram(e);
        return -1;
    }

    memcpy(dst->token_history, sq->token_history, (size_t)sq->pos * sizeof(int32_t));
    qw_snapshot_pool_release_mem(&dst->snapshots);
    if (seq_id == 0 && qw_snapshot_pool_count(&e->snapshots) > 0) {
        qw_snapshot_evict_after(&e->snapshots, sq->pos);
        qw_snapshot_pool_swap(&e->snapshots, &dst->snapshots);
        size_t remain = (budget > base_need) ? (budget - base_need) : 0;
        qw_snapshot_pool_trim_to_budget(&dst->snapshots, remain);
    }
    dst->pos = sq->pos;
    dst->occupied = 1;
    dst->lru_stamp = ++e->slot_lru_clock;
    slot_recompute_ram(e);
    return 0;
}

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
) {
    if (!e || seq_id < 0 || seq_id >= e->max_batch || !e->seq[seq_id].active) return -1;
    if ((n > 0 && !tokens) || n < 0 || n_vis_tokens < 0) return -1;
    if (n_vis_tokens > 0 && !vis_embeds) return -1;
    if (cancel_flag && *cancel_flag) return QW_ERR_CANCELLED;

    qw_batch_seq *sq = &e->seq[seq_id];
    if (n == 0) {
        if (update_rope_delta) {
            sq->rope_delta = next_rope_delta;
            if (seq_id == 0) e->rope_delta = next_rope_delta;
        }
        return 0;
    }
    if (n > e->max_context - sq->pos) return -1;

    const int img_tok_id = e->w->vision.loaded ? e->w->vision.cfg.image_token_id : 248056;
    if (vis_embeds != NULL) {
        int img_cnt = 0;
        for (int i = 0; i < n; i++) {
            if (tokens[i] < 0 || tokens[i] >= e->w->cfg.vocab_size) return -1;
            if (tokens[i] == img_tok_id) img_cnt++;
        }
        if (img_cnt != n_vis_tokens) return -1;
    }

    int vis_cursor = 0;
    int done = 0;
    int cur_slot = e->batch_pf_slot & 1;

    if (e->ple_async != NULL && n >= 64) {
        int first_chunk = (n > QW_PREFILL_CHUNK) ? QW_PREFILL_CHUNK : n;
        int next_submitted = 0;
        int next_off = 0;
        int next_chunk = 0;
        int chunk_in_flight = 0;

        if (e->h2d_stage_pending[cur_slot]) {
            if (cudaEventSynchronize(e->h2d_stage_done[cur_slot]) != cudaSuccess) return -1;
            e->h2d_stage_pending[cur_slot] = 0;
        }
        if (cur_slot == 0 && e->h2d_pending) {
            if (cudaEventSynchronize(e->h2d_done) != cudaSuccess) return -1;
            e->h2d_pending = 0;
        }
        qw_ple_stage_req req;
        memset(&req, 0, sizeof(req));
        req.tokens = tokens;
        req.n_tokens = first_chunk;
        req.ple_state_in = sq->ple_host_state;
        req.vis_embeds = vis_embeds;
        req.n_vis_avail = n_vis_tokens;
        req.vis_cursor_in = 0;
        req.img_tok_id = img_tok_id;
        req.pos3d = pos3d;
        if (qw_ple_async_submit(e->ple_async, cur_slot, &req) != 0) return -1;
        next_submitted = 1;
        next_off = 0;
        next_chunk = first_chunk;

        while (done < n) {
            if (cancel_flag != NULL) {
                if (chunk_in_flight) {
                    if (cudaEventSynchronize(e->chunk_done) != cudaSuccess) {
                        qw_ple_async_drain(e->ple_async);
                        return -1;
                    }
                    chunk_in_flight = 0;
                }
                if (*cancel_flag) {
                    qw_ple_async_drain(e->ple_async);
                    return QW_ERR_CANCELLED;
                }
            }

            int chunk = (next_submitted && next_off == done)
                ? next_chunk
                : (((n - done) > QW_PREFILL_CHUNK) ? QW_PREFILL_CHUNK : (n - done));
            int is_last = (done + chunk == n);
            const qw_ple_stage_buf *sbuf = qw_ple_async_wait(e->ple_async, cur_slot);
            next_submitted = 0;
            if (!sbuf || sbuf->status != 0) {
                qw_ple_async_drain(e->ple_async);
                return -1;
            }

            int after_done = done + chunk;
            int nxt_slot = cur_slot ^ 1;
            if (after_done < n) {
                int nc = ((n - after_done) > QW_PREFILL_CHUNK) ? QW_PREFILL_CHUNK : (n - after_done);
                if (e->h2d_stage_pending[nxt_slot]) {
                    if (cudaEventSynchronize(e->h2d_stage_done[nxt_slot]) != cudaSuccess) {
                        qw_ple_async_drain(e->ple_async);
                        return -1;
                    }
                    e->h2d_stage_pending[nxt_slot] = 0;
                }
                if (nxt_slot == 0 && e->h2d_pending) {
                    if (cudaEventSynchronize(e->h2d_done) != cudaSuccess) {
                        qw_ple_async_drain(e->ple_async);
                        return -1;
                    }
                    e->h2d_pending = 0;
                }
                qw_ple_stage_req nreq;
                memset(&nreq, 0, sizeof(nreq));
                nreq.tokens = tokens + after_done;
                nreq.n_tokens = nc;
                nreq.ple_state_in = sbuf->ple_state_out;
                nreq.vis_embeds = vis_embeds;
                nreq.n_vis_avail = n_vis_tokens;
                nreq.vis_cursor_in = sbuf->vis_cursor_out;
                nreq.img_tok_id = img_tok_id;
                nreq.pos3d = pos3d ? (pos3d + (size_t)after_done * 3u) : NULL;
                if (qw_ple_async_submit(e->ple_async, nxt_slot, &nreq) != 0) {
                    qw_ple_async_drain(e->ple_async);
                    return -1;
                }
                next_submitted = 1;
                next_off = after_done;
                next_chunk = nc;
            }

            if (step_chunk_staged_ex(e, seq_id, 1, tokens + done, sbuf, cur_slot, NULL, 0, &vis_cursor, NULL,
                                     chunk, is_last ? compute_logits : 0) != 0) {
                qw_ple_async_drain(e->ple_async);
                return -1;
            }
            if (cancel_flag != NULL && after_done < n) {
                if (cudaEventRecord(e->chunk_done, e->stream) != cudaSuccess) {
                    qw_ple_async_drain(e->ple_async);
                    return -1;
                }
                chunk_in_flight = 1;
            }
            done = after_done;
            cur_slot = nxt_slot;
        }
        qw_ple_async_drain(e->ple_async);
    } else {
        while (done < n) {
            if (cancel_flag && *cancel_flag) return QW_ERR_CANCELLED;
            int rem = n - done;
            int chunk = (rem > QW_PREFILL_CHUNK) ? QW_PREFILL_CHUNK : rem;
            int is_last = (done + chunk == n);
            const int32_t *pos_chunk = pos3d ? (pos3d + (size_t)done * 3u) : NULL;
            if (step_chunk_staged_ex(e, seq_id, 1, tokens + done, NULL, cur_slot, vis_embeds, n_vis_tokens, &vis_cursor,
                                     pos_chunk, chunk, is_last ? compute_logits : 0) != 0) {
                return -1;
            }
            done += chunk;
            cur_slot ^= 1;
        }
    }
    e->batch_pf_slot = cur_slot;

    if (update_rope_delta) {
        sq->rope_delta = next_rope_delta;
        if (seq_id == 0) e->rope_delta = next_rope_delta;
    }
    if (n_vis_tokens > 0 || (update_rope_delta && next_rope_delta != 0)) {
        sq->has_vision = 1;
        if (seq_id == 0) e->has_vision = 1;
    }
    if (compute_logits && !sq->has_vision && sq->rope_delta == 0 && sq->pos >= QW_RADIX_MIN_TOKENS) {
        (void)radix_insert_seq(e, seq_id, 1);
    }
    return 0;
}

int qw_batch_prefill_chunk(
    qw_engine *e,
    int seq_id,
    const int32_t *tokens,
    int n,
    int compute_logits,
    const volatile int *cancel_flag
) {
    return qw_batch_prefill_multimodal_chunk(e, seq_id, tokens, n, NULL, 0, NULL, 0, 0, compute_logits, cancel_flag);
}

int qw_batch_sample_seq_cached(
    qw_engine *e,
    int seq_id,
    const qw_sampling *s,
    const uint32_t *allowed_mask,
    uint64_t mask_id,
    int32_t *out_token
) {
    if (!e || !out_token || seq_id < 0 || seq_id >= e->max_batch) return -1;
    if (!e->batch_mode && seq_id == 0) {
        return qw_sample_masked_cached(e, s, allowed_mask, mask_id, out_token);
    }
    qw_batch_seq *sq = &e->seq[seq_id];
    if (!sq->active || !sq->logits_valid) return -1;

    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    float min_p = 0.0f;
    float presence_penalty = 0.0f;
    uint64_t seed = 0;
    if (s) {
        temperature = s->temperature;
        top_p = s->top_p;
        top_k = s->top_k;
        min_p = s->min_p;
        presence_penalty = s->presence_penalty;
        seed = s->seed;
    }

    if (!sq->rng_seeded || (seed != 0 && seed != sq->rng_seed_tag)) {
        sq->rng_state = (seed != 0) ? seed : default_entropy_seed(sq);
        sq->rng_seed_tag = seed;
        sq->rng_seeded = 1;
    }
    uint64_t r = splitmix64_next(&sq->rng_state);
    float rand_u = (float)((r >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
    const float *src_logits = sq->live_logits ? sq->live_logits : sq->logits;

    cudaError_t serr;
    if (allowed_mask != NULL) {
        unsigned int used_slots = 0u;
        int merr = 0;
        const uint32_t *d_mask = stage_allowed_mask_cached(
            e, allowed_mask, mask_id, seq_id, &used_slots, e->stream, &merr);
        if (merr != 0) return -1;
        serr = qw_sample_masked_gpu(
            src_logits,
            (presence_penalty != 0.0f) ? sq->d_presence : NULL,
            d_mask,
            e->w->cfg.vocab_size,
            temperature, top_p, top_k, min_p, presence_penalty, rand_u,
            &e->sample_sc, out_token, e->stream);
    } else {
        serr = qw_sample_gpu(
            src_logits,
            (presence_penalty != 0.0f) ? sq->d_presence : NULL,
            e->w->cfg.vocab_size,
            temperature, top_p, top_k, min_p, presence_penalty, rand_u,
            &e->sample_sc, out_token, e->stream);
    }
    if (serr != cudaSuccess) return -1;
    e->h2d_pending = 0;

    if (*out_token >= 0 && *out_token < e->w->cfg.vocab_size) {
        if (cudaMemsetAsync(sq->d_presence + *out_token, 1, 1u, e->stream) != cudaSuccess ||
            qw_inc_tok_count_gpu(sq->d_tok_counts, *out_token, e->w->cfg.vocab_size, e->stream) != cudaSuccess) {
            return -1;
        }
    }
    if (seq_id == 0) {
        e->rng_state = sq->rng_state;
        e->rng_seed_tag = sq->rng_seed_tag;
        e->rng_seeded = sq->rng_seeded;
    }
    return 0;
}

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
) {
    if (!e || !out_token || seq_id < 0 || seq_id >= e->max_batch) return -1;
    if (!e->batch_mode && seq_id == 0) {
        return qw_sample_ext_cached(e, s, ext, allowed_mask, mask_id, top_logprobs, out_token, out_lp);
    }
    qw_batch_seq *sq = &e->seq[seq_id];
    if (!sq->active || !sq->logits_valid) return -1;

    int ext_active = (ext != NULL) &&
        ((isfinite(ext->frequency_penalty) && ext->frequency_penalty != 0.0f) ||
         (isfinite(ext->repetition_penalty) && ext->repetition_penalty > 0.0f && ext->repetition_penalty != 1.0f) ||
         ext->n_bias > 0);
    if (!ext_active && out_lp == NULL && (ext == NULL || ext->n_bias == 0)) {
        return qw_batch_sample_seq_cached(e, seq_id, s, allowed_mask, mask_id, out_token);
    }

    const float *src_logits = sq->live_logits ? sq->live_logits : sq->logits;
    int rc = sample_ext_impl(
        e, src_logits, sq->d_presence, sq->d_tok_counts,
        &sq->rng_state, &sq->rng_seed_tag, &sq->rng_seeded, sq, seq_id,
        s, ext, allowed_mask, mask_id, top_logprobs, out_token, out_lp);
    if (rc == 0 && seq_id == 0) {
        e->rng_state = sq->rng_state;
        e->rng_seed_tag = sq->rng_seed_tag;
        e->rng_seeded = sq->rng_seeded;
    }
    return rc;
}

int qw_batch_sample_seq(
    qw_engine *e,
    int seq_id,
    const qw_sampling *s,
    const uint32_t *allowed_mask,
    int32_t *out_token
) {
    return qw_batch_sample_seq_cached(e, seq_id, s, allowed_mask, 0ULL, out_token);
}

int qw_batch_force_tokens(
    qw_engine *e,
    int seq_id,
    const int32_t *tokens,
    int n_tokens
) {
    if (!e || !tokens || n_tokens <= 0 || seq_id < 0 || seq_id >= e->max_batch) return -1;
    if (!e->batch_mode && seq_id == 0) {
        return prefill_internal_cancellable(e, tokens, n_tokens, 0, NULL);
    }
    if (!e->seq[seq_id].active) return -1;
    return qw_batch_prefill_chunk(e, seq_id, tokens, n_tokens, 1, NULL);
}

int qw_batch_decode_step_cached(
    qw_engine *e,
    const qw_batch_step_item *items,
    const uint64_t *mask_ids,
    int n_items,
    int32_t *out_tokens
) {
    if (!e || !items || !out_tokens || n_items < 1 || n_items > e->max_batch || e->max_batch <= 1) {
        return -1;
    }
    const qw_weights *w = e->w;
    const int V = w->cfg.vocab_size;
    cudaStream_t st = e->stream;

    /* 1. Validate all items & ensure unique active seq_ids before mutating any state. */
    unsigned int seen_mask = 0u;
    for (int b = 0; b < n_items; b++) {
        int sid = items[b].seq_id;
        if (sid < 0 || sid >= e->max_batch || !e->seq[sid].active) return -1;
        if (seen_mask & (1u << (unsigned)sid)) return -1;
        seen_mask |= (1u << (unsigned)sid);
        if (items[b].token < 0 || items[b].token >= V) return -1;
        if (e->seq[sid].pos >= e->max_context) return -1;
    }

    if (e->h2d_pending) {
        if (cudaEventSynchronize(e->h2d_done) != cudaSuccess) return -1;
        e->h2d_pending = 0;
    }

    /* 2. Defensive CoW on any shared partial trunk or MTP tail block, then allocate newly crossed KV blocks. */
    int32_t pinned[QW_MAX_BATCH * 4 + QW_MAX_BATCH * 3];
    int n_pinned = batch_collect_pinned_blks(e, -1, pinned, QW_MAX_BATCH * 4);
    for (int b = 0; b < n_items; b++) {
        int sid = items[b].seq_id;
        qw_batch_seq *sq = &e->seq[sid];
        int lb = sq->pos >> 2;
        if ((sq->pos & 3) != 0) {
            int32_t cur_pb = e->kv_i8.blk_tables_host[sid][lb];
            if (cur_pb >= 0 && e->kv_i8.phys_refcnt[cur_pb] > 1u) {
                if (qw_kv_paged_cow_block(&e->kv_i8, sid, lb, pinned, n_pinned, st) != 0) {
                    return -1;
                }
                if (sid == 0) sq->is_identity = 0;
                if (n_pinned < (int)(sizeof(pinned) / sizeof(pinned[0]))) {
                    pinned[n_pinned++] = e->kv_i8.blk_tables_host[sid][lb];
                }
            }
        } else if (e->mtp.enabled && sq->pos > 0) {
            int mtp_lb = (sq->pos - 1) >> 2;
            int32_t mpb = e->kv_i8.blk_tables_host[sid][mtp_lb];
            if (mpb >= 0 && e->kv_i8.phys_refcnt[mpb] > 1u) {
                if (qw_kv_paged_cow_block(&e->kv_i8, sid, mtp_lb, pinned, n_pinned, st) != 0) {
                    return -1;
                }
                if (sid == 0) sq->is_identity = 0;
                if (n_pinned < (int)(sizeof(pinned) / sizeof(pinned[0]))) {
                    pinned[n_pinned++] = e->kv_i8.blk_tables_host[sid][mtp_lb];
                }
            }
        }
    }

    int ops_sid[QW_MAX_BATCH];
    int ops_lb[QW_MAX_BATCH];
    int32_t ops_pb[QW_MAX_BATCH];
    int32_t ops_slot[QW_MAX_BATCH];
    int32_t ops_evict[QW_MAX_BATCH];
    int n_ops = 0;
    int upload_lb[QW_MAX_BATCH];
    int saved_seq0_id = e->seq[0].is_identity;

    for (int b = 0; b < n_items; b++) {
        int sid = items[b].seq_id;
        qw_batch_seq *sq = &e->seq[sid];
        int lb = sq->pos >> 2;
        upload_lb[b] = -1;
        int32_t pb = -1, slot = -1, evict = -1;
        int was_new = 0;
        int pref_id = (sid == 0 && sq->is_identity);
        if (qw_kv_paged_alloc_one(&e->kv_i8, sid, lb, pref_id, pinned, n_pinned,
                                  &pb, &slot, &evict, &was_new) != 0) {
            /* Roll back any newly allocated blocks in reverse order to leave host pool intact. */
            for (int r = n_ops - 1; r >= 0; r--) {
                qw_kv_paged_rollback_one(&e->kv_i8, ops_sid[r], ops_lb[r], ops_pb[r], ops_slot[r], ops_evict[r]);
            }
            e->seq[0].is_identity = saved_seq0_id;
            return -1;
        }
        if (was_new) {
            if (n_pinned < (int)(sizeof(pinned) / sizeof(pinned[0]))) pinned[n_pinned++] = pb;
            ops_sid[n_ops] = sid;
            ops_lb[n_ops] = lb;
            ops_pb[n_ops] = pb;
            ops_slot[n_ops] = slot;
            ops_evict[n_ops] = evict;
            n_ops++;
            if (sid == 0 && sq->is_identity) {
                if (pb != lb || (slot >= 0 && slot != (lb % e->kv_i8.hot_blocks))) {
                    sq->is_identity = 0;
                }
            }
        }
        if (sq->blk_table_synced_blks <= lb) {
            upload_lb[b] = lb;
        }
    }

    if (n_ops > 0) {
        if (qw_kv_paged_apply_slot_ops(&e->kv_i8, ops_pb, ops_slot, ops_evict, n_ops, st) != 0) {
            return -1;
        }
    }
    for (int b = 0; b < n_items; b++) {
        if (upload_lb[b] >= 0) {
            int sid = items[b].seq_id;
            qw_batch_seq *sq = &e->seq[sid];
            if (qw_kv_paged_upload_table(&e->kv_i8, sid, sq->blk_table_synced_blks, upload_lb[b] + 1, st) != 0) {
                return -1;
            }
            sq->blk_table_synced_blks = upload_lb[b] + 1;
        }
    }

    /* 3. Capture split B-seq CUDA graphs on first use for this batch size B in 1..4. */
    if ((!e->batch.graph_l0[n_items] || !e->batch.graph_l1_39[n_items]) &&
        capture_batch_decode_graph(e, n_items) != 0) {
        return -1;
    }

    /* Materialize lazy logits ONLY for any active seq NOT in this step before logits_work is overwritten! */
    for (int sid = 0; sid < e->max_batch; sid++) {
        if (e->seq[sid].active && !(seen_mask & (1u << (unsigned)sid)) &&
            e->seq[sid].logits_valid && e->seq[sid].live_logits != e->seq[sid].logits) {
            if (cudaMemcpyAsync(e->seq[sid].logits, e->seq[sid].live_logits,
                                (size_t)V * sizeof(float), cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                return -1;
            }
            e->seq[sid].live_logits = e->seq[sid].logits;
        }
    }

    /* 4. Stage per-seq embeds, ~112B step descriptor, and validate PLE row indices before launching L0. */
    qw_ple_state next_ple[QW_MAX_BATCH];
    int64_t ple_rows[QW_MAX_BATCH * QW_PLE_HEADS];
    memset(e->batch.h_desc, 0, sizeof(*e->batch.h_desc));
    e->batch.h_desc->B = n_items;

    for (int b = 0; b < n_items; b++) {
        int sid = items[b].seq_id;
        qw_batch_seq *sq = &e->seq[sid];
        int32_t tok = items[b].token;

        e->batch.h_desc->seq_slot[b] = sid;
        e->batch.h_desc->pos[b] = sq->pos;
        e->batch.h_desc->rope_delta[b] = sq->rope_delta;
        e->batch.h_desc->mtp_pos[b] = (sq->pos > 0) ? (sq->pos - 1) : -1;
        e->batch.h_desc->blk_table[b] = e->kv_i8.blk_tables_dev[sid];

        memcpy(e->batch.h_embed + (size_t)b * 2048u,
               w->host_embed_tokens + (size_t)tok * 2048u,
               2048u * sizeof(uint16_t));
        next_ple[b] = sq->ple_host_state;
        qw_ple_hash_tokens(
            &next_ple[b], &tok, 1,
            w->ple_multipliers, w->ple_head_vocab_sizes, w->ple_head_offsets,
            ple_rows + (size_t)b * QW_PLE_HEADS);
        for (int h = 0; h < QW_PLE_HEADS; h++) {
            int64_t r = ple_rows[(size_t)b * QW_PLE_HEADS + (size_t)h];
            if (r < 0 || r >= w->ple_table_rows) return -1;
        }
    }

    /* 5. Launch split L0 graph immediately so host PLE gather overlaps behind GPU Layer 0! */
    if (cudaGraphLaunch(e->batch.graph_l0[n_items], st) != cudaSuccess) {
        cudaStreamSynchronize(st);
        return -1;
    }

    if (qw_ple_gather_fp8(w->host_ple_table, w->ple_table_rows, ple_rows, n_items, e->batch.h_ple_fp8) != 0) {
        cudaStreamSynchronize(st);
        return -1;
    }

    if (cudaGraphLaunch(e->batch.graph_l1_39[n_items], st) != cudaSuccess) {
        cudaStreamSynchronize(st);
        return -1;
    }

    /* 6. Single-sync batched multi-sequence sampling (zero redundant 1 MB*B logits D2D copies, cached masks!). */
    uint8_t *pres_ptrs[QW_MAX_BATCH];
    const uint32_t *mask_ptrs[QW_MAX_BATCH];
    qw_sample_batch_params sparams[QW_MAX_BATCH];
    unsigned int used_mask_slots = 0u;
    int any_sampled = 0;

    for (int b = 0; b < n_items; b++) {
        int sid = items[b].seq_id;
        qw_batch_seq *sq = &e->seq[sid];
        const qw_sampling *sp = &items[b].sampling;
        sparams[b].temperature = sp->temperature;
        sparams[b].top_p = sp->top_p;
        sparams[b].top_k = sp->top_k;
        sparams[b].min_p = sp->min_p;
        sparams[b].presence_penalty = sp->presence_penalty;
        sparams[b].skip = (items[b].skip_sample != 0) ? 1 : 0;

        if (!sparams[b].skip) {
            any_sampled = 1;
            if (!sq->rng_seeded || (sp->seed != 0 && sp->seed != sq->rng_seed_tag)) {
                sq->rng_state = (sp->seed != 0) ? sp->seed : default_entropy_seed(sq);
                sq->rng_seed_tag = sp->seed;
                sq->rng_seeded = 1;
            }
            uint64_t r = splitmix64_next(&sq->rng_state);
            sparams[b].rand_u = (float)((r >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
            pres_ptrs[b] = sq->d_presence;
            if (items[b].allowed_mask != NULL) {
                uint64_t mid = mask_ids ? mask_ids[b] : 0ULL;
                const uint32_t *reused = NULL;
                if (mid == 0ULL) {
                    for (int j = 0; j < b; j++) {
                        if (!sparams[j].skip && items[j].allowed_mask == items[b].allowed_mask && mask_ptrs[j] != NULL) {
                            reused = mask_ptrs[j];
                            break;
                        }
                    }
                }
                if (reused != NULL) {
                    mask_ptrs[b] = reused;
                } else {
                    int merr = 0;
                    mask_ptrs[b] = stage_allowed_mask_cached(
                        e, items[b].allowed_mask, mid, b, &used_mask_slots, st, &merr);
                    if (merr != 0) {
                        cudaStreamSynchronize(st);
                        return -1;
                    }
                }
            } else {
                mask_ptrs[b] = NULL;
            }
        } else {
            sparams[b].rand_u = 0.0f;
            pres_ptrs[b] = NULL;
            mask_ptrs[b] = NULL;
        }
    }

    if (qw_sample_batch_gpu(
            e->batch.logits_work, pres_ptrs, mask_ptrs, sparams,
            n_items, V, 1, &e->sample_sc, out_tokens, st) != cudaSuccess) {
        cudaStreamSynchronize(st);
        return -1;
    }
    if (any_sampled) {
        uint16_t *cnt_ptrs[QW_MAX_BATCH];
        int32_t cnt_toks[QW_MAX_BATCH];
        int n_cnt = 0;
        for (int b = 0; b < n_items; b++) {
            if (!sparams[b].skip && out_tokens[b] >= 0 && out_tokens[b] < V) {
                cnt_ptrs[n_cnt] = e->seq[items[b].seq_id].d_tok_counts;
                cnt_toks[n_cnt] = out_tokens[b];
                n_cnt++;
            }
        }
        if (n_cnt > 0 && qw_inc_tok_counts_batch_gpu(cnt_ptrs, cnt_toks, n_cnt, V, st) != cudaSuccess) {
            cudaStreamSynchronize(st);
            return -1;
        }
    }
    if (!any_sampled && cudaStreamSynchronize(st) != cudaSuccess) {
        return -1;
    }

    /* 7. Commit per-seq host metadata with lazy live_logits pointers (mirror seq 0 to primary engine state). */
    for (int b = 0; b < n_items; b++) {
        int sid = items[b].seq_id;
        qw_batch_seq *sq = &e->seq[sid];
        int old_pos = sq->pos;
        sq->ple_host_state = next_ple[b];
        sq->token_history[old_pos] = items[b].token;
        sq->pos = old_pos + 1;
        sq->live_logits = e->batch.logits_work + (size_t)b * (size_t)V;
        sq->logits_valid = 1;
        if (e->mtp.enabled && old_pos > 0) {
            sq->mtp_kv_pos = old_pos;
        }
        if (sid == 0) {
            sync_primary_from_seq0(e);
            qw_prompt_lookup_advance(&e->lookup, e->token_history, sq->pos);
        }
    }
    return 0;
}

int qw_batch_decode_step(
    qw_engine *e,
    const qw_batch_step_item *items,
    int n_items,
    int32_t *out_tokens
) {
    return qw_batch_decode_step_cached(e, items, NULL, n_items, out_tokens);
}

/* ======================= SGLANG-INSPIRED COW RADIX PREFIX CACHE ======================= */

static void radix_init(qw_radix_cache *rc) {
    if (!rc) return;
    memset(rc, 0, sizeof(*rc));
    for (int i = 0; i < QW_RADIX_POOL_CAP; i++) {
        rc->nodes[i].parent = -1;
        rc->nodes[i].first_child = -1;
        rc->nodes[i].next_sibling = -1;
        rc->nodes[i].tail_pb = -1;
    }
    rc->nodes[0].in_use = 1;
}

static size_t radix_node_calc_ram(const qw_radix_node *nd) {
    size_t b = 0;
    if (nd->has_state) b += qw_snapshot_item_ram_bytes(&nd->state);
    if (nd->edge_tokens) b += (size_t)nd->edge_len * sizeof(int32_t);
    if (nd->full_phys_blks) b += (size_t)nd->n_full_blks * sizeof(int32_t);
    return b;
}

static int radix_alloc_node_idx(qw_radix_cache *rc) {
    for (int i = 1; i < QW_RADIX_POOL_CAP; i++) {
        if (!rc->nodes[i].in_use) return i;
    }
    return -1;
}

static int radix_count_free_nodes(const qw_radix_cache *rc) {
    return QW_RADIX_MAX_NODES - rc->n_nodes;
}

static void radix_attach_child(qw_radix_cache *rc, int parent_idx, int child_idx) {
    qw_radix_node *p = &rc->nodes[parent_idx];
    qw_radix_node *c = &rc->nodes[child_idx];
    c->parent = parent_idx;
    c->next_sibling = p->first_child;
    p->first_child = child_idx;
    p->n_children++;
}

static void radix_detach_child(qw_radix_cache *rc, int parent_idx, int child_idx) {
    if (parent_idx < 0 || parent_idx >= QW_RADIX_POOL_CAP) return;
    qw_radix_node *p = &rc->nodes[parent_idx];
    int prev = -1;
    int cur = p->first_child;
    while (cur >= 0) {
        if (cur == child_idx) {
            int nxt = rc->nodes[cur].next_sibling;
            if (prev < 0) p->first_child = nxt;
            else rc->nodes[prev].next_sibling = nxt;
            rc->nodes[cur].next_sibling = -1;
            rc->nodes[cur].parent = -1;
            if (p->n_children > 0) p->n_children--;
            return;
        }
        prev = cur;
        cur = rc->nodes[cur].next_sibling;
    }
}

static void radix_touch_path(qw_radix_cache *rc, int idx) {
    uint64_t stamp = ++rc->lru_clock;
    while (idx > 0 && idx < QW_RADIX_POOL_CAP && rc->nodes[idx].in_use) {
        rc->nodes[idx].lru_clock = stamp;
        idx = rc->nodes[idx].parent;
    }
}

static int radix_free_leaf_node(qw_engine *e, int idx) {
    if (idx <= 0 || idx >= QW_RADIX_POOL_CAP) return -1;
    qw_radix_cache *rc = &e->radix;
    qw_radix_node *nd = &rc->nodes[idx];
    if (!nd->in_use || nd->n_children != 0) return -1;

    int parent = nd->parent;
    radix_detach_child(rc, parent, idx);

    for (int i = 0; i < nd->n_full_blks; i++) {
        qw_kv_paged_release_radix(&e->kv_i8, nd->full_phys_blks[i]);
    }
    rc->cached_blocks -= nd->n_full_blks;
    if (nd->tail_pb >= 0) {
        qw_kv_paged_release_radix(&e->kv_i8, nd->tail_pb);
        rc->cached_blocks--;
    }
    if (rc->cached_blocks < 0) rc->cached_blocks = 0;

    free(nd->edge_tokens);
    free(nd->full_phys_blks);
    if (nd->has_state) {
        qw_snapshot_item_free(&nd->state);
    }
    if (rc->ram_bytes >= nd->ram_bytes) rc->ram_bytes -= nd->ram_bytes;
    else rc->ram_bytes = 0;

    memset(nd, 0, sizeof(*nd));
    nd->parent = -1;
    nd->first_child = -1;
    nd->next_sibling = -1;
    nd->tail_pb = -1;
    if (rc->n_nodes > 0) rc->n_nodes--;
    return parent;
}

static void radix_compress_ancestor(qw_engine *e, int idx) {
    qw_radix_cache *rc = &e->radix;
    while (idx > 0 && idx < QW_RADIX_POOL_CAP) {
        qw_radix_node *nd = &rc->nodes[idx];
        if (!nd->in_use) break;
        if (nd->n_children == 0 && !nd->has_state) {
            idx = radix_free_leaf_node(e, idx);
            continue;
        }
        if (nd->n_children == 1 && !nd->has_state && nd->tail_pb < 0) {
            int cidx = nd->first_child;
            qw_radix_node *ch = &rc->nodes[cidx];
            int new_elen = nd->edge_len + ch->edge_len;
            int new_nfull = nd->n_full_blks + ch->n_full_blks;
            int32_t *new_toks = (int32_t *)malloc((size_t)new_elen * sizeof(int32_t));
            int32_t *new_blks = (new_nfull > 0)
                ? (int32_t *)malloc((size_t)new_nfull * sizeof(int32_t)) : NULL;
            if (!new_toks || (new_nfull > 0 && !new_blks)) {
                free(new_toks);
                free(new_blks);
                break;
            }
            if (nd->edge_len > 0) memcpy(new_toks, nd->edge_tokens, (size_t)nd->edge_len * sizeof(int32_t));
            if (ch->edge_len > 0) memcpy(new_toks + nd->edge_len, ch->edge_tokens, (size_t)ch->edge_len * sizeof(int32_t));
            if (nd->n_full_blks > 0) memcpy(new_blks, nd->full_phys_blks, (size_t)nd->n_full_blks * sizeof(int32_t));
            if (ch->n_full_blks > 0) memcpy(new_blks + nd->n_full_blks, ch->full_phys_blks, (size_t)ch->n_full_blks * sizeof(int32_t));

            int gp = nd->parent;
            radix_detach_child(rc, idx, cidx);
            radix_detach_child(rc, gp, idx);
            radix_attach_child(rc, gp, cidx);

            if (rc->ram_bytes >= nd->ram_bytes) rc->ram_bytes -= nd->ram_bytes;
            else rc->ram_bytes = 0;
            if (rc->ram_bytes >= ch->ram_bytes) rc->ram_bytes -= ch->ram_bytes;
            else rc->ram_bytes = 0;

            free(nd->edge_tokens);
            free(nd->full_phys_blks);
            free(ch->edge_tokens);
            free(ch->full_phys_blks);

            ch->edge_tokens = new_toks;
            ch->edge_len = new_elen;
            ch->full_start = nd->full_start;
            ch->full_phys_blks = new_blks;
            ch->n_full_blks = new_nfull;
            ch->ram_bytes = radix_node_calc_ram(ch);
            rc->ram_bytes += ch->ram_bytes;

            memset(nd, 0, sizeof(*nd));
            nd->parent = -1;
            nd->first_child = -1;
            nd->next_sibling = -1;
            nd->tail_pb = -1;
            if (rc->n_nodes > 0) rc->n_nodes--;
            break;
        }
        break;
    }
}

static void radix_evict_subtree(qw_engine *e, int idx) {
    if (idx <= 0 || idx >= QW_RADIX_POOL_CAP || !e->radix.nodes[idx].in_use) return;
    while (e->radix.nodes[idx].first_child >= 0) {
        int ch = e->radix.nodes[idx].first_child;
        radix_evict_subtree(e, ch);
    }
    int parent = radix_free_leaf_node(e, idx);
    radix_compress_ancestor(e, parent);
}

static int radix_node_has_freeable_phys(const qw_kv_tiered *kv, const qw_radix_node *nd) {
    for (int i = 0; i < nd->n_full_blks; i++) {
        int32_t pb = nd->full_phys_blks[i];
        if (pb >= 0 && pb < kv->max_blocks &&
            kv->phys_active_refcnt[pb] == 0u && kv->phys_refcnt[pb] == 1u) {
            return 1;
        }
    }
    if (nd->tail_pb >= 0 && nd->tail_pb < kv->max_blocks &&
        kv->phys_active_refcnt[nd->tail_pb] == 0u && kv->phys_refcnt[nd->tail_pb] == 1u) {
        return 1;
    }
    return 0;
}

static int radix_evict_lru_leaf_ex(qw_engine *e, int require_free_phys, int protect_node) {
    if (!e || e->radix.n_nodes <= 0) return 0;
    qw_radix_cache *rc = &e->radix;
    const qw_kv_tiered *kv = &e->kv_i8;

    int victim = -1;
    uint64_t best_lru = UINT64_MAX;
    if (require_free_phys) {
        for (int i = 1; i < QW_RADIX_POOL_CAP; i++) {
            const qw_radix_node *nd = &rc->nodes[i];
            if (!nd->in_use || nd->n_children != 0 || i == protect_node) continue;
            if (!radix_node_has_freeable_phys(kv, nd)) continue;
            if (nd->lru_clock < best_lru) {
                best_lru = nd->lru_clock;
                victim = i;
            }
        }
    }
    if (victim < 0) {
        if (require_free_phys) {
            int any_freeable = 0;
            for (int i = 1; i < QW_RADIX_POOL_CAP; i++) {
                const qw_radix_node *nd = &rc->nodes[i];
                if (nd->in_use && radix_node_has_freeable_phys(kv, nd)) {
                    any_freeable = 1;
                    break;
                }
            }
            if (!any_freeable) return 0;
        }
        for (int i = 1; i < QW_RADIX_POOL_CAP; i++) {
            const qw_radix_node *nd = &rc->nodes[i];
            if (!nd->in_use || nd->n_children != 0 || i == protect_node) continue;
            if (nd->lru_clock < best_lru) {
                best_lru = nd->lru_clock;
                victim = i;
            }
        }
    }
    if (victim < 0) return 0;
    int parent = radix_free_leaf_node(e, victim);
    radix_compress_ancestor(e, parent);
    return 1;
}

static int radix_evict_cb(void *ctx) {
    return radix_evict_lru_leaf_ex((qw_engine *)ctx, 1, -1);
}

static void radix_enforce_ram_budget(qw_engine *e, size_t extra_need, int protect_node) {
    if (!e) return;
    size_t budget = atomic_load_explicit(&e->slot_ram_budget, memory_order_relaxed) / 2u;
    while (e->radix.ram_bytes + extra_need > budget) {
        if (!radix_evict_lru_leaf_ex(e, 0, protect_node)) break;
    }
}

static int radix_slot_in_range(int sl, int lo_lb, int hi_lb, int hot) {
    if (hot <= 0 || sl < 0) return 0;
    if (hi_lb - lo_lb >= hot) return 1;
    int s0 = lo_lb % hot;
    int s1 = (hi_lb - 1) % hot;
    return (s0 <= s1) ? (sl >= s0 && sl <= s1) : (sl >= s0 || sl <= s1);
}

static int radix_b1_pb_conflicts(const qw_kv_tiered *kv, int32_t pb, int lo_lb, int hi_lb) {
    if (pb < 0 || pb >= kv->max_blocks) return 0;
    if (pb >= lo_lb && pb < hi_lb) return 1;
    if (kv->hot_blocks > 0 && kv->phys_to_hot != NULL) {
        int32_t sl = kv->phys_to_hot[pb];
        if (sl >= 0 && radix_slot_in_range(sl, lo_lb, hi_lb, kv->hot_blocks)) {
            return 1;
        }
    }
    return 0;
}

static void radix_prepare_b1_write(qw_engine *e, int lo_lb, int hi_lb) {
    if (!e || e->opt.kv_dtype != QW_KV_INT8 || e->radix.n_nodes <= 0) return;
    qw_kv_tiered *kv = &e->kv_i8;
    if (lo_lb < 0) lo_lb = 0;
    if (hi_lb > kv->max_blocks) hi_lb = kv->max_blocks;
    if (lo_lb >= hi_lb) return;

    /*
     * Copy-on-Write preservation of the single frontier block `lo_lb` (> 0) when B=1 extends forward
     * past a radix checkpoint (e.g. MTP layer-10 writing pos-1 or appending into a partial tail block).
     * Cloning that single 4-token block top-down keeps the entire ancestor radix prefix intact in O(1)!
     */
    if (lo_lb > 0 && kv->phys_refcnt[lo_lb] > kv->phys_active_refcnt[lo_lb]) {
        int32_t new_pb = -1;
        if (qw_kv_paged_clone_radix_block(kv, lo_lb, &new_pb, e->stream) == 0) {
            if (!radix_b1_pb_conflicts(kv, new_pb, lo_lb, hi_lb)) {
                int used_initial_ref = 0;
                for (int i = 1; i < QW_RADIX_POOL_CAP; i++) {
                    qw_radix_node *nd = &e->radix.nodes[i];
                    if (!nd->in_use) continue;
                    for (int k = 0; k < nd->n_full_blks; k++) {
                        if (nd->full_phys_blks[k] == lo_lb) {
                            if (used_initial_ref) {
                                qw_kv_paged_retain_radix(kv, new_pb);
                            } else {
                                used_initial_ref = 1;
                            }
                            nd->full_phys_blks[k] = new_pb;
                            qw_kv_paged_release_radix(kv, lo_lb);
                        }
                    }
                    if (nd->tail_pb == lo_lb) {
                        if (used_initial_ref) {
                            qw_kv_paged_retain_radix(kv, new_pb);
                        } else {
                            used_initial_ref = 1;
                        }
                        nd->tail_pb = new_pb;
                        qw_kv_paged_release_radix(kv, lo_lb);
                    }
                }
                if (!used_initial_ref) {
                    qw_kv_paged_release_radix(kv, new_pb);
                }
            } else {
                qw_kv_paged_release_radix(kv, new_pb);
            }
        }
    }

    int conflict = 0;
    for (int lb = lo_lb; lb < hi_lb; lb++) {
        if (kv->phys_refcnt[lb] > kv->phys_active_refcnt[lb]) {
            conflict = 1;
            break;
        }
        if (kv->hot_blocks > 0) {
            int32_t ho = kv->hot_owner[lb % kv->hot_blocks];
            if (ho >= 0 && ho != lb && kv->phys_refcnt[ho] > kv->phys_active_refcnt[ho]) {
                conflict = 1;
                break;
            }
        }
    }
    if (!conflict) return;

    int changed = 1;
    while (changed && e->radix.n_nodes > 0) {
        changed = 0;
        for (int i = 1; i < QW_RADIX_POOL_CAP; i++) {
            qw_radix_node *nd = &e->radix.nodes[i];
            if (!nd->in_use) continue;
            int full_hit = 0;
            for (int k = 0; k < nd->n_full_blks; k++) {
                if (radix_b1_pb_conflicts(kv, nd->full_phys_blks[k], lo_lb, hi_lb)) {
                    full_hit = 1;
                    break;
                }
            }
            if (full_hit) {
                radix_evict_subtree(e, i);
                changed = 1;
                break;
            }
            if (nd->tail_pb >= 0 && radix_b1_pb_conflicts(kv, nd->tail_pb, lo_lb, hi_lb)) {
                if (nd->n_children == 0) {
                    int p = radix_free_leaf_node(e, i);
                    radix_compress_ancestor(e, p);
                } else {
                    qw_kv_paged_release_radix(&e->kv_i8, nd->tail_pb);
                    nd->tail_pb = -1;
                    if (e->radix.cached_blocks > 0) e->radix.cached_blocks--;
                    if (nd->has_state) {
                        size_t sram = qw_snapshot_item_ram_bytes(&nd->state);
                        qw_snapshot_item_free(&nd->state);
                        nd->has_state = 0;
                        if (e->radix.ram_bytes >= sram) e->radix.ram_bytes -= sram;
                        else e->radix.ram_bytes = 0;
                        nd->ram_bytes = radix_node_calc_ram(nd);
                    }
                    radix_compress_ancestor(e, i);
                }
                changed = 1;
                break;
            }
        }
    }
}

static int radix_insert_seq(qw_engine *e, int seq_id, int is_batch) {
    if (!e || e->opt.kv_dtype != QW_KV_INT8 || e->dumper != NULL) return 0;
    if (seq_id < 0 || seq_id >= e->max_batch) return -1;

    int pos = 0;
    int rope_delta = 0;
    int has_vision = 0;
    int logits_valid = 0;
    const int32_t *tokens = NULL;
    const int32_t *bt = e->kv_i8.blk_tables_host[seq_id];
    const qw_ple_state *ple_host = NULL;
    const uint16_t *ple_conv = NULL;
    float *const *gdn_states = NULL;
    uint16_t *const *gdn_convs = NULL;
    uint16_t *const *qsa_tails = NULL;
    const uint16_t *d_fh = NULL;
    const uint16_t *d_mr = NULL;
    const uint16_t *d_mt = NULL;
    const int32_t *d_tp3 = NULL;

    if (!is_batch) {
        pos = load_pos(e);
        rope_delta = e->rope_delta;
        has_vision = e->has_vision;
        logits_valid = e->logits_valid;
        tokens = e->token_history;
        ple_host = &e->ple_host_state;
        ple_conv = e->ple_conv_state;
        gdn_states = e->gdn_states;
        gdn_convs = e->gdn_conv_states;
        qsa_tails = e->qsa_tail;
        d_fh = logits_valid ? e->sc.final_hidden : NULL;
        d_mr = e->mtp.enabled ? e->mtp.last_res_hc : NULL;
        d_mt = e->mtp.enabled ? e->kv_i8.tail_buf[QW_NUM_QSA_LAYERS] : NULL;
        d_tp3 = e->d_qsa_tail_pos3d;
    } else {
        const qw_batch_seq *sq = &e->seq[seq_id];
        if (!sq->active) return 0;
        pos = sq->pos;
        rope_delta = sq->rope_delta;
        has_vision = sq->has_vision;
        logits_valid = sq->logits_valid;
        tokens = sq->token_history;
        ple_host = &sq->ple_host_state;
        ple_conv = sq->ple_conv_state;
        gdn_states = sq->gdn_states;
        gdn_convs = sq->gdn_conv_states;
        qsa_tails = sq->qsa_tail;
        d_fh = logits_valid ? sq->final_hidden : NULL;
        d_mr = e->mtp.enabled ? sq->last_res_hc : NULL;
        d_mt = e->mtp.enabled ? sq->qsa_tail[QW_NUM_QSA_LAYERS] : NULL;
        d_tp3 = sq->d_qsa_tail_pos3d;
    }

    if (pos < QW_RADIX_MIN_TOKENS || has_vision || rope_delta != 0 || !tokens || !bt) return 0;
    size_t radix_budget = atomic_load_explicit(&e->slot_ram_budget, memory_order_relaxed) / 2u;
    size_t snap_est = (qw_snapshot_blob_bytes() + ((size_t)2u << 20) - 1u) & ~(((size_t)2u << 20) - 1u);
    if (radix_budget < snap_est) return 0;

    int n_full = pos / QW_KV_BLOCK_TOKENS;
    int has_tail = (pos % QW_KV_BLOCK_TOKENS != 0) ? 1 : 0;
    int n_need_blks = n_full + has_tail;
    if (n_need_blks <= 0 || n_need_blks > e->kv_i8.max_blocks) return 0;
    for (int lb = 0; lb < n_need_blks; lb++) {
        int32_t pb = bt[lb];
        if (pb < 0 || pb >= e->kv_i8.max_blocks || e->kv_i8.phys_refcnt[pb] == 0u) {
            return 0;
        }
    }

    /* Quick read-only dedupe check before any LRU eviction. */
    qw_radix_cache *rc = &e->radix;
    {
        int cur = 0;
        while (cur >= 0) {
            int matched_child = -1;
            int ch = rc->nodes[cur].first_child;
            while (ch >= 0) {
                const qw_radix_node *cnd = &rc->nodes[ch];
                if (cnd->edge_len > 0 && cnd->edge_tokens[0] == tokens[rc->nodes[cur].depth]) {
                    matched_child = ch;
                    break;
                }
                ch = cnd->next_sibling;
            }
            if (matched_child < 0) break;
            const qw_radix_node *cnd = &rc->nodes[matched_child];
            int rem = pos - rc->nodes[cur].depth;
            if (rem < cnd->edge_len) break;
            int ok = 1;
            for (int k = 0; k < cnd->edge_len; k++) {
                if (cnd->edge_tokens[k] != tokens[rc->nodes[cur].depth + k]) {
                    ok = 0;
                    break;
                }
            }
            if (!ok) break;
            cur = matched_child;
            if (rc->nodes[cur].depth == pos) {
                const qw_radix_node *hit = &rc->nodes[cur];
                if (hit->has_state &&
                    (!logits_valid || hit->state.has_final_hidden) &&
                    (!e->mtp.enabled || hit->state.has_mtp) &&
                    (!has_tail || hit->tail_pb >= 0)) {
                    radix_touch_path(rc, cur);
                    return 0;
                }
                break;
            }
        }
    }

    if (!is_batch || seq_id == 0) {
        if (ensure_gdn_bank0(e) != 0) return -1;
    }

    /* Pre-evict LRU leaves BEFORE walking so tree topology stays stable during walk + insert/split. */
    while (radix_count_free_nodes(rc) < 2) {
        if (!radix_evict_lru_leaf_ex(e, 0, -1)) return 0;
    }
    radix_enforce_ram_budget(e, snap_est, -1);
    if (rc->ram_bytes + snap_est > radix_budget) return 0;

    /* Walk compressed radix tree to find insertion point (exact node, split point, or child attach). */
    int cur = 0;
    while (cur >= 0) {
        int cur_depth = rc->nodes[cur].depth;
        if (cur_depth == pos) {
            /* Upgrade existing node in-place with state (and optional partial tail_pb). */
            qw_radix_node *nd = &rc->nodes[cur];
            size_t old_ram = nd->ram_bytes;
            if (qw_snapshot_item_save_mrope(
                    &nd->state, e->snapshots.stage, pos, 0, d_tp3, ple_host,
                    d_fh, d_mr, d_mt, ple_conv, gdn_states, gdn_convs, qsa_tails, e->stream) != 0) {
                return -1;
            }
            e->h2d_pending = 0;
            for (int st_i = 0; st_i < QW_PLE_STAGE_SLOTS; st_i++) e->h2d_stage_pending[st_i] = 0;
            if (has_tail && nd->tail_pb < 0) {
                if (qw_kv_paged_retain_radix(&e->kv_i8, bt[n_full]) != 0) {
                    if (!nd->has_state) qw_snapshot_item_free(&nd->state);
                    return -1;
                }
                nd->tail_pb = bt[n_full];
                rc->cached_blocks++;
            }
            nd->has_state = 1;
            nd->ram_bytes = radix_node_calc_ram(nd);
            rc->ram_bytes = (rc->ram_bytes >= old_ram) ? (rc->ram_bytes - old_ram + nd->ram_bytes) : nd->ram_bytes;
            radix_touch_path(rc, cur);
            return 0;
        }

        int matched_child = -1;
        int ch = rc->nodes[cur].first_child;
        while (ch >= 0) {
            const qw_radix_node *cnd = &rc->nodes[ch];
            if (cnd->edge_len > 0 && cnd->edge_tokens[0] == tokens[cur_depth]) {
                matched_child = ch;
                break;
            }
            ch = cnd->next_sibling;
        }
        if (matched_child < 0) break;

        qw_radix_node *cnd = &rc->nodes[matched_child];
        int rem = pos - cur_depth;
        int lim = (cnd->edge_len < rem) ? cnd->edge_len : rem;
        int m = 0;
        while (m < lim && cnd->edge_tokens[m] == tokens[cur_depth + m]) m++;

        if (m == cnd->edge_len) {
            cur = matched_child;
            continue;
        }

        /* Split edge cur -> matched_child at offset m (0 < m < cnd->edge_len). */
        int s_idx = radix_alloc_node_idx(rc);
        if (s_idx < 0) return 0;

        int s_depth = cur_depth + m;
        int p_full = cur_depth / QW_KV_BLOCK_TOKENS;
        int s_full = s_depth / QW_KV_BLOCK_TOKENS;
        int s_nfull = s_full - p_full;
        int c_new_elen = cnd->edge_len - m;
        int c_new_nfull = cnd->n_full_blks - s_nfull;

        int32_t *s_toks = (int32_t *)malloc((size_t)m * sizeof(int32_t));
        int32_t *s_blks = (s_nfull > 0) ? (int32_t *)malloc((size_t)s_nfull * sizeof(int32_t)) : NULL;
        int32_t *c_toks = (int32_t *)malloc((size_t)c_new_elen * sizeof(int32_t));
        int32_t *c_blks = (c_new_nfull > 0) ? (int32_t *)malloc((size_t)c_new_nfull * sizeof(int32_t)) : NULL;
        if (!s_toks || (s_nfull > 0 && !s_blks) || !c_toks || (c_new_nfull > 0 && !c_blks)) {
            free(s_toks); free(s_blks); free(c_toks); free(c_blks);
            return -1;
        }

        memcpy(s_toks, cnd->edge_tokens, (size_t)m * sizeof(int32_t));
        if (s_nfull > 0) memcpy(s_blks, cnd->full_phys_blks, (size_t)s_nfull * sizeof(int32_t));
        memcpy(c_toks, cnd->edge_tokens + m, (size_t)c_new_elen * sizeof(int32_t));
        if (c_new_nfull > 0) memcpy(c_blks, cnd->full_phys_blks + s_nfull, (size_t)c_new_nfull * sizeof(int32_t));

        size_t old_c_ram = cnd->ram_bytes;
        free(cnd->edge_tokens);
        free(cnd->full_phys_blks);

        qw_radix_node *snd = &rc->nodes[s_idx];
        memset(snd, 0, sizeof(*snd));
        snd->in_use = 1;
        snd->parent = -1;
        snd->first_child = -1;
        snd->next_sibling = -1;
        snd->depth = s_depth;
        snd->edge_len = m;
        snd->edge_tokens = s_toks;
        snd->full_start = p_full;
        snd->n_full_blks = s_nfull;
        snd->full_phys_blks = s_blks;
        snd->tail_pb = -1;
        snd->has_state = 0;
        snd->lru_clock = cnd->lru_clock;
        snd->ram_bytes = radix_node_calc_ram(snd);

        cnd->edge_len = c_new_elen;
        cnd->edge_tokens = c_toks;
        cnd->full_start = s_full;
        cnd->n_full_blks = c_new_nfull;
        cnd->full_phys_blks = c_blks;
        cnd->ram_bytes = radix_node_calc_ram(cnd);

        radix_detach_child(rc, cur, matched_child);
        radix_attach_child(rc, cur, s_idx);
        radix_attach_child(rc, s_idx, matched_child);
        rc->n_nodes++;
        rc->ram_bytes = (rc->ram_bytes >= old_c_ram)
            ? (rc->ram_bytes - old_c_ram + snd->ram_bytes + cnd->ram_bytes)
            : (snd->ram_bytes + cnd->ram_bytes);

        cur = s_idx;
        if (s_depth == pos) {
            /* New prefix terminates right at the split point s_idx -> attach state directly on snd. */
            continue;
        }
        break;
    }

    /* Attach new leaf node under cur covering tokens[cur->depth .. pos - 1]. */
    int l_idx = radix_alloc_node_idx(rc);
    if (l_idx < 0) return 0;

    int cur_depth = rc->nodes[cur].depth;
    int edge_len = pos - cur_depth;
    int full_start = cur_depth / QW_KV_BLOCK_TOKENS;
    int l_nfull = n_full - full_start;
    if (edge_len <= 0 || l_nfull < 0) return -1;

    int32_t *l_toks = (int32_t *)malloc((size_t)edge_len * sizeof(int32_t));
    int32_t *l_blks = (l_nfull > 0) ? (int32_t *)malloc((size_t)l_nfull * sizeof(int32_t)) : NULL;
    if (!l_toks || (l_nfull > 0 && !l_blks)) {
        free(l_toks);
        free(l_blks);
        return -1;
    }
    memcpy(l_toks, tokens + cur_depth, (size_t)edge_len * sizeof(int32_t));
    if (l_nfull > 0) {
        memcpy(l_blks, bt + full_start, (size_t)l_nfull * sizeof(int32_t));
    }

    qw_radix_node *lnd = &rc->nodes[l_idx];
    memset(lnd, 0, sizeof(*lnd));
    lnd->parent = -1;
    lnd->first_child = -1;
    lnd->next_sibling = -1;
    lnd->tail_pb = -1;

    if (qw_snapshot_item_save_mrope(
            &lnd->state, e->snapshots.stage, pos, 0, d_tp3, ple_host,
            d_fh, d_mr, d_mt, ple_conv, gdn_states, gdn_convs, qsa_tails, e->stream) != 0) {
        free(l_toks);
        free(l_blks);
        return -1;
    }
    e->h2d_pending = 0;
    for (int st_i = 0; st_i < QW_PLE_STAGE_SLOTS; st_i++) e->h2d_stage_pending[st_i] = 0;

    int retained = 0;
    for (int i = 0; i < l_nfull; i++) {
        if (qw_kv_paged_retain_radix(&e->kv_i8, l_blks[i]) != 0) {
            for (int r = 0; r < retained; r++) qw_kv_paged_release_radix(&e->kv_i8, l_blks[r]);
            qw_snapshot_item_free(&lnd->state);
            free(l_toks);
            free(l_blks);
            return -1;
        }
        retained++;
    }
    int32_t tail_pb = -1;
    if (has_tail) {
        if (qw_kv_paged_retain_radix(&e->kv_i8, bt[n_full]) != 0) {
            for (int r = 0; r < retained; r++) qw_kv_paged_release_radix(&e->kv_i8, l_blks[r]);
            qw_snapshot_item_free(&lnd->state);
            free(l_toks);
            free(l_blks);
            return -1;
        }
        tail_pb = bt[n_full];
    }

    lnd->in_use = 1;
    lnd->depth = pos;
    lnd->edge_len = edge_len;
    lnd->edge_tokens = l_toks;
    lnd->full_start = full_start;
    lnd->n_full_blks = l_nfull;
    lnd->full_phys_blks = l_blks;
    lnd->tail_pb = tail_pb;
    lnd->has_state = 1;
    lnd->ram_bytes = radix_node_calc_ram(lnd);

    radix_attach_child(rc, cur, l_idx);
    rc->n_nodes++;
    rc->cached_blocks += l_nfull + (tail_pb >= 0 ? 1 : 0);
    rc->ram_bytes += lnd->ram_bytes;
    radix_touch_path(rc, l_idx);
    return 0;
}

int qw_radix_stats(
    const qw_engine *e,
    int *out_nodes,
    int *out_cached_blocks,
    int *out_shared_blocks,
    uint64_t *out_hits,
    uint64_t *out_hit_tokens
) {
    if (!e) return -1;
    if (out_nodes) *out_nodes = e->radix.n_nodes;
    if (out_cached_blocks) *out_cached_blocks = e->radix.cached_blocks;
    if (out_shared_blocks) *out_shared_blocks = (e->opt.kv_dtype == QW_KV_INT8) ? e->kv_i8.n_phys_shared : 0;
    if (out_hits) *out_hits = e->radix.hits;
    if (out_hit_tokens) *out_hit_tokens = e->radix.hit_tokens;
    return 0;
}

int qw_radix_clear(qw_engine *e) {
    if (!e) return -1;
    while (e->radix.nodes[0].first_child >= 0) {
        radix_evict_subtree(e, e->radix.nodes[0].first_child);
    }
    e->radix.n_nodes = 0;
    e->radix.cached_blocks = 0;
    e->radix.ram_bytes = 0;
    return 0;
}

int qw_batch_load_radix_prefix(qw_engine *e, int seq_id, const int32_t *tokens, int n) {
    if (!e || seq_id < 0 || seq_id >= e->max_batch || !e->seq[seq_id].active || n < 0 || (n > 0 && !tokens)) {
        return -1;
    }
    qw_batch_seq *sq = &e->seq[seq_id];
    if (sq->pos != 0) return -1;
    if (n == 0 || e->opt.kv_dtype != QW_KV_INT8 || e->radix.n_nodes <= 0) return 0;

    /* Walk radix tree to find deepest valid checkpoint matching tokens[0..n-1]. */
    qw_radix_cache *rc = &e->radix;
    int cur = 0;
    int best_node = -1;
    int best_depth = 0;
    while (cur >= 0) {
        int cur_depth = rc->nodes[cur].depth;
        if (cur_depth >= n) break;
        int matched_child = -1;
        int ch = rc->nodes[cur].first_child;
        while (ch >= 0) {
            const qw_radix_node *cnd = &rc->nodes[ch];
            if (cnd->edge_len > 0 && cnd->edge_tokens[0] == tokens[cur_depth]) {
                matched_child = ch;
                break;
            }
            ch = cnd->next_sibling;
        }
        if (matched_child < 0) break;
        const qw_radix_node *cnd = &rc->nodes[matched_child];
        if (n - cur_depth < cnd->edge_len) break;
        int ok = 1;
        for (int k = 0; k < cnd->edge_len; k++) {
            if (cnd->edge_tokens[k] != tokens[cur_depth + k]) {
                ok = 0;
                break;
            }
        }
        if (!ok) break;
        cur = matched_child;
        if (cnd->has_state &&
            cnd->depth <= e->max_context &&
            (!e->mtp.enabled || cnd->state.has_mtp) &&
            (cnd->depth < n || cnd->state.has_final_hidden) &&
            ((cnd->depth % QW_KV_BLOCK_TOKENS == 0) || cnd->tail_pb >= 0)) {
            best_node = cur;
            best_depth = cnd->depth;
        }
    }

    if (best_node < 0 || best_depth <= 0) return 0;

    int match_pos = best_depth;
    int n_full = match_pos / QW_KV_BLOCK_TOKENS;
    int has_tail = (match_pos % QW_KV_BLOCK_TOKENS != 0) ? 1 : 0;
    int n_blks_total = n_full + has_tail;

    int32_t stack_blks[1024];
    int32_t *src_blks = (n_blks_total <= 1024)
        ? stack_blks : (int32_t *)malloc((size_t)n_blks_total * sizeof(int32_t));
    if (!src_blks) return -1;
    for (int i = 0; i < n_blks_total; i++) src_blks[i] = -1;

    /* Collect ancestor full physical blocks from best_node up to root. */
    int walk = best_node;
    while (walk > 0) {
        const qw_radix_node *nd = &rc->nodes[walk];
        if (nd->full_start + nd->n_full_blks > n_full) {
            if (src_blks != stack_blks) free(src_blks);
            return -1;
        }
        for (int k = 0; k < nd->n_full_blks; k++) {
            src_blks[nd->full_start + k] = nd->full_phys_blks[k];
        }
        walk = nd->parent;
    }
    if (has_tail) {
        src_blks[n_full] = rc->nodes[best_node].tail_pb;
    }
    for (int i = 0; i < n_blks_total; i++) {
        if (src_blks[i] < 0) {
            if (src_blks != stack_blks) free(src_blks);
            return -1;
        }
    }

    if (cudaStreamSynchronize(e->stream) != cudaSuccess) {
        if (src_blks != stack_blks) free(src_blks);
        return -1;
    }
    e->h2d_pending = 0;
    for (int i = 0; i < QW_PLE_STAGE_SLOTS; i++) e->h2d_stage_pending[i] = 0;

    /* 1. Mark matched path fresh in LRU and restore recurrent state before any CoW block allocation. */
    radix_touch_path(rc, best_node);
    int has_fh = 0;
    int has_mtp = 0;
    const qw_radix_node *hit_nd = &rc->nodes[best_node];
    if (qw_snapshot_item_restore_mrope(
            &hit_nd->state, e->snapshots.stage,
            &sq->rope_delta, sq->d_qsa_tail_pos3d, &sq->ple_host_state,
            sq->final_hidden, &has_fh,
            e->mtp.enabled ? sq->last_res_hc : NULL,
            e->mtp.enabled ? sq->qsa_tail[QW_NUM_QSA_LAYERS] : NULL,
            &has_mtp,
            sq->ple_conv_state, sq->gdn_states, sq->gdn_conv_states, sq->qsa_tail, e->stream) != 0) {
        if (src_blks != stack_blks) free(src_blks);
        return -1;
    }
    (void)has_mtp;

    /* 2. Zero-copy share all full blocks (+ temporary share of tail_pb, immediately CoW'd below). */
    if (qw_kv_paged_share_blocks(&e->kv_i8, seq_id, src_blks, n_blks_total, e->stream) != 0) {
        if (src_blks != stack_blks) free(src_blks);
        return -1;
    }
    if (src_blks != stack_blks) free(src_blks);

    /* 3. If partial tail block exists, immediately CoW-copy that 1 single 4 KB block to an exclusive block. */
    if (has_tail) {
        int32_t pinned[QW_MAX_BATCH * 4];
        int n_pinned = batch_collect_pinned_blks(e, seq_id, pinned, QW_MAX_BATCH * 4);
        if (qw_kv_paged_cow_block(&e->kv_i8, seq_id, n_full, pinned, n_pinned, e->stream) != 0) {
            qw_kv_paged_free_seq_blocks(&e->kv_i8, seq_id, n_blks_total);
            return -1;
        }
    }

    /* 4. Compute logits if exact 100% hit (match_pos == n) and final_hidden is present. */
    sq->logits_valid = 0;
    sq->live_logits = sq->logits;
    if (match_pos == n && has_fh) {
        cudaError_t lerr = e->w->dense_is_int8
            ? qw_gemv_i8_to_f32_fast(
                  e->w->lm_head_i8.q, e->w->lm_head_i8.scale, sq->final_hidden, sq->logits,
                  e->w->cfg.vocab_size, 2048, e->stream)
            : qw_gemv_bf16_to_f32_fast(
                  e->w->lm_head, sq->final_hidden, sq->logits,
                  e->w->cfg.vocab_size, 2048, e->stream);
        if (lerr != cudaSuccess) {
            qw_kv_paged_free_seq_blocks(&e->kv_i8, seq_id, n_blks_total);
            return -1;
        }
        sq->logits_valid = 1;
    }

    size_t v = (size_t)e->w->cfg.vocab_size;
    if (seq_id == 0) {
        *e->h_rope_delta = sq->rope_delta;
        if (cudaMemcpyAsync(e->d_rope_delta, e->h_rope_delta, sizeof(int),
                            cudaMemcpyHostToDevice, e->stream) != cudaSuccess) {
            qw_kv_paged_free_seq_blocks(&e->kv_i8, seq_id, n_blks_total);
            return -1;
        }
    }
    if (cudaMemsetAsync(sq->d_presence, 0, v, e->stream) != cudaSuccess ||
        cudaMemsetAsync(sq->d_tok_counts, 0, v * sizeof(uint16_t), e->stream) != cudaSuccess ||
        cudaStreamSynchronize(e->stream) != cudaSuccess) {
        qw_kv_paged_free_seq_blocks(&e->kv_i8, seq_id, n_blks_total);
        return -1;
    }

    memcpy(sq->token_history, tokens, (size_t)match_pos * sizeof(int32_t));
    sq->pos = match_pos;
    sq->has_vision = 0;
    sq->mtp_kv_pos = (e->mtp.enabled && match_pos > 0) ? (match_pos - 1) : 0;
    sq->blk_table_synced_blks = n_blks_total;
    sq->rng_seeded = 0;
    sq->is_identity = 0;

    if (seq_id == 0) {
        e->mtp.gdn_bank = 0;
        sq->is_identity = 1;
        for (int lb = 0; lb < n_blks_total; lb++) {
            int32_t pb = e->kv_i8.blk_tables_host[0][lb];
            if (pb != lb || (e->kv_i8.phys_to_hot[pb] >= 0 && e->kv_i8.phys_to_hot[pb] != (lb % e->kv_i8.hot_blocks))) {
                sq->is_identity = 0;
                break;
            }
        }
        sync_primary_from_seq0(e);
        qw_prompt_lookup_rebuild(&e->lookup, e->token_history, match_pos);
        e->lookup_streak = 0;
    }

    rc->hits++;
    rc->hit_tokens += (uint64_t)match_pos;
    return match_pos;
}

int32_t qw_batch_seq_phys_block(const qw_engine *e, int seq_id, int lb) {
    if (!e || e->opt.kv_dtype != QW_KV_INT8 || seq_id < 0 || seq_id >= e->max_batch ||
        lb < 0 || lb >= e->kv_i8.max_blocks || !e->kv_i8.blk_tables_host[seq_id]) {
        return -1;
    }
    return e->kv_i8.blk_tables_host[seq_id][lb];
}

int qw_kv_pool_stats(const qw_engine *e, int *out_phys_used, int *out_phys_shared, int *out_max_blocks) {
    if (!e || e->opt.kv_dtype != QW_KV_INT8) return -1;
    if (out_phys_used) *out_phys_used = e->kv_i8.n_phys_used;
    if (out_phys_shared) *out_phys_shared = e->kv_i8.n_phys_shared;
    if (out_max_blocks) *out_max_blocks = e->kv_i8.max_blocks;
    return 0;
}
