#ifndef QWEN_KV_TIERED_H
#define QWEN_KV_TIERED_H

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#define QW_KV_NUM_QSA_LAYERS 10
#define QW_KV_MAX_QSA_LAYERS 11
#define QW_KV_BLOCK_TOKENS 4
#define QW_KV_IDX_BATCH_MAX 64
#define QW_KV_COLD_STAGE_CAP 8192
#define QW_KV_MAX_BATCH 4
#define QW_KV_SLOT_OP_MAX 1024

/*
 * 4-token block-major per-(token, head) symmetric INT8 KV block.
 * Size = 2048 + 32 + 2048 + 32 = 4,160 bytes (260 x 16B, 16-byte aligned for uint4/int4 loads).
 */
typedef struct __attribute__((aligned(16))) {
    int8_t k[4][2][256];      /* [tok_in_blk][kv_head][256] */
    float k_scale[4][2];      /* per-(token, head) amax / 127.0f */
    int8_t v[4][2][256];      /* [tok_in_blk][kv_head][256] */
    float v_scale[4][2];      /* per-(token, head) amax / 127.0f */
} qw_kv_block_i8;

typedef struct {
    int max_context;
    int max_blocks;           /* (max_context + 3) / 4 */
    int hot_blocks;           /* VRAM hot slots per QSA layer (<= max_blocks) */
    int num_layers;           /* 10 (trunk only) or 11 (trunk + MTP layer 0) */
    int has_host_tier;        /* 1 when max_blocks > hot_blocks, 0 when 100% VRAM-resident */

    /* 1M VRAM pooled indexer (per-block symmetric INT8: 128B data + 4B scale = 132B/block). */
    int8_t *pooled_k_q[QW_KV_MAX_QSA_LAYERS];    /* [max_blocks, 128] in VRAM */
    float *pooled_k_s[QW_KV_MAX_QSA_LAYERS];     /* [max_blocks] in VRAM */
    uint16_t *tail_buf[QW_KV_MAX_QSA_LAYERS];    /* [4, 128] bf16 in VRAM */

    /* Tiered block-major INT8 KV storage. */
    qw_kv_block_i8 *vram_kv[QW_KV_MAX_QSA_LAYERS];      /* [hot_blocks] in VRAM */
    qw_kv_block_i8 *host_kv_host[QW_KV_MAX_QSA_LAYERS]; /* [max_blocks] pinned host (NULL if !has_host_tier) */
    qw_kv_block_i8 *host_kv_dev[QW_KV_MAX_QSA_LAYERS];  /* mapped device ptr to host_kv_host */
    int32_t *vram_slot[QW_KV_MAX_QSA_LAYERS];           /* [max_blocks] in VRAM (-1 = cold host) */

    /* Shared scratch for multi-block 11-bit radix top-512 indexer (reused across layers). */
    uint32_t *idx_hist11;      /* [2048] */
    uint32_t *idx_meta;        /* [16]: per-batch strict_wr[0..7], eq_cnt[8..15] / B=1 metadata */
    int32_t *idx_strict_blk;   /* [512] */
    int32_t *idx_eq_blk;       /* [65536] */
    uint32_t *idx_eq_key;      /* [65536] */

    /* Stage 6 batched 1M indexer scratch (reused across layers). */
    uint32_t *idx_hist_batch;  /* [QW_KV_IDX_BATCH_MAX * 2048] */

    /* Stage 6 unique cold-block VRAM staging pool (allocated only when has_host_tier == 1). */
    uint32_t *cold_seen;       /* [(max_blocks + 31) / 32] */
    int32_t *cold_map;         /* [max_blocks], initialized to -1 */
    int32_t *cold_list;        /* [QW_KV_COLD_STAGE_CAP] */
    uint32_t *cold_cnt;        /* [1] */
    qw_kv_block_i8 *cold_stage;/* [QW_KV_COLD_STAGE_CAP] */

    /* Continuous-batching paged virtual-to-physical block allocator (QW_KV_INT8). */
    int32_t *blk_tables_host[QW_KV_MAX_BATCH]; /* [max_blocks] host logical->physical map */
    int32_t *blk_tables_dev[QW_KV_MAX_BATCH];  /* [max_blocks] device logical->physical map */
    uint16_t *phys_refcnt;                     /* [max_blocks] host: 0=free, >0=active seqs + radix nodes */
    uint16_t *phys_active_refcnt;              /* [max_blocks] host: refs held by active sequences only */
    int32_t *hot_owner;                        /* [hot_blocks] host: phys blk in vram_kv slot, or -1 */
    int32_t *phys_to_hot;                      /* [max_blocks] host: hot vram_kv slot, or -1 (cold) */
    int next_evict_slot;                       /* clock eviction hand into [0..hot_blocks-1] */
    int n_phys_used;                           /* count of allocated physical blocks (phys_refcnt > 0) */
    int n_phys_shared;                         /* count of shared physical blocks (phys_refcnt >= 2) */
    int n_hot_used;                            /* count of occupied hot VRAM slots */
    int (*evict_cb)(void *ctx);                /* optional callback to evict idle radix blocks on OOM */
    void *evict_ctx;
    int32_t **d_vram_slot_ptrs;                /* [QW_KV_MAX_QSA_LAYERS] device ptrs to vram_slot[l] */
    int32_t *h_slot_ops_pb;                    /* [QW_KV_SLOT_OP_MAX] pinned host */
    int32_t *h_slot_ops_slot;                  /* [QW_KV_SLOT_OP_MAX] pinned host */
    int32_t *h_slot_ops_evict;                 /* [QW_KV_SLOT_OP_MAX] pinned host */
    int32_t *d_slot_ops_pb;                    /* [QW_KV_SLOT_OP_MAX] device */
    int32_t *d_slot_ops_slot;                  /* [QW_KV_SLOT_OP_MAX] device */
    int32_t *d_slot_ops_evict;                 /* [QW_KV_SLOT_OP_MAX] device */
    cudaEvent_t slot_ops_done;                 /* guards reuse of h_slot_ops_* across async calls */
    int slot_ops_pending;
    cudaEvent_t stage_ev[2];                   /* double-buffered async snapshot save/restore events */

    size_t vram_bytes;
    size_t host_pinned_bytes;
    void *host_map_raw;       /* non-NULL when cold tier is backed by a single mmap + cudaHostRegister */
    size_t host_map_raw_bytes;
    void *host_single_alloc;  /* non-NULL when cold tier is backed by one contiguous cudaHostAlloc */
} qw_kv_tiered;

#ifdef __cplusplus
extern "C" {
#endif

/* Background pre-faulting handle for overlapping host-RAM cold KV prep with weight loading. */
typedef struct qw_kv_host_prep qw_kv_host_prep;

qw_kv_host_prep *qw_kv_host_prep_start(int max_context, int num_layers);
void qw_kv_host_prep_discard(qw_kv_host_prep *prep);

/*
 * Allocate 1M VRAM INT8 indexer + dynamically sized hot VRAM KV tier + pinned mapped host-RAM
 * cold tier (only when max_blocks > hot_blocks). Respects 23.50 GiB VRAM cap.
 * If prep != NULL, consumes and frees prep (joining its background thread and reusing its
 * pre-populated anonymous mapping when has_host_tier == 1, or unmapping it otherwise).
 */
int qw_kv_tiered_alloc_with_prep(
    qw_kv_tiered *kv,
    int max_context,
    int num_layers,
    size_t vram_reserve_bytes,
    qw_kv_host_prep *prep
);

int qw_kv_tiered_alloc_ex(
    qw_kv_tiered *kv,
    int max_context,
    int num_layers,
    size_t vram_reserve_bytes
);

int qw_kv_tiered_alloc(
    qw_kv_tiered *kv,
    int max_context,
    size_t vram_reserve_bytes
);

void qw_kv_tiered_free(qw_kv_tiered *kv);

/* Reset all vram_slot entries to -1, clear physical block refcounts, and zero tail buffers. */
int qw_kv_tiered_reset(qw_kv_tiered *kv, cudaStream_t stream);

/* Reset only transient indexer/cold scratch & tail buffers (preserving cached radix blocks). */
int qw_kv_tiered_reset_scratch(qw_kv_tiered *kv, cudaStream_t stream);

/* Discard vram_slot entries strictly after block ((new_pos - 1) >> 2) on truncate (all trunk layers). */
int qw_kv_tiered_truncate(qw_kv_tiered *kv, int old_pos, int new_pos, cudaStream_t stream);

/* Discard vram_slot entries strictly after block ((new_pos - 1) >> 2) for a single QSA layer. */
int qw_kv_tiered_truncate_layer(qw_kv_tiered *kv, int layer_idx, int old_pos, int new_pos, cudaStream_t stream);

/*
 * Compact host-RAM snapshot of active INT8 KV blocks [0 .. (pos+3)/4) and pooled indexer keys
 * [0 .. pos/4) across all QSA layers (10 trunk + optional 1 MTP). 0 extra VRAM; bit-exact restore.
 */
typedef struct {
    int valid;
    int pos;
    int mtp_pos;
    int num_layers;
    int kv_blocks[QW_KV_MAX_QSA_LAYERS];
    int pool_blocks[QW_KV_MAX_QSA_LAYERS];
    uint16_t tail_buf[QW_KV_MAX_QSA_LAYERS][4 * 128];
    uint8_t *buf;
    size_t buf_cap;
    size_t buf_used;
    size_t kv_off[QW_KV_MAX_QSA_LAYERS];
    size_t pkq_off[QW_KV_MAX_QSA_LAYERS];
    size_t pks_off[QW_KV_MAX_QSA_LAYERS];
} qw_kv_snapshot;

void qw_kv_snapshot_init(qw_kv_snapshot *snap);
void qw_kv_snapshot_free(qw_kv_snapshot *snap);
void qw_kv_snapshot_clear(qw_kv_snapshot *snap, int release_mem);
size_t qw_kv_snapshot_ram_bytes(const qw_kv_snapshot *snap);
size_t qw_kv_snapshot_bytes_needed(int pos, int mtp_pos, int num_layers);

int qw_kv_snapshot_save(
    const qw_kv_tiered *kv,
    int pos,
    int mtp_pos,
    qw_kv_snapshot *snap,
    uint8_t *pinned_stage,
    size_t stage_bytes,
    cudaStream_t stream
);

int qw_kv_snapshot_restore(
    qw_kv_tiered *kv,
    const qw_kv_snapshot *snap,
    uint8_t *pinned_stage,
    size_t stage_bytes,
    cudaStream_t stream
);

/* ======================= PAGED BLOCK POOL & PAGED SNAPSHOTS (B=1..4) ======================= */

/* Keep host paged-pool bookkeeping synchronized when B=1 fast path advances or truncates seq 0. */
void qw_kv_paged_sync_identity_seq0(qw_kv_tiered *kv, int old_pos, int new_pos);

/*
 * Allocate one physical block for logical block `lb` of `seq_id` (no-op if already allocated).
 * `pinned_blks[0..n_pinned-1]` are physical blocks that must NOT be evicted from hot VRAM.
 * Outputs: *out_pb, *out_slot (>=0 hot or -1 cold), *out_evict_pb (-1 if none), *out_was_new (0 or 1).
 * Returns 0 on success, -1 if physical block pool is exhausted.
 */
int qw_kv_paged_alloc_one(
    qw_kv_tiered *kv,
    int seq_id,
    int lb,
    int prefer_identity,
    const int32_t *pinned_blks,
    int n_pinned,
    int32_t *out_pb,
    int32_t *out_slot,
    int32_t *out_evict_pb,
    int *out_was_new
);

/* Allocate logical blocks [from_lb .. to_lb - 1] for seq_id, upload blk_table slice, and update GPU vram_slot[0..nl-1]. */
int qw_kv_paged_ensure_range(
    qw_kv_tiered *kv,
    int seq_id,
    int from_lb,
    int to_lb,
    int prefer_identity,
    const int32_t *pinned_blks,
    int n_pinned,
    cudaStream_t stream
);

/* Race-free batched update of GPU vram_slot[0..num_layers-1] for n_ops (<= QW_KV_SLOT_OP_MAX) host arrays. */
int qw_kv_paged_apply_slot_ops(
    qw_kv_tiered *kv,
    const int32_t *phys_blks,
    const int32_t *new_slots,
    const int32_t *evict_blks,
    int n_ops,
    cudaStream_t stream
);

/* Upload blk_tables_host[seq_id][from_lb .. to_lb - 1] -> blk_tables_dev[seq_id]. */
int qw_kv_paged_upload_table(
    qw_kv_tiered *kv,
    int seq_id,
    int from_lb,
    int to_lb,
    cudaStream_t stream
);

/* Free logical blocks [0 .. n_blocks - 1] owned by seq_id back to the unified physical pool. */
void qw_kv_paged_free_seq_blocks(qw_kv_tiered *kv, int seq_id, int n_blocks);

/* Copy-on-Write: if blk_tables_host[seq_id][lb] has phys_refcnt > 1, clone into an exclusive block. */
int qw_kv_paged_cow_block(
    qw_kv_tiered *kv,
    int seq_id,
    int lb,
    const int32_t *pinned_blks,
    int n_pinned,
    cudaStream_t stream
);

/* Copy-on-Write clone of a single physical block for radix preservation (returns new radix-refcnt=1 block). */
int qw_kv_paged_clone_radix_block(
    qw_kv_tiered *kv,
    int32_t old_pb,
    int32_t *out_new_pb,
    cudaStream_t stream
);

/*
 * Copy-on-Write clone of a Radix physical block placing both the new physical block ID and its hot
 * VRAM slot outside B=1's upcoming write range [avoid_lo_lb, avoid_hi_lb) without invoking evict_cb.
 */
int qw_kv_paged_clone_radix_block_avoid(
    qw_kv_tiered *kv,
    int32_t old_pb,
    int avoid_lo_lb,
    int avoid_hi_lb,
    int32_t *out_new_pb,
    cudaStream_t stream
);

/* Zero-copy share physical blocks src_phys_blks[0..n_blks-1] into empty dst_seq_id[0..n_blks-1]. */
int qw_kv_paged_share_blocks(
    qw_kv_tiered *kv,
    int dst_seq_id,
    const int32_t *src_phys_blks,
    int n_blks,
    cudaStream_t stream
);

/*
 * Promote cold shared physical blocks in seq_id[0..n_blks-1] (phys_to_hot[pb] < 0) back into hot VRAM
 * using free hot slots or unpinned idle radix-only hot slots (phys_active_refcnt == 0), prioritizing
 * attention-sink blocks (lb < 64) and recent tail blocks with coalesced contiguous H2D DMA runs.
 * Returns 0 on success (including when no cold blocks or no reclaimable hot slots exist), -1 on error.
 */
int qw_kv_paged_warm_shared_blocks(
    qw_kv_tiered *kv,
    int seq_id,
    int n_blks,
    const int32_t *pinned_blks,
    int n_pinned,
    cudaStream_t stream
);

/* Retain/release a radix-cache (non-active) reference on physical block pb. */
int qw_kv_paged_retain_radix(qw_kv_tiered *kv, int32_t pb);
void qw_kv_paged_release_radix(qw_kv_tiered *kv, int32_t pb);

/* Roll back one newly allocated (not yet GPU-applied) physical block from qw_kv_paged_alloc_one. */
void qw_kv_paged_rollback_one(
    qw_kv_tiered *kv,
    int seq_id,
    int lb,
    int32_t pb,
    int32_t slot,
    int32_t evict_pb
);

/* Returns 1 if any logical block in [0 .. n_blocks - 1] of seq_id is currently cold (phys_to_hot[pb] < 0). */
int qw_kv_paged_seq_has_cold(const qw_kv_tiered *kv, int seq_id, int n_blocks);

/* Save paged sequence's KV + pooled_k + tail_bufs into canonical contiguous qw_kv_snapshot. */
int qw_kv_snapshot_save_paged(
    const qw_kv_tiered *kv,
    int pos,
    int mtp_pos,
    const int32_t *blk_table_host,
    const int32_t *blk_table_dev,
    uint16_t *const tail_bufs[QW_KV_MAX_QSA_LAYERS],
    qw_kv_snapshot *snap,
    uint8_t *pinned_stage,
    size_t stage_bytes,
    void *scratch_dev,
    size_t scratch_bytes,
    cudaStream_t stream
);

/*
 * Restore canonical contiguous qw_kv_snapshot (truncated to <= max_pos / max_mtp_pos) directly into
 * newly allocated paged physical blocks of `seq_id`, without disturbing any other active sequence!
 */
int qw_kv_snapshot_restore_paged(
    qw_kv_tiered *kv,
    const qw_kv_snapshot *snap,
    int max_pos,
    int max_mtp_pos,
    int seq_id,
    int prefer_identity,
    const int32_t *pinned_blks,
    int n_pinned,
    uint16_t *const tail_bufs_dst[QW_KV_MAX_QSA_LAYERS],
    uint8_t *pinned_stage,
    size_t stage_bytes,
    void *scratch_dev,
    size_t scratch_bytes,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif

#endif
