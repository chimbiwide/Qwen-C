#ifndef QWEN_GDN_STATE_H
#define QWEN_GDN_STATE_H

#include "ple_host.h"

#include <cuda_runtime.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>

#define QW_GDN_LAYERS 30
#define QW_QSA_LAYERS 10
#define QW_DEFAULT_MAX_SNAPSHOTS 32

/*
 * Shared persistent 4-thread host copy/prep worker pool (0% CPU burn when idle; cleanly joined at exit).
 * Replaces per-layer ad-hoc pthread_create/pthread_join across gdn_state.c and kv_tiered.c.
 */
typedef void (*qw_host_par_fn)(int tid, int n_threads, void *ctx);
void qw_host_par_run(qw_host_par_fn fn, void *ctx);
void qw_host_par_memcpy(uint8_t *dst, const uint8_t *src, size_t n);

typedef struct {
    int pos;
    int rope_delta;
    int has_final_hidden;
    int has_mtp;
    int has_tail_pos3d;
    qw_ple_state ple_host;
    uint16_t final_hidden[2048];
    uint16_t mtp_last_res_hc[8192];
    uint16_t mtp_tail[4 * 128];
    int32_t qsa_tail_pos3d[QW_QSA_LAYERS + 1][3];
    uint8_t *blob; /* Single owned host buffer holding all device recurrent/conv/tail states. */
} qw_snapshot;

typedef struct {
    qw_snapshot *items;
    _Atomic int count;
    int max_snapshots;
    uint8_t *stage;      /* pinned [qw_snapshot_blob_bytes()] D2H/H2D staging, NULL if pinning failed */
    size_t stage_bytes;  /* backing mmap size when stage_is_mmap != 0 */
    int owns_stage;      /* 1 if this pool owns and frees stage; 0 when borrowing shared stage */
    int stage_is_mmap;   /* 1 if stage came from mmap+cudaHostRegister, 0 if cudaHostAlloc */
    cudaEvent_t d2h_ev[4]; /* cached wave events overlapping D2H DMA with host par_memcpy */
    uint8_t *spare_blob; /* one recycled blob mapping kept to avoid first-touch faults */
} qw_snapshot_pool;

size_t qw_snapshot_blob_bytes(void);
int qw_snapshot_pool_init(qw_snapshot_pool *pool, int max_snapshots);
int qw_snapshot_pool_init_shared(qw_snapshot_pool *pool, int max_snapshots, uint8_t *shared_stage);
void qw_snapshot_pool_swap(qw_snapshot_pool *a, qw_snapshot_pool *b);
void qw_snapshot_pool_free(qw_snapshot_pool *pool);
void qw_snapshot_pool_clear(qw_snapshot_pool *pool);
void qw_snapshot_evict_after(qw_snapshot_pool *pool, int max_pos);
int qw_snapshot_find_le(const qw_snapshot_pool *pool, int pos);
int qw_snapshot_find_valid_le(
    const qw_snapshot_pool *pool,
    int pos,
    int require_mtp,
    int require_final_hidden_on_exact
);
int qw_snapshot_pool_count(const qw_snapshot_pool *pool);
size_t qw_snapshot_pool_ram_bytes(const qw_snapshot_pool *pool);
size_t qw_snapshot_item_ram_bytes(const qw_snapshot *snap);
void qw_snapshot_pool_release_mem(qw_snapshot_pool *pool);
void qw_snapshot_pool_trim_to_budget(qw_snapshot_pool *pool, size_t max_bytes);

/* Standalone single-snapshot helpers for 2-slot warm session save/restore (0 extra pinned RAM). */
void qw_snapshot_item_clear(qw_snapshot *snap, int release_mem);
void qw_snapshot_item_free(qw_snapshot *snap);
int qw_snapshot_item_clone(qw_snapshot *dst, const qw_snapshot *src);

int qw_snapshot_item_save_mrope(
    qw_snapshot *dst,
    uint8_t *stage,
    int pos,
    int rope_delta,
    const int32_t *d_qsa_tail_pos3d,
    const qw_ple_state *ple_host,
    const uint16_t *d_final_hidden,
    const uint16_t *d_mtp_last_res,
    const uint16_t *d_mtp_tail,
    const uint16_t *d_ple_conv,
    float *const d_gdn_states[QW_GDN_LAYERS],
    uint16_t *const d_gdn_convs[QW_GDN_LAYERS],
    uint16_t *const d_qsa_tails[QW_QSA_LAYERS],
    cudaStream_t stream
);

int qw_snapshot_item_restore_mrope(
    const qw_snapshot *src,
    uint8_t *stage,
    int *rope_delta_out,
    int32_t *d_qsa_tail_pos3d_out,
    qw_ple_state *ple_host_out,
    uint16_t *d_final_hidden_out,
    int *has_final_hidden_out,
    uint16_t *d_mtp_last_res_out,
    uint16_t *d_mtp_tail_out,
    int *has_mtp_out,
    uint16_t *d_ple_conv,
    float *const d_gdn_states[QW_GDN_LAYERS],
    uint16_t *const d_gdn_convs[QW_GDN_LAYERS],
    uint16_t *const d_qsa_tails[QW_QSA_LAYERS],
    cudaStream_t stream
);

int qw_snapshot_save_mrope(
    qw_snapshot_pool *pool,
    int pos,
    int rope_delta,
    const int32_t *d_qsa_tail_pos3d, /* optional [(QW_QSA_LAYERS + 1) * 3] device ints */
    const qw_ple_state *ple_host,
    const uint16_t *d_final_hidden, /* NULL if logits/final_hidden not valid at pos */
    const uint16_t *d_mtp_last_res, /* optional [8192] bf16 when MTP enabled */
    const uint16_t *d_mtp_tail,     /* optional [4*128] bf16 when MTP enabled */
    const uint16_t *d_ple_conv,
    float *const d_gdn_states[QW_GDN_LAYERS],
    uint16_t *const d_gdn_convs[QW_GDN_LAYERS],
    uint16_t *const d_qsa_tails[QW_QSA_LAYERS],
    cudaStream_t stream
);

int qw_snapshot_restore_mrope(
    const qw_snapshot_pool *pool,
    int snap_idx,
    int *rope_delta_out,            /* optional */
    int32_t *d_qsa_tail_pos3d_out,  /* optional [(QW_QSA_LAYERS + 1) * 3] device ints */
    qw_ple_state *ple_host_out,
    uint16_t *d_final_hidden_out,   /* optional */
    int *has_final_hidden_out,      /* optional */
    uint16_t *d_mtp_last_res_out,   /* optional */
    uint16_t *d_mtp_tail_out,       /* optional */
    int *has_mtp_out,               /* optional */
    uint16_t *d_ple_conv,
    float *const d_gdn_states[QW_GDN_LAYERS],
    uint16_t *const d_gdn_convs[QW_GDN_LAYERS],
    uint16_t *const d_qsa_tails[QW_QSA_LAYERS],
    cudaStream_t stream
);

int qw_snapshot_save_ex(
    qw_snapshot_pool *pool,
    int pos,
    const qw_ple_state *ple_host,
    const uint16_t *d_final_hidden, /* NULL if logits/final_hidden not valid at pos */
    const uint16_t *d_mtp_last_res, /* optional [8192] bf16 when MTP enabled */
    const uint16_t *d_mtp_tail,     /* optional [4*128] bf16 when MTP enabled */
    const uint16_t *d_ple_conv,
    float *const d_gdn_states[QW_GDN_LAYERS],
    uint16_t *const d_gdn_convs[QW_GDN_LAYERS],
    uint16_t *const d_qsa_tails[QW_QSA_LAYERS],
    cudaStream_t stream
);

int qw_snapshot_restore_ex(
    const qw_snapshot_pool *pool,
    int snap_idx,
    qw_ple_state *ple_host_out,
    uint16_t *d_final_hidden_out,   /* optional */
    int *has_final_hidden_out,      /* optional */
    uint16_t *d_mtp_last_res_out,   /* optional */
    uint16_t *d_mtp_tail_out,       /* optional */
    int *has_mtp_out,               /* optional */
    uint16_t *d_ple_conv,
    float *const d_gdn_states[QW_GDN_LAYERS],
    uint16_t *const d_gdn_convs[QW_GDN_LAYERS],
    uint16_t *const d_qsa_tails[QW_QSA_LAYERS],
    cudaStream_t stream
);

int qw_snapshot_save(
    qw_snapshot_pool *pool,
    int pos,
    const qw_ple_state *ple_host,
    const uint16_t *d_final_hidden, /* NULL if logits/final_hidden not valid at pos */
    const uint16_t *d_ple_conv,
    float *const d_gdn_states[QW_GDN_LAYERS],
    uint16_t *const d_gdn_convs[QW_GDN_LAYERS],
    uint16_t *const d_qsa_tails[QW_QSA_LAYERS],
    cudaStream_t stream
);

int qw_snapshot_restore(
    const qw_snapshot_pool *pool,
    int snap_idx,
    qw_ple_state *ple_host_out,
    uint16_t *d_final_hidden_out, /* optional; populated if snapshot has_final_hidden */
    int *has_final_hidden_out,    /* optional */
    uint16_t *d_ple_conv,
    float *const d_gdn_states[QW_GDN_LAYERS],
    uint16_t *const d_gdn_convs[QW_GDN_LAYERS],
    uint16_t *const d_qsa_tails[QW_QSA_LAYERS],
    cudaStream_t stream
);

#endif
