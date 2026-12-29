#ifndef QWEN_KV_INTERNAL_H
#define QWEN_KV_INTERNAL_H

#include "kv_tiered.h"
#include "gdn_state.h"

#define QW_KV_HOST_HUGE_ALIGN ((size_t)2u << 20)
#define QW_KV_INTERNAL __attribute__((visibility("hidden")))

static inline size_t qw_kv_align16(size_t n) {
    return (n + 15u) & ~(size_t)15u;
}

static inline size_t qw_kv_align256(size_t n) {
    return (n + 255u) & ~(size_t)255u;
}

static inline size_t qw_kv_align_down256(size_t n) {
    return n & ~(size_t)255u;
}

static inline void qw_kv_par_memcpy(uint8_t *dst, const uint8_t *src, size_t n) {
    qw_host_par_memcpy(dst, src, n);
}

static inline int qw_kv_is_pinned_blk(int32_t pb, const int32_t *pinned_blks, int n_pinned) {
    if (!pinned_blks || n_pinned <= 0) return 0;
    for (int i = 0; i < n_pinned; i++) {
        if (pinned_blks[i] == pb) return 1;
    }
    return 0;
}

/* Shared snapshot helpers defined in snapshot.c and reused by snapshot_paged.c. */
QW_KV_INTERNAL int qw_kv_save_host_layers_mt(
    uint8_t *snap_buf,
    qw_kv_block_i8 *const *host_kv_host,
    const int32_t *blk_table_host,
    const int *kv_b,
    const size_t *kvo,
    int nl
);

QW_KV_INTERNAL size_t qw_kv_snapshot_layout(
    int pos,
    int mtp_pos,
    int nl,
    int kv_blocks[QW_KV_MAX_QSA_LAYERS],
    int pool_blocks[QW_KV_MAX_QSA_LAYERS],
    size_t kv_off[QW_KV_MAX_QSA_LAYERS],
    size_t pkq_off[QW_KV_MAX_QSA_LAYERS],
    size_t pks_off[QW_KV_MAX_QSA_LAYERS],
    size_t *out_pk_total
);

QW_KV_INTERNAL int qw_kv_snapshot_ensure_cap(qw_kv_snapshot *snap, size_t need);

#endif
