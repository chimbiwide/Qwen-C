#define _DEFAULT_SOURCE
#include "gdn_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

static uint8_t *blob_alloc(qw_snapshot_pool *pool) {
    if (pool->spare_blob) {
        uint8_t *reused = pool->spare_blob;
        pool->spare_blob = NULL;
        return reused;
    }
    return qw_gdn_int_blob_alloc_standalone();
}

static void blob_release(qw_snapshot_pool *pool, uint8_t *blob) {
    if (!blob) return;
    if (!pool->spare_blob) {
        pool->spare_blob = blob;
        return;
    }
    qw_gdn_int_blob_unmap(blob);
}

int qw_snapshot_pool_init(qw_snapshot_pool *pool, int max_snapshots) {
    if (!pool || max_snapshots <= 0) return -1;
    memset(pool, 0, sizeof(*pool));
    pool->items = (qw_snapshot *)calloc((size_t)max_snapshots, sizeof(qw_snapshot));
    if (!pool->items) return -1;
    atomic_init(&pool->count, 0);
    pool->max_snapshots = max_snapshots;
    pool->owns_stage = 1;

    /* Fast THP mmap + cudaHostRegister (~4 ms vs ~28 ms cudaHostAlloc). */
    size_t st_bytes = qw_gdn_int_blob_map_bytes();
    void *sm = mmap(NULL, st_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (sm != MAP_FAILED) {
#ifdef MADV_HUGEPAGE
        (void)madvise(sm, st_bytes, MADV_HUGEPAGE);
#endif
        if (cudaHostRegister(sm, st_bytes, cudaHostRegisterDefault) == cudaSuccess) {
            pool->stage = (uint8_t *)sm;
            pool->stage_bytes = st_bytes;
            pool->stage_is_mmap = 1;
        } else {
            (void)cudaGetLastError();
            munmap(sm, st_bytes);
        }
    }
    if (!pool->stage &&
        cudaHostAlloc((void **)&pool->stage, qw_snapshot_blob_bytes(), cudaHostAllocDefault) != cudaSuccess) {
        pool->stage = NULL;
        (void)cudaGetLastError();
    }
    for (int i = 0; i < 4; i++) {
        if (cudaEventCreateWithFlags(&pool->d2h_ev[i], cudaEventDisableTiming) != cudaSuccess) {
            (void)cudaGetLastError();
            for (int j = 0; j < i; j++) {
                cudaEventDestroy(pool->d2h_ev[j]);
                pool->d2h_ev[j] = NULL;
            }
            break;
        }
    }
    return 0;
}

int qw_snapshot_pool_init_shared(qw_snapshot_pool *pool, int max_snapshots, uint8_t *shared_stage) {
    if (!pool || max_snapshots <= 0) return -1;
    memset(pool, 0, sizeof(*pool));
    pool->items = (qw_snapshot *)calloc((size_t)max_snapshots, sizeof(qw_snapshot));
    if (!pool->items) return -1;
    atomic_init(&pool->count, 0);
    pool->max_snapshots = max_snapshots;
    pool->stage = shared_stage;
    pool->owns_stage = 0;
    pool->stage_is_mmap = 0;
    pool->stage_bytes = 0;
    return 0;
}

void qw_snapshot_pool_swap(qw_snapshot_pool *a, qw_snapshot_pool *b) {
    if (!a || !b || a == b) return;
    qw_snapshot *tmp_items = a->items;
    a->items = b->items;
    b->items = tmp_items;

    int ca = atomic_load_explicit(&a->count, memory_order_relaxed);
    int cb = atomic_load_explicit(&b->count, memory_order_relaxed);
    atomic_store_explicit(&a->count, cb, memory_order_relaxed);
    atomic_store_explicit(&b->count, ca, memory_order_relaxed);

    int tmp_max = a->max_snapshots;
    a->max_snapshots = b->max_snapshots;
    b->max_snapshots = tmp_max;

    uint8_t *tmp_spare = a->spare_blob;
    a->spare_blob = b->spare_blob;
    b->spare_blob = tmp_spare;
}

int qw_snapshot_pool_count(const qw_snapshot_pool *pool) {
    if (!pool) return 0;
    return atomic_load_explicit(&pool->count, memory_order_relaxed);
}

size_t qw_snapshot_pool_ram_bytes(const qw_snapshot_pool *pool) {
    if (!pool) return 0;
    size_t per = qw_gdn_int_blob_map_bytes();
    size_t total = 0;
    int cnt = atomic_load_explicit(&pool->count, memory_order_relaxed);
    if (pool->items) {
        for (int i = 0; i < cnt; i++) {
            if (pool->items[i].blob) total += per;
        }
    }
    if (pool->spare_blob) total += per;
    return total;
}

void qw_snapshot_pool_release_mem(qw_snapshot_pool *pool) {
    if (!pool) return;
    if (pool->items) {
        int cnt = atomic_load_explicit(&pool->count, memory_order_relaxed);
        for (int i = 0; i < cnt; i++) {
            qw_gdn_int_blob_unmap(pool->items[i].blob);
            pool->items[i].blob = NULL;
        }
        atomic_store_explicit(&pool->count, 0, memory_order_relaxed);
    }
    qw_gdn_int_blob_unmap(pool->spare_blob);
    pool->spare_blob = NULL;
}

void qw_snapshot_pool_trim_to_budget(qw_snapshot_pool *pool, size_t max_bytes) {
    if (!pool) return;
    if (pool->spare_blob && qw_snapshot_pool_ram_bytes(pool) > max_bytes) {
        qw_gdn_int_blob_unmap(pool->spare_blob);
        pool->spare_blob = NULL;
    }
    if (!pool->items) return;
    int cnt = atomic_load_explicit(&pool->count, memory_order_relaxed);
    size_t per = qw_gdn_int_blob_map_bytes();
    while (cnt > 0 && (size_t)cnt * per > max_bytes) {
        /* Evict densest interior snapshot first (or oldest if cnt <= 2) to preserve span coverage. */
        int victim = 0;
        if (cnt >= 3) {
            int best_span = pool->items[2].pos - pool->items[0].pos;
            victim = 1;
            for (int i = 2; i < cnt - 1; i++) {
                int span = pool->items[i + 1].pos - pool->items[i - 1].pos;
                if (span < best_span) {
                    best_span = span;
                    victim = i;
                }
            }
        }
        qw_gdn_int_blob_unmap(pool->items[victim].blob);
        for (int i = victim; i + 1 < cnt; i++) {
            pool->items[i] = pool->items[i + 1];
        }
        cnt--;
        pool->items[cnt].blob = NULL;
        atomic_store_explicit(&pool->count, cnt, memory_order_relaxed);
    }
}

void qw_snapshot_pool_clear(qw_snapshot_pool *pool) {
    if (!pool || !pool->items) return;
    int cnt = atomic_load_explicit(&pool->count, memory_order_relaxed);
    for (int i = 0; i < cnt; i++) {
        blob_release(pool, pool->items[i].blob);
        pool->items[i].blob = NULL;
    }
    atomic_store_explicit(&pool->count, 0, memory_order_relaxed);
}

void qw_snapshot_pool_free(qw_snapshot_pool *pool) {
    if (!pool) return;
    qw_snapshot_pool_clear(pool);
    qw_gdn_int_blob_unmap(pool->spare_blob);
    pool->spare_blob = NULL;
    if (pool->owns_stage) {
        for (int i = 0; i < 4; i++) {
            if (pool->d2h_ev[i]) {
                cudaEventDestroy(pool->d2h_ev[i]);
                pool->d2h_ev[i] = NULL;
            }
        }
        if (pool->stage) {
            if (pool->stage_is_mmap) {
                cudaHostUnregister(pool->stage);
                munmap(pool->stage, pool->stage_bytes);
            } else {
                cudaFreeHost(pool->stage);
            }
        }
    }
    pool->stage = NULL;
    pool->stage_bytes = 0;
    pool->owns_stage = 0;
    pool->stage_is_mmap = 0;
    free(pool->items);
    pool->items = NULL;
    pool->max_snapshots = 0;
    atomic_store_explicit(&pool->count, 0, memory_order_relaxed);
}

void qw_snapshot_evict_after(qw_snapshot_pool *pool, int max_pos) {
    if (!pool || !pool->items) return;
    int cnt = atomic_load_explicit(&pool->count, memory_order_relaxed);
    int keep = 0;
    for (int i = 0; i < cnt; i++) {
        if (pool->items[i].pos <= max_pos) {
            if (keep != i) pool->items[keep] = pool->items[i];
            keep++;
        } else {
            blob_release(pool, pool->items[i].blob);
            pool->items[i].blob = NULL;
        }
    }
    atomic_store_explicit(&pool->count, keep, memory_order_relaxed);
}

int qw_snapshot_find_le(const qw_snapshot_pool *pool, int pos) {
    if (!pool || !pool->items) return -1;
    int cnt = atomic_load_explicit(&pool->count, memory_order_relaxed);
    int best = -1;
    for (int i = 0; i < cnt; i++) {
        if (pool->items[i].pos <= pos) {
            best = i;
        } else {
            break;
        }
    }
    return best;
}

int qw_snapshot_find_valid_le(
    const qw_snapshot_pool *pool,
    int pos,
    int require_mtp,
    int require_final_hidden_on_exact
) {
    if (!pool || !pool->items || pos <= 0) return -1;
    int idx = qw_snapshot_find_le(pool, pos);
    while (idx >= 0 &&
           ((require_mtp && !pool->items[idx].has_mtp) ||
            (require_final_hidden_on_exact && pool->items[idx].pos == pos && !pool->items[idx].has_final_hidden))) {
        idx--;
    }
    return idx;
}

int qw_snapshot_save_mrope(
    qw_snapshot_pool *pool,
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
) {
    if (!pool || !pool->items || !ple_host || pos <= 0) return -1;

    int cnt = atomic_load_explicit(&pool->count, memory_order_relaxed);
    uint16_t tmp_fh[2048];
    uint16_t tmp_mtp_res[8192];
    uint16_t tmp_mtp_tail[4 * 128];
    int32_t tmp_tail_pos3d[QW_QSA_LAYERS + 1][3];
    int save_mtp = (d_mtp_last_res != NULL && d_mtp_tail != NULL);
    int save_tp3 = (d_qsa_tail_pos3d != NULL);

    /* Update in place via temp blob swap so a failed copy never corrupts an existing snapshot. */
    for (int i = 0; i < cnt; i++) {
        if (pool->items[i].pos == pos) {
            uint8_t *fresh = blob_alloc(pool);
            if (!fresh) return -1;
            if (qw_gdn_int_copy_state_d2h(fresh, pool->stage, pool->d2h_ev, tmp_fh, d_final_hidden,
                                          save_mtp ? tmp_mtp_res : NULL, save_mtp ? d_mtp_last_res : NULL,
                                          save_mtp ? tmp_mtp_tail : NULL, save_mtp ? d_mtp_tail : NULL,
                                          save_tp3 ? &tmp_tail_pos3d[0][0] : NULL, save_tp3 ? d_qsa_tail_pos3d : NULL,
                                          d_ple_conv, d_gdn_states, d_gdn_convs, d_qsa_tails, stream) != 0) {
                blob_release(pool, fresh);
                return -1;
            }
            blob_release(pool, pool->items[i].blob);
            pool->items[i].blob = fresh;
            pool->items[i].rope_delta = rope_delta;
            pool->items[i].ple_host = *ple_host;
            pool->items[i].has_final_hidden = (d_final_hidden != NULL) ? 1 : 0;
            if (d_final_hidden != NULL) memcpy(pool->items[i].final_hidden, tmp_fh, sizeof(tmp_fh));
            pool->items[i].has_mtp = save_mtp;
            if (save_mtp) {
                memcpy(pool->items[i].mtp_last_res_hc, tmp_mtp_res, sizeof(tmp_mtp_res));
                memcpy(pool->items[i].mtp_tail, tmp_mtp_tail, sizeof(tmp_mtp_tail));
            }
            pool->items[i].has_tail_pos3d = save_tp3;
            if (save_tp3) {
                memcpy(pool->items[i].qsa_tail_pos3d, tmp_tail_pos3d, sizeof(tmp_tail_pos3d));
            }
            return 0;
        }
    }

    uint8_t *blob = NULL;
    int evicted = 0;
    if (cnt >= pool->max_snapshots) {
        int victim = 0;
        if (cnt >= 3) {
            int best_span = pool->items[2].pos - pool->items[0].pos;
            victim = 1;
            for (int i = 2; i < cnt - 1; i++) {
                int span = pool->items[i + 1].pos - pool->items[i - 1].pos;
                if (span < best_span) {
                    best_span = span;
                    victim = i;
                }
            }
        }
        blob = pool->items[victim].blob;
        for (int i = victim; i + 1 < cnt; i++) {
            pool->items[i] = pool->items[i + 1];
        }
        cnt--;
        atomic_store_explicit(&pool->count, cnt, memory_order_relaxed);
        evicted = 1;
    } else {
        blob = blob_alloc(pool);
        if (!blob) {
            fprintf(stderr, "qw_snapshot_save: blob mmap(%zu) failed\n", qw_gdn_int_blob_map_bytes());
            return -1;
        }
    }

    if (qw_gdn_int_copy_state_d2h(blob, pool->stage, pool->d2h_ev, tmp_fh, d_final_hidden,
                                  save_mtp ? tmp_mtp_res : NULL, save_mtp ? d_mtp_last_res : NULL,
                                  save_mtp ? tmp_mtp_tail : NULL, save_mtp ? d_mtp_tail : NULL,
                                  save_tp3 ? &tmp_tail_pos3d[0][0] : NULL, save_tp3 ? d_qsa_tail_pos3d : NULL,
                                  d_ple_conv, d_gdn_states, d_gdn_convs, d_qsa_tails, stream) != 0) {
        (void)evicted;
        blob_release(pool, blob);
        return -1;
    }

    /* Insert keeping items sorted ascending by pos. */
    int ins = cnt;
    while (ins > 0 && pool->items[ins - 1].pos > pos) {
        pool->items[ins] = pool->items[ins - 1];
        ins--;
    }
    pool->items[ins].pos = pos;
    pool->items[ins].rope_delta = rope_delta;
    pool->items[ins].has_final_hidden = (d_final_hidden != NULL) ? 1 : 0;
    if (d_final_hidden != NULL) {
        memcpy(pool->items[ins].final_hidden, tmp_fh, sizeof(tmp_fh));
    }
    pool->items[ins].has_mtp = save_mtp;
    if (save_mtp) {
        memcpy(pool->items[ins].mtp_last_res_hc, tmp_mtp_res, sizeof(tmp_mtp_res));
        memcpy(pool->items[ins].mtp_tail, tmp_mtp_tail, sizeof(tmp_mtp_tail));
    }
    pool->items[ins].has_tail_pos3d = save_tp3;
    if (save_tp3) {
        memcpy(pool->items[ins].qsa_tail_pos3d, tmp_tail_pos3d, sizeof(tmp_tail_pos3d));
    }
    pool->items[ins].ple_host = *ple_host;
    pool->items[ins].blob = blob;
    atomic_store_explicit(&pool->count, cnt + 1, memory_order_relaxed);
    return 0;
}

int qw_snapshot_save_ex(
    qw_snapshot_pool *pool, int pos, const qw_ple_state *ple_host,
    const uint16_t *d_final_hidden, const uint16_t *d_mtp_last_res, const uint16_t *d_mtp_tail,
    const uint16_t *d_ple_conv, float *const d_gdn_states[QW_GDN_LAYERS],
    uint16_t *const d_gdn_convs[QW_GDN_LAYERS], uint16_t *const d_qsa_tails[QW_QSA_LAYERS],
    cudaStream_t stream
) {
    return qw_snapshot_save_mrope(
        pool, pos, 0, NULL, ple_host, d_final_hidden, d_mtp_last_res, d_mtp_tail,
        d_ple_conv, d_gdn_states, d_gdn_convs, d_qsa_tails, stream);
}

int qw_snapshot_save(
    qw_snapshot_pool *pool, int pos, const qw_ple_state *ple_host,
    const uint16_t *d_final_hidden, const uint16_t *d_ple_conv,
    float *const d_gdn_states[QW_GDN_LAYERS], uint16_t *const d_gdn_convs[QW_GDN_LAYERS],
    uint16_t *const d_qsa_tails[QW_QSA_LAYERS], cudaStream_t stream
) {
    return qw_snapshot_save_mrope(
        pool, pos, 0, NULL, ple_host, d_final_hidden, NULL, NULL,
        d_ple_conv, d_gdn_states, d_gdn_convs, d_qsa_tails, stream);
}

int qw_snapshot_restore_mrope(
    const qw_snapshot_pool *pool,
    int snap_idx,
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
) {
    int cnt = qw_snapshot_pool_count(pool);
    if (!pool || !pool->items || snap_idx < 0 || snap_idx >= cnt || !ple_host_out) {
        return -1;
    }
    const qw_snapshot *s = &pool->items[snap_idx];
    const uint16_t *h_fh = s->has_final_hidden ? s->final_hidden : NULL;
    uint16_t *d_fh = s->has_final_hidden ? d_final_hidden_out : NULL;
    const uint16_t *h_mr = s->has_mtp ? s->mtp_last_res_hc : NULL;
    uint16_t *d_mr = s->has_mtp ? d_mtp_last_res_out : NULL;
    const uint16_t *h_mt = s->has_mtp ? s->mtp_tail : NULL;
    uint16_t *d_mt = s->has_mtp ? d_mtp_tail_out : NULL;
    const int32_t *h_tp3 = s->has_tail_pos3d ? &s->qsa_tail_pos3d[0][0] : NULL;
    int32_t *d_tp3 = s->has_tail_pos3d ? d_qsa_tail_pos3d_out : NULL;
    if (!s->has_tail_pos3d && d_qsa_tail_pos3d_out != NULL) {
        if (cudaMemsetAsync(d_qsa_tail_pos3d_out, 0, (size_t)(QW_QSA_LAYERS + 1) * 3u * sizeof(int32_t),
                            stream) != cudaSuccess) {
            return -1;
        }
    }
    if (qw_gdn_int_copy_state_h2d(s->blob, pool->stage, h_fh, d_fh, h_mr, d_mr, h_mt, d_mt, h_tp3, d_tp3, d_ple_conv,
                                  d_gdn_states, d_gdn_convs, d_qsa_tails, stream) != 0) {
        return -1;
    }
    *ple_host_out = s->ple_host;
    if (rope_delta_out) *rope_delta_out = s->rope_delta;
    if (has_final_hidden_out) *has_final_hidden_out = s->has_final_hidden;
    if (has_mtp_out) *has_mtp_out = s->has_mtp;
    return 0;
}

int qw_snapshot_restore_ex(
    const qw_snapshot_pool *pool, int snap_idx, qw_ple_state *ple_host_out,
    uint16_t *d_final_hidden_out, int *has_final_hidden_out,
    uint16_t *d_mtp_last_res_out, uint16_t *d_mtp_tail_out, int *has_mtp_out,
    uint16_t *d_ple_conv, float *const d_gdn_states[QW_GDN_LAYERS],
    uint16_t *const d_gdn_convs[QW_GDN_LAYERS], uint16_t *const d_qsa_tails[QW_QSA_LAYERS],
    cudaStream_t stream
) {
    return qw_snapshot_restore_mrope(
        pool, snap_idx, NULL, NULL, ple_host_out, d_final_hidden_out, has_final_hidden_out,
        d_mtp_last_res_out, d_mtp_tail_out, has_mtp_out,
        d_ple_conv, d_gdn_states, d_gdn_convs, d_qsa_tails, stream);
}

int qw_snapshot_restore(
    const qw_snapshot_pool *pool, int snap_idx, qw_ple_state *ple_host_out,
    uint16_t *d_final_hidden_out, int *has_final_hidden_out, uint16_t *d_ple_conv,
    float *const d_gdn_states[QW_GDN_LAYERS], uint16_t *const d_gdn_convs[QW_GDN_LAYERS],
    uint16_t *const d_qsa_tails[QW_QSA_LAYERS], cudaStream_t stream
) {
    return qw_snapshot_restore_mrope(
        pool, snap_idx, NULL, NULL, ple_host_out, d_final_hidden_out, has_final_hidden_out,
        NULL, NULL, NULL, d_ple_conv, d_gdn_states, d_gdn_convs, d_qsa_tails, stream);
}
