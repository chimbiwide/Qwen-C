#define _DEFAULT_SOURCE
#include "kv_internal.h"

#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

typedef struct {
    uint8_t *snap_buf;
    qw_kv_block_i8 *const *host_kv_host;
    const int32_t *blk_table_host; /* NULL for contiguous [0..kv_b[l]-1] */
    const int *kv_b;
    const size_t *kvo;
    int nl;
    int total_blocks;
} kv_save_all_layers_ctx;

static void kv_save_all_layers_worker(int tid, int n_threads, void *arg) {
    const kv_save_all_layers_ctx *c = (const kv_save_all_layers_ctx *)arg;
    int part = (c->total_blocks + n_threads - 1) / n_threads;
    int g_start = tid * part;
    if (g_start >= c->total_blocks) return;
    int g_end = g_start + part;
    if (g_end > c->total_blocks) g_end = c->total_blocks;
    const size_t bs = sizeof(qw_kv_block_i8);
    int base = 0;
    for (int l = 0; l < c->nl; l++) {
        int nb = c->kv_b[l];
        int l_end = base + nb;
        if (nb > 0 && l_end > g_start && base < g_end) {
            int lb0 = (g_start > base) ? (g_start - base) : 0;
            int lb1 = (g_end < l_end) ? (g_end - base) : nb;
            uint8_t *dst_l = c->snap_buf + c->kvo[l];
            const qw_kv_block_i8 *src_l = c->host_kv_host[l];
            if (c->blk_table_host == NULL) {
                memcpy(dst_l + (size_t)lb0 * bs, src_l + lb0, (size_t)(lb1 - lb0) * bs);
            } else {
                for (int lb = lb0; lb < lb1; lb++) {
                    int32_t pb = c->blk_table_host[lb];
                    memcpy(dst_l + (size_t)lb * bs, src_l + pb, bs);
                }
            }
        }
        base = l_end;
    }
}

/* Save all nl layers' host_kv blocks into snap->buf in ONE persistent 4-thread pool dispatch (1 barrier vs 11!). */
QW_KV_INTERNAL int qw_kv_save_host_layers_mt(
    uint8_t *snap_buf,
    qw_kv_block_i8 *const *host_kv_host,
    const int32_t *blk_table_host,
    const int *kv_b,
    const size_t *kvo,
    int nl
) {
    int total_blocks = 0;
    for (int l = 0; l < nl; l++) {
        if (kv_b[l] > 0) {
            if (!host_kv_host[l]) return -1;
            total_blocks += kv_b[l];
        }
    }
    if (total_blocks <= 0) return 0;
    kv_save_all_layers_ctx ctx = {
        snap_buf, host_kv_host, blk_table_host, kv_b, kvo, nl, total_blocks
    };
    if (total_blocks < 64) {
        kv_save_all_layers_worker(0, 1, &ctx);
        return 0;
    }
    qw_host_par_run(kv_save_all_layers_worker, &ctx);
    return 0;
}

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
) {
    size_t off = 0;
    size_t pk_total = 0;
    for (int l = 0; l < QW_KV_MAX_QSA_LAYERS; l++) {
        if (l >= nl) {
            kv_blocks[l] = 0;
            pool_blocks[l] = 0;
            kv_off[l] = 0;
            pkq_off[l] = 0;
            pks_off[l] = 0;
            continue;
        }
        int l_pos = (l < QW_KV_NUM_QSA_LAYERS) ? pos : mtp_pos;
        int n_kv = (l_pos > 0) ? ((l_pos + QW_KV_BLOCK_TOKENS - 1) / QW_KV_BLOCK_TOKENS) : 0;
        int n_pk = (l_pos > 0) ? (l_pos / QW_KV_BLOCK_TOKENS) : 0;
        kv_blocks[l] = n_kv;
        pool_blocks[l] = n_pk;

        size_t kv_bytes = (size_t)n_kv * sizeof(qw_kv_block_i8);
        size_t pkq_bytes = (size_t)n_pk * 128u;
        size_t pks_bytes = qw_kv_align16((size_t)n_pk * sizeof(float));

        kv_off[l] = off;
        off += kv_bytes;
        pkq_off[l] = off;
        off += pkq_bytes;
        pks_off[l] = off;
        off += pks_bytes;
        pk_total += pkq_bytes + pks_bytes;
    }
    if (out_pk_total) *out_pk_total = pk_total;
    return off;
}

void qw_kv_snapshot_init(qw_kv_snapshot *snap) {
    if (!snap) return;
    memset(snap, 0, sizeof(*snap));
}

void qw_kv_snapshot_clear(qw_kv_snapshot *snap, int release_mem) {
    if (!snap) return;
    uint8_t *buf = snap->buf;
    size_t cap = snap->buf_cap;
    memset(snap, 0, sizeof(*snap));
    if (release_mem) {
        if (buf) munmap(buf, cap);
    } else {
        snap->buf = buf;
        snap->buf_cap = cap;
    }
}

void qw_kv_snapshot_free(qw_kv_snapshot *snap) {
    qw_kv_snapshot_clear(snap, 1);
}

size_t qw_kv_snapshot_bytes_needed(int pos, int mtp_pos, int num_layers) {
    if (pos < 0 || mtp_pos < 0 || num_layers <= 0 || num_layers > QW_KV_MAX_QSA_LAYERS) return 0;
    int kv_b[QW_KV_MAX_QSA_LAYERS], pk_b[QW_KV_MAX_QSA_LAYERS];
    size_t kvo[QW_KV_MAX_QSA_LAYERS], pqo[QW_KV_MAX_QSA_LAYERS], pso[QW_KV_MAX_QSA_LAYERS];
    return qw_kv_snapshot_layout(pos, mtp_pos, num_layers, kv_b, pk_b, kvo, pqo, pso, NULL);
}

QW_KV_INTERNAL int qw_kv_snapshot_ensure_cap(qw_kv_snapshot *snap, size_t need) {
    if (need <= snap->buf_cap) return 0;
    size_t new_cap = (need + QW_KV_HOST_HUGE_ALIGN - 1u) & ~(QW_KV_HOST_HUGE_ALIGN - 1u);
    if (new_cap < need) return -1;
    void *m = mmap(NULL, new_cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) return -1;
#ifdef MADV_HUGEPAGE
    (void)madvise(m, new_cap, MADV_HUGEPAGE);
#endif
    if (snap->buf) munmap(snap->buf, snap->buf_cap);
    snap->buf = (uint8_t *)m;
    snap->buf_cap = new_cap;
    return 0;
}

int qw_kv_snapshot_save(
    const qw_kv_tiered *kv,
    int pos,
    int mtp_pos,
    qw_kv_snapshot *snap,
    uint8_t *pinned_stage,
    size_t stage_bytes,
    cudaStream_t stream
) {
    if (!kv || !snap || pos < 0 || pos > kv->max_context || mtp_pos < 0 || mtp_pos > kv->max_context) {
        return -1;
    }
    int nl = kv->num_layers;
    if (nl <= 0 || nl > QW_KV_MAX_QSA_LAYERS) return -1;
    if (nl <= QW_KV_NUM_QSA_LAYERS) mtp_pos = 0;

    /* Drain stream first so all GPU writes to mapped host_kv_dev / vram_kv / pooled_k are coherent. */
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        snap->valid = 0;
        return -1;
    }

    int kv_b[QW_KV_MAX_QSA_LAYERS];
    int pk_b[QW_KV_MAX_QSA_LAYERS];
    size_t kvo[QW_KV_MAX_QSA_LAYERS];
    size_t pqo[QW_KV_MAX_QSA_LAYERS];
    size_t pso[QW_KV_MAX_QSA_LAYERS];
    size_t pk_total = 0;
    size_t need = qw_kv_snapshot_layout(pos, mtp_pos, nl, kv_b, pk_b, kvo, pqo, pso, &pk_total);

    if (need == 0) {
        snap->pos = 0;
        snap->mtp_pos = 0;
        snap->num_layers = nl;
        snap->buf_used = 0;
        memset(snap->kv_blocks, 0, sizeof(snap->kv_blocks));
        memset(snap->pool_blocks, 0, sizeof(snap->pool_blocks));
        memset(snap->tail_buf, 0, sizeof(snap->tail_buf));
        memset(snap->kv_off, 0, sizeof(snap->kv_off));
        memset(snap->pkq_off, 0, sizeof(snap->pkq_off));
        memset(snap->pks_off, 0, sizeof(snap->pks_off));
        snap->valid = 1;
        return 0;
    }

    if (qw_kv_snapshot_ensure_cap(snap, need) != 0) {
        snap->valid = 0;
        return -1;
    }

    int failed = 0;
    /* Save per-layer QSA/MTP tail_buf so qw_kv_snapshot is 100% self-contained and call-order-independent. */
    memset(snap->tail_buf, 0, sizeof(snap->tail_buf));
    for (int l = 0; !failed && l < nl; l++) {
        if (kv->tail_buf[l] &&
            cudaMemcpyAsync(snap->tail_buf[l], kv->tail_buf[l], 4u * 128u * sizeof(uint16_t),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
            failed = 1;
        }
    }
    if (kv->has_host_tier) {
        int stage_pk = (pk_total > 0 && pinned_stage != NULL && pk_total <= stage_bytes);
        size_t st_pq_off[QW_KV_MAX_QSA_LAYERS] = {0};
        size_t st_ps_off[QW_KV_MAX_QSA_LAYERS] = {0};
        if (stage_pk) {
            size_t so = 0;
            for (int l = 0; !failed && l < nl; l++) {
                if (pk_b[l] <= 0) continue;
                size_t qb = (size_t)pk_b[l] * 128u;
                size_t sb = (size_t)pk_b[l] * sizeof(float);
                st_pq_off[l] = so;
                so += qb;
                st_ps_off[l] = so;
                so += qw_kv_align16(sb);
                if (cudaMemcpyAsync(pinned_stage + st_pq_off[l], kv->pooled_k_q[l], qb,
                                    cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                    cudaMemcpyAsync(pinned_stage + st_ps_off[l], kv->pooled_k_s[l], sb,
                                    cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                    failed = 1;
                }
            }
        } else {
            for (int l = 0; !failed && l < nl; l++) {
                if (pk_b[l] <= 0) continue;
                size_t qb = (size_t)pk_b[l] * 128u;
                size_t sb = (size_t)pk_b[l] * sizeof(float);
                if (cudaMemcpyAsync(snap->buf + pqo[l], kv->pooled_k_q[l], qb,
                                    cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                    cudaMemcpyAsync(snap->buf + pso[l], kv->pooled_k_s[l], sb,
                                    cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                    failed = 1;
                }
            }
        }

        /* Overlap single-barrier 4-thread CPU copy of all nl host_kv_host layers behind async pooled_k D2H DMA! */
        if (!failed && qw_kv_save_host_layers_mt(snap->buf, kv->host_kv_host, NULL, kv_b, kvo, nl) != 0) {
            failed = 1;
        }

        if (cudaStreamSynchronize(stream) != cudaSuccess) failed = 1;
        if (!failed && stage_pk) {
            for (int l = 0; l < nl; l++) {
                if (pk_b[l] <= 0) continue;
                memcpy(snap->buf + pqo[l], pinned_stage + st_pq_off[l], (size_t)pk_b[l] * 128u);
                memcpy(snap->buf + pso[l], pinned_stage + st_ps_off[l], (size_t)pk_b[l] * sizeof(float));
            }
        }
    } else {
        /* 100% VRAM-resident KV (has_host_tier == 0): double-buffer pinned_stage with stage_ev[2]
         * to overlap 4-thread CPU qw_kv_par_memcpy behind PCIe D2H DMA (eliminates 11+ stream sync stalls!). */
        size_t half_bytes = pinned_stage ? qw_kv_align_down256(stage_bytes / 2u) : 0u;
        int use_dbuf = (kv->stage_ev[0] != NULL && kv->stage_ev[1] != NULL &&
                        half_bytes >= sizeof(qw_kv_block_i8));
        size_t slot_bytes = use_dbuf ? half_bytes : (pinned_stage ? stage_bytes : 0u);
        size_t chunk_blocks = (slot_bytes >= sizeof(qw_kv_block_i8))
            ? (slot_bytes / sizeof(qw_kv_block_i8)) : 0u;

        if (chunk_blocks > 0) {
            uint8_t *st_buf[2] = { pinned_stage, use_dbuf ? (pinned_stage + slot_bytes) : pinned_stage };
            int cur = 0;
            int pend_valid = 0;
            int pend_slot = 0;
            uint8_t *pend_dst = NULL;
            size_t pend_bytes = 0;

            for (int l = 0; !failed && l < nl; l++) {
                int done = 0;
                while (done < kv_b[l] && !failed) {
                    int n = kv_b[l] - done;
                    if ((size_t)n > chunk_blocks) n = (int)chunk_blocks;
                    size_t nbytes = (size_t)n * sizeof(qw_kv_block_i8);
                    uint8_t *dst_ptr = snap->buf + kvo[l] + (size_t)done * sizeof(qw_kv_block_i8);
                    if (use_dbuf) {
                        if (cudaMemcpyAsync(st_buf[cur], kv->vram_kv[l] + done, nbytes,
                                            cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                            cudaEventRecord(kv->stage_ev[cur], stream) != cudaSuccess) {
                            failed = 1;
                            break;
                        }
                        if (pend_valid) {
                            if (cudaEventSynchronize(kv->stage_ev[pend_slot]) != cudaSuccess) {
                                failed = 1;
                                break;
                            }
                            qw_kv_par_memcpy(pend_dst, st_buf[pend_slot], pend_bytes);
                        }
                        pend_valid = 1;
                        pend_slot = cur;
                        pend_dst = dst_ptr;
                        pend_bytes = nbytes;
                        cur ^= 1;
                    } else {
                        if (cudaMemcpyAsync(st_buf[0], kv->vram_kv[l] + done, nbytes,
                                            cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                            cudaStreamSynchronize(stream) != cudaSuccess) {
                            failed = 1;
                            break;
                        }
                        qw_kv_par_memcpy(dst_ptr, st_buf[0], nbytes);
                    }
                    done += n;
                }
            }
            for (int l = 0; !failed && l < nl; l++) {
                if (pk_b[l] <= 0) continue;
                size_t qb = (size_t)pk_b[l] * 128u;
                size_t sb = (size_t)pk_b[l] * sizeof(float);
                if (cudaMemcpyAsync(snap->buf + pqo[l], kv->pooled_k_q[l], qb,
                                    cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                    cudaMemcpyAsync(snap->buf + pso[l], kv->pooled_k_s[l], sb,
                                    cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                    failed = 1;
                }
            }
            if (!failed && pend_valid) {
                if (cudaEventSynchronize(kv->stage_ev[pend_slot]) != cudaSuccess) {
                    failed = 1;
                } else {
                    qw_kv_par_memcpy(pend_dst, st_buf[pend_slot], pend_bytes);
                }
            }
        } else {
            for (int l = 0; !failed && l < nl; l++) {
                if (kv_b[l] > 0 &&
                    cudaMemcpyAsync(snap->buf + kvo[l], kv->vram_kv[l],
                                    (size_t)kv_b[l] * sizeof(qw_kv_block_i8),
                                    cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                    failed = 1;
                }
                if (!failed && pk_b[l] > 0) {
                    size_t qb = (size_t)pk_b[l] * 128u;
                    size_t sb = (size_t)pk_b[l] * sizeof(float);
                    if (cudaMemcpyAsync(snap->buf + pqo[l], kv->pooled_k_q[l], qb,
                                        cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                        cudaMemcpyAsync(snap->buf + pso[l], kv->pooled_k_s[l], sb,
                                        cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                        failed = 1;
                    }
                }
            }
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) failed = 1;
    }

    if (failed) {
        snap->valid = 0;
        return -1;
    }

    snap->pos = pos;
    snap->mtp_pos = mtp_pos;
    snap->num_layers = nl;
    snap->buf_used = need;
    memcpy(snap->kv_blocks, kv_b, sizeof(kv_b));
    memcpy(snap->pool_blocks, pk_b, sizeof(pk_b));
    memcpy(snap->kv_off, kvo, sizeof(kvo));
    memcpy(snap->pkq_off, pqo, sizeof(pqo));
    memcpy(snap->pks_off, pso, sizeof(pso));
    snap->valid = 1;
    return 0;
}

int qw_kv_snapshot_restore(
    qw_kv_tiered *kv,
    const qw_kv_snapshot *snap,
    uint8_t *pinned_stage,
    size_t stage_bytes,
    cudaStream_t stream
) {
    if (!kv || !snap || !snap->valid) return -1;
    int nl = kv->num_layers;
    if (nl <= 0 || nl > QW_KV_MAX_QSA_LAYERS || snap->num_layers != nl) return -1;
    if (snap->pos < 0 || snap->pos > kv->max_context || snap->mtp_pos < 0 || snap->mtp_pos > kv->max_context) {
        return -1;
    }

    if (qw_kv_tiered_reset(kv, stream) != 0) {
        (void)cudaStreamSynchronize(stream);
        return -1;
    }
    if (snap->pos == 0 && snap->mtp_pos == 0) {
        return (cudaStreamSynchronize(stream) == cudaSuccess) ? 0 : -1;
    }
    if (!snap->buf) return -1;

    int hot = kv->hot_blocks;
    if (hot <= 0) return -1;

    /* Pre-build canonical circular vram_slot tables for trunk (0..9) and optional MTP (10). */
    int n_kv_trunk = snap->kv_blocks[0];
    int n_kv_mtp = (nl > QW_KV_NUM_QSA_LAYERS) ? snap->kv_blocks[QW_KV_NUM_QSA_LAYERS] : 0;
    if (n_kv_trunk > kv->max_blocks || n_kv_mtp > kv->max_blocks) return -1;

    int first_hot_t = (n_kv_trunk > hot) ? (n_kv_trunk - hot) : 0;
    int hot_cnt_t = n_kv_trunk - first_hot_t;
    int first_hot_m = (n_kv_mtp > hot) ? (n_kv_mtp - hot) : 0;
    int hot_cnt_m = n_kv_mtp - first_hot_m;

    int32_t *h_slots_t = NULL;
    int32_t *h_slots_m = NULL;
    if (hot_cnt_t > 0) {
        h_slots_t = (int32_t *)malloc((size_t)hot_cnt_t * sizeof(int32_t));
        if (!h_slots_t) return -1;
        for (int k = 0; k < hot_cnt_t; k++) h_slots_t[k] = (first_hot_t + k) % hot;
    }
    if (hot_cnt_m > 0 && n_kv_mtp != n_kv_trunk) {
        h_slots_m = (int32_t *)malloc((size_t)hot_cnt_m * sizeof(int32_t));
        if (!h_slots_m) {
            free(h_slots_t);
            return -1;
        }
        for (int k = 0; k < hot_cnt_m; k++) h_slots_m[k] = (first_hot_m + k) % hot;
    }

    int failed = 0;
    /* Restore per-layer QSA/MTP tail_buf after qw_kv_tiered_reset so restore is call-order-independent. */
    for (int l = 0; !failed && l < nl; l++) {
        if (kv->tail_buf[l] &&
            cudaMemcpyAsync(kv->tail_buf[l], snap->tail_buf[l], 4u * 128u * sizeof(uint16_t),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            failed = 1;
        }
    }
    size_t pk_total = 0;
    for (int l = 0; l < nl; l++) {
        if (snap->pool_blocks[l] > 0) {
            pk_total += (size_t)snap->pool_blocks[l] * 128u
                      + qw_kv_align16((size_t)snap->pool_blocks[l] * sizeof(float));
        }
    }

    /* 1. Restore pooled indexer keys (pooled_k_q + pooled_k_s) across all layers. */
    int stage_pk = (pk_total > 0 && pinned_stage != NULL && pk_total <= stage_bytes);
    if (stage_pk) {
        size_t so = 0;
        for (int l = 0; !failed && l < nl; l++) {
            int npk = snap->pool_blocks[l];
            if (npk <= 0) continue;
            size_t qb = (size_t)npk * 128u;
            size_t sb = (size_t)npk * sizeof(float);
            uint8_t *st_q = pinned_stage + so;
            so += qb;
            uint8_t *st_s = pinned_stage + so;
            so += qw_kv_align16(sb);
            memcpy(st_q, snap->buf + snap->pkq_off[l], qb);
            memcpy(st_s, snap->buf + snap->pks_off[l], sb);
            if (cudaMemcpyAsync(kv->pooled_k_q[l], st_q, qb, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                cudaMemcpyAsync(kv->pooled_k_s[l], st_s, sb, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                failed = 1;
            }
        }
        /* If !has_host_tier will reuse pinned_stage for vram_kv below, drain pooled_k H2D first. */
        if (!failed && !kv->has_host_tier && cudaStreamSynchronize(stream) != cudaSuccess) {
            failed = 1;
        }
    } else {
        for (int l = 0; !failed && l < nl; l++) {
            int npk = snap->pool_blocks[l];
            if (npk <= 0) continue;
            size_t qb = (size_t)npk * 128u;
            size_t sb = (size_t)npk * sizeof(float);
            if (cudaMemcpyAsync(kv->pooled_k_q[l], snap->buf + snap->pkq_off[l], qb,
                                cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                cudaMemcpyAsync(kv->pooled_k_s[l], snap->buf + snap->pks_off[l], sb,
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                failed = 1;
            }
        }
    }

    /* 2. Restore KV blocks (pipelining per-layer host_kv copy + hot VRAM H2D DMA, or double-buffered
     *    pinned staging when !has_host_tier -> 1 final sync!) and vram_slot[l]. */
    size_t half_bytes = (!kv->has_host_tier && pinned_stage) ? qw_kv_align_down256(stage_bytes / 2u) : 0u;
    int use_dbuf = (!kv->has_host_tier && kv->stage_ev[0] != NULL && kv->stage_ev[1] != NULL &&
                    half_bytes >= sizeof(qw_kv_block_i8));
    size_t slot_bytes = use_dbuf ? half_bytes
        : ((!kv->has_host_tier && pinned_stage) ? stage_bytes : 0u);
    size_t chunk_blocks = (slot_bytes >= sizeof(qw_kv_block_i8))
        ? (slot_bytes / sizeof(qw_kv_block_i8)) : 0u;
    uint8_t *st_buf[2] = { pinned_stage, use_dbuf ? (pinned_stage + slot_bytes) : pinned_stage };
    int in_flight[2] = {0, 0};
    int cur = 0;

    for (int l = 0; !failed && l < nl; l++) {
        int n_kv = snap->kv_blocks[l];
        if (n_kv <= 0) continue;
        if (n_kv > kv->max_blocks ||
            (l < QW_KV_NUM_QSA_LAYERS && n_kv != n_kv_trunk) ||
            (l >= QW_KV_NUM_QSA_LAYERS && n_kv != n_kv_mtp)) {
            failed = 1;
            break;
        }
        int first_hot = (n_kv > hot) ? (n_kv - hot) : 0;
        int hot_cnt = n_kv - first_hot;
        int start_slot = first_hot % hot;
        int first_chunk = hot - start_slot;

        if (kv->has_host_tier) {
            if (!kv->host_kv_host[l]) {
                failed = 1;
                break;
            }
            qw_kv_par_memcpy((uint8_t *)kv->host_kv_host[l], snap->buf + snap->kv_off[l],
                             (size_t)n_kv * sizeof(qw_kv_block_i8));
            if (hot_cnt <= first_chunk) {
                if (cudaMemcpyAsync(kv->vram_kv[l] + start_slot, kv->host_kv_host[l] + first_hot,
                                    (size_t)hot_cnt * sizeof(qw_kv_block_i8),
                                    cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                    failed = 1;
                    break;
                }
            } else {
                int rem_chunk = hot_cnt - first_chunk;
                if (cudaMemcpyAsync(kv->vram_kv[l] + start_slot, kv->host_kv_host[l] + first_hot,
                                    (size_t)first_chunk * sizeof(qw_kv_block_i8),
                                    cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                    cudaMemcpyAsync(kv->vram_kv[l], kv->host_kv_host[l] + first_hot + first_chunk,
                                    (size_t)rem_chunk * sizeof(qw_kv_block_i8),
                                    cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                    failed = 1;
                    break;
                }
            }
        } else {
            /* 100% VRAM-resident: hot == max_blocks >= n_kv, so first_hot == 0 and start_slot == 0. */
            if (chunk_blocks > 0) {
                int done = 0;
                while (done < n_kv && !failed) {
                    int n = n_kv - done;
                    if ((size_t)n > chunk_blocks) n = (int)chunk_blocks;
                    size_t nbytes = (size_t)n * sizeof(qw_kv_block_i8);
                    if (in_flight[cur]) {
                        cudaError_t werr = use_dbuf
                            ? cudaEventSynchronize(kv->stage_ev[cur])
                            : cudaStreamSynchronize(stream);
                        if (werr != cudaSuccess) { failed = 1; break; }
                        in_flight[cur] = 0;
                    }
                    qw_kv_par_memcpy(st_buf[cur],
                                     snap->buf + snap->kv_off[l] + (size_t)done * sizeof(qw_kv_block_i8),
                                     nbytes);
                    if (cudaMemcpyAsync(kv->vram_kv[l] + done, st_buf[cur], nbytes,
                                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                        failed = 1;
                        break;
                    }
                    if (use_dbuf && cudaEventRecord(kv->stage_ev[cur], stream) != cudaSuccess) {
                        failed = 1;
                        break;
                    }
                    in_flight[cur] = 1;
                    if (use_dbuf) cur ^= 1;
                    done += n;
                }
            } else {
                if (cudaMemcpyAsync(kv->vram_kv[l], snap->buf + snap->kv_off[l],
                                    (size_t)n_kv * sizeof(qw_kv_block_i8),
                                    cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                    failed = 1;
                    break;
                }
            }
        }

        const int32_t *slots_src = (l < QW_KV_NUM_QSA_LAYERS || n_kv_mtp == n_kv_trunk)
            ? h_slots_t : h_slots_m;
        if (!failed && hot_cnt > 0) {
            if (!slots_src ||
                cudaMemcpyAsync(kv->vram_slot[l] + first_hot, slots_src,
                                (size_t)hot_cnt * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                failed = 1;
                break;
            }
        }
    }

    /* Always drain stream before freeing host slot tables so no async H2D reads freed memory. */
    cudaError_t sync_err = cudaStreamSynchronize(stream);
    free(h_slots_t);
    free(h_slots_m);
    if (!failed && sync_err == cudaSuccess) {
        qw_kv_paged_sync_identity_seq0(kv, 0, snap->pos);
        return 0;
    }
    return -1;
}

size_t qw_kv_snapshot_ram_bytes(const qw_kv_snapshot *snap) {
    if (!snap || !snap->buf) return 0;
    return snap->buf_cap;
}
