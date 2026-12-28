#include "kv_internal.h"
#include "kernels/batch_decode.h"

#include <string.h>

typedef struct {
    uint8_t *snap_kv_base;
    qw_kv_block_i8 *host_kv_layer;
    const int32_t *blk_table_host;
    int n_blocks;
    int is_save; /* 1 = host_kv -> snap, 0 = snap -> host_kv */
} kv_paged_host_copy_ctx;

static void kv_paged_host_copy_worker(int tid, int n_threads, void *arg) {
    const kv_paged_host_copy_ctx *c = (const kv_paged_host_copy_ctx *)arg;
    int part = (c->n_blocks + n_threads - 1) / n_threads;
    int start_lb = tid * part;
    if (start_lb >= c->n_blocks) return;
    int end_lb = start_lb + part;
    if (end_lb > c->n_blocks) end_lb = c->n_blocks;
    const size_t bs = sizeof(qw_kv_block_i8);
    if (c->is_save) {
        for (int lb = start_lb; lb < end_lb; lb++) {
            int32_t pb = c->blk_table_host[lb];
            memcpy(c->snap_kv_base + (size_t)lb * bs, c->host_kv_layer + pb, bs);
        }
    } else {
        for (int lb = start_lb; lb < end_lb; lb++) {
            int32_t pb = c->blk_table_host[lb];
            memcpy(c->host_kv_layer + pb, c->snap_kv_base + (size_t)lb * bs, bs);
        }
    }
}

static void kv_paged_host_copy_mt(
    uint8_t *snap_kv_base,
    qw_kv_block_i8 *host_kv_layer,
    const int32_t *blk_table_host,
    int n_blocks,
    int is_save
) {
    if (n_blocks <= 0) return;
    kv_paged_host_copy_ctx ctx = { snap_kv_base, host_kv_layer, blk_table_host, n_blocks, is_save };
    if (n_blocks < 64) {
        kv_paged_host_copy_worker(0, 1, &ctx);
        return;
    }
    qw_host_par_run(kv_paged_host_copy_worker, &ctx);
}

#define KV_MAX_DIRECT_RUNS 64

typedef struct {
    int32_t pb_start;
    int32_t slot_start;
    int len;
} kv_hot_run;

/*
 * Detect maximal contiguous (pb, slot) hot runs across logical blocks [0..n_kv-1].
 * Covers both ascending identity (seq 0) and descending (seq 1..3) allocations in 1-2 DMA ops,
 * eliminating the second CPU copy + scratch_dev bounce + scatter_vram kernel!
 * Returns run count in [0..KV_MAX_DIRECT_RUNS], or -1 if fragmented beyond KV_MAX_DIRECT_RUNS.
 */
static int kv_build_hot_runs(
    const qw_kv_tiered *kv,
    const int32_t *bt_host,
    int n_kv,
    kv_hot_run runs[KV_MAX_DIRECT_RUNS]
) {
    int n_runs = 0;
    int has_cur = 0;
    kv_hot_run cur = {0, 0, 0};
    for (int lb = 0; lb < n_kv; lb++) {
        int32_t pb = bt_host[lb];
        if (pb < 0 || pb >= kv->max_blocks) continue;
        int32_t sl = kv->phys_to_hot[pb];
        if (sl < 0) {
            if (has_cur) {
                if (n_runs >= KV_MAX_DIRECT_RUNS) return -1;
                runs[n_runs++] = cur;
                has_cur = 0;
            }
            continue;
        }
        if (!has_cur) {
            cur.pb_start = pb;
            cur.slot_start = sl;
            cur.len = 1;
            has_cur = 1;
        } else if (pb == cur.pb_start + cur.len && sl == cur.slot_start + cur.len) {
            cur.len++;
        } else if (pb == cur.pb_start - 1 && sl == cur.slot_start - 1) {
            cur.pb_start = pb;
            cur.slot_start = sl;
            cur.len++;
        } else {
            if (n_runs >= KV_MAX_DIRECT_RUNS) return -1;
            runs[n_runs++] = cur;
            cur.pb_start = pb;
            cur.slot_start = sl;
            cur.len = 1;
        }
    }
    if (has_cur) {
        if (n_runs >= KV_MAX_DIRECT_RUNS) return -1;
        runs[n_runs++] = cur;
    }
    return n_runs;
}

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
) {
    if (!kv || !snap || !blk_table_host || !blk_table_dev || !tail_bufs ||
        !pinned_stage || stage_bytes < sizeof(qw_kv_block_i8) ||
        !scratch_dev || scratch_bytes < sizeof(qw_kv_block_i8)) {
        return -1;
    }
    if (pos < 0 || pos > kv->max_context || mtp_pos < 0 || mtp_pos > kv->max_context) return -1;
    int nl = kv->num_layers;
    if (nl <= 0 || nl > QW_KV_MAX_QSA_LAYERS) return -1;
    if (nl <= QW_KV_NUM_QSA_LAYERS) mtp_pos = 0;

    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        snap->valid = 0;
        return -1;
    }

    int kv_b[QW_KV_MAX_QSA_LAYERS];
    int pk_b[QW_KV_MAX_QSA_LAYERS];
    size_t kvo[QW_KV_MAX_QSA_LAYERS];
    size_t pqo[QW_KV_MAX_QSA_LAYERS];
    size_t pso[QW_KV_MAX_QSA_LAYERS];
    size_t need = qw_kv_snapshot_layout(pos, mtp_pos, nl, kv_b, pk_b, kvo, pqo, pso, NULL);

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

    memset(snap->tail_buf, 0, sizeof(snap->tail_buf));
    for (int l = 0; l < nl; l++) {
        if (tail_bufs[l] &&
            cudaMemcpyAsync(snap->tail_buf[l], tail_bufs[l], 4u * 128u * sizeof(uint16_t),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
            (void)cudaStreamSynchronize(stream);
            snap->valid = 0;
            return -1;
        }
    }

    size_t win_bytes = (stage_bytes < scratch_bytes) ? stage_bytes : scratch_bytes;
    size_t chunk_kv = win_bytes / sizeof(qw_kv_block_i8);
    size_t chunk_pk = (win_bytes > 512u) ? ((win_bytes - 512u) / (128u + sizeof(float))) : 0;
    if (chunk_kv < 1 || chunk_pk < 1) {
        (void)cudaStreamSynchronize(stream);
        snap->valid = 0;
        return -1;
    }

    int failed = 0;

    /* Fast overlapped path when has_host_tier == 1 and all layers' pooled_k fit in staging window:
     * queue all 11 layers' pooled_k gathers + async D2H, run 4-thread host_kv copy behind them, 1 sync! */
    size_t pk_stage_total = 0;
    size_t st_pkq_off[QW_KV_MAX_QSA_LAYERS] = {0};
    size_t st_pks_off[QW_KV_MAX_QSA_LAYERS] = {0};
    for (int l = 0; l < nl; l++) {
        if (pk_b[l] <= 0) continue;
        size_t qb = (size_t)pk_b[l] * 128u;
        size_t sb = (size_t)pk_b[l] * sizeof(float);
        st_pkq_off[l] = pk_stage_total;
        pk_stage_total += qw_kv_align256(qb);
        st_pks_off[l] = pk_stage_total;
        pk_stage_total += qw_kv_align256(sb);
    }
    int overlap_pk = (kv->has_host_tier && pk_stage_total > 0 && pk_stage_total <= win_bytes);

    if (overlap_pk) {
        for (int l = 0; !failed && l < nl; l++) {
            if (pk_b[l] <= 0) continue;
            size_t qb = (size_t)pk_b[l] * 128u;
            size_t sb = (size_t)pk_b[l] * sizeof(float);
            int8_t *dq = (int8_t *)((uint8_t *)scratch_dev + st_pkq_off[l]);
            float *ds = (float *)((uint8_t *)scratch_dev + st_pks_off[l]);
            if (qw_kv_paged_gather_pooled(
                    kv->pooled_k_q[l], kv->pooled_k_s[l], blk_table_dev,
                    0, pk_b[l], dq, ds, stream) != cudaSuccess ||
                cudaMemcpyAsync(pinned_stage + st_pkq_off[l], dq, qb, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                cudaMemcpyAsync(pinned_stage + st_pks_off[l], ds, sb, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                failed = 1;
                break;
            }
        }
        /* Overlap single-barrier 4-thread CPU copy of all nl host_kv_host layers behind async GPU gather + D2H! */
        if (!failed && qw_kv_save_host_layers_mt(snap->buf, kv->host_kv_host, blk_table_host, kv_b, kvo, nl) != 0) {
            failed = 1;
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) failed = 1;
        if (!failed) {
            for (int l = 0; l < nl; l++) {
                if (pk_b[l] <= 0) continue;
                memcpy(snap->buf + pqo[l], pinned_stage + st_pkq_off[l], (size_t)pk_b[l] * 128u);
                memcpy(snap->buf + pso[l], pinned_stage + st_pks_off[l], (size_t)pk_b[l] * sizeof(float));
            }
        }
    } else {
        int use_dbuf = (kv->stage_ev[0] != NULL && kv->stage_ev[1] != NULL &&
                        qw_kv_align_down256(win_bytes / 2u) >= sizeof(qw_kv_block_i8) &&
                        qw_kv_align_down256(win_bytes / 2u) >= 1024u);
        size_t slot_bytes = use_dbuf ? qw_kv_align_down256(win_bytes / 2u) : win_bytes;
        size_t db_chunk_kv = slot_bytes / sizeof(qw_kv_block_i8);
        size_t db_chunk_pk = (slot_bytes > 512u) ? ((slot_bytes - 512u) / (128u + sizeof(float))) : 0;
        uint8_t *st_buf[2] = { pinned_stage, use_dbuf ? (pinned_stage + slot_bytes) : pinned_stage };
        uint8_t *dv_buf[2] = { (uint8_t *)scratch_dev, use_dbuf ? ((uint8_t *)scratch_dev + slot_bytes) : (uint8_t *)scratch_dev };

        /* 1. Save KV blocks across all layers (1-barrier host pool or double-buffered D2H when !has_host_tier!). */
        if (kv->has_host_tier) {
            if (!failed && qw_kv_save_host_layers_mt(snap->buf, kv->host_kv_host, blk_table_host, kv_b, kvo, nl) != 0) {
                failed = 1;
            }
        } else {
            int cur = 0;
            int pend_valid = 0;
            int pend_slot = 0;
            uint8_t *pend_dst = NULL;
            size_t pend_bytes = 0;
            for (int l = 0; !failed && l < nl; l++) {
                int done = 0;
                while (done < kv_b[l] && !failed) {
                    int n = kv_b[l] - done;
                    if ((size_t)n > db_chunk_kv) n = (int)db_chunk_kv;
                    size_t nb = (size_t)n * sizeof(qw_kv_block_i8);
                    uint8_t *dst_ptr = snap->buf + kvo[l] + (size_t)done * sizeof(qw_kv_block_i8);
                    if (use_dbuf) {
                        if (qw_kv_paged_gather_vram(
                                kv->vram_kv[l], kv->vram_slot[l], blk_table_dev,
                                done, n, (qw_kv_block_i8 *)dv_buf[cur], stream) != cudaSuccess ||
                            cudaMemcpyAsync(st_buf[cur], dv_buf[cur], nb, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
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
                        pend_bytes = nb;
                        cur ^= 1;
                    } else {
                        if (qw_kv_paged_gather_vram(
                                kv->vram_kv[l], kv->vram_slot[l], blk_table_dev,
                                done, n, (qw_kv_block_i8 *)dv_buf[0], stream) != cudaSuccess ||
                            cudaMemcpyAsync(st_buf[0], dv_buf[0], nb, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                            cudaStreamSynchronize(stream) != cudaSuccess) {
                            failed = 1;
                            break;
                        }
                        qw_kv_par_memcpy(dst_ptr, st_buf[0], nb);
                    }
                    done += n;
                }
            }
            if (!failed && pend_valid) {
                if (cudaEventSynchronize(kv->stage_ev[pend_slot]) != cudaSuccess) {
                    failed = 1;
                } else {
                    qw_kv_par_memcpy(pend_dst, st_buf[pend_slot], pend_bytes);
                }
            }
        }

        /* 2. Save pooled indexer keys across all layers (double-buffered gather + D2H). */
        {
            int cur = 0;
            int pend_valid = 0;
            int pend_slot = 0;
            uint8_t *pend_q_dst = NULL;
            uint8_t *pend_s_dst = NULL;
            size_t pend_qb = 0;
            size_t pend_s_off = 0;
            size_t pend_sb = 0;
            for (int l = 0; !failed && l < nl; l++) {
                int done = 0;
                while (done < pk_b[l] && !failed) {
                    int n = pk_b[l] - done;
                    if ((size_t)n > db_chunk_pk) n = (int)db_chunk_pk;
                    size_t qb = (size_t)n * 128u;
                    size_t s_off = qw_kv_align256(qb);
                    size_t sb = (size_t)n * sizeof(float);
                    int8_t *dq = (int8_t *)dv_buf[cur];
                    float *ds = (float *)(dv_buf[cur] + s_off);
                    uint8_t *q_dst = snap->buf + pqo[l] + (size_t)done * 128u;
                    uint8_t *s_dst = snap->buf + pso[l] + (size_t)done * sizeof(float);
                    if (use_dbuf) {
                        if (qw_kv_paged_gather_pooled(
                                kv->pooled_k_q[l], kv->pooled_k_s[l], blk_table_dev,
                                done, n, dq, ds, stream) != cudaSuccess ||
                            cudaMemcpyAsync(st_buf[cur], dq, qb, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                            cudaMemcpyAsync(st_buf[cur] + s_off, ds, sb, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                            cudaEventRecord(kv->stage_ev[cur], stream) != cudaSuccess) {
                            failed = 1;
                            break;
                        }
                        if (pend_valid) {
                            if (cudaEventSynchronize(kv->stage_ev[pend_slot]) != cudaSuccess) {
                                failed = 1;
                                break;
                            }
                            memcpy(pend_q_dst, st_buf[pend_slot], pend_qb);
                            memcpy(pend_s_dst, st_buf[pend_slot] + pend_s_off, pend_sb);
                        }
                        pend_valid = 1;
                        pend_slot = cur;
                        pend_q_dst = q_dst;
                        pend_s_dst = s_dst;
                        pend_qb = qb;
                        pend_s_off = s_off;
                        pend_sb = sb;
                        cur ^= 1;
                    } else {
                        if (qw_kv_paged_gather_pooled(
                                kv->pooled_k_q[l], kv->pooled_k_s[l], blk_table_dev,
                                done, n, dq, ds, stream) != cudaSuccess ||
                            cudaMemcpyAsync(st_buf[0], dq, qb, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                            cudaMemcpyAsync(st_buf[0] + s_off, ds, sb, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                            cudaStreamSynchronize(stream) != cudaSuccess) {
                            failed = 1;
                            break;
                        }
                        memcpy(q_dst, st_buf[0], qb);
                        memcpy(s_dst, st_buf[0] + s_off, sb);
                    }
                    done += n;
                }
            }
            if (!failed && pend_valid) {
                if (cudaEventSynchronize(kv->stage_ev[pend_slot]) != cudaSuccess) {
                    failed = 1;
                } else {
                    memcpy(pend_q_dst, st_buf[pend_slot], pend_qb);
                    memcpy(pend_s_dst, st_buf[pend_slot] + pend_s_off, pend_sb);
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
) {
    if (!kv || !snap || !snap->valid || seq_id < 0 || seq_id >= QW_KV_MAX_BATCH ||
        !tail_bufs_dst || !pinned_stage || stage_bytes < sizeof(qw_kv_block_i8) ||
        !scratch_dev || scratch_bytes < sizeof(qw_kv_block_i8)) {
        return -1;
    }
    int nl = kv->num_layers;
    if (nl <= 0 || nl > QW_KV_MAX_QSA_LAYERS || snap->num_layers != nl) return -1;

    int eff_pos = (max_pos < snap->pos) ? max_pos : snap->pos;
    int eff_mtp = (nl > QW_KV_NUM_QSA_LAYERS)
        ? ((max_mtp_pos < snap->mtp_pos) ? max_mtp_pos : snap->mtp_pos) : 0;
    if (eff_pos < 0) eff_pos = 0;
    if (eff_mtp < 0) eff_mtp = 0;
    if (eff_pos > kv->max_context || eff_mtp > kv->max_context) return -1;

    if (eff_pos == 0 && eff_mtp == 0) {
        for (int l = 0; l < nl; l++) {
            if (tail_bufs_dst[l] &&
                cudaMemsetAsync(tail_bufs_dst[l], 0, 4u * 128u * sizeof(uint16_t), stream) != cudaSuccess) {
                return -1;
            }
        }
        return (cudaStreamSynchronize(stream) == cudaSuccess) ? 0 : -1;
    }
    if (!snap->buf) return -1;

    int n_kv_trunk = (eff_pos > 0) ? ((eff_pos + QW_KV_BLOCK_TOKENS - 1) / QW_KV_BLOCK_TOKENS) : 0;
    int n_kv_mtp = (nl > QW_KV_NUM_QSA_LAYERS && eff_mtp > 0)
        ? ((eff_mtp + QW_KV_BLOCK_TOKENS - 1) / QW_KV_BLOCK_TOKENS) : 0;
    int n_kv_alloc = (n_kv_trunk > n_kv_mtp) ? n_kv_trunk : n_kv_mtp;
    if (n_kv_alloc > kv->max_blocks) return -1;

    /* Allocate fresh physical blocks & set vram_slot[0..nl-1] + upload blk_table[seq_id]. */
    if (qw_kv_paged_ensure_range(kv, seq_id, 0, n_kv_alloc, prefer_identity,
                                 pinned_blks, n_pinned, stream) != 0) {
        return -1;
    }

    size_t win_bytes = (stage_bytes < scratch_bytes) ? stage_bytes : scratch_bytes;
    int use_dbuf = (kv->stage_ev[0] != NULL && kv->stage_ev[1] != NULL &&
                    qw_kv_align_down256(win_bytes / 2u) >= sizeof(qw_kv_block_i8) &&
                    qw_kv_align_down256(win_bytes / 2u) >= 1024u);
    size_t slot_bytes = use_dbuf ? qw_kv_align_down256(win_bytes / 2u) : win_bytes;
    size_t chunk_kv = slot_bytes / sizeof(qw_kv_block_i8);
    size_t chunk_pk = (slot_bytes > 512u) ? ((slot_bytes - 512u) / (128u + sizeof(float))) : 0;
    if (chunk_kv < 1 || chunk_pk < 1) {
        qw_kv_paged_free_seq_blocks(kv, seq_id, n_kv_alloc);
        return -1;
    }

    uint8_t *st_buf[2] = { pinned_stage, use_dbuf ? (pinned_stage + slot_bytes) : pinned_stage };
    uint8_t *dv_buf[2] = { (uint8_t *)scratch_dev, use_dbuf ? ((uint8_t *)scratch_dev + slot_bytes) : (uint8_t *)scratch_dev };
    int in_flight[2] = {0, 0};
    int cur = 0;

    const int32_t *bt_host = kv->blk_tables_host[seq_id];
    const int32_t *bt_dev = kv->blk_tables_dev[seq_id];
    int failed = 0;

    for (int l = 0; !failed && l < nl; l++) {
        if (tail_bufs_dst[l] &&
            cudaMemcpyAsync(tail_bufs_dst[l], snap->tail_buf[l], 4u * 128u * sizeof(uint16_t),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            failed = 1;
            break;
        }
    }

    /* Precompute direct contiguous (pb -> hot_slot) runs when has_host_tier == 1 (eliminates 2nd CPU copy!). */
    kv_hot_run runs_trunk[KV_MAX_DIRECT_RUNS];
    kv_hot_run runs_mtp[KV_MAX_DIRECT_RUNS];
    int n_runs_trunk = -1;
    int n_runs_mtp = -1;
    int runs_trunk_nkv = 0;
    int runs_mtp_nkv = 0;
    if (kv->has_host_tier) {
        int eff_t = (n_kv_trunk <= snap->kv_blocks[0]) ? n_kv_trunk : snap->kv_blocks[0];
        if (eff_t > 0) {
            n_runs_trunk = kv_build_hot_runs(kv, bt_host, eff_t, runs_trunk);
            runs_trunk_nkv = eff_t;
        }
        if (nl > QW_KV_NUM_QSA_LAYERS) {
            int eff_m = (n_kv_mtp <= snap->kv_blocks[QW_KV_NUM_QSA_LAYERS])
                ? n_kv_mtp : snap->kv_blocks[QW_KV_NUM_QSA_LAYERS];
            if (eff_m == eff_t && n_runs_trunk >= 0) {
                memcpy(runs_mtp, runs_trunk, (size_t)n_runs_trunk * sizeof(kv_hot_run));
                n_runs_mtp = n_runs_trunk;
                runs_mtp_nkv = eff_m;
            } else if (eff_m > 0) {
                n_runs_mtp = kv_build_hot_runs(kv, bt_host, eff_m, runs_mtp);
                runs_mtp_nkv = eff_m;
            }
        }
    }

    /* 1. Pipeline pooled indexer keys across all layers using double-buffered pinned+device staging (0 stream syncs!). */
    for (int l = 0; !failed && l < nl; l++) {
        int l_pos = (l < QW_KV_NUM_QSA_LAYERS) ? eff_pos : eff_mtp;
        int n_pk = (l_pos > 0) ? (l_pos / QW_KV_BLOCK_TOKENS) : 0;
        if (n_pk > snap->pool_blocks[l]) n_pk = snap->pool_blocks[l];
        int done = 0;
        while (done < n_pk && !failed) {
            int n = n_pk - done;
            if ((size_t)n > chunk_pk) n = (int)chunk_pk;
            size_t qb = (size_t)n * 128u;
            size_t s_off = qw_kv_align256(qb);
            size_t sb = (size_t)n * sizeof(float);
            if (in_flight[cur]) {
                cudaError_t werr = use_dbuf
                    ? cudaEventSynchronize(kv->stage_ev[cur])
                    : cudaStreamSynchronize(stream);
                if (werr != cudaSuccess) { failed = 1; break; }
                in_flight[cur] = 0;
            }
            memcpy(st_buf[cur], snap->buf + snap->pkq_off[l] + (size_t)done * 128u, qb);
            memcpy(st_buf[cur] + s_off, snap->buf + snap->pks_off[l] + (size_t)done * sizeof(float), sb);
            int8_t *dq = (int8_t *)dv_buf[cur];
            float *ds = (float *)(dv_buf[cur] + s_off);
            if (cudaMemcpyAsync(dv_buf[cur], st_buf[cur], s_off + sb, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                qw_kv_paged_scatter_pooled(
                    dq, ds, bt_dev, done, n,
                    kv->pooled_k_q[l], kv->pooled_k_s[l], stream) != cudaSuccess) {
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
    }

    /* 2. Restore KV blocks across all layers (direct H2D from pinned host_kv_host[l] or double-buffered scatter; 0 syncs!). */
    for (int l = 0; !failed && l < nl; l++) {
        int n_kv = (l < QW_KV_NUM_QSA_LAYERS) ? n_kv_trunk : n_kv_mtp;
        if (n_kv > snap->kv_blocks[l]) n_kv = snap->kv_blocks[l];
        if (n_kv <= 0) continue;

        if (kv->has_host_tier) {
            if (!kv->host_kv_host[l]) {
                failed = 1;
                break;
            }
            /* Populate pinned host_kv_host[l] with persistent 4-thread pool (overlaps with GPU DMA of layer l-1!). */
            kv_paged_host_copy_mt(snap->buf + snap->kv_off[l], kv->host_kv_host[l], bt_host, n_kv, 0);

            int n_runs = (l < QW_KV_NUM_QSA_LAYERS)
                ? ((n_kv == runs_trunk_nkv) ? n_runs_trunk : -1)
                : ((n_kv == runs_mtp_nkv) ? n_runs_mtp : -1);
            const kv_hot_run *runs = (l < QW_KV_NUM_QSA_LAYERS) ? runs_trunk : runs_mtp;
            if (n_runs >= 0) {
                for (int r = 0; r < n_runs; r++) {
                    if (cudaMemcpyAsync(
                            kv->vram_kv[l] + runs[r].slot_start,
                            kv->host_kv_host[l] + runs[r].pb_start,
                            (size_t)runs[r].len * sizeof(qw_kv_block_i8),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                        failed = 1;
                        break;
                    }
                }
                continue;
            }
        }

        /* Fragmented hot blocks or !has_host_tier: double-buffered async H2D + scatter_vram (0 stream syncs!). */
        int done = 0;
        while (done < n_kv && !failed) {
            int n = n_kv - done;
            if ((size_t)n > chunk_kv) n = (int)chunk_kv;
            int any_hot = !kv->has_host_tier;
            if (!any_hot) {
                for (int k = 0; k < n; k++) {
                    int32_t pb = bt_host[done + k];
                    if (pb >= 0 && pb < kv->max_blocks && kv->phys_to_hot[pb] >= 0) {
                        any_hot = 1;
                        break;
                    }
                }
            }
            if (any_hot) {
                size_t nb = (size_t)n * sizeof(qw_kv_block_i8);
                if (in_flight[cur]) {
                    cudaError_t werr = use_dbuf
                        ? cudaEventSynchronize(kv->stage_ev[cur])
                        : cudaStreamSynchronize(stream);
                    if (werr != cudaSuccess) { failed = 1; break; }
                    in_flight[cur] = 0;
                }
                qw_kv_par_memcpy(st_buf[cur],
                                 snap->buf + snap->kv_off[l] + (size_t)done * sizeof(qw_kv_block_i8),
                                 nb);
                if (cudaMemcpyAsync(dv_buf[cur], st_buf[cur], nb, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                    qw_kv_paged_scatter_vram(
                        (const qw_kv_block_i8 *)dv_buf[cur], kv->vram_slot[l], bt_dev,
                        done, n, kv->vram_kv[l], stream) != cudaSuccess) {
                    failed = 1;
                    break;
                }
                if (use_dbuf && cudaEventRecord(kv->stage_ev[cur], stream) != cudaSuccess) {
                    failed = 1;
                    break;
                }
                in_flight[cur] = 1;
                if (use_dbuf) cur ^= 1;
            }
            done += n;
        }
    }

    /* Single final stream synchronization at end of restore! */
    if (cudaStreamSynchronize(stream) != cudaSuccess) failed = 1;
    if (failed) {
        qw_kv_paged_free_seq_blocks(kv, seq_id, n_kv_alloc);
        return -1;
    }
    return 0;
}
