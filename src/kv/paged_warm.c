#include "kv_internal.h"

#include <stdlib.h>

typedef struct {
    int32_t pb;
    int32_t sl;
    int32_t ev;
} kv_warm_op;

static int kv_cmp_i32_asc(const void *a, const void *b) {
    int32_t va = *(const int32_t *)a;
    int32_t vb = *(const int32_t *)b;
    return (va > vb) - (va < vb);
}

static int kv_cmp_warm_op_pb(const void *a, const void *b) {
    int32_t va = ((const kv_warm_op *)a)->pb;
    int32_t vb = ((const kv_warm_op *)b)->pb;
    return (va > vb) - (va < vb);
}

static int kv_is_sorted_i32(const int32_t *a, int n) {
    for (int i = 1; i < n; i++) {
        if (a[i] < a[i - 1]) return 0;
    }
    return 1;
}

static void kv_warm_clear_gpu_slots(
    qw_kv_tiered *kv,
    const kv_warm_op *ops,
    int count,
    int32_t *b_pb,
    int32_t *b_sl,
    int32_t *b_ev,
    cudaStream_t stream
) {
    for (int off = 0; off < count; off += QW_KV_SLOT_OP_MAX) {
        int chunk = count - off;
        if (chunk > QW_KV_SLOT_OP_MAX) chunk = QW_KV_SLOT_OP_MAX;
        for (int i = 0; i < chunk; i++) {
            b_pb[i] = ops[off + i].pb;
            b_sl[i] = -1;
            b_ev[i] = -1;
        }
        (void)qw_kv_paged_apply_slot_ops(kv, b_pb, b_sl, b_ev, chunk, stream);
    }
}

int qw_kv_paged_warm_shared_blocks(
    qw_kv_tiered *kv,
    int seq_id,
    int n_blks,
    const int32_t *pinned_blks,
    int n_pinned,
    cudaStream_t stream
) {
    if (!kv || seq_id < 0 || seq_id >= QW_KV_MAX_BATCH || n_blks < 0 || n_blks > kv->max_blocks) {
        return -1;
    }
    if (n_blks == 0 || !kv->has_host_tier || kv->hot_blocks <= 0) return 0;
    if (!kv->blk_tables_host[seq_id] || !kv->phys_to_hot || !kv->hot_owner || !kv->phys_active_refcnt) {
        return -1;
    }
    int nl = (kv->num_layers > 0 && kv->num_layers <= QW_KV_MAX_QSA_LAYERS)
                 ? kv->num_layers : QW_KV_NUM_QSA_LAYERS;
    for (int l = 0; l < nl; l++) {
        if (!kv->host_kv_host[l] || !kv->vram_kv[l]) return -1;
    }
    if (!qw_kv_paged_seq_has_cold(kv, seq_id, n_blks)) return 0;

    int hot = kv->hot_blocks;
    int max_b = kv->max_blocks;
    int n_free_total = (kv->n_hot_used < hot) ? (hot - kv->n_hot_used) : 0;
    int first_idle_step = 0;
    if (n_free_total == 0) {
        int found = 0;
        for (int i = 0; i < hot; i++) {
            int cand = (kv->next_evict_slot + i) % hot;
            int32_t owner = kv->hot_owner[cand];
            if (owner >= 0 && owner < max_b && kv->phys_active_refcnt[owner] == 0u &&
                !qw_kv_is_pinned_blk(owner, pinned_blks, n_pinned)) {
                first_idle_step = i;
                found = 1;
                break;
            }
        }
        if (!found) return 0;
    }

    int cap_cold = (n_blks < hot) ? n_blks : hot;
    int32_t *cold_pbs = (int32_t *)malloc((size_t)cap_cold * sizeof(int32_t));
    if (!cold_pbs) return -1;

    /* Collect cold blocks in priority order: sink blocks [0..63] first, then recent tail downward. */
    const int32_t *bt = kv->blk_tables_host[seq_id];
    int sink_end = (n_blks < 64) ? n_blks : 64;
    int n_cold = 0;
    for (int lb = 0; lb < sink_end && n_cold < cap_cold; lb++) {
        int32_t pb = bt[lb];
        if (pb >= 0 && pb < max_b && kv->phys_to_hot[pb] < 0) cold_pbs[n_cold++] = pb;
    }
    for (int lb = n_blks - 1; lb >= sink_end && n_cold < cap_cold; lb--) {
        int32_t pb = bt[lb];
        if (pb >= 0 && pb < max_b && kv->phys_to_hot[pb] < 0) cold_pbs[n_cold++] = pb;
    }
    if (n_cold == 0) {
        free(cold_pbs);
        return 0;
    }

    /* Single clock sweep for unpinned idle radix slots only if free slots alone are insufficient. */
    int32_t *idle_slots = NULL;
    int n_idle = 0;
    if (n_cold > n_free_total) {
        int idle_need = n_cold - n_free_total;
        idle_slots = (int32_t *)malloc((size_t)idle_need * sizeof(int32_t));
        if (!idle_slots) {
            free(cold_pbs);
            return -1;
        }
        for (int i = first_idle_step; i < hot && n_idle < idle_need; i++) {
            int cand = (kv->next_evict_slot + i) % hot;
            int32_t owner = kv->hot_owner[cand];
            if (owner >= 0 && owner < max_b && kv->phys_active_refcnt[owner] == 0u &&
                !qw_kv_is_pinned_blk(owner, pinned_blks, n_pinned)) {
                idle_slots[n_idle++] = cand;
            }
        }
    }

    int n_promote = n_free_total + n_idle;
    if (n_promote > n_cold) n_promote = n_cold;
    if (n_promote == 0) {
        free(idle_slots);
        free(cold_pbs);
        return 0;
    }

    int32_t *rem_pbs = (int32_t *)malloc((size_t)n_promote * sizeof(int32_t));
    int32_t *rem_slots = (int32_t *)malloc((size_t)n_promote * sizeof(int32_t));
    kv_warm_op *ops = (kv_warm_op *)malloc((size_t)n_promote * sizeof(kv_warm_op));
    if (!rem_pbs || !rem_slots || !ops) {
        free(ops);
        free(rem_slots);
        free(rem_pbs);
        free(idle_slots);
        free(cold_pbs);
        return -1;
    }

    int old_next_evict = kv->next_evict_slot;
    int n_ops = 0;
    int n_rem = 0;

    /* Pass A: claim free identity ring slots (pb % hot) first to preserve B=1 fast-path eligibility. */
    for (int i = 0; i < n_promote; i++) {
        int32_t pb = cold_pbs[i];
        if (kv->phys_to_hot[pb] >= 0) continue;
        int32_t pref = pb % hot;
        if (kv->hot_owner[pref] < 0) {
            kv->hot_owner[pref] = pb;
            kv->phys_to_hot[pb] = pref;
            kv->n_hot_used++;
            ops[n_ops++] = (kv_warm_op){ pb, pref, -1 };
        } else {
            rem_pbs[n_rem++] = pb;
        }
    }

    /* Pass B: pair remaining cold blocks with remaining free + idle slots in ascending order for DMA coalescing. */
    if (n_rem > 0) {
        if (!kv_is_sorted_i32(rem_pbs, n_rem)) {
            qsort(rem_pbs, (size_t)n_rem, sizeof(int32_t), kv_cmp_i32_asc);
        }
        int n_uniq = 0;
        for (int i = 0; i < n_rem; i++) {
            if (i == 0 || rem_pbs[i] != rem_pbs[i - 1]) rem_pbs[n_uniq++] = rem_pbs[i];
        }
        n_rem = n_uniq;

        int n_rem_slots = 0;
        if (kv->n_hot_used < hot) {
            for (int s = 0; s < hot && n_rem_slots < n_rem; s++) {
                if (kv->hot_owner[s] < 0) rem_slots[n_rem_slots++] = s;
            }
        }
        int n_idle_take = 0;
        while (n_rem_slots < n_rem && n_idle_take < n_idle) {
            rem_slots[n_rem_slots++] = idle_slots[n_idle_take++];
        }
        if (n_idle_take > 0) {
            kv->next_evict_slot = (idle_slots[n_idle_take - 1] + 1) % hot;
        }
        int n_pair = (n_rem < n_rem_slots) ? n_rem : n_rem_slots;
        if (n_pair > 1 && !kv_is_sorted_i32(rem_slots, n_pair)) {
            qsort(rem_slots, (size_t)n_pair, sizeof(int32_t), kv_cmp_i32_asc);
        }
        for (int i = 0; i < n_pair; i++) {
            int32_t pb = rem_pbs[i];
            int32_t sl = rem_slots[i];
            int32_t ev = kv->hot_owner[sl];
            if (ev >= 0 && ev < max_b) {
                kv->phys_to_hot[ev] = -1;
            } else {
                ev = -1;
                kv->n_hot_used++;
            }
            kv->hot_owner[sl] = pb;
            kv->phys_to_hot[pb] = sl;
            ops[n_ops++] = (kv_warm_op){ pb, sl, ev };
        }
    }

    int rc = 0;
    if (n_ops == 0) goto cleanup;

    int ops_sorted = 1;
    for (int i = 1; i < n_ops; i++) {
        if (ops[i].pb < ops[i - 1].pb) {
            ops_sorted = 0;
            break;
        }
    }
    if (!ops_sorted) {
        qsort(ops, (size_t)n_ops, sizeof(kv_warm_op), kv_cmp_warm_op_pb);
    }

    /* Update GPU vram_slot[0..nl-1] first so each 1024-op chunk finishes before async H2D bulk DMA. */
    int32_t b_pb[QW_KV_SLOT_OP_MAX];
    int32_t b_sl[QW_KV_SLOT_OP_MAX];
    int32_t b_ev[QW_KV_SLOT_OP_MAX];
    for (int off = 0; off < n_ops; off += QW_KV_SLOT_OP_MAX) {
        int chunk = n_ops - off;
        if (chunk > QW_KV_SLOT_OP_MAX) chunk = QW_KV_SLOT_OP_MAX;
        for (int i = 0; i < chunk; i++) {
            b_pb[i] = ops[off + i].pb;
            b_sl[i] = ops[off + i].sl;
            b_ev[i] = ops[off + i].ev;
        }
        if (qw_kv_paged_apply_slot_ops(kv, b_pb, b_sl, b_ev, chunk, stream) != 0) {
            for (int j = n_ops - 1; j >= 0; j--) {
                kv->phys_to_hot[ops[j].pb] = -1;
                if (j >= off) {
                    int32_t ev = ops[j].ev;
                    kv->hot_owner[ops[j].sl] = ev;
                    if (ev >= 0 && ev < max_b) kv->phys_to_hot[ev] = ops[j].sl;
                    else if (kv->n_hot_used > 0) kv->n_hot_used--;
                } else {
                    kv->hot_owner[ops[j].sl] = -1;
                    if (kv->n_hot_used > 0) kv->n_hot_used--;
                }
            }
            kv->next_evict_slot = old_next_evict;
            if (off > 0) {
                kv_warm_clear_gpu_slots(kv, ops, off, b_pb, b_sl, b_ev, stream);
            }
            rc = -1;
            goto cleanup;
        }
    }

    /* Coalesce maximal contiguous (pb_start + k, sl_start + k) runs once and DMA across all layers. */
    int n_runs = 0;
    for (int i = 0; i < n_ops; ) {
        int32_t pb_s = ops[i].pb;
        int32_t sl_s = ops[i].sl;
        int len = 1;
        while (i + len < n_ops &&
               ops[i + len].pb == pb_s + len &&
               ops[i + len].sl == sl_s + len) {
            len++;
        }
        rem_pbs[n_runs] = pb_s;
        rem_slots[n_runs] = sl_s;
        cold_pbs[n_runs] = len;
        n_runs++;
        i += len;
    }

    const size_t bs = sizeof(qw_kv_block_i8);
    for (int l = 0; l < nl; l++) {
        for (int r = 0; r < n_runs; r++) {
            if (cudaMemcpyAsync(
                    kv->vram_kv[l] + rem_slots[r],
                    kv->host_kv_host[l] + rem_pbs[r],
                    (size_t)cold_pbs[r] * bs,
                    cudaMemcpyHostToDevice,
                    stream) != cudaSuccess) {
                for (int j = 0; j < n_ops; j++) {
                    kv->phys_to_hot[ops[j].pb] = -1;
                    kv->hot_owner[ops[j].sl] = -1;
                    if (kv->n_hot_used > 0) kv->n_hot_used--;
                }
                kv_warm_clear_gpu_slots(kv, ops, n_ops, b_pb, b_sl, b_ev, stream);
                rc = -1;
                goto cleanup;
            }
        }
    }

cleanup:
    free(ops);
    free(rem_slots);
    free(rem_pbs);
    free(idle_slots);
    free(cold_pbs);
    return rc;
}
