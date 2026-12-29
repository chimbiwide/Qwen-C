#include "kv_internal.h"
#include "kernels/batch_decode.h"

#include <limits.h>
#include <string.h>

static inline void kv_phys_inc_ref(qw_kv_tiered *kv, int32_t pb, int is_active) {
    uint16_t prev = kv->phys_refcnt[pb];
    if (prev == 0u) kv->n_phys_used++;
    else if (prev == 1u) kv->n_phys_shared++;
    kv->phys_refcnt[pb] = (uint16_t)(prev + 1u);
    if (is_active) kv->phys_active_refcnt[pb]++;
}

static inline void kv_phys_dec_ref(qw_kv_tiered *kv, int32_t pb, int is_active) {
    if (is_active && kv->phys_active_refcnt[pb] > 0u) {
        kv->phys_active_refcnt[pb]--;
    }
    uint16_t prev = kv->phys_refcnt[pb];
    if (prev == 0u) return;
    uint16_t next = (uint16_t)(prev - 1u);
    kv->phys_refcnt[pb] = next;
    if (prev == 2u) {
        if (kv->n_phys_shared > 0) kv->n_phys_shared--;
    }
    if (next == 0u) {
        int32_t sl = kv->phys_to_hot[pb];
        if (sl >= 0 && sl < kv->hot_blocks && kv->hot_owner[sl] == pb) {
            kv->hot_owner[sl] = -1;
            if (kv->n_hot_used > 0) kv->n_hot_used--;
        }
        kv->phys_to_hot[pb] = -1;
        if (kv->n_phys_used > 0) kv->n_phys_used--;
    }
}

int qw_kv_paged_retain_radix(qw_kv_tiered *kv, int32_t pb) {
    if (!kv || !kv->phys_refcnt || pb < 0 || pb >= kv->max_blocks) return -1;
    if (kv->phys_refcnt[pb] == 0u || kv->phys_refcnt[pb] == UINT16_MAX) return -1;
    kv_phys_inc_ref(kv, pb, 0);
    return 0;
}

void qw_kv_paged_release_radix(qw_kv_tiered *kv, int32_t pb) {
    if (!kv || !kv->phys_refcnt || !kv->hot_owner || !kv->phys_to_hot) return;
    if (pb < 0 || pb >= kv->max_blocks) return;
    kv_phys_dec_ref(kv, pb, 0);
}

void qw_kv_paged_rollback_one(
    qw_kv_tiered *kv,
    int seq_id,
    int lb,
    int32_t pb,
    int32_t slot,
    int32_t evict_pb
) {
    if (!kv || seq_id < 0 || seq_id >= QW_KV_MAX_BATCH || lb < 0 || lb >= kv->max_blocks) return;
    if (!kv->phys_refcnt || !kv->phys_active_refcnt || !kv->hot_owner || !kv->phys_to_hot || !kv->blk_tables_host[seq_id]) {
        return;
    }
    kv->blk_tables_host[seq_id][lb] = -1;
    if (pb < 0 || pb >= kv->max_blocks) return;
    kv->phys_to_hot[pb] = -1;
    if (slot >= 0 && slot < kv->hot_blocks) {
        kv->hot_owner[slot] = evict_pb;
        if (evict_pb >= 0 && evict_pb < kv->max_blocks) {
            kv->phys_to_hot[evict_pb] = slot;
        } else if (kv->n_hot_used > 0) {
            kv->n_hot_used--;
        }
    }
    if (kv->phys_active_refcnt[pb] > 0u) kv->phys_active_refcnt[pb]--;
    uint16_t prev = kv->phys_refcnt[pb];
    if (prev > 0u) {
        if (prev == 2u && kv->n_phys_shared > 0) kv->n_phys_shared--;
        kv->phys_refcnt[pb] = (uint16_t)(prev - 1u);
        if (prev == 1u && kv->n_phys_used > 0) kv->n_phys_used--;
    }
}

void qw_kv_paged_sync_identity_seq0(qw_kv_tiered *kv, int old_pos, int new_pos) {
    if (!kv || !kv->phys_refcnt || !kv->phys_active_refcnt || !kv->hot_owner ||
        !kv->phys_to_hot || !kv->blk_tables_host[0]) {
        return;
    }
    int old_blks = (old_pos > 0) ? ((old_pos + QW_KV_BLOCK_TOKENS - 1) / QW_KV_BLOCK_TOKENS) : 0;
    int new_blks = (new_pos > 0) ? ((new_pos + QW_KV_BLOCK_TOKENS - 1) / QW_KV_BLOCK_TOKENS) : 0;
    if (old_blks > kv->max_blocks) old_blks = kv->max_blocks;
    if (new_blks > kv->max_blocks) new_blks = kv->max_blocks;
    int hot = kv->hot_blocks;
    if (hot <= 0) return;

    if (new_blks > old_blks) {
        for (int lb = old_blks; lb < new_blks; lb++) {
            int32_t cur_pb = kv->blk_tables_host[0][lb];
            if (cur_pb != lb) {
                if (cur_pb >= 0 && cur_pb < kv->max_blocks) {
                    kv_phys_dec_ref(kv, cur_pb, 1);
                }
                kv->blk_tables_host[0][lb] = lb;
                kv_phys_inc_ref(kv, lb, 1);
            }
            int slot = lb % hot;
            int32_t old_owner = kv->hot_owner[slot];
            if (old_owner >= 0 && old_owner != lb) {
                kv->phys_to_hot[old_owner] = -1;
            } else if (old_owner < 0) {
                kv->n_hot_used++;
            }
            kv->hot_owner[slot] = lb;
            kv->phys_to_hot[lb] = slot;
        }
    } else if (new_blks < old_blks) {
        for (int lb = new_blks; lb < old_blks; lb++) {
            int32_t pb = kv->blk_tables_host[0][lb];
            kv->blk_tables_host[0][lb] = -1;
            if (pb >= 0 && pb < kv->max_blocks) {
                kv_phys_dec_ref(kv, pb, 1);
            }
        }
    }
}

/* Allocate one free physical block + hot slot (triggering evict_cb on OOM), without touching blk_table. */
static int kv_paged_alloc_phys(
    qw_kv_tiered *kv,
    int seq_id,
    int prefer_pb,
    const int32_t *pinned_blks,
    int n_pinned,
    int32_t *out_pb,
    int32_t *out_slot,
    int32_t *out_evict_pb
) {
    int max_b = kv->max_blocks;
    int hot = kv->hot_blocks;
    int32_t pb = -1;

    for (;;) {
        if (prefer_pb >= 0 && prefer_pb < max_b && kv->phys_refcnt[prefer_pb] == 0u) {
            pb = prefer_pb;
        } else if (seq_id == 0) {
            for (int p = 0; p < max_b; p++) {
                if (kv->phys_refcnt[p] == 0u) {
                    pb = p;
                    break;
                }
            }
        } else {
            /* Allocate seq 1..3 downward from hot_blocks-1 so seq 0 grows identity-mapped upward from 0! */
            int top_hot = (hot < max_b) ? hot : max_b;
            for (int p = top_hot - 1; p >= 0; p--) {
                if (kv->phys_refcnt[p] == 0u) {
                    pb = p;
                    break;
                }
            }
            if (pb < 0) {
                for (int p = top_hot; p < max_b; p++) {
                    if (kv->phys_refcnt[p] == 0u) {
                        pb = p;
                        break;
                    }
                }
            }
        }
        if (pb >= 0) break;
        if (!kv->evict_cb || kv->evict_cb(kv->evict_ctx) <= 0) return -1;
    }

    kv_phys_inc_ref(kv, pb, 1);

    int32_t slot = -1;
    int32_t evict_pb = -1;

    if (pb < hot && kv->hot_owner[pb] < 0) {
        slot = pb;
        kv->hot_owner[slot] = pb;
        kv->phys_to_hot[pb] = slot;
        kv->n_hot_used++;
    } else if (kv->n_hot_used < hot) {
        for (int i = 0; i < hot; i++) {
            int cand = (kv->next_evict_slot + i) % hot;
            if (kv->hot_owner[cand] < 0) {
                slot = cand;
                kv->next_evict_slot = (cand + 1) % hot;
                kv->hot_owner[slot] = pb;
                kv->phys_to_hot[pb] = slot;
                kv->n_hot_used++;
                break;
            }
        }
    } else if (kv->has_host_tier) {
        /*
         * Pass 0: evict an unpinned idle radix-only block (phys_active_refcnt == 0).
         * Pass 1: evict an unpinned single-owner block (phys_refcnt <= 1), protecting shared multi-session prefixes.
         * Pass 2: fallback evict any unpinned block.
         */
        for (int pass = 0; pass < 3 && slot < 0; pass++) {
            for (int i = 0; i < hot; i++) {
                int cand = (kv->next_evict_slot + i) % hot;
                int32_t owner = kv->hot_owner[cand];
                if (owner < 0) {
                    slot = cand;
                    kv->next_evict_slot = (cand + 1) % hot;
                    evict_pb = -1;
                    kv->n_hot_used++;
                    kv->hot_owner[slot] = pb;
                    kv->phys_to_hot[pb] = slot;
                    break;
                }
                if (qw_kv_is_pinned_blk(owner, pinned_blks, n_pinned)) continue;
                if (pass == 0 && owner < max_b && kv->phys_active_refcnt[owner] > 0u) continue;
                if (pass == 1 && owner < max_b && kv->phys_refcnt[owner] > 1u) continue;
                slot = cand;
                kv->next_evict_slot = (cand + 1) % hot;
                evict_pb = owner;
                if (owner < max_b) {
                    kv->phys_to_hot[owner] = -1;
                }
                kv->hot_owner[slot] = pb;
                kv->phys_to_hot[pb] = slot;
                break;
            }
        }
    } else {
        /* !has_host_tier guarantees hot == max_blocks so a free slot must exist; fail safely if violated. */
        kv_phys_dec_ref(kv, pb, 1);
        return -1;
    }

    *out_pb = pb;
    *out_slot = slot;
    *out_evict_pb = evict_pb;
    return 0;
}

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
) {
    if (!kv || seq_id < 0 || seq_id >= QW_KV_MAX_BATCH || lb < 0 || lb >= kv->max_blocks) {
        return -1;
    }
    if (!kv->phys_refcnt || !kv->phys_active_refcnt || !kv->hot_owner ||
        !kv->phys_to_hot || !kv->blk_tables_host[seq_id]) {
        return -1;
    }

    int32_t existing = kv->blk_tables_host[seq_id][lb];
    if (existing >= 0) {
        if (out_pb) *out_pb = existing;
        if (out_slot) *out_slot = kv->phys_to_hot[existing];
        if (out_evict_pb) *out_evict_pb = -1;
        if (out_was_new) *out_was_new = 0;
        return 0;
    }

    int32_t pb = -1, slot = -1, evict_pb = -1;
    if (kv_paged_alloc_phys(kv, seq_id, prefer_identity ? lb : -1,
                            pinned_blks, n_pinned, &pb, &slot, &evict_pb) != 0) {
        return -1;
    }
    kv->blk_tables_host[seq_id][lb] = pb;

    if (out_pb) *out_pb = pb;
    if (out_slot) *out_slot = slot;
    if (out_evict_pb) *out_evict_pb = evict_pb;
    if (out_was_new) *out_was_new = 1;
    return 0;
}

static int kv_paged_wait_slot_ops_host(qw_kv_tiered *kv) {
    if (kv->slot_ops_pending) {
        if (cudaEventSynchronize(kv->slot_ops_done) != cudaSuccess) return -1;
        kv->slot_ops_pending = 0;
    }
    return 0;
}

static int kv_paged_flush_slot_ops(qw_kv_tiered *kv, int n_ops, cudaStream_t stream) {
    if (n_ops <= 0) return 0;
    size_t nb = (size_t)n_ops * sizeof(int32_t);
    if (cudaMemcpyAsync(kv->d_slot_ops_pb, kv->h_slot_ops_pb, nb, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(kv->d_slot_ops_slot, kv->h_slot_ops_slot, nb, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(kv->d_slot_ops_evict, kv->h_slot_ops_evict, nb, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaEventRecord(kv->slot_ops_done, stream) != cudaSuccess) {
        return -1;
    }
    kv->slot_ops_pending = 1;
    if (qw_kv_paged_set_vram_slots(
            kv->d_vram_slot_ptrs,
            kv->d_slot_ops_pb, kv->d_slot_ops_slot, kv->d_slot_ops_evict,
            n_ops, kv->num_layers, stream) != cudaSuccess) {
        return -1;
    }
    return 0;
}

int qw_kv_paged_apply_slot_ops(
    qw_kv_tiered *kv,
    const int32_t *phys_blks,
    const int32_t *new_slots,
    const int32_t *evict_blks,
    int n_ops,
    cudaStream_t stream
) {
    if (!kv || n_ops < 0) return -1;
    if (n_ops == 0) return 0;
    if (!phys_blks || !new_slots || !evict_blks) return -1;
    int off = 0;
    while (off < n_ops) {
        int n = n_ops - off;
        if (n > QW_KV_SLOT_OP_MAX) n = QW_KV_SLOT_OP_MAX;
        if (kv_paged_wait_slot_ops_host(kv) != 0) return -1;
        memcpy(kv->h_slot_ops_pb, phys_blks + off, (size_t)n * sizeof(int32_t));
        memcpy(kv->h_slot_ops_slot, new_slots + off, (size_t)n * sizeof(int32_t));
        memcpy(kv->h_slot_ops_evict, evict_blks + off, (size_t)n * sizeof(int32_t));
        if (kv_paged_flush_slot_ops(kv, n, stream) != 0) return -1;
        off += n;
    }
    return 0;
}

int qw_kv_paged_upload_table(
    qw_kv_tiered *kv,
    int seq_id,
    int from_lb,
    int to_lb,
    cudaStream_t stream
) {
    if (!kv || seq_id < 0 || seq_id >= QW_KV_MAX_BATCH || from_lb < 0 || to_lb < from_lb || to_lb > kv->max_blocks) {
        return -1;
    }
    if (to_lb == from_lb) return 0;
    return (cudaMemcpyAsync(
                kv->blk_tables_dev[seq_id] + from_lb,
                kv->blk_tables_host[seq_id] + from_lb,
                (size_t)(to_lb - from_lb) * sizeof(int32_t),
                cudaMemcpyHostToDevice, stream) == cudaSuccess) ? 0 : -1;
}

int qw_kv_paged_ensure_range(
    qw_kv_tiered *kv,
    int seq_id,
    int from_lb,
    int to_lb,
    int prefer_identity,
    const int32_t *pinned_blks,
    int n_pinned,
    cudaStream_t stream
) {
    if (!kv || seq_id < 0 || seq_id >= QW_KV_MAX_BATCH || from_lb < 0 || to_lb < from_lb || to_lb > kv->max_blocks) {
        return -1;
    }
    if (to_lb == from_lb) return 0;

    int first_new_lb = -1;
    int last_new_lb = -1;
    int n_ops = 0;

    if (kv_paged_wait_slot_ops_host(kv) != 0) return -1;

    /* Protect newly allocated blocks in this range too by pinning up to 2 most recent. */
    int32_t local_pin[QW_KV_MAX_BATCH * 4 + 4];
    int np = (n_pinned < QW_KV_MAX_BATCH * 4) ? n_pinned : (QW_KV_MAX_BATCH * 4);
    for (int i = 0; i < np; i++) local_pin[i] = pinned_blks[i];

    for (int lb = from_lb; lb < to_lb; lb++) {
        int32_t pb = -1, sl = -1, ev = -1;
        int was_new = 0;
        if (qw_kv_paged_alloc_one(kv, seq_id, lb, prefer_identity, local_pin, np,
                                  &pb, &sl, &ev, &was_new) != 0) {
            /* Roll back any blocks newly allocated in this call. */
            if (first_new_lb >= 0) {
                for (int r = first_new_lb; r < lb; r++) {
                    int32_t rpb = kv->blk_tables_host[seq_id][r];
                    kv->blk_tables_host[seq_id][r] = -1;
                    if (rpb >= 0 && rpb < kv->max_blocks) {
                        kv_phys_dec_ref(kv, rpb, 1);
                    }
                }
            }
            return -1;
        }
        if (was_new) {
            if (first_new_lb < 0) first_new_lb = lb;
            last_new_lb = lb;
            kv->h_slot_ops_pb[n_ops] = pb;
            kv->h_slot_ops_slot[n_ops] = sl;
            kv->h_slot_ops_evict[n_ops] = ev;
            n_ops++;
            if (n_ops == QW_KV_SLOT_OP_MAX) {
                if (kv_paged_flush_slot_ops(kv, n_ops, stream) != 0 ||
                    kv_paged_wait_slot_ops_host(kv) != 0) {
                    return -1;
                }
                n_ops = 0;
            }
        }
    }

    if (n_ops > 0) {
        if (kv_paged_flush_slot_ops(kv, n_ops, stream) != 0) {
            return -1;
        }
    }
    if (first_new_lb >= 0) {
        if (qw_kv_paged_upload_table(kv, seq_id, first_new_lb, last_new_lb + 1, stream) != 0) {
            return -1;
        }
    }
    return 0;
}

void qw_kv_paged_free_seq_blocks(qw_kv_tiered *kv, int seq_id, int n_blocks) {
    if (!kv || seq_id < 0 || seq_id >= QW_KV_MAX_BATCH || !kv->blk_tables_host[seq_id] ||
        !kv->phys_refcnt || !kv->phys_active_refcnt) {
        return;
    }
    if (n_blocks < 0) return;
    if (n_blocks > kv->max_blocks) n_blocks = kv->max_blocks;
    for (int lb = 0; lb < n_blocks; lb++) {
        int32_t pb = kv->blk_tables_host[seq_id][lb];
        kv->blk_tables_host[seq_id][lb] = -1;
        if (pb >= 0 && pb < kv->max_blocks) {
            kv_phys_dec_ref(kv, pb, 1);
        }
    }
}

/* Copy KV block + pooled_k metadata from old_pb into newly allocated new_pb across all layers. */
static int kv_paged_copy_block_data(
    qw_kv_tiered *kv,
    int32_t old_pb,
    int32_t new_pb,
    int32_t new_slot,
    int32_t evict_pb,
    cudaStream_t stream
) {
    int nl = (kv->num_layers > 0 && kv->num_layers <= QW_KV_MAX_QSA_LAYERS)
                 ? kv->num_layers : QW_KV_NUM_QSA_LAYERS;
    int32_t old_slot = kv->phys_to_hot[old_pb];
    const size_t bs = sizeof(qw_kv_block_i8);

    if (qw_kv_paged_apply_slot_ops(kv, &new_pb, &new_slot, &evict_pb, 1, stream) != 0) {
        return -1;
    }

    if (old_slot < 0) {
        /* Cold source block: drain stream so pinned host_kv_host[l][old_pb] is coherent before CPU copy. */
        if (!kv->has_host_tier || cudaStreamSynchronize(stream) != cudaSuccess) {
            return -1;
        }
        for (int l = 0; l < nl; l++) {
            if (!kv->host_kv_host[l]) {
                return -1;
            }
            memcpy(kv->host_kv_host[l] + new_pb, kv->host_kv_host[l] + old_pb, bs);
            if (new_slot >= 0) {
                if (cudaMemcpyAsync(kv->vram_kv[l] + new_slot, kv->host_kv_host[l] + new_pb, bs,
                                    cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                    return -1;
                }
            }
        }
    } else {
        for (int l = 0; l < nl; l++) {
            if (new_slot >= 0) {
                if (cudaMemcpyAsync(kv->vram_kv[l] + new_slot, kv->vram_kv[l] + old_slot, bs,
                                    cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                    return -1;
                }
            }
            if (kv->has_host_tier && kv->host_kv_host[l]) {
                if (cudaMemcpyAsync(kv->host_kv_host[l] + new_pb, kv->vram_kv[l] + old_slot, bs,
                                    cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                    return -1;
                }
            }
        }
    }

    for (int l = 0; l < nl; l++) {
        if (cudaMemcpyAsync(kv->pooled_k_q[l] + (size_t)new_pb * 128u,
                            kv->pooled_k_q[l] + (size_t)old_pb * 128u,
                            128u, cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(kv->pooled_k_s[l] + new_pb,
                            kv->pooled_k_s[l] + old_pb,
                            sizeof(float), cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            return -1;
        }
    }
    return 0;
}

int qw_kv_paged_cow_block(
    qw_kv_tiered *kv,
    int seq_id,
    int lb,
    const int32_t *pinned_blks,
    int n_pinned,
    cudaStream_t stream
) {
    if (!kv || seq_id < 0 || seq_id >= QW_KV_MAX_BATCH || lb < 0 || lb >= kv->max_blocks) {
        return -1;
    }
    if (!kv->phys_refcnt || !kv->phys_active_refcnt || !kv->hot_owner ||
        !kv->phys_to_hot || !kv->blk_tables_host[seq_id]) {
        return -1;
    }

    int32_t old_pb = kv->blk_tables_host[seq_id][lb];
    if (old_pb < 0 || old_pb >= kv->max_blocks) return 0;
    if (kv->phys_refcnt[old_pb] <= 1u) return 0;

    int32_t local_pin[QW_KV_MAX_BATCH * 4 + 4];
    int np = 0;
    if (pinned_blks && n_pinned > 0) {
        int lim = (n_pinned < QW_KV_MAX_BATCH * 4 + 2) ? n_pinned : (QW_KV_MAX_BATCH * 4 + 2);
        for (int i = 0; i < lim; i++) local_pin[np++] = pinned_blks[i];
    }
    local_pin[np++] = old_pb;

    int32_t new_pb = -1, new_slot = -1, evict_pb = -1;
    if (kv_paged_alloc_phys(kv, seq_id, -1, local_pin, np, &new_pb, &new_slot, &evict_pb) != 0) {
        return -1;
    }

    if (kv_paged_copy_block_data(kv, old_pb, new_pb, new_slot, evict_pb, stream) != 0) {
        kv_phys_dec_ref(kv, new_pb, 1);
        return -1;
    }

    kv->blk_tables_host[seq_id][lb] = new_pb;
    if (qw_kv_paged_upload_table(kv, seq_id, lb, lb + 1, stream) != 0) {
        kv->blk_tables_host[seq_id][lb] = old_pb;
        kv_phys_dec_ref(kv, new_pb, 1);
        return -1;
    }

    kv_phys_dec_ref(kv, old_pb, 1);
    return 0;
}

static int kv_slot_in_avoid_range(int sl, int lo_lb, int hi_lb, int hot) {
    if (lo_lb >= hi_lb || hot <= 0 || sl < 0) return 0;
    if (hi_lb - lo_lb >= hot) return 1;
    int s0 = lo_lb % hot;
    int s1 = (hi_lb - 1) % hot;
    return (s0 <= s1) ? (sl >= s0 && sl <= s1) : (sl >= s0 || sl <= s1);
}

int qw_kv_paged_clone_radix_block_avoid(
    qw_kv_tiered *kv,
    int32_t old_pb,
    int avoid_lo_lb,
    int avoid_hi_lb,
    int32_t *out_new_pb,
    cudaStream_t stream
) {
    if (!kv || !out_new_pb || old_pb < 0 || old_pb >= kv->max_blocks) {
        return -1;
    }
    if (!kv->phys_refcnt || !kv->phys_active_refcnt || !kv->hot_owner || !kv->phys_to_hot) {
        return -1;
    }
    if (kv->phys_refcnt[old_pb] == 0u) {
        return -1;
    }
    if (avoid_lo_lb < 0) avoid_lo_lb = 0;
    if (avoid_hi_lb > kv->max_blocks) avoid_hi_lb = kv->max_blocks;

    int max_b = kv->max_blocks;
    int hot = kv->hot_blocks;
    int top_hot = (hot < max_b) ? hot : max_b;
    int32_t new_pb = -1;

    /* Allocate top-down outside [avoid_lo_lb, avoid_hi_lb), never calling evict_cb while caller iterates radix nodes. */
    for (int p = top_hot - 1; p >= 0; p--) {
        if (kv->phys_refcnt[p] == 0u && !(avoid_lo_lb < avoid_hi_lb && p >= avoid_lo_lb && p < avoid_hi_lb)) {
            new_pb = p;
            break;
        }
    }
    if (new_pb < 0) {
        for (int p = top_hot; p < max_b; p++) {
            if (kv->phys_refcnt[p] == 0u && !(avoid_lo_lb < avoid_hi_lb && p >= avoid_lo_lb && p < avoid_hi_lb)) {
                new_pb = p;
                break;
            }
        }
    }
    if (new_pb < 0) {
        return -1;
    }

    int32_t new_slot = -1;
    int32_t evict_pb = -1;
    int all_hot_avoided = (hot > 0 && avoid_lo_lb < avoid_hi_lb && (avoid_hi_lb - avoid_lo_lb) >= hot);

    if (!all_hot_avoided && hot > 0) {
        if (new_pb < hot && kv->hot_owner[new_pb] < 0 &&
            !kv_slot_in_avoid_range(new_pb, avoid_lo_lb, avoid_hi_lb, hot)) {
            new_slot = new_pb;
            kv->hot_owner[new_slot] = new_pb;
            kv->phys_to_hot[new_pb] = new_slot;
            kv->n_hot_used++;
        } else if (kv->n_hot_used < hot) {
            for (int i = 0; i < hot; i++) {
                int cand = (kv->next_evict_slot + i) % hot;
                if (kv->hot_owner[cand] < 0 &&
                    !kv_slot_in_avoid_range(cand, avoid_lo_lb, avoid_hi_lb, hot)) {
                    new_slot = cand;
                    kv->next_evict_slot = (cand + 1) % hot;
                    kv->hot_owner[new_slot] = new_pb;
                    kv->phys_to_hot[new_pb] = new_slot;
                    kv->n_hot_used++;
                    break;
                }
            }
        }
        if (new_slot < 0 && kv->has_host_tier) {
            for (int i = 0; i < hot; i++) {
                int cand = (kv->next_evict_slot + i) % hot;
                if (kv_slot_in_avoid_range(cand, avoid_lo_lb, avoid_hi_lb, hot)) continue;
                int32_t owner = kv->hot_owner[cand];
                if (owner < 0) {
                    new_slot = cand;
                    kv->next_evict_slot = (cand + 1) % hot;
                    kv->hot_owner[new_slot] = new_pb;
                    kv->phys_to_hot[new_pb] = new_slot;
                    kv->n_hot_used++;
                    break;
                }
                if (owner == old_pb) continue;
                if (owner < max_b && kv->phys_active_refcnt[owner] > 0u) continue;
                if (owner < max_b && kv->phys_refcnt[owner] > 1u) continue;
                new_slot = cand;
                kv->next_evict_slot = (cand + 1) % hot;
                evict_pb = owner;
                if (owner < max_b) {
                    kv->phys_to_hot[owner] = -1;
                }
                kv->hot_owner[new_slot] = new_pb;
                kv->phys_to_hot[new_pb] = new_slot;
                break;
            }
        }
    }

    if (new_slot < 0 && !kv->has_host_tier) {
        return -1;
    }

    kv_phys_inc_ref(kv, new_pb, 0);
    if (new_slot < 0) {
        kv->phys_to_hot[new_pb] = -1;
    }

    if (kv_paged_copy_block_data(kv, old_pb, new_pb, new_slot, evict_pb, stream) != 0) {
        if (evict_pb >= 0 && evict_pb < max_b && new_slot >= 0 && new_slot < hot) {
            kv->hot_owner[new_slot] = evict_pb;
            kv->phys_to_hot[evict_pb] = new_slot;
            kv->phys_to_hot[new_pb] = -1;
        }
        kv_phys_dec_ref(kv, new_pb, 0);
        return -1;
    }

    *out_new_pb = new_pb;
    return 0;
}

int qw_kv_paged_clone_radix_block(
    qw_kv_tiered *kv,
    int32_t old_pb,
    int32_t *out_new_pb,
    cudaStream_t stream
) {
    return qw_kv_paged_clone_radix_block_avoid(kv, old_pb, 0, 0, out_new_pb, stream);
}

int qw_kv_paged_share_blocks(
    qw_kv_tiered *kv,
    int dst_seq_id,
    const int32_t *src_phys_blks,
    int n_blks,
    cudaStream_t stream
) {
    if (!kv || dst_seq_id < 0 || dst_seq_id >= QW_KV_MAX_BATCH || n_blks < 0 || n_blks > kv->max_blocks) {
        return -1;
    }
    if (n_blks == 0) return 0;
    if (!src_phys_blks || !kv->blk_tables_host[dst_seq_id] || !kv->phys_refcnt || !kv->phys_active_refcnt) {
        return -1;
    }

    for (int lb = 0; lb < n_blks; lb++) {
        int32_t pb = src_phys_blks[lb];
        if (pb < 0 || pb >= kv->max_blocks ||
            kv->phys_refcnt[pb] == 0u || kv->phys_refcnt[pb] == UINT16_MAX ||
            kv->phys_active_refcnt[pb] == UINT16_MAX ||
            kv->blk_tables_host[dst_seq_id][lb] >= 0) {
            return -1;
        }
    }

    for (int lb = 0; lb < n_blks; lb++) {
        int32_t pb = src_phys_blks[lb];
        kv->blk_tables_host[dst_seq_id][lb] = pb;
        kv_phys_inc_ref(kv, pb, 1);
    }

    if (qw_kv_paged_upload_table(kv, dst_seq_id, 0, n_blks, stream) != 0) {
        for (int lb = 0; lb < n_blks; lb++) {
            int32_t pb = kv->blk_tables_host[dst_seq_id][lb];
            kv->blk_tables_host[dst_seq_id][lb] = -1;
            if (pb >= 0 && pb < kv->max_blocks) {
                kv_phys_dec_ref(kv, pb, 1);
            }
        }
        return -1;
    }
    return 0;
}

int qw_kv_paged_seq_has_cold(const qw_kv_tiered *kv, int seq_id, int n_blocks) {
    if (!kv || !kv->has_host_tier || seq_id < 0 || seq_id >= QW_KV_MAX_BATCH ||
        !kv->blk_tables_host[seq_id] || !kv->phys_to_hot) {
        return 0;
    }
    if (n_blocks > kv->max_blocks) n_blocks = kv->max_blocks;
    for (int lb = 0; lb < n_blocks; lb++) {
        int32_t pb = kv->blk_tables_host[seq_id][lb];
        if (pb >= 0 && pb < kv->max_blocks && kv->phys_to_hot[pb] < 0) {
            return 1;
        }
    }
    return 0;
}
