#include "engine_internal.h"
#include "kernels/dense_i8.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>

int qw_snapshot_pos_le(const qw_engine *e, int pos) {
    if (!e || pos <= 0) return 0;
    int r = qw_slot_snapshot_pos_le(e, e->active_slot, pos);
    return (r > 0) ? r : 0;
}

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

void qw_eng_ensure_active_slot_unoccupied(qw_engine *e) {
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
    if (slot_is_live_active(e, slot_id)) return qw_eng_load_pos(e);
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
        hist_len = qw_eng_load_pos(e);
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
        int cur_pos = qw_eng_load_pos(e);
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
    qw_eng_radix_enforce_ram_budget(e, 0, -1);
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
    int pos = is_act ? qw_eng_load_pos(e) : (s->occupied ? s->pos : 0);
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

    if (qw_eng_ensure_gdn_bank0(e) != 0 || cudaStreamSynchronize(e->stream) != cudaSuccess) return -1;
    e->h2d_pending = 0;
    for (int i = 0; i < QW_PLE_STAGE_SLOTS; i++) e->h2d_stage_pending[i] = 0;

    int old_slot = e->active_slot;
    qw_parked_slot *out_s = &e->slots[old_slot];
    qw_parked_slot *in_s = &e->slots[slot_id];
    size_t stage_bytes = e->snapshots.stage ? qw_snapshot_blob_bytes() : 0;
    size_t budget = atomic_load_explicit(&e->slot_ram_budget, memory_order_relaxed);

    /* ---- Phase 1: Park outgoing active slot into host RAM (bounded by RAM budget + slot_max_tokens) ---- */
    int cur_pos = qw_eng_load_pos(e);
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
        if (qw_eng_zero_recurrent_states(e) != 0 || qw_reset_presence(e) != 0) {
            e->active_slot = slot_id;
            slot_recompute_ram(e);
            return -1;
        }
        e->active_slot = slot_id;
        in_s->lru_stamp = ++e->slot_lru_clock;
        qw_eng_sync_seq0_from_primary(e);
        e->seq[0].is_identity = 1;
        e->seq[0].blk_table_synced_blks = 0;
        slot_recompute_ram(e);
        return 0;
    }

    int new_pos = in_s->pos;
    int new_mtp = (e->mtp.enabled && new_pos > 0) ? (new_pos - 1) : 0;
    int n_blks = (new_pos + QW_KV_BLOCK_TOKENS - 1) / QW_KV_BLOCK_TOKENS;
    int has_fh = 0;
    int has_mtp = 0;
    int used_paged = 0;

    if (e->radix.n_nodes > 0) {
        if (cur_pos > 0) {
            int old_blks = (cur_pos + QW_KV_BLOCK_TOKENS - 1) / QW_KV_BLOCK_TOKENS;
            qw_kv_paged_free_seq_blocks(&e->kv_i8, 0, old_blks);
            qw_eng_store_pos(e, 0);
        }
        qw_eng_radix_prepare_b1_write(e, 0, n_blks);
    }

    int kv_rc = -1;
    if (e->radix.n_nodes > 0 && e->snapshots.stage != NULL && stage_bytes >= sizeof(qw_kv_block_i8) &&
        e->sc.branch_pool != NULL && e->sc.branch_pool_bytes >= sizeof(qw_kv_block_i8)) {
        if (qw_kv_tiered_reset_scratch(&e->kv_i8, e->stream) == 0) {
            e->kv_i8.next_evict_slot = 0;
            kv_rc = qw_kv_snapshot_restore_paged(
                &e->kv_i8, &in_s->kv_snap, new_pos, new_mtp,
                0, 1, NULL, 0, e->seq[0].qsa_tail,
                e->snapshots.stage, stage_bytes,
                e->sc.branch_pool, e->sc.branch_pool_bytes, e->stream);
            if (kv_rc == 0) used_paged = 1;
        }
    } else {
        if (e->radix.n_nodes > 0) (void)qw_radix_clear(e);
        kv_rc = qw_kv_snapshot_restore(
            &e->kv_i8, &in_s->kv_snap, e->snapshots.stage, stage_bytes, e->stream);
    }

    if (kv_rc != 0 ||
        qw_snapshot_item_restore_mrope(
            &in_s->active_state, e->snapshots.stage,
            &e->rope_delta, e->d_qsa_tail_pos3d, &e->ple_host_state,
            e->sc.final_hidden, &has_fh,
            e->mtp.enabled ? e->mtp.last_res_hc : NULL,
            e->mtp.enabled ? e->kv_i8.tail_buf[QW_NUM_QSA_LAYERS] : NULL,
            &has_mtp,
            e->ple_conv_state, e->gdn_states, e->gdn_conv_states, e->qsa_tail, e->stream) != 0) {
        if (used_paged) qw_kv_paged_free_seq_blocks(&e->kv_i8, 0, n_blks);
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
        if (used_paged) qw_kv_paged_free_seq_blocks(&e->kv_i8, 0, n_blks);
        parked_slot_clear(in_s, 1);
        (void)qw_engine_reset(e);
        e->active_slot = slot_id;
        slot_recompute_ram(e);
        return -1;
    }

    e->logits_valid = 0;
    if (has_fh && qw_eng_recompute_logits_from_final_hidden(e) != 0) {
        if (used_paged) qw_kv_paged_free_seq_blocks(&e->kv_i8, 0, n_blks);
        parked_slot_clear(in_s, 1);
        (void)qw_engine_reset(e);
        e->active_slot = slot_id;
        slot_recompute_ram(e);
        return -1;
    }

    if (cudaStreamSynchronize(e->stream) != cudaSuccess) {
        if (used_paged) qw_kv_paged_free_seq_blocks(&e->kv_i8, 0, n_blks);
        parked_slot_clear(in_s, 1);
        (void)qw_engine_reset(e);
        e->active_slot = slot_id;
        slot_recompute_ram(e);
        return -1;
    }
    e->h2d_pending = 0;

    memcpy(e->token_history, in_s->token_history, (size_t)new_pos * sizeof(int32_t));
    e->mtp.kv_pos = new_mtp;
    e->mtp.gdn_bank = 0;
    (void)has_mtp;
    qw_prompt_lookup_rebuild(&e->lookup, e->token_history, new_pos);
    e->lookup_streak = 0;
    qw_snapshot_pool_swap(&e->snapshots, &in_s->snapshots);
    qw_eng_store_pos(e, new_pos);

    /* Recycle incoming slot's host staging buffers (avoiding mmap/munmap churn); RAM budget trims if tight. */
    parked_slot_clear(in_s, 0);
    in_s->lru_stamp = ++e->slot_lru_clock;
    e->active_slot = slot_id;
    qw_eng_sync_seq0_from_primary(e);
    e->seq[0].is_identity = 1;
    if (used_paged && n_blks > 0) {
        int hot = e->kv_i8.hot_blocks;
        int first_hot = (n_blks > hot) ? (n_blks - hot) : 0;
        for (int lb = first_hot; lb < n_blks; lb++) {
            int32_t pb = e->kv_i8.blk_tables_host[0][lb];
            if (pb != lb || e->kv_i8.phys_to_hot[lb] != (lb % hot)) {
                e->seq[0].is_identity = 0;
                break;
            }
        }
        e->seq[0].blk_table_synced_blks = n_blks;
    } else {
        e->seq[0].blk_table_synced_blks = 0;
    }
    slot_enforce_ram_budget(e, 0, -1, -1);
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
    int n_pinned = qw_eng_batch_collect_pinned_blks(e, seq_id, pinned, QW_MAX_BATCH * 4);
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
        qw_eng_sync_primary_from_seq0(e);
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

    if (seq_id == 0 && qw_eng_ensure_gdn_bank0(e) != 0) return -1;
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
