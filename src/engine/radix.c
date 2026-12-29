#include "engine_internal.h"
#include "kernels/dense_i8.h"
#include "kernels/gemv_fast.h"

#include <stdlib.h>
#include <string.h>

int qw_eng_radix_insert_seq(qw_engine *e, int seq_id, int is_batch) {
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
        pos = qw_eng_load_pos(e);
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
    int protect_node = -1;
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
                    qw_eng_radix_touch_path(rc, cur);
                    return 0;
                }
                break;
            }
        }
        if (cur > 0) protect_node = cur;
    }

    if (!is_batch || seq_id == 0) {
        if (qw_eng_ensure_gdn_bank0(e) != 0) return -1;
    }

    /* Pre-evict LRU leaves BEFORE walking so tree topology stays stable during walk + insert/split. */
    while (qw_eng_radix_count_free_nodes(rc) < 2) {
        if (!qw_eng_radix_evict_lru_leaf_ex(e, 0, protect_node) &&
            (protect_node < 0 || !qw_eng_radix_evict_lru_leaf_ex(e, 0, -1))) {
            return 0;
        }
    }
    qw_eng_radix_enforce_ram_budget(e, snap_est, protect_node);
    if (rc->ram_bytes + snap_est > radix_budget && protect_node >= 0) {
        qw_eng_radix_enforce_ram_budget(e, snap_est, -1);
    }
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
            nd->ram_bytes = qw_eng_radix_node_calc_ram(nd);
            rc->ram_bytes = (rc->ram_bytes >= old_ram) ? (rc->ram_bytes - old_ram + nd->ram_bytes) : nd->ram_bytes;
            qw_eng_radix_touch_path(rc, cur);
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
        int s_idx = qw_eng_radix_alloc_node_idx(rc);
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
        snd->ram_bytes = qw_eng_radix_node_calc_ram(snd);

        cnd->edge_len = c_new_elen;
        cnd->edge_tokens = c_toks;
        cnd->full_start = s_full;
        cnd->n_full_blks = c_new_nfull;
        cnd->full_phys_blks = c_blks;
        cnd->ram_bytes = qw_eng_radix_node_calc_ram(cnd);

        qw_eng_radix_detach_child(rc, cur, matched_child);
        qw_eng_radix_attach_child(rc, cur, s_idx);
        qw_eng_radix_attach_child(rc, s_idx, matched_child);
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
    int l_idx = qw_eng_radix_alloc_node_idx(rc);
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

    int cur_was_leaf = (cur > 0 && rc->nodes[cur].first_child < 0 && rc->nodes[cur].n_children == 0);

    lnd->in_use = 1;
    lnd->depth = pos;
    lnd->edge_len = edge_len;
    lnd->edge_tokens = l_toks;
    lnd->full_start = full_start;
    lnd->n_full_blks = l_nfull;
    lnd->full_phys_blks = l_blks;
    lnd->tail_pb = tail_pb;
    lnd->has_state = 1;
    lnd->ram_bytes = qw_eng_radix_node_calc_ram(lnd);

    qw_eng_radix_attach_child(rc, cur, l_idx);
    rc->n_nodes++;
    rc->cached_blocks += l_nfull + (tail_pb >= 0 ? 1 : 0);
    rc->ram_bytes += lnd->ram_bytes;

    /*
     * Multi-turn checkpoint compaction: when extending an unshared leaf `cur` by < 2048 tokens
     * and an ancestor checkpoint already exists within 4096 tokens, drop `cur`'s intermediate
     * 63 MiB GDN/PLE state + partial tail block and compress `cur` into `l_idx` (preserving all
     * edge tokens & full physical KV blocks while preventing 100-turn RAM blowup!).
     */
    if (cur_was_leaf && rc->nodes[cur].has_state && (pos - cur_depth) < 2048) {
        int last_ckpt = -1;
        int anc = rc->nodes[cur].parent;
        while (anc > 0) {
            if (rc->nodes[anc].has_state) {
                last_ckpt = rc->nodes[anc].depth;
                break;
            }
            anc = rc->nodes[anc].parent;
        }
        if (last_ckpt >= 0 && (cur_depth - last_ckpt) < 4096) {
            qw_radix_node *cnd_p = &rc->nodes[cur];
            size_t old_p_ram = cnd_p->ram_bytes;
            if (cnd_p->tail_pb >= 0) {
                qw_kv_paged_release_radix(&e->kv_i8, cnd_p->tail_pb);
                cnd_p->tail_pb = -1;
                if (rc->cached_blocks > 0) rc->cached_blocks--;
            }
            qw_snapshot_item_free(&cnd_p->state);
            cnd_p->has_state = 0;
            cnd_p->ram_bytes = qw_eng_radix_node_calc_ram(cnd_p);
            rc->ram_bytes = (rc->ram_bytes >= old_p_ram)
                ? (rc->ram_bytes - old_p_ram + cnd_p->ram_bytes) : cnd_p->ram_bytes;
            qw_eng_radix_compress_ancestor(e, cur);
        }
    }

    qw_eng_radix_touch_path(rc, l_idx);
    return 0;
}

static int radix_find_best_node(const qw_engine *e, const int32_t *tokens, int n, int *out_best_depth) {
    if (out_best_depth) *out_best_depth = 0;
    if (!e || n <= 0 || !tokens || e->opt.kv_dtype != QW_KV_INT8 || e->radix.n_nodes <= 0) {
        return -1;
    }
    const qw_radix_cache *rc = &e->radix;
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
    if (out_best_depth) *out_best_depth = best_depth;
    return best_node;
}

int qw_radix_match_len(const qw_engine *e, const int32_t *tokens, int n) {
    int best_depth = 0;
    (void)radix_find_best_node(e, tokens, n, &best_depth);
    return best_depth;
}

int qw_batch_radix_insert(qw_engine *e, int seq_id) {
    if (!e || seq_id < 0 || seq_id >= e->max_batch || !e->seq[seq_id].active) {
        return -1;
    }
    return qw_eng_radix_insert_seq(e, seq_id, 1);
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
        qw_eng_radix_evict_subtree(e, e->radix.nodes[0].first_child);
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
    int best_depth = 0;
    int best_node = radix_find_best_node(e, tokens, n, &best_depth);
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
    qw_eng_radix_touch_path(rc, best_node);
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
        int n_pinned = qw_eng_batch_collect_pinned_blks(e, seq_id, pinned, QW_MAX_BATCH * 4);
        if (qw_kv_paged_cow_block(&e->kv_i8, seq_id, n_full, pinned, n_pinned, e->stream) != 0) {
            qw_kv_paged_free_seq_blocks(&e->kv_i8, seq_id, n_blks_total);
            return -1;
        }
    }

    /* 3b. Re-warm cold shared prefix blocks into free or idle-radix hot VRAM slots (fixes cold-poisoning). */
    if (e->kv_i8.has_host_tier && n_blks_total > 0) {
        int32_t pinned[QW_MAX_BATCH * 4];
        int n_pinned = qw_eng_batch_collect_pinned_blks(e, seq_id, pinned, QW_MAX_BATCH * 4);
        if (qw_kv_paged_warm_shared_blocks(&e->kv_i8, seq_id, n_blks_total, pinned, n_pinned, e->stream) != 0) {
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
        qw_eng_sync_primary_from_seq0(e);
        qw_prompt_lookup_rebuild(&e->lookup, e->token_history, match_pos);
        e->lookup_streak = 0;
    }

    rc->hits++;
    rc->hit_tokens += (uint64_t)match_pos;
    return match_pos;
}
