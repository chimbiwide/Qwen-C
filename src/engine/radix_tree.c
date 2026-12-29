#include "engine_internal.h"

#include <stdlib.h>
#include <string.h>

void qw_eng_radix_init(qw_radix_cache *rc) {
    if (!rc) return;
    memset(rc, 0, sizeof(*rc));
    for (int i = 0; i < QW_RADIX_POOL_CAP; i++) {
        rc->nodes[i].parent = -1;
        rc->nodes[i].first_child = -1;
        rc->nodes[i].next_sibling = -1;
        rc->nodes[i].tail_pb = -1;
    }
    rc->nodes[0].in_use = 1;
}

size_t qw_eng_radix_node_calc_ram(const qw_radix_node *nd) {
    size_t b = 0;
    if (nd->has_state) b += qw_snapshot_item_ram_bytes(&nd->state);
    if (nd->edge_tokens) b += (size_t)nd->edge_len * sizeof(int32_t);
    if (nd->full_phys_blks) b += (size_t)nd->n_full_blks * sizeof(int32_t);
    return b;
}

int qw_eng_radix_alloc_node_idx(qw_radix_cache *rc) {
    for (int i = 1; i < QW_RADIX_POOL_CAP; i++) {
        if (!rc->nodes[i].in_use) return i;
    }
    return -1;
}

int qw_eng_radix_count_free_nodes(const qw_radix_cache *rc) {
    return QW_RADIX_MAX_NODES - rc->n_nodes;
}

void qw_eng_radix_attach_child(qw_radix_cache *rc, int parent_idx, int child_idx) {
    qw_radix_node *p = &rc->nodes[parent_idx];
    qw_radix_node *c = &rc->nodes[child_idx];
    c->parent = parent_idx;
    c->next_sibling = p->first_child;
    p->first_child = child_idx;
    p->n_children++;
}

void qw_eng_radix_detach_child(qw_radix_cache *rc, int parent_idx, int child_idx) {
    if (parent_idx < 0 || parent_idx >= QW_RADIX_POOL_CAP) return;
    qw_radix_node *p = &rc->nodes[parent_idx];
    int prev = -1;
    int cur = p->first_child;
    while (cur >= 0) {
        if (cur == child_idx) {
            int nxt = rc->nodes[cur].next_sibling;
            if (prev < 0) p->first_child = nxt;
            else rc->nodes[prev].next_sibling = nxt;
            rc->nodes[cur].next_sibling = -1;
            rc->nodes[cur].parent = -1;
            if (p->n_children > 0) p->n_children--;
            return;
        }
        prev = cur;
        cur = rc->nodes[cur].next_sibling;
    }
}

void qw_eng_radix_touch_path(qw_radix_cache *rc, int idx) {
    uint64_t stamp = ++rc->lru_clock;
    while (idx > 0 && idx < QW_RADIX_POOL_CAP && rc->nodes[idx].in_use) {
        rc->nodes[idx].lru_clock = stamp;
        idx = rc->nodes[idx].parent;
    }
}

static int radix_free_leaf_node(qw_engine *e, int idx) {
    if (idx <= 0 || idx >= QW_RADIX_POOL_CAP) return -1;
    qw_radix_cache *rc = &e->radix;
    qw_radix_node *nd = &rc->nodes[idx];
    if (!nd->in_use || nd->n_children != 0) return -1;

    int parent = nd->parent;
    qw_eng_radix_detach_child(rc, parent, idx);

    for (int i = 0; i < nd->n_full_blks; i++) {
        qw_kv_paged_release_radix(&e->kv_i8, nd->full_phys_blks[i]);
    }
    rc->cached_blocks -= nd->n_full_blks;
    if (nd->tail_pb >= 0) {
        qw_kv_paged_release_radix(&e->kv_i8, nd->tail_pb);
        rc->cached_blocks--;
    }
    if (rc->cached_blocks < 0) rc->cached_blocks = 0;

    free(nd->edge_tokens);
    free(nd->full_phys_blks);
    if (nd->has_state) {
        qw_snapshot_item_free(&nd->state);
    }
    if (rc->ram_bytes >= nd->ram_bytes) rc->ram_bytes -= nd->ram_bytes;
    else rc->ram_bytes = 0;

    memset(nd, 0, sizeof(*nd));
    nd->parent = -1;
    nd->first_child = -1;
    nd->next_sibling = -1;
    nd->tail_pb = -1;
    if (rc->n_nodes > 0) rc->n_nodes--;
    return parent;
}

void qw_eng_radix_compress_ancestor(qw_engine *e, int idx) {
    qw_radix_cache *rc = &e->radix;
    while (idx > 0 && idx < QW_RADIX_POOL_CAP) {
        qw_radix_node *nd = &rc->nodes[idx];
        if (!nd->in_use) break;
        if (nd->n_children == 0 && !nd->has_state) {
            idx = radix_free_leaf_node(e, idx);
            continue;
        }
        if (nd->n_children == 1 && !nd->has_state && nd->tail_pb < 0) {
            int cidx = nd->first_child;
            qw_radix_node *ch = &rc->nodes[cidx];
            int new_elen = nd->edge_len + ch->edge_len;
            int new_nfull = nd->n_full_blks + ch->n_full_blks;
            int32_t *new_toks = (int32_t *)malloc((size_t)new_elen * sizeof(int32_t));
            int32_t *new_blks = (new_nfull > 0)
                ? (int32_t *)malloc((size_t)new_nfull * sizeof(int32_t)) : NULL;
            if (!new_toks || (new_nfull > 0 && !new_blks)) {
                free(new_toks);
                free(new_blks);
                break;
            }
            if (nd->edge_len > 0) memcpy(new_toks, nd->edge_tokens, (size_t)nd->edge_len * sizeof(int32_t));
            if (ch->edge_len > 0) memcpy(new_toks + nd->edge_len, ch->edge_tokens, (size_t)ch->edge_len * sizeof(int32_t));
            if (nd->n_full_blks > 0) memcpy(new_blks, nd->full_phys_blks, (size_t)nd->n_full_blks * sizeof(int32_t));
            if (ch->n_full_blks > 0) memcpy(new_blks + nd->n_full_blks, ch->full_phys_blks, (size_t)ch->n_full_blks * sizeof(int32_t));

            int gp = nd->parent;
            qw_eng_radix_detach_child(rc, idx, cidx);
            qw_eng_radix_detach_child(rc, gp, idx);
            qw_eng_radix_attach_child(rc, gp, cidx);

            if (rc->ram_bytes >= nd->ram_bytes) rc->ram_bytes -= nd->ram_bytes;
            else rc->ram_bytes = 0;
            if (rc->ram_bytes >= ch->ram_bytes) rc->ram_bytes -= ch->ram_bytes;
            else rc->ram_bytes = 0;

            free(nd->edge_tokens);
            free(nd->full_phys_blks);
            free(ch->edge_tokens);
            free(ch->full_phys_blks);

            ch->edge_tokens = new_toks;
            ch->edge_len = new_elen;
            ch->full_start = nd->full_start;
            ch->full_phys_blks = new_blks;
            ch->n_full_blks = new_nfull;
            ch->ram_bytes = qw_eng_radix_node_calc_ram(ch);
            rc->ram_bytes += ch->ram_bytes;

            memset(nd, 0, sizeof(*nd));
            nd->parent = -1;
            nd->first_child = -1;
            nd->next_sibling = -1;
            nd->tail_pb = -1;
            if (rc->n_nodes > 0) rc->n_nodes--;
            break;
        }
        break;
    }
}

void qw_eng_radix_evict_subtree(qw_engine *e, int idx) {
    if (idx <= 0 || idx >= QW_RADIX_POOL_CAP || !e->radix.nodes[idx].in_use) return;
    while (e->radix.nodes[idx].first_child >= 0) {
        int ch = e->radix.nodes[idx].first_child;
        qw_eng_radix_evict_subtree(e, ch);
    }
    int parent = radix_free_leaf_node(e, idx);
    qw_eng_radix_compress_ancestor(e, parent);
}

static int radix_node_has_freeable_phys(const qw_kv_tiered *kv, const qw_radix_node *nd) {
    for (int i = 0; i < nd->n_full_blks; i++) {
        int32_t pb = nd->full_phys_blks[i];
        if (pb >= 0 && pb < kv->max_blocks &&
            kv->phys_active_refcnt[pb] == 0u && kv->phys_refcnt[pb] == 1u) {
            return 1;
        }
    }
    if (nd->tail_pb >= 0 && nd->tail_pb < kv->max_blocks &&
        kv->phys_active_refcnt[nd->tail_pb] == 0u && kv->phys_refcnt[nd->tail_pb] == 1u) {
        return 1;
    }
    return 0;
}

int qw_eng_radix_evict_lru_leaf_ex(qw_engine *e, int require_free_phys, int protect_node) {
    if (!e || e->radix.n_nodes <= 0) return 0;
    qw_radix_cache *rc = &e->radix;
    const qw_kv_tiered *kv = &e->kv_i8;

    int victim = -1;
    uint64_t best_lru = UINT64_MAX;
    if (require_free_phys) {
        for (int i = 1; i < QW_RADIX_POOL_CAP; i++) {
            const qw_radix_node *nd = &rc->nodes[i];
            if (!nd->in_use || nd->n_children != 0 || i == protect_node) continue;
            if (!radix_node_has_freeable_phys(kv, nd)) continue;
            if (nd->lru_clock < best_lru) {
                best_lru = nd->lru_clock;
                victim = i;
            }
        }
    }
    if (victim < 0) {
        if (require_free_phys) {
            int any_freeable = 0;
            for (int i = 1; i < QW_RADIX_POOL_CAP; i++) {
                const qw_radix_node *nd = &rc->nodes[i];
                if (nd->in_use && radix_node_has_freeable_phys(kv, nd)) {
                    any_freeable = 1;
                    break;
                }
            }
            if (!any_freeable) return 0;
        }
        for (int i = 1; i < QW_RADIX_POOL_CAP; i++) {
            const qw_radix_node *nd = &rc->nodes[i];
            if (!nd->in_use || nd->n_children != 0 || i == protect_node) continue;
            if (nd->lru_clock < best_lru) {
                best_lru = nd->lru_clock;
                victim = i;
            }
        }
    }
    if (victim < 0) return 0;
    int parent = radix_free_leaf_node(e, victim);
    qw_eng_radix_compress_ancestor(e, parent);
    return 1;
}

int qw_eng_radix_evict_cb(void *ctx) {
    return qw_eng_radix_evict_lru_leaf_ex((qw_engine *)ctx, 1, -1);
}

void qw_eng_radix_enforce_ram_budget(qw_engine *e, size_t extra_need, int protect_node) {
    if (!e) return;
    size_t budget = atomic_load_explicit(&e->slot_ram_budget, memory_order_relaxed) / 2u;
    while (e->radix.ram_bytes + extra_need > budget) {
        if (!qw_eng_radix_evict_lru_leaf_ex(e, 0, protect_node)) break;
    }
}

static int radix_slot_in_range(int sl, int lo_lb, int hi_lb, int hot) {
    if (hot <= 0 || sl < 0) return 0;
    if (hi_lb - lo_lb >= hot) return 1;
    int s0 = lo_lb % hot;
    int s1 = (hi_lb - 1) % hot;
    return (s0 <= s1) ? (sl >= s0 && sl <= s1) : (sl >= s0 || sl <= s1);
}

static int radix_b1_pb_conflicts(const qw_kv_tiered *kv, int32_t pb, int lo_lb, int hi_lb) {
    if (pb < 0 || pb >= kv->max_blocks) return 0;
    if (pb >= lo_lb && pb < hi_lb) return 1;
    if (kv->hot_blocks > 0 && kv->phys_to_hot != NULL) {
        int32_t sl = kv->phys_to_hot[pb];
        if (sl >= 0 && radix_slot_in_range(sl, lo_lb, hi_lb, kv->hot_blocks)) {
            return 1;
        }
    }
    return 0;
}

static int radix_cow_migrate_pb(qw_engine *e, int32_t old_pb, int lo_lb, int hi_lb) {
    qw_kv_tiered *kv = &e->kv_i8;
    if (old_pb < 0 || old_pb >= kv->max_blocks) return -1;
    if (kv->phys_refcnt[old_pb] <= kv->phys_active_refcnt[old_pb]) return 0;

    int32_t new_pb = -1;
    if (qw_kv_paged_clone_radix_block_avoid(kv, old_pb, lo_lb, hi_lb, &new_pb, e->stream) != 0) {
        return -1;
    }
    if (radix_b1_pb_conflicts(kv, new_pb, lo_lb, hi_lb)) {
        qw_kv_paged_release_radix(kv, new_pb);
        return -1;
    }

    int used_initial_ref = 0;
    for (int i = 1; i < QW_RADIX_POOL_CAP; i++) {
        qw_radix_node *nd = &e->radix.nodes[i];
        if (!nd->in_use) continue;
        for (int k = 0; k < nd->n_full_blks; k++) {
            if (nd->full_phys_blks[k] == old_pb) {
                if (used_initial_ref) {
                    qw_kv_paged_retain_radix(kv, new_pb);
                } else {
                    used_initial_ref = 1;
                }
                nd->full_phys_blks[k] = new_pb;
                qw_kv_paged_release_radix(kv, old_pb);
            }
        }
        if (nd->tail_pb == old_pb) {
            if (used_initial_ref) {
                qw_kv_paged_retain_radix(kv, new_pb);
            } else {
                used_initial_ref = 1;
            }
            nd->tail_pb = new_pb;
            qw_kv_paged_release_radix(kv, old_pb);
        }
    }
    if (!used_initial_ref) {
        qw_kv_paged_release_radix(kv, new_pb);
        return -1;
    }
    return 0;
}

void qw_eng_radix_prepare_b1_write(qw_engine *e, int lo_lb, int hi_lb) {
    if (!e || e->opt.kv_dtype != QW_KV_INT8 || e->radix.n_nodes <= 0) return;
    qw_kv_tiered *kv = &e->kv_i8;
    if (lo_lb < 0) lo_lb = 0;
    if (hi_lb > kv->max_blocks) hi_lb = kv->max_blocks;
    if (lo_lb >= hi_lb) return;

    /*
     * Copy-on-Write preservation of all conflicting Radix blocks (both single-block frontier
     * extensions `lo_lb > 0` and full B=1 slot switches / prefills `lo_lb == 0`).
     * Migrating conflicting blocks top-down outside `[lo_lb, hi_lb)` keeps shared multi-session
     * Radix subtrees completely intact across B=1 <-> Batched transitions.
     */
    for (int i = 1; i < QW_RADIX_POOL_CAP; i++) {
        qw_radix_node *nd = &e->radix.nodes[i];
        if (!nd->in_use) continue;
        for (int k = 0; k < nd->n_full_blks; k++) {
            int32_t pb = nd->full_phys_blks[k];
            if (radix_b1_pb_conflicts(kv, pb, lo_lb, hi_lb)) {
                (void)radix_cow_migrate_pb(e, pb, lo_lb, hi_lb);
            }
        }
        if (nd->tail_pb >= 0 && radix_b1_pb_conflicts(kv, nd->tail_pb, lo_lb, hi_lb)) {
            (void)radix_cow_migrate_pb(e, nd->tail_pb, lo_lb, hi_lb);
        }
    }

    int conflict = 0;
    for (int lb = lo_lb; lb < hi_lb; lb++) {
        if (kv->phys_refcnt[lb] > kv->phys_active_refcnt[lb]) {
            conflict = 1;
            break;
        }
        if (kv->hot_blocks > 0) {
            int32_t ho = kv->hot_owner[lb % kv->hot_blocks];
            if (ho >= 0 && ho != lb && kv->phys_refcnt[ho] > kv->phys_active_refcnt[ho]) {
                conflict = 1;
                break;
            }
        }
    }
    if (!conflict) return;

    int changed = 1;
    while (changed && e->radix.n_nodes > 0) {
        changed = 0;
        for (int i = 1; i < QW_RADIX_POOL_CAP; i++) {
            qw_radix_node *nd = &e->radix.nodes[i];
            if (!nd->in_use) continue;
            int full_hit = 0;
            for (int k = 0; k < nd->n_full_blks; k++) {
                if (radix_b1_pb_conflicts(kv, nd->full_phys_blks[k], lo_lb, hi_lb)) {
                    full_hit = 1;
                    break;
                }
            }
            if (full_hit) {
                qw_eng_radix_evict_subtree(e, i);
                changed = 1;
                break;
            }
            if (nd->tail_pb >= 0 && radix_b1_pb_conflicts(kv, nd->tail_pb, lo_lb, hi_lb)) {
                if (nd->n_children == 0) {
                    int p = radix_free_leaf_node(e, i);
                    qw_eng_radix_compress_ancestor(e, p);
                } else {
                    qw_kv_paged_release_radix(&e->kv_i8, nd->tail_pb);
                    nd->tail_pb = -1;
                    if (e->radix.cached_blocks > 0) e->radix.cached_blocks--;
                    if (nd->has_state) {
                        size_t sram = qw_snapshot_item_ram_bytes(&nd->state);
                        qw_snapshot_item_free(&nd->state);
                        nd->has_state = 0;
                        if (e->radix.ram_bytes >= sram) e->radix.ram_bytes -= sram;
                        else e->radix.ram_bytes = 0;
                        nd->ram_bytes = qw_eng_radix_node_calc_ram(nd);
                    }
                    qw_eng_radix_compress_ancestor(e, i);
                }
                changed = 1;
                break;
            }
        }
    }
}
