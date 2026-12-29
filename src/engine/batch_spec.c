#include "engine_internal.h"

#include <math.h>
#include <string.h>

static int spec_is_stop_tok(int32_t tok, const int32_t *stop_ids, int n_stop_ids) {
    for (int i = 0; i < n_stop_ids; i++) {
        if (stop_ids[i] == tok) return 1;
    }
    return 0;
}

static float spec_seq_next_rand_u(qw_batch_seq *sq) {
    uint64_t r = qw_eng_splitmix64_next(&sq->rng_state);
    return (float)((r >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

static void spec_seq_ensure_rng(qw_batch_seq *sq, const qw_sampling *sp) {
    if (!sq->rng_seeded || (sp->seed != 0 && sp->seed != sq->rng_seed_tag)) {
        sq->rng_state = (sp->seed != 0) ? sp->seed : qw_eng_default_entropy_seed(sq);
        sq->rng_seed_tag = sp->seed;
        sq->rng_seeded = 1;
    }
}

/* Fast backward suffix scan over the last 32K tokens (5-gram preferred, 4-gram fallback). */
static int32_t spec_prompt_lookup_one(
    const qw_batch_seq *sq,
    int32_t cur_tok,
    int vocab_size,
    int32_t eos_id,
    const int32_t *stop_ids,
    int n_stop_ids,
    const uint32_t *mask_row0
) {
    int pos = sq->pos;
    if (pos < 4 || !sq->token_history) return -1;
    const int32_t *hist = sq->token_history;
    int lo = (pos > 32768) ? (pos - 32768) : 0;
    int32_t h1 = hist[pos - 1];
    int32_t h2 = hist[pos - 2];
    int32_t h3 = hist[pos - 3];
    int32_t h4 = hist[pos - 4];
    int32_t cand4 = -1;

    for (int i = pos - 2; i >= lo + 3; i--) {
        if (hist[i] != cur_tok || hist[i - 1] != h1 || hist[i - 2] != h2 || hist[i - 3] != h3) {
            continue;
        }
        int32_t cand = hist[i + 1];
        if (cand < 0 || cand >= vocab_size || cand == eos_id ||
            spec_is_stop_tok(cand, stop_ids, n_stop_ids) ||
            !qw_eng_mask_bit_allowed(mask_row0, cand)) {
            continue;
        }
        if (i >= 4 && hist[i - 4] == h4) {
            return cand;
        }
        if (cand4 < 0) {
            cand4 = cand;
        }
    }
    return cand4;
}

static int spec_fallback_decode(
    qw_engine *e,
    const qw_batch_spec_item *items,
    int n_items,
    int32_t *out_tokens,
    int *out_counts
) {
    qw_batch_step_item bitems[QW_MAX_BATCH];
    uint64_t mids[QW_MAX_BATCH];
    int32_t tok0[QW_MAX_BATCH];
    for (int b = 0; b < n_items; b++) {
        bitems[b].seq_id = items[b].seq_id;
        bitems[b].token = items[b].token;
        bitems[b].sampling = items[b].sampling;
        bitems[b].allowed_mask = items[b].mask_row0;
        bitems[b].skip_sample = 0;
        mids[b] = items[b].mask_id_row0;
    }
    if (qw_batch_decode_step_cached(e, bitems, mids, n_items, tok0) != 0) {
        return -1;
    }
    for (int b = 0; b < n_items; b++) {
        out_tokens[b * 2 + 0] = tok0[b];
        out_tokens[b * 2 + 1] = -1;
        out_counts[b] = 1;
    }
    return 0;
}

static int spec_cow_block_if_shared(
    qw_engine *e,
    int sid,
    int lb,
    int32_t *pinned,
    int *n_pinned,
    int max_pinned,
    cudaStream_t st
) {
    if (lb < 0 || lb >= e->kv_i8.max_blocks || !e->kv_i8.blk_tables_host[sid]) return 0;
    int32_t pb = e->kv_i8.blk_tables_host[sid][lb];
    if (pb >= 0 && e->kv_i8.phys_refcnt[pb] > 1u) {
        if (qw_kv_paged_cow_block(&e->kv_i8, sid, lb, pinned, *n_pinned, st) != 0) {
            return -1;
        }
        if (sid == 0) e->seq[0].is_identity = 0;
        if (*n_pinned < max_pinned) {
            pinned[(*n_pinned)++] = e->kv_i8.blk_tables_host[sid][lb];
        }
    }
    return 0;
}

int qw_batch_spec_step_cached(
    qw_engine *e,
    const qw_batch_spec_item *items,
    int n_items,
    const int32_t *stop_ids,
    int n_stop_ids,
    qw_batch_spec_mask_cb mask_cb,
    void *mask_ctx,
    int32_t *out_tokens,
    int *out_counts
) {
    if (!e || !items || !out_tokens || !out_counts ||
        n_items < 1 || n_items > e->max_batch || e->max_batch <= 1 ||
        n_stop_ids < 0 || (n_stop_ids > 0 && !stop_ids)) {
        return -1;
    }

    const qw_weights *w = e->w;
    const int V = w->cfg.vocab_size;
    cudaStream_t st = e->stream;

    /* 1. Validate all items & determine speculative eligibility before mutating any state. */
    unsigned int seen_mask = 0u;
    int can_spec[QW_MAX_BATCH];
    int is_greedy[QW_MAX_BATCH];
    int use_pres[QW_MAX_BATCH];
    int any_can_spec = 0;

    for (int b = 0; b < n_items; b++) {
        int sid = items[b].seq_id;
        if (sid < 0 || sid >= e->max_batch || !e->seq[sid].active) return -1;
        if (seen_mask & (1u << (unsigned)sid)) return -1;
        seen_mask |= (1u << (unsigned)sid);
        if (items[b].token < 0 || items[b].token >= V || items[b].max_new < 1) return -1;
        qw_batch_seq *sq = &e->seq[sid];
        if (sq->pos >= e->max_context) return -1;

        const qw_sampling *sp = &items[b].sampling;
        is_greedy[b] = !(sp->temperature > 0.0f) || !isfinite(sp->temperature) || sp->top_k == 1
            || (isfinite(sp->top_p) && sp->top_p <= 0.0f);
        use_pres[b] = (sp->presence_penalty != 0.0f);

        int q_slot_ok = is_greedy[b] || (qw_eng_batch_spec_q_probs_dev(e, b) != NULL);
        can_spec[b] = (e->mtp.enabled && q_slot_ok && items[b].max_new >= 2 &&
                       sq->pos >= 1 && sq->pos + 2 <= e->max_context &&
                       sq->mtp_kv_pos == sq->pos - 1) ? 1 : 0;
        if (can_spec[b]) any_can_spec = 1;
    }

    if (!any_can_spec) {
        return spec_fallback_decode(e, items, n_items, out_tokens, out_counts);
    }

    if ((seen_mask & 1u) && qw_eng_ensure_gdn_bank0(e) != 0) return -1;
    if (e->h2d_pending) {
        if (cudaEventSynchronize(e->h2d_done) != cudaSuccess) return -1;
        e->h2d_pending = 0;
    }

    /* Materialize lazy live_logits for non-participating active seqs BEFORE Phase A/B overwrites verify_logits! */
    for (int sid = 0; sid < e->max_batch; sid++) {
        if (e->seq[sid].active && !(seen_mask & (1u << (unsigned)sid)) &&
            e->seq[sid].logits_valid && e->seq[sid].live_logits != e->seq[sid].logits) {
            if (cudaMemcpyAsync(e->seq[sid].logits, e->seq[sid].live_logits,
                                (size_t)V * sizeof(float), cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                return -1;
            }
            e->seq[sid].live_logits = e->seq[sid].logits;
        }
    }

    for (int b = 0; b < n_items; b++) {
        if (!is_greedy[b]) {
            spec_seq_ensure_rng(&e->seq[items[b].seq_id], &items[b].sampling);
        }
    }

    int32_t pinned[QW_MAX_BATCH * 4 + QW_MAX_BATCH * 5];
    int n_pinned = qw_eng_batch_collect_pinned_blks(e, -1, pinned, QW_MAX_BATCH * 4);
    const int max_pinned = (int)(sizeof(pinned) / sizeof(pinned[0]));

    /* ---------------- Phase A: Hybrid Per-Seq Prompt-Lookup + Batched MTP D=1 Draft ---------------- */
    int32_t draft[QW_MAX_BATCH];
    float draft_q_prob[QW_MAX_BATCH];
    int draft_is_onehot[QW_MAX_BATCH];
    int has_draft[QW_MAX_BATCH];
    int pruned_stoch_draft[QW_MAX_BATCH];
    int did_mtp_draft[QW_MAX_BATCH];
    int mtp_draft_items[QW_MAX_BATCH];
    int B_d = 0;

    for (int b = 0; b < n_items; b++) {
        draft[b] = -1;
        draft_q_prob[b] = 1.0f;
        draft_is_onehot[b] = 0;
        has_draft[b] = 0;
        pruned_stoch_draft[b] = 0;
        did_mtp_draft[b] = 0;
        if (!can_spec[b]) continue;

        qw_batch_seq *sq = &e->seq[items[b].seq_id];
        if (e->prompt_lookup_enabled && sq->pos >= 4) {
            int32_t cand = spec_prompt_lookup_one(
                sq, items[b].token, V, w->cfg.eos_token_id, stop_ids, n_stop_ids, items[b].mask_row0);
            if (cand >= 0) {
                draft[b] = cand;
                draft_q_prob[b] = 1.0f;
                draft_is_onehot[b] = 1;
                has_draft[b] = 1;
                continue;
            }
        }
        mtp_draft_items[B_d++] = b;
    }

    if (B_d > 0) {
        const int v_short = e->mtp.shortlist_v;
        const int tail_start = e->mtp.shortlist_tail_start;

        /* CoW any shared MTP tail block (pos-1)>>2 before batched MTP Layer-10 writes into it. */
        for (int d = 0; d < B_d; d++) {
            int b = mtp_draft_items[d];
            int sid = items[b].seq_id;
            qw_batch_seq *sq = &e->seq[sid];
            int mtp_lb = (sq->pos - 1) >> 2;
            if (spec_cow_block_if_shared(e, sid, mtp_lb, pinned, &n_pinned, max_pinned, st) != 0) {
                return -1;
            }
            if (sq->blk_table_synced_blks <= mtp_lb) {
                if (qw_kv_paged_upload_table(&e->kv_i8, sid, sq->blk_table_synced_blks, mtp_lb + 1, st) != 0) {
                    return -1;
                }
                sq->blk_table_synced_blks = mtp_lb + 1;
            }
        }

        if (!e->batch.mtp_draft_graph[B_d] && qw_eng_capture_batch_mtp_draft_graph(e, B_d) != 0) {
            return -1;
        }

        memset(e->batch.h_desc, 0, sizeof(*e->batch.h_desc));
        e->batch.h_desc->B = B_d;
        for (int d = 0; d < B_d; d++) {
            int b = mtp_draft_items[d];
            int sid = items[b].seq_id;
            qw_batch_seq *sq = &e->seq[sid];
            e->batch.h_desc->seq_slot[d] = sid;
            e->batch.h_desc->pos[d] = sq->pos - 1;
            e->batch.h_desc->rope_delta[d] = sq->rope_delta + 1; /* exact MTP rope_offset = 1 */
            e->batch.h_desc->mtp_pos[d] = sq->pos - 1;
            e->batch.h_desc->blk_table[d] = e->kv_i8.blk_tables_dev[sid];
            memcpy(e->batch.h_embed + (size_t)d * 2048u,
                   w->host_embed_tokens + (size_t)items[b].token * 2048u,
                   2048u * sizeof(uint16_t));
        }

        if (cudaGraphLaunch(e->batch.mtp_draft_graph[B_d], st) != cudaSuccess) {
            cudaStreamSynchronize(st);
            return -1;
        }
        for (int d = 0; d < B_d; d++) {
            int b = mtp_draft_items[d];
            int sid = items[b].seq_id;
            did_mtp_draft[b] = 1;
            e->seq[sid].mtp_kv_pos = e->seq[sid].pos;
            if (sid == 0) e->mtp.kv_pos = e->seq[0].mtp_kv_pos;
        }

        const float *g_logits[QW_BATCH_MAX];
        const uint8_t *g_pres[QW_BATCH_MAX];
        float g_pen[QW_BATCH_MAX];
        int g_b[QW_BATCH_MAX];
        int32_t g_toks[QW_BATCH_MAX];
        int n_g = 0;
        for (int d = 0; d < B_d; d++) {
            int b = mtp_draft_items[d];
            if (!is_greedy[b]) continue;
            int sid = items[b].seq_id;
            qw_batch_seq *sq = &e->seq[sid];
            g_logits[n_g] = e->mtp.verify_logits + (size_t)d * (size_t)V;
            g_pres[n_g] = use_pres[b] ? sq->d_presence : NULL;
            g_pen[n_g] = items[b].sampling.presence_penalty;
            g_b[n_g] = b;
            n_g++;
        }
        if (n_g > 0) {
            if (qw_sample_shortlist_greedy_batch_gpu(
                    g_logits, g_pres, g_pen, n_g, v_short, tail_start, V,
                    &e->sample_sc, g_toks, st) != cudaSuccess) {
                return -1;
            }
            for (int i = 0; i < n_g; i++) {
                draft[g_b[i]] = g_toks[i];
                draft_q_prob[g_b[i]] = 1.0f;
            }
        }

        for (int d = 0; d < B_d; d++) {
            int b = mtp_draft_items[d];
            if (!is_greedy[b]) {
                int sid = items[b].seq_id;
                qw_batch_seq *sq = &e->seq[sid];
                const qw_sampling *sp = &items[b].sampling;
                const float *d_logits_d = e->mtp.verify_logits + (size_t)d * (size_t)V;
                float *q_dst = qw_eng_batch_spec_q_probs_dev(e, b);
                if (!q_dst || qw_sample_shortlist_dist_peek_gpu(
                        d_logits_d, use_pres[b] ? sq->d_presence : NULL, -1, -1,
                        v_short, tail_start, V,
                        sp->temperature, sp->top_p, sp->top_k, sp->min_p, sp->presence_penalty,
                        spec_seq_next_rand_u(sq), &e->sample_sc,
                        q_dst, &draft[b], &draft_q_prob[b], NULL, st) != cudaSuccess) {
                    return -1;
                }
            }
            draft_is_onehot[b] = 0;
            /* Lossless prune: skip m1 trunk work & mask_cb if draft[b] is masked out by row-0 mask or is a stop token. */
            if (draft[b] >= 0 && draft[b] < V &&
                qw_eng_mask_bit_allowed(items[b].mask_row0, draft[b]) &&
                !spec_is_stop_tok(draft[b], stop_ids, n_stop_ids)) {
                has_draft[b] = 1;
            } else if (!is_greedy[b] && draft[b] >= 0 && draft[b] < V) {
                /* Preserve exact lossless rejection/residual distribution against Q without running m1 or mask_cb! */
                has_draft[b] = 0;
                pruned_stoch_draft[b] = 1;
            } else {
                draft[b] = -1;
                has_draft[b] = 0;
            }
        }
    }

    /* ---------------- Phase B: KV CoW/Alloc + Single-Pass M <= 8 Batched Trunk Verify ---------------- */
    for (int b = 0; b < n_items; b++) {
        int sid = items[b].seq_id;
        qw_batch_seq *sq = &e->seq[sid];
        if ((sq->pos & 3) != 0) {
            if (spec_cow_block_if_shared(e, sid, sq->pos >> 2, pinned, &n_pinned, max_pinned, st) != 0) {
                return -1;
            }
        }
        if (sq->pos > 0 && !did_mtp_draft[b] && sq->mtp_kv_pos == sq->pos - 1) {
            if (spec_cow_block_if_shared(e, sid, (sq->pos - 1) >> 2, pinned, &n_pinned, max_pinned, st) != 0) {
                return -1;
            }
        }
    }

    int ops_sid[QW_BATCH_SPEC_MAX_M];
    int ops_lb[QW_BATCH_SPEC_MAX_M];
    int32_t ops_pb[QW_BATCH_SPEC_MAX_M];
    int32_t ops_slot[QW_BATCH_SPEC_MAX_M];
    int32_t ops_evict[QW_BATCH_SPEC_MAX_M];
    int n_ops = 0;
    int upload_max_lb[QW_MAX_BATCH];
    int alloc_m1_new[QW_MAX_BATCH];
    int alloc_m1_lb[QW_MAX_BATCH];
    int32_t alloc_m1_pb[QW_MAX_BATCH];
    int saved_seq0_id = e->seq[0].is_identity;
    int seq0_id_after_m0 = e->seq[0].is_identity;

    for (int b = 0; b < n_items; b++) {
        int sid = items[b].seq_id;
        qw_batch_seq *sq = &e->seq[sid];
        int lb0 = sq->pos >> 2;
        int lb1 = has_draft[b] ? ((sq->pos + 1) >> 2) : lb0;
        upload_max_lb[b] = -1;
        alloc_m1_new[b] = 0;
        alloc_m1_lb[b] = -1;
        alloc_m1_pb[b] = -1;

        for (int lb = lb0; lb <= lb1; lb++) {
            int32_t pb = -1, slot = -1, evict = -1;
            int was_new = 0;
            int pref_id = (sid == 0 && sq->is_identity);
            if (qw_kv_paged_alloc_one(&e->kv_i8, sid, lb, pref_id, pinned, n_pinned,
                                      &pb, &slot, &evict, &was_new) != 0) {
                for (int r = n_ops - 1; r >= 0; r--) {
                    qw_kv_paged_rollback_one(&e->kv_i8, ops_sid[r], ops_lb[r], ops_pb[r], ops_slot[r], ops_evict[r]);
                }
                e->seq[0].is_identity = saved_seq0_id;
                return -1;
            }
            if (was_new) {
                if (n_pinned < max_pinned) pinned[n_pinned++] = pb;
                ops_sid[n_ops] = sid;
                ops_lb[n_ops] = lb;
                ops_pb[n_ops] = pb;
                ops_slot[n_ops] = slot;
                ops_evict[n_ops] = evict;
                n_ops++;
                if (sid == 0 && sq->is_identity) {
                    if (pb != lb || (slot >= 0 && slot != (lb % e->kv_i8.hot_blocks))) {
                        sq->is_identity = 0;
                    }
                }
                if (lb > lb0) {
                    alloc_m1_new[b] = 1;
                    alloc_m1_lb[b] = lb;
                    alloc_m1_pb[b] = pb;
                }
            }
            if (lb == lb0 && sid == 0) {
                seq0_id_after_m0 = sq->is_identity;
            }
            if (sq->blk_table_synced_blks <= lb) {
                upload_max_lb[b] = lb;
            }
        }
    }

    if (n_ops > 0 && qw_kv_paged_apply_slot_ops(&e->kv_i8, ops_pb, ops_slot, ops_evict, n_ops, st) != 0) {
        return -1;
    }
    for (int b = 0; b < n_items; b++) {
        if (upload_max_lb[b] >= 0) {
            int sid = items[b].seq_id;
            qw_batch_seq *sq = &e->seq[sid];
            if (qw_kv_paged_upload_table(&e->kv_i8, sid, sq->blk_table_synced_blks, upload_max_lb[b] + 1, st) != 0) {
                return -1;
            }
            sq->blk_table_synced_blks = upload_max_lb[b] + 1;
        }
    }

    /* Build verify descriptor, copy embeds, and compute per-row PLE hashes. */
    qw_batch_spec_desc *hd = e->batch.h_spec_desc;
    memset(hd, 0, sizeof(*hd));
    int seq_m0[QW_MAX_BATCH];
    int seq_slots[QW_MAX_BATCH];
    qw_ple_state ple_after[QW_BATCH_SPEC_MAX_M];
    int64_t ple_rows[QW_BATCH_SPEC_MAX_M * QW_PLE_HEADS];
    int M = 0;

    for (int b = 0; b < n_items; b++) {
        int sid = items[b].seq_id;
        qw_batch_seq *sq = &e->seq[sid];
        int nt = has_draft[b] ? 2 : 1;
        seq_m0[b] = M;
        seq_slots[b] = sid;

        hd->seq_slot[b] = sid;
        hd->seq_m0[b] = M;
        hd->seq_n_toks[b] = nt;
        hd->seq_pos[b] = sq->pos;
        hd->seq_rope_delta[b] = sq->rope_delta;
        hd->seq_blk_table[b] = e->kv_i8.blk_tables_dev[sid];

        qw_ple_state ple_cur = sq->ple_host_state;
        int32_t seq_toks[2] = { items[b].token, draft[b] };
        for (int step = 0; step < nt; step++) {
            int m = M + step;
            int32_t tok = seq_toks[step];
            hd->tok_seq_slot[m] = sid;
            hd->tok_pos[m] = sq->pos + step;
            hd->tok_rope_delta[m] = sq->rope_delta;
            hd->tok_blk_table[m] = e->kv_i8.blk_tables_dev[sid];

            memcpy(e->mtp.h_embed_batch + (size_t)m * 2048u,
                   w->host_embed_tokens + (size_t)tok * 2048u,
                   2048u * sizeof(uint16_t));
            qw_ple_hash_tokens(
                &ple_cur, &tok, 1,
                w->ple_multipliers, w->ple_head_vocab_sizes, w->ple_head_offsets,
                ple_rows + (size_t)m * QW_PLE_HEADS);
            ple_after[m] = ple_cur;
            for (int h = 0; h < QW_PLE_HEADS; h++) {
                int64_t r = ple_rows[(size_t)m * QW_PLE_HEADS + (size_t)h];
                if (r < 0 || r >= w->ple_table_rows) return -1;
            }
        }
        M += nt;
    }
    hd->n_seqs = n_items;
    hd->M = M;

    if ((!e->batch.spec_graph_l0[M] || !e->batch.spec_graph_l1_39[M]) &&
        qw_eng_capture_batch_spec_verify_graph(e, M) != 0) {
        return -1;
    }

    if (cudaGraphLaunch(e->batch.spec_graph_l0[M], st) != cudaSuccess) {
        cudaStreamSynchronize(st);
        return -1;
    }
    if (qw_ple_gather_fp8(w->host_ple_table, w->ple_table_rows, ple_rows, M, e->mtp.h_ple_batch) != 0) {
        cudaStreamSynchronize(st);
        return -1;
    }
    if (cudaGraphLaunch(e->batch.spec_graph_l1_39[M], st) != cudaSuccess ||
        cudaEventRecord(e->h2d_done, st) != cudaSuccess) {
        cudaStreamSynchronize(st);
        e->h2d_pending = 0;
        return -1;
    }
    e->h2d_pending = 1;

    /* ---------------- Phase C: Overlapped Masks + Exact Greedy/Stochastic Verification ---------------- */
    int n_committed[QW_MAX_BATCH];
    int accepted[QW_MAX_BATCH];
    if (qw_eng_batch_spec_verify_phase_c(
            e, items, n_items, is_greedy, use_pres, has_draft, pruned_stoch_draft,
            draft, draft_q_prob, draft_is_onehot,
            seq_m0, M, stop_ids, n_stop_ids, mask_cb, mask_ctx,
            out_tokens, out_counts, n_committed, accepted, st) != 0) {
        return -1;
    }

    /* ---------------- Phase D: Commit Accepted States, Roll Back Rejected Tails/Blocks & Sync ---------------- */
    uint32_t commit_mask = 0u;
    uint32_t restore_mask = 0u;
    int32_t rb_pb[QW_MAX_BATCH];
    int32_t rb_neg1[QW_MAX_BATCH];
    int n_rb = 0;
    int chosen_m[QW_MAX_BATCH];

    for (int b = 0; b < n_items; b++) {
        chosen_m[b] = seq_m0[b] + (n_committed[b] - 1);
        if (n_committed[b] == 2) {
            commit_mask |= (1u << (unsigned)b);
        } else if (has_draft[b]) {
            restore_mask |= (1u << (unsigned)b);
            if (alloc_m1_new[b]) {
                int sid = items[b].seq_id;
                int32_t pb1 = alloc_m1_pb[b];
                int32_t cur_sl = e->kv_i8.phys_to_hot[pb1];
                qw_kv_paged_rollback_one(&e->kv_i8, sid, alloc_m1_lb[b], pb1, cur_sl, -1);
                e->seq[sid].blk_table_synced_blks = alloc_m1_lb[b];
                if (sid == 0) e->seq[0].is_identity = seq0_id_after_m0;
                rb_pb[n_rb] = pb1;
                rb_neg1[n_rb] = -1;
                n_rb++;
            }
        }
    }

    if (commit_mask != 0u) {
        float *gdn_state_base[QW_BATCH_MAX];
        uint16_t *gdn_conv_base[QW_BATCH_MAX];
        uint16_t *ple_conv_slots[QW_BATCH_MAX];
        for (int s_i = 0; s_i < QW_BATCH_MAX; s_i++) {
            gdn_state_base[s_i] = e->seq[s_i].gdn_states[0];
            gdn_conv_base[s_i] = e->seq[s_i].gdn_conv_states[0];
            ple_conv_slots[s_i] = e->seq[s_i].ple_conv_state;
        }
        if (qw_batch_spec_commit_gdn_ple(
                gdn_state_base, gdn_conv_base, ple_conv_slots,
                e->mtp.spec_gdn_qkv_in, e->mtp.spec_gdn_qkv_conv,
                e->mtp.spec_gdn_a, e->mtp.spec_gdn_b, e->mtp.spec_ple_norm_conv,
                e->mtp.d_gdn_alog_ptrs, e->mtp.d_gdn_dt_ptrs,
                seq_slots, commit_mask, st) != cudaSuccess) {
            return -1;
        }
    }

    if (restore_mask != 0u) {
        uint16_t *seq_tail_base[QW_BATCH_MAX];
        int32_t *seq_tp3_base[QW_BATCH_MAX];
        for (int s_i = 0; s_i < QW_BATCH_MAX; s_i++) {
            seq_tail_base[s_i] = e->seq[s_i].qsa_tail[0];
            seq_tp3_base[s_i] = e->seq[s_i].d_qsa_tail_pos3d;
        }
        if (qw_batch_spec_restore_qsa_tails(
                e->mtp.d_qsa_tail_ptrs, seq_tail_base, seq_tp3_base,
                qw_eng_batch_spec_qsa_tail_bak_dev(e),
                qw_eng_batch_spec_qsa_tp3_bak_dev(e),
                seq_slots, restore_mask, st) != cudaSuccess) {
            return -1;
        }
    }

    if (n_rb > 0 && qw_kv_paged_apply_slot_ops(&e->kv_i8, rb_pb, rb_neg1, rb_neg1, n_rb, st) != 0) {
        return -1;
    }

    /* Scatter committed final_hidden BEFORE MTP KV advance reuses e->sc.cur! */
    uint16_t *final_hidden_slots[QW_BATCH_MAX];
    uint16_t *last_res_hc_slots[QW_BATCH_MAX];
    for (int s_i = 0; s_i < QW_BATCH_MAX; s_i++) {
        final_hidden_slots[s_i] = e->seq[s_i].final_hidden;
        last_res_hc_slots[s_i] = e->seq[s_i].last_res_hc;
    }
    if (qw_batch_spec_scatter_rows(
            e->sc.cur, final_hidden_slots, seq_slots, chosen_m, n_items, 2048, st) != cudaSuccess) {
        return -1;
    }

    /* Advance MTP Layer-10 KV (reads old sq->last_res_hc BEFORE we overwrite it below!). */
    if (qw_eng_batch_spec_mtp_advance_kv(
            e, items, n_items, did_mtp_draft, n_committed, draft, seq_m0, st) != 0) {
        return -1;
    }

    if (qw_batch_spec_scatter_rows(
            e->mtp.verify_res_hc, last_res_hc_slots, seq_slots, chosen_m, n_items, 8192, st) != cudaSuccess) {
        return -1;
    }

    /* Update per-seq d_presence & d_tok_counts for all emitted non-stop tokens in one batch. */
    uint8_t *upd_pres_ptrs[QW_BATCH_SPEC_MAX_M];
    uint16_t *upd_cnt_ptrs[QW_BATCH_SPEC_MAX_M];
    int32_t upd_toks[QW_BATCH_SPEC_MAX_M];
    int n_upd = 0;
    for (int b = 0; b < n_items; b++) {
        int sid = items[b].seq_id;
        for (int k = 0; k < out_counts[b]; k++) {
            int32_t tok = out_tokens[b * 2 + k];
            if (tok >= 0 && tok < V && !spec_is_stop_tok(tok, stop_ids, n_stop_ids)) {
                upd_pres_ptrs[n_upd] = e->seq[sid].d_presence;
                upd_cnt_ptrs[n_upd] = e->seq[sid].d_tok_counts;
                upd_toks[n_upd] = tok;
                n_upd++;
            }
        }
    }
    if (n_upd > 0) {
        if (qw_batch_set_presence_multi(upd_pres_ptrs, upd_toks, n_upd, V, st) != cudaSuccess ||
            qw_inc_tok_counts_batch_gpu(upd_cnt_ptrs, upd_toks, n_upd, V, st) != cudaSuccess) {
            return -1;
        }
    }

    /* Update speculative stats, host sequence metadata, lazy live_logits, and seq-0 primary mirror. */
    int any_drafted_step = 0;
    for (int b = 0; b < n_items; b++) {
        if (has_draft[b]) {
            any_drafted_step = 1;
            if (draft_is_onehot[b]) {
                e->spec_stats.lookup_full_hits++;
                e->spec_stats.lookup_drafted++;
                if (accepted[b]) e->spec_stats.lookup_accepted++;
            } else {
                e->spec_stats.mtp_drafted++;
                if (accepted[b]) e->spec_stats.mtp_accepted++;
            }
        } else if (pruned_stoch_draft[b]) {
            any_drafted_step = 1;
            e->spec_stats.mtp_drafted++;
            if (accepted[b]) e->spec_stats.mtp_accepted++;
        }
    }
    if (any_drafted_step) e->spec_stats.spec_steps++;

    for (int b = 0; b < n_items; b++) {
        int sid = items[b].seq_id;
        qw_batch_seq *sq = &e->seq[sid];
        int old_pos = sq->pos;
        int mtp_was_aligned = (old_pos == 0 || did_mtp_draft[b] || sq->mtp_kv_pos == old_pos - 1);
        sq->token_history[old_pos] = items[b].token;
        if (n_committed[b] == 2) {
            sq->token_history[old_pos + 1] = draft[b];
        }
        sq->ple_host_state = ple_after[chosen_m[b]];
        sq->pos = old_pos + n_committed[b];
        if (mtp_was_aligned) {
            sq->mtp_kv_pos = (sq->pos > 0) ? (sq->pos - 1) : 0;
        }
        sq->live_logits = e->mtp.verify_logits + (size_t)chosen_m[b] * (size_t)V;
        sq->logits_valid = 1;
        if (sid == 0) {
            qw_eng_sync_primary_from_seq0(e);
            qw_prompt_lookup_advance(&e->lookup, e->token_history, sq->pos);
        }
    }
    return 0;
}
