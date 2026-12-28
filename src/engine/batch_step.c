#include "engine_internal.h"

#include <string.h>

int qw_batch_promote_seq_to_b1_fast(qw_engine *e, int seq_id, int slot_id) {
    if (!e || seq_id < 0 || seq_id >= e->max_batch || slot_id < 0 || slot_id >= e->n_slots) {
        return -1;
    }
    if (!e->batch_mode) {
        return (seq_id == 0) ? 0 : -1;
    }
    if (atomic_load_explicit(&e->batch_active_cnt, memory_order_relaxed) != 1 || !e->seq[seq_id].active) {
        return -1;
    }
    if (seq_id == 0 && qw_batch_can_use_b1_fast(e, 0)) {
        return qw_batch_release_to_b1_fast(e);
    }
    if (e->opt.kv_dtype != QW_KV_INT8) return -1;

    qw_batch_seq *sq = &e->seq[seq_id];
    if (e->mtp.enabled && sq->pos > 0 && sq->mtp_kv_pos != sq->pos - 1) {
        return -1;
    }

    size_t V = (size_t)e->w->cfg.vocab_size;
    uint64_t saved_rng_state = sq->rng_state;
    uint64_t saved_rng_tag = sq->rng_seed_tag;
    int saved_rng_seeded = sq->rng_seeded;

    if (sq->pos <= 0) {
        if (cudaStreamSynchronize(e->stream) != cudaSuccess) return -1;
        e->h2d_pending = 0;
        for (int i = 0; i < QW_PLE_STAGE_SLOTS; i++) e->h2d_stage_pending[i] = 0;
        if (seq_id != 0 &&
            (cudaMemcpyAsync(e->d_presence, sq->d_presence, V, cudaMemcpyDeviceToDevice, e->stream) != cudaSuccess ||
             cudaMemcpyAsync(e->d_tok_counts, sq->d_tok_counts, V * sizeof(uint16_t), cudaMemcpyDeviceToDevice, e->stream) != cudaSuccess)) {
            return -1;
        }
        if (qw_batch_free_seq(e, seq_id) != 0) return -1;
        if (qw_eng_zero_recurrent_states(e) != 0) return -1;
        e->rng_state = saved_rng_state;
        e->rng_seed_tag = saved_rng_tag;
        e->rng_seeded = saved_rng_seeded;
        qw_eng_ensure_active_slot_unoccupied(e);
        return 0;
    }

    /* Non-destructive budget check before mutating any state. */
    size_t budget = atomic_load_explicit(&e->slot_ram_budget, memory_order_relaxed);
    int mtp_pos = e->mtp.enabled ? sq->mtp_kv_pos : 0;
    size_t base_need = qw_snapshot_blob_bytes()
                     + qw_kv_snapshot_bytes_needed(sq->pos, mtp_pos, e->kv_i8.num_layers)
                     + (size_t)sq->pos * sizeof(int32_t);
    if (budget == 0 || sq->pos > e->slot_max_tokens || base_need > budget) {
        return -1;
    }

    /* Preserve d_presence & d_tok_counts safely across qw_slot_switch (which clears both). */
    uint8_t *pres_backup = (seq_id != 0) ? sq->d_presence : e->seq[1].d_presence;
    uint16_t *cnt_backup = (seq_id != 0) ? sq->d_tok_counts : e->seq[1].d_tok_counts;
    if (seq_id == 0) {
        if (!pres_backup || !cnt_backup) return -1;
        if (cudaMemcpyAsync(pres_backup, e->d_presence, V, cudaMemcpyDeviceToDevice, e->stream) != cudaSuccess ||
            cudaMemcpyAsync(cnt_backup, e->d_tok_counts, V * sizeof(uint16_t), cudaMemcpyDeviceToDevice, e->stream) != cudaSuccess) {
            return -1;
        }
    }

    if (qw_batch_save_to_slot(e, seq_id, slot_id) != 0 || !e->slots[slot_id].occupied) {
        return -1;
    }
    if (qw_batch_free_seq(e, seq_id) != 0) {
        return -1;
    }
    if (qw_slot_switch(e, slot_id) != 0) {
        return -1;
    }
    if (cudaMemcpyAsync(e->d_presence, pres_backup, V, cudaMemcpyDeviceToDevice, e->stream) != cudaSuccess ||
        cudaMemcpyAsync(e->d_tok_counts, cnt_backup, V * sizeof(uint16_t), cudaMemcpyDeviceToDevice, e->stream) != cudaSuccess ||
        cudaStreamSynchronize(e->stream) != cudaSuccess) {
        return -1;
    }
    e->rng_state = saved_rng_state;
    e->rng_seed_tag = saved_rng_tag;
    e->rng_seeded = saved_rng_seeded;
    e->h2d_pending = 0;
    return 0;
}

int qw_batch_prefill_multimodal_chunk(
    qw_engine *e,
    int seq_id,
    const int32_t *tokens,
    int n,
    const uint16_t *vis_embeds,
    int n_vis_tokens,
    const int32_t *pos3d,
    int update_rope_delta,
    int next_rope_delta,
    int compute_logits,
    const volatile int *cancel_flag
) {
    if (!e || seq_id < 0 || seq_id >= e->max_batch || !e->seq[seq_id].active) return -1;
    if ((n > 0 && !tokens) || n < 0 || n_vis_tokens < 0) return -1;
    if (n_vis_tokens > 0 && !vis_embeds) return -1;
    if (cancel_flag && *cancel_flag) return QW_ERR_CANCELLED;

    qw_batch_seq *sq = &e->seq[seq_id];
    if (n == 0) {
        if (update_rope_delta) {
            sq->rope_delta = next_rope_delta;
            if (seq_id == 0) e->rope_delta = next_rope_delta;
        }
        return 0;
    }
    if (n > e->max_context - sq->pos) return -1;

    const int img_tok_id = e->w->vision.loaded ? e->w->vision.cfg.image_token_id : 248056;
    if (vis_embeds != NULL) {
        int img_cnt = 0;
        for (int i = 0; i < n; i++) {
            if (tokens[i] < 0 || tokens[i] >= e->w->cfg.vocab_size) return -1;
            if (tokens[i] == img_tok_id) img_cnt++;
        }
        if (img_cnt != n_vis_tokens) return -1;
    }

    int vis_cursor = 0;
    int done = 0;
    int cur_slot = e->batch_pf_slot & 1;

    if (e->ple_async != NULL && n >= 64) {
        int first_chunk = (n > QW_PREFILL_CHUNK) ? QW_PREFILL_CHUNK : n;
        int next_submitted = 0;
        int next_off = 0;
        int next_chunk = 0;
        int chunk_in_flight = 0;

        if (e->h2d_stage_pending[cur_slot]) {
            if (cudaEventSynchronize(e->h2d_stage_done[cur_slot]) != cudaSuccess) return -1;
            e->h2d_stage_pending[cur_slot] = 0;
        }
        if (cur_slot == 0 && e->h2d_pending) {
            if (cudaEventSynchronize(e->h2d_done) != cudaSuccess) return -1;
            e->h2d_pending = 0;
        }
        qw_ple_stage_req req;
        memset(&req, 0, sizeof(req));
        req.tokens = tokens;
        req.n_tokens = first_chunk;
        req.ple_state_in = sq->ple_host_state;
        req.vis_embeds = vis_embeds;
        req.n_vis_avail = n_vis_tokens;
        req.vis_cursor_in = 0;
        req.img_tok_id = img_tok_id;
        req.pos3d = pos3d;
        if (qw_ple_async_submit(e->ple_async, cur_slot, &req) != 0) return -1;
        next_submitted = 1;
        next_off = 0;
        next_chunk = first_chunk;

        while (done < n) {
            if (cancel_flag != NULL) {
                if (chunk_in_flight) {
                    if (cudaEventSynchronize(e->chunk_done) != cudaSuccess) {
                        qw_ple_async_drain(e->ple_async);
                        return -1;
                    }
                    chunk_in_flight = 0;
                }
                if (*cancel_flag) {
                    qw_ple_async_drain(e->ple_async);
                    return QW_ERR_CANCELLED;
                }
            }

            int chunk = (next_submitted && next_off == done)
                ? next_chunk
                : (((n - done) > QW_PREFILL_CHUNK) ? QW_PREFILL_CHUNK : (n - done));
            int is_last = (done + chunk == n);
            const qw_ple_stage_buf *sbuf = qw_ple_async_wait(e->ple_async, cur_slot);
            next_submitted = 0;
            if (!sbuf || sbuf->status != 0) {
                qw_ple_async_drain(e->ple_async);
                return -1;
            }

            int after_done = done + chunk;
            int nxt_slot = cur_slot ^ 1;
            if (after_done < n) {
                int nc = ((n - after_done) > QW_PREFILL_CHUNK) ? QW_PREFILL_CHUNK : (n - after_done);
                if (e->h2d_stage_pending[nxt_slot]) {
                    if (cudaEventSynchronize(e->h2d_stage_done[nxt_slot]) != cudaSuccess) {
                        qw_ple_async_drain(e->ple_async);
                        return -1;
                    }
                    e->h2d_stage_pending[nxt_slot] = 0;
                }
                if (nxt_slot == 0 && e->h2d_pending) {
                    if (cudaEventSynchronize(e->h2d_done) != cudaSuccess) {
                        qw_ple_async_drain(e->ple_async);
                        return -1;
                    }
                    e->h2d_pending = 0;
                }
                qw_ple_stage_req nreq;
                memset(&nreq, 0, sizeof(nreq));
                nreq.tokens = tokens + after_done;
                nreq.n_tokens = nc;
                nreq.ple_state_in = sbuf->ple_state_out;
                nreq.vis_embeds = vis_embeds;
                nreq.n_vis_avail = n_vis_tokens;
                nreq.vis_cursor_in = sbuf->vis_cursor_out;
                nreq.img_tok_id = img_tok_id;
                nreq.pos3d = pos3d ? (pos3d + (size_t)after_done * 3u) : NULL;
                if (qw_ple_async_submit(e->ple_async, nxt_slot, &nreq) != 0) {
                    qw_ple_async_drain(e->ple_async);
                    return -1;
                }
                next_submitted = 1;
                next_off = after_done;
                next_chunk = nc;
            }

            if (qw_eng_step_chunk_staged_ex(e, seq_id, 1, tokens + done, sbuf, cur_slot, NULL, 0, &vis_cursor, NULL,
                                            chunk, is_last ? compute_logits : 0) != 0) {
                qw_ple_async_drain(e->ple_async);
                return -1;
            }
            if (cancel_flag != NULL && after_done < n) {
                if (cudaEventRecord(e->chunk_done, e->stream) != cudaSuccess) {
                    qw_ple_async_drain(e->ple_async);
                    return -1;
                }
                chunk_in_flight = 1;
            }
            done = after_done;
            cur_slot = nxt_slot;
        }
        qw_ple_async_drain(e->ple_async);
    } else {
        while (done < n) {
            if (cancel_flag && *cancel_flag) return QW_ERR_CANCELLED;
            int rem = n - done;
            int chunk = (rem > QW_PREFILL_CHUNK) ? QW_PREFILL_CHUNK : rem;
            int is_last = (done + chunk == n);
            const int32_t *pos_chunk = pos3d ? (pos3d + (size_t)done * 3u) : NULL;
            if (qw_eng_step_chunk_staged_ex(e, seq_id, 1, tokens + done, NULL, cur_slot, vis_embeds, n_vis_tokens,
                                            &vis_cursor, pos_chunk, chunk, is_last ? compute_logits : 0) != 0) {
                return -1;
            }
            done += chunk;
            cur_slot ^= 1;
        }
    }
    e->batch_pf_slot = cur_slot;

    if (update_rope_delta) {
        sq->rope_delta = next_rope_delta;
        if (seq_id == 0) e->rope_delta = next_rope_delta;
    }
    if (n_vis_tokens > 0 || (update_rope_delta && next_rope_delta != 0)) {
        sq->has_vision = 1;
        if (seq_id == 0) e->has_vision = 1;
    }
    if (compute_logits && !sq->has_vision && sq->rope_delta == 0 && sq->pos >= QW_RADIX_MIN_TOKENS) {
        (void)qw_eng_radix_insert_seq(e, seq_id, 1);
    }
    return 0;
}

int qw_batch_prefill_chunk(
    qw_engine *e,
    int seq_id,
    const int32_t *tokens,
    int n,
    int compute_logits,
    const volatile int *cancel_flag
) {
    return qw_batch_prefill_multimodal_chunk(e, seq_id, tokens, n, NULL, 0, NULL, 0, 0, compute_logits, cancel_flag);
}

int qw_batch_force_tokens(
    qw_engine *e,
    int seq_id,
    const int32_t *tokens,
    int n_tokens
) {
    if (!e || !tokens || n_tokens <= 0 || seq_id < 0 || seq_id >= e->max_batch) return -1;
    if (!e->batch_mode && seq_id == 0) {
        return qw_eng_prefill_internal_cancellable(e, tokens, n_tokens, 0, NULL);
    }
    if (!e->seq[seq_id].active) return -1;
    return qw_batch_prefill_chunk(e, seq_id, tokens, n_tokens, 1, NULL);
}

int qw_batch_decode_step_cached(
    qw_engine *e,
    const qw_batch_step_item *items,
    const uint64_t *mask_ids,
    int n_items,
    int32_t *out_tokens
) {
    if (!e || !items || !out_tokens || n_items < 1 || n_items > e->max_batch || e->max_batch <= 1) {
        return -1;
    }
    const qw_weights *w = e->w;
    const int V = w->cfg.vocab_size;
    cudaStream_t st = e->stream;

    /* 1. Validate all items & ensure unique active seq_ids before mutating any state. */
    unsigned int seen_mask = 0u;
    for (int b = 0; b < n_items; b++) {
        int sid = items[b].seq_id;
        if (sid < 0 || sid >= e->max_batch || !e->seq[sid].active) return -1;
        if (seen_mask & (1u << (unsigned)sid)) return -1;
        seen_mask |= (1u << (unsigned)sid);
        if (items[b].token < 0 || items[b].token >= V) return -1;
        if (e->seq[sid].pos >= e->max_context) return -1;
    }

    if (e->h2d_pending) {
        if (cudaEventSynchronize(e->h2d_done) != cudaSuccess) return -1;
        e->h2d_pending = 0;
    }

    /* 2. Defensive CoW on any shared partial trunk or MTP tail block, then allocate newly crossed KV blocks. */
    int32_t pinned[QW_MAX_BATCH * 4 + QW_MAX_BATCH * 3];
    int n_pinned = qw_eng_batch_collect_pinned_blks(e, -1, pinned, QW_MAX_BATCH * 4);
    for (int b = 0; b < n_items; b++) {
        int sid = items[b].seq_id;
        qw_batch_seq *sq = &e->seq[sid];
        int lb = sq->pos >> 2;
        if ((sq->pos & 3) != 0) {
            int32_t cur_pb = e->kv_i8.blk_tables_host[sid][lb];
            if (cur_pb >= 0 && e->kv_i8.phys_refcnt[cur_pb] > 1u) {
                if (qw_kv_paged_cow_block(&e->kv_i8, sid, lb, pinned, n_pinned, st) != 0) {
                    return -1;
                }
                if (sid == 0) sq->is_identity = 0;
                if (n_pinned < (int)(sizeof(pinned) / sizeof(pinned[0]))) {
                    pinned[n_pinned++] = e->kv_i8.blk_tables_host[sid][lb];
                }
            }
        } else if (e->mtp.enabled && sq->pos > 0) {
            int mtp_lb = (sq->pos - 1) >> 2;
            int32_t mpb = e->kv_i8.blk_tables_host[sid][mtp_lb];
            if (mpb >= 0 && e->kv_i8.phys_refcnt[mpb] > 1u) {
                if (qw_kv_paged_cow_block(&e->kv_i8, sid, mtp_lb, pinned, n_pinned, st) != 0) {
                    return -1;
                }
                if (sid == 0) sq->is_identity = 0;
                if (n_pinned < (int)(sizeof(pinned) / sizeof(pinned[0]))) {
                    pinned[n_pinned++] = e->kv_i8.blk_tables_host[sid][mtp_lb];
                }
            }
        }
    }

    int ops_sid[QW_MAX_BATCH];
    int ops_lb[QW_MAX_BATCH];
    int32_t ops_pb[QW_MAX_BATCH];
    int32_t ops_slot[QW_MAX_BATCH];
    int32_t ops_evict[QW_MAX_BATCH];
    int n_ops = 0;
    int upload_lb[QW_MAX_BATCH];
    int saved_seq0_id = e->seq[0].is_identity;

    for (int b = 0; b < n_items; b++) {
        int sid = items[b].seq_id;
        qw_batch_seq *sq = &e->seq[sid];
        int lb = sq->pos >> 2;
        upload_lb[b] = -1;
        int32_t pb = -1, slot = -1, evict = -1;
        int was_new = 0;
        int pref_id = (sid == 0 && sq->is_identity);
        if (qw_kv_paged_alloc_one(&e->kv_i8, sid, lb, pref_id, pinned, n_pinned,
                                  &pb, &slot, &evict, &was_new) != 0) {
            /* Roll back any newly allocated blocks in reverse order to leave host pool intact. */
            for (int r = n_ops - 1; r >= 0; r--) {
                qw_kv_paged_rollback_one(&e->kv_i8, ops_sid[r], ops_lb[r], ops_pb[r], ops_slot[r], ops_evict[r]);
            }
            e->seq[0].is_identity = saved_seq0_id;
            return -1;
        }
        if (was_new) {
            if (n_pinned < (int)(sizeof(pinned) / sizeof(pinned[0]))) pinned[n_pinned++] = pb;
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
        }
        if (sq->blk_table_synced_blks <= lb) {
            upload_lb[b] = lb;
        }
    }

    if (n_ops > 0) {
        if (qw_kv_paged_apply_slot_ops(&e->kv_i8, ops_pb, ops_slot, ops_evict, n_ops, st) != 0) {
            return -1;
        }
    }
    for (int b = 0; b < n_items; b++) {
        if (upload_lb[b] >= 0) {
            int sid = items[b].seq_id;
            qw_batch_seq *sq = &e->seq[sid];
            if (qw_kv_paged_upload_table(&e->kv_i8, sid, sq->blk_table_synced_blks, upload_lb[b] + 1, st) != 0) {
                return -1;
            }
            sq->blk_table_synced_blks = upload_lb[b] + 1;
        }
    }

    /* 3. Capture split B-seq CUDA graphs on first use for this batch size B in 1..4. */
    if ((!e->batch.graph_l0[n_items] || !e->batch.graph_l1_39[n_items]) &&
        qw_eng_capture_batch_decode_graph(e, n_items) != 0) {
        return -1;
    }

    /* Materialize lazy logits ONLY for any active seq NOT in this step before logits_work is overwritten! */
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

    /* 4. Stage per-seq embeds, ~112B step descriptor, and validate PLE row indices before launching L0. */
    qw_ple_state next_ple[QW_MAX_BATCH];
    int64_t ple_rows[QW_MAX_BATCH * QW_PLE_HEADS];
    memset(e->batch.h_desc, 0, sizeof(*e->batch.h_desc));
    e->batch.h_desc->B = n_items;

    for (int b = 0; b < n_items; b++) {
        int sid = items[b].seq_id;
        qw_batch_seq *sq = &e->seq[sid];
        int32_t tok = items[b].token;

        e->batch.h_desc->seq_slot[b] = sid;
        e->batch.h_desc->pos[b] = sq->pos;
        e->batch.h_desc->rope_delta[b] = sq->rope_delta;
        e->batch.h_desc->mtp_pos[b] = (sq->pos > 0) ? (sq->pos - 1) : -1;
        e->batch.h_desc->blk_table[b] = e->kv_i8.blk_tables_dev[sid];

        memcpy(e->batch.h_embed + (size_t)b * 2048u,
               w->host_embed_tokens + (size_t)tok * 2048u,
               2048u * sizeof(uint16_t));
        next_ple[b] = sq->ple_host_state;
        qw_ple_hash_tokens(
            &next_ple[b], &tok, 1,
            w->ple_multipliers, w->ple_head_vocab_sizes, w->ple_head_offsets,
            ple_rows + (size_t)b * QW_PLE_HEADS);
        for (int h = 0; h < QW_PLE_HEADS; h++) {
            int64_t r = ple_rows[(size_t)b * QW_PLE_HEADS + (size_t)h];
            if (r < 0 || r >= w->ple_table_rows) return -1;
        }
    }

    /* 5. Launch split L0 graph immediately so host PLE gather overlaps behind GPU Layer 0! */
    if (cudaGraphLaunch(e->batch.graph_l0[n_items], st) != cudaSuccess) {
        cudaStreamSynchronize(st);
        return -1;
    }

    if (qw_ple_gather_fp8(w->host_ple_table, w->ple_table_rows, ple_rows, n_items, e->batch.h_ple_fp8) != 0) {
        cudaStreamSynchronize(st);
        return -1;
    }

    if (cudaGraphLaunch(e->batch.graph_l1_39[n_items], st) != cudaSuccess) {
        cudaStreamSynchronize(st);
        return -1;
    }

    /* 6. Single-sync batched multi-sequence sampling (zero redundant 1 MB*B logits D2D copies, cached masks!). */
    uint8_t *pres_ptrs[QW_MAX_BATCH];
    const uint32_t *mask_ptrs[QW_MAX_BATCH];
    qw_sample_batch_params sparams[QW_MAX_BATCH];
    unsigned int used_mask_slots = 0u;
    int any_sampled = 0;

    for (int b = 0; b < n_items; b++) {
        int sid = items[b].seq_id;
        qw_batch_seq *sq = &e->seq[sid];
        const qw_sampling *sp = &items[b].sampling;
        sparams[b].temperature = sp->temperature;
        sparams[b].top_p = sp->top_p;
        sparams[b].top_k = sp->top_k;
        sparams[b].min_p = sp->min_p;
        sparams[b].presence_penalty = sp->presence_penalty;
        sparams[b].skip = (items[b].skip_sample != 0) ? 1 : 0;

        if (!sparams[b].skip) {
            any_sampled = 1;
            if (!sq->rng_seeded || (sp->seed != 0 && sp->seed != sq->rng_seed_tag)) {
                sq->rng_state = (sp->seed != 0) ? sp->seed : qw_eng_default_entropy_seed(sq);
                sq->rng_seed_tag = sp->seed;
                sq->rng_seeded = 1;
            }
            uint64_t r = qw_eng_splitmix64_next(&sq->rng_state);
            sparams[b].rand_u = (float)((r >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
            pres_ptrs[b] = sq->d_presence;
            if (items[b].allowed_mask != NULL) {
                uint64_t mid = mask_ids ? mask_ids[b] : 0ULL;
                const uint32_t *reused = NULL;
                if (mid == 0ULL) {
                    for (int j = 0; j < b; j++) {
                        if (!sparams[j].skip && items[j].allowed_mask == items[b].allowed_mask && mask_ptrs[j] != NULL) {
                            reused = mask_ptrs[j];
                            break;
                        }
                    }
                }
                if (reused != NULL) {
                    mask_ptrs[b] = reused;
                } else {
                    int merr = 0;
                    mask_ptrs[b] = qw_eng_stage_allowed_mask_cached(
                        e, items[b].allowed_mask, mid, b, &used_mask_slots, st, &merr);
                    if (merr != 0) {
                        cudaStreamSynchronize(st);
                        return -1;
                    }
                }
            } else {
                mask_ptrs[b] = NULL;
            }
        } else {
            sparams[b].rand_u = 0.0f;
            pres_ptrs[b] = NULL;
            mask_ptrs[b] = NULL;
        }
    }

    if (qw_sample_batch_gpu(
            e->batch.logits_work, pres_ptrs, mask_ptrs, sparams,
            n_items, V, 1, &e->sample_sc, out_tokens, st) != cudaSuccess) {
        cudaStreamSynchronize(st);
        return -1;
    }
    if (any_sampled) {
        uint16_t *cnt_ptrs[QW_MAX_BATCH];
        int32_t cnt_toks[QW_MAX_BATCH];
        int n_cnt = 0;
        for (int b = 0; b < n_items; b++) {
            if (!sparams[b].skip && out_tokens[b] >= 0 && out_tokens[b] < V) {
                cnt_ptrs[n_cnt] = e->seq[items[b].seq_id].d_tok_counts;
                cnt_toks[n_cnt] = out_tokens[b];
                n_cnt++;
            }
        }
        if (n_cnt > 0 && qw_inc_tok_counts_batch_gpu(cnt_ptrs, cnt_toks, n_cnt, V, st) != cudaSuccess) {
            cudaStreamSynchronize(st);
            return -1;
        }
    }
    if (!any_sampled && cudaStreamSynchronize(st) != cudaSuccess) {
        return -1;
    }

    /* 7. Commit per-seq host metadata with lazy live_logits pointers (mirror seq 0 to primary engine state). */
    for (int b = 0; b < n_items; b++) {
        int sid = items[b].seq_id;
        qw_batch_seq *sq = &e->seq[sid];
        int old_pos = sq->pos;
        sq->ple_host_state = next_ple[b];
        sq->token_history[old_pos] = items[b].token;
        sq->pos = old_pos + 1;
        sq->live_logits = e->batch.logits_work + (size_t)b * (size_t)V;
        sq->logits_valid = 1;
        if (e->mtp.enabled && old_pos > 0) {
            sq->mtp_kv_pos = old_pos;
        }
        if (sid == 0) {
            qw_eng_sync_primary_from_seq0(e);
            qw_prompt_lookup_advance(&e->lookup, e->token_history, sq->pos);
        }
    }
    return 0;
}

int qw_batch_decode_step(
    qw_engine *e,
    const qw_batch_step_item *items,
    int n_items,
    int32_t *out_tokens
) {
    return qw_batch_decode_step_cached(e, items, NULL, n_items, out_tokens);
}
