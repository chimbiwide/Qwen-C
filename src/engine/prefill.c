#include "engine_internal.h"
#include "kernels/dense_i8.h"
#include "kernels/qsa_i8.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int prefill_chunk_size_at(const qw_engine *e, int cur_pos, int rem, int max_chunk, int auto_snap) {
    int chunk = (rem > max_chunk) ? max_chunk : rem;
    if (auto_snap) {
        int next_snap = ((cur_pos / e->snapshot_interval) + 1) * e->snapshot_interval;
        if (chunk > next_snap - cur_pos) {
            chunk = next_snap - cur_pos;
        }
    }
    return chunk;
}

static int rollback_cancelled_prefill(qw_engine *e, int pre_pos, int pre_rope_delta) {
    if (e->ple_async) qw_ple_async_drain(e->ple_async);
    (void)cudaStreamSynchronize(e->stream);
    e->h2d_pending = 0;
    for (int i = 0; i < QW_PLE_STAGE_SLOTS; i++) e->h2d_stage_pending[i] = 0;
    qw_snapshot_evict_after(&e->snapshots, pre_pos);
    int cur = qw_eng_load_pos(e);
    if (pre_pos == 0) {
        (void)qw_engine_reset(e);
    } else if (cur != pre_pos) {
        if (qw_truncate(e, pre_pos) != 0) {
            (void)qw_engine_reset(e);
        }
    }
    e->rope_delta = pre_rope_delta;
    *e->h_rope_delta = pre_rope_delta;
    (void)cudaMemcpyAsync(e->d_rope_delta, e->h_rope_delta, sizeof(int), cudaMemcpyHostToDevice, e->stream);
    (void)cudaStreamSynchronize(e->stream);
    return QW_ERR_CANCELLED;
}

int qw_eng_prefill_internal_cancellable(
    qw_engine *e,
    const int32_t *tokens,
    int n,
    int auto_snap,
    const volatile int *cancel_flag
) {
    if (!e || (n > 0 && !tokens) || n < 0) return -1;
    if (n == 0) return 0;
    int pre_pos = qw_eng_load_pos(e);
    int pre_rope_delta = e->rope_delta;
    if (n > e->max_context - pre_pos) return -1;
    if (cancel_flag && *cancel_flag) return QW_ERR_CANCELLED;
    if (!e->batch_mode) qw_eng_ensure_active_slot_unoccupied(e);

    /* When a dumper is attached, fall back to token-by-token so every position is dumped cleanly. */
    if (e->dumper != NULL) {
        for (int i = 0; i < n; i++) {
            if (cancel_flag && *cancel_flag) {
                return rollback_cancelled_prefill(e, pre_pos, pre_rope_delta);
            }
            int is_last = (i + 1 == n);
            if (qw_eng_step_one_token(e, tokens[i], is_last) != 0) return -1;
        }
        return (cudaStreamSynchronize(e->stream) == cudaSuccess) ? 0 : -1;
    }

    /* Guarantee an O(1) rollback checkpoint at pre_pos before mutating state if cancellation is enabled. */
    if (cancel_flag != NULL && pre_pos > 0) {
        int snap_idx = qw_snapshot_find_valid_le(&e->snapshots, pre_pos, e->mtp.enabled, 1);
        if (snap_idx < 0 || e->snapshots.items[snap_idx].pos != pre_pos) {
            if (qw_save_snapshot(e) != 0) return -1;
        }
    }

    int use_async = (e->ple_async != NULL && n > 1);
    if (!use_async) {
        int done = 0;
        while (done < n) {
            if (cancel_flag && *cancel_flag) {
                return rollback_cancelled_prefill(e, pre_pos, pre_rope_delta);
            }
            int cur_pos = qw_eng_load_pos(e);
            int chunk = prefill_chunk_size_at(e, cur_pos, n - done, QW_PREFILL_CHUNK, auto_snap);
            int is_last_chunk = (done + chunk == n);
            if (chunk == 1) {
                if (is_last_chunk && e->use_fast_decode && e->dumper == NULL) {
                    if (qw_eng_step_one_token_fast_graph(e, tokens[done]) != 0) return -1;
                } else {
                    if (qw_eng_step_one_token(e, tokens[done], is_last_chunk) != 0) return -1;
                }
            } else {
                if (qw_eng_step_chunk_staged_ex(e, 0, 0, tokens + done, NULL, 0, NULL, 0, NULL, NULL,
                                                chunk, is_last_chunk) != 0) {
                    return -1;
                }
            }
            done += chunk;
            if (auto_snap && (qw_eng_load_pos(e) % e->snapshot_interval) == 0) {
                if (qw_save_snapshot(e) != 0) return -1;
            }
        }
        if (cudaStreamSynchronize(e->stream) != cudaSuccess) return -1;
        e->h2d_pending = 0;
        for (int st_i = 0; st_i < QW_PLE_STAGE_SLOTS; st_i++) e->h2d_stage_pending[st_i] = 0;
        if (auto_snap && !e->batch_mode && e->opt.kv_dtype == QW_KV_INT8) {
            (void)qw_eng_radix_insert_seq(e, 0, 0);
        }
        return 0;
    }

    /* Double-buffered async overlapped host PLE gather + embed staging! */
    int done = 0;
    int cur_slot = 0;
    int next_submitted = 0;
    int next_off = 0;
    int next_chunk = 0;
    int chunk_in_flight = 0;

    /* Kick off chunk 0 staging immediately on 4-thread worker pool! */
    int first_chunk = prefill_chunk_size_at(e, pre_pos, n, QW_PREFILL_CHUNK, auto_snap);
    if (first_chunk > 1) {
        if (e->h2d_stage_pending[0]) {
            if (cudaEventSynchronize(e->h2d_stage_done[0]) != cudaSuccess) return -1;
            e->h2d_stage_pending[0] = 0;
        }
        if (e->h2d_pending) {
            if (cudaEventSynchronize(e->h2d_done) != cudaSuccess) return -1;
            e->h2d_pending = 0;
        }
        qw_ple_stage_req req;
        memset(&req, 0, sizeof(req));
        req.tokens = tokens;
        req.n_tokens = first_chunk;
        req.ple_state_in = e->ple_host_state;
        if (qw_ple_async_submit(e->ple_async, 0, &req) != 0) return -1;
        next_submitted = 1;
        next_off = 0;
        next_chunk = first_chunk;
    }

    while (done < n) {
        if (cancel_flag != NULL) {
            /* Bound in-flight GPU work to at most 1 chunk (~180 ms) so cancel reacts fast with 0 bubble! */
            if (chunk_in_flight) {
                if (cudaEventSynchronize(e->chunk_done) != cudaSuccess) {
                    qw_ple_async_drain(e->ple_async);
                    return -1;
                }
                chunk_in_flight = 0;
            }
            if (*cancel_flag) {
                return rollback_cancelled_prefill(e, pre_pos, pre_rope_delta);
            }
        }

        int cur_pos = qw_eng_load_pos(e);
        int chunk = (next_submitted && next_off == done)
            ? next_chunk
            : prefill_chunk_size_at(e, cur_pos, n - done, QW_PREFILL_CHUNK, auto_snap);
        int is_last_chunk = (done + chunk == n);

        if (chunk == 1) {
            if (next_submitted) {
                qw_ple_async_drain(e->ple_async);
                next_submitted = 0;
            }
            if (is_last_chunk && e->use_fast_decode && e->dumper == NULL) {
                if (qw_eng_step_one_token_fast_graph(e, tokens[done]) != 0) return -1;
            } else {
                if (qw_eng_step_one_token(e, tokens[done], is_last_chunk) != 0) return -1;
            }
            done += 1;
            if (auto_snap && (qw_eng_load_pos(e) % e->snapshot_interval) == 0) {
                if (qw_save_snapshot(e) != 0) return -1;
            }
            continue;
        }

        const qw_ple_stage_buf *sbuf = NULL;
        if (next_submitted && next_off == done) {
            sbuf = qw_ple_async_wait(e->ple_async, cur_slot);
            next_submitted = 0;
        } else {
            if (e->h2d_stage_pending[cur_slot]) {
                if (cudaEventSynchronize(e->h2d_stage_done[cur_slot]) != cudaSuccess) return -1;
                e->h2d_stage_pending[cur_slot] = 0;
            }
            qw_ple_stage_req req;
            memset(&req, 0, sizeof(req));
            req.tokens = tokens + done;
            req.n_tokens = chunk;
            req.ple_state_in = e->ple_host_state;
            if (qw_ple_async_submit(e->ple_async, cur_slot, &req) != 0) return -1;
            sbuf = qw_ple_async_wait(e->ple_async, cur_slot);
        }
        if (!sbuf || sbuf->status != 0) {
            qw_ple_async_drain(e->ple_async);
            return -1;
        }

        /* Immediately overlap chunk c+1 host PLE+embed gather on slot ^ 1 while GPU runs chunk c! */
        int after_done = done + chunk;
        int after_pos = cur_pos + chunk;
        int nxt_slot = cur_slot ^ 1;
        if (after_done < n) {
            int nc = prefill_chunk_size_at(e, after_pos, n - after_done, QW_PREFILL_CHUNK, auto_snap);
            if (nc > 1) {
                if (e->h2d_stage_pending[nxt_slot]) {
                    if (cudaEventSynchronize(e->h2d_stage_done[nxt_slot]) != cudaSuccess) {
                        qw_ple_async_drain(e->ple_async);
                        return -1;
                    }
                    e->h2d_stage_pending[nxt_slot] = 0;
                }
                qw_ple_stage_req nreq;
                memset(&nreq, 0, sizeof(nreq));
                nreq.tokens = tokens + after_done;
                nreq.n_tokens = nc;
                nreq.ple_state_in = sbuf->ple_state_out;
                if (qw_ple_async_submit(e->ple_async, nxt_slot, &nreq) != 0) {
                    qw_ple_async_drain(e->ple_async);
                    return -1;
                }
                next_submitted = 1;
                next_off = after_done;
                next_chunk = nc;
            }
        }

        if (qw_eng_step_chunk_staged_ex(e, 0, 0, tokens + done, sbuf, cur_slot, NULL, 0, NULL, NULL,
                                        chunk, is_last_chunk) != 0) {
            qw_ple_async_drain(e->ple_async);
            return -1;
        }
        if (cancel_flag != NULL) {
            if (cudaEventRecord(e->chunk_done, e->stream) != cudaSuccess) {
                qw_ple_async_drain(e->ple_async);
                return -1;
            }
            chunk_in_flight = 1;
        }
        done = after_done;
        cur_slot = nxt_slot;

        if (auto_snap && (qw_eng_load_pos(e) % e->snapshot_interval) == 0) {
            if (qw_save_snapshot(e) != 0) {
                qw_ple_async_drain(e->ple_async);
                return -1;
            }
            chunk_in_flight = 0;
        }
    }

    qw_ple_async_drain(e->ple_async);
    if (cudaStreamSynchronize(e->stream) != cudaSuccess) return -1;
    e->h2d_pending = 0;
    for (int st_i = 0; st_i < QW_PLE_STAGE_SLOTS; st_i++) e->h2d_stage_pending[st_i] = 0;
    if (auto_snap && !e->batch_mode && e->opt.kv_dtype == QW_KV_INT8) {
        (void)qw_eng_radix_insert_seq(e, 0, 0);
    }
    return 0;
}

int qw_prefill_cancellable(
    qw_engine *e,
    const int32_t *tokens,
    int n,
    const volatile int *cancel_flag
) {
    return qw_eng_prefill_internal_cancellable(e, tokens, n, 1, cancel_flag);
}

int qw_prefill(qw_engine *e, const int32_t *tokens, int n) {
    return qw_eng_prefill_internal_cancellable(e, tokens, n, 1, NULL);
}

int qw_engine_prefill_token_by_token(qw_engine *e, const int32_t *tokens, int n) {
    if (!e || (n > 0 && !tokens) || n < 0 || n > e->max_context - qw_eng_load_pos(e)) return -1;
    for (int i = 0; i < n; i++) {
        int is_last = (i + 1 == n);
        if (qw_eng_step_one_token(e, tokens[i], is_last) != 0) return -1;
    }
    return (cudaStreamSynchronize(e->stream) == cudaSuccess) ? 0 : -1;
}

int qw_truncate(qw_engine *e, int n_tokens) {
    if (!e) return -1;
    int cur_pos = qw_eng_load_pos(e);
    if (n_tokens < 0 || n_tokens > cur_pos) {
        int aslot = e->active_slot;
        int parked = (aslot >= 0 && aslot < e->n_slots) ? e->slots[aslot].occupied : 0;
        int parked_pos = (parked) ? e->slots[aslot].pos : 0;
        fprintf(stderr, "qw_truncate(%d): out of range (cur_pos=%d, active_slot=%d, parked=%d, parked_pos=%d)\n",
                n_tokens, cur_pos, aslot, parked, parked_pos);
        return -1;
    }
    if (n_tokens == 0) {
        return qw_engine_reset(e);
    }

    qw_snapshot_evict_after(&e->snapshots, n_tokens);
    if (n_tokens == cur_pos && e->logits_valid) {
        return 0;
    }

    int snap_idx = qw_snapshot_find_le(&e->snapshots, n_tokens);
    /* Skip any snapshot missing MTP state when MTP is enabled, or missing final_hidden on exact hit. */
    while (snap_idx >= 0 &&
           ((e->mtp.enabled && !e->snapshots.items[snap_idx].has_mtp) ||
            (e->snapshots.items[snap_idx].pos == n_tokens && !e->snapshots.items[snap_idx].has_final_hidden))) {
        snap_idx--;
    }

    int snap_pos = 0;
    int has_fh = 0;
    int has_mtp = 0;
    if (snap_idx >= 0) {
        snap_pos = e->snapshots.items[snap_idx].pos;
        if (e->opt.kv_dtype == QW_KV_INT8) {
            int old_blocks = (cur_pos + QW_KV_BLOCK_TOKENS - 1) / QW_KV_BLOCK_TOKENS;
            if (old_blocks > e->kv_i8.max_blocks) old_blocks = e->kv_i8.max_blocks;
            int first_clear = (snap_pos > 0) ? ((snap_pos + QW_KV_BLOCK_TOKENS - 1) / QW_KV_BLOCK_TOKENS) : 0;
            int evict_lo = first_clear;
            if (e->mtp.enabled) {
                int mtp_new = (snap_pos > 0) ? (snap_pos - 1) : 0;
                int mtp_fc = (mtp_new > 0) ? ((mtp_new + QW_KV_BLOCK_TOKENS - 1) / QW_KV_BLOCK_TOKENS) : 0;
                if (mtp_fc < evict_lo) evict_lo = mtp_fc;
            }
            if (evict_lo < old_blocks) {
                qw_eng_radix_prepare_b1_write(e, evict_lo, old_blocks);
            }
            if (snap_pos > 0) {
                if (first_clear < old_blocks &&
                    qw_kv_vram_slot_clear_layers_fast(
                        e->kv_i8.d_vram_slot_ptrs, QW_NUM_QSA_LAYERS,
                        first_clear, old_blocks - first_clear, e->stream) != cudaSuccess) {
                    fprintf(stderr, "qw_truncate(%d): kv_vram_slot_clear_layers(cur=%d -> snap=%d) failed (%s)\n",
                            n_tokens, cur_pos, snap_pos, cudaGetErrorString(cudaGetLastError()));
                    return -1;
                }
            } else {
                for (int i = 0; i < QW_NUM_QSA_LAYERS; i++) {
                    if (qw_kv_tiered_truncate_layer(&e->kv_i8, i, cur_pos, snap_pos, e->stream) != 0) {
                        fprintf(stderr, "qw_truncate(%d): kv_tiered_truncate_layer(%d, cur=%d -> snap=%d) failed (%s)\n",
                                n_tokens, i, cur_pos, snap_pos, cudaGetErrorString(cudaGetLastError()));
                        return -1;
                    }
                }
            }
            if (e->mtp.enabled) {
                int mtp_new = (snap_pos > 0) ? (snap_pos - 1) : 0;
                if (qw_kv_tiered_truncate_layer(&e->kv_i8, QW_NUM_QSA_LAYERS, e->mtp.kv_pos, mtp_new, e->stream) != 0) {
                    fprintf(stderr, "qw_truncate(%d): mtp kv_tiered_truncate_layer(kv_pos=%d -> %d) failed (%s)\n",
                            n_tokens, e->mtp.kv_pos, mtp_new, cudaGetErrorString(cudaGetLastError()));
                    return -1;
                }
            }
        }
        if (qw_snapshot_restore_mrope(
                &e->snapshots, snap_idx, &e->rope_delta, e->d_qsa_tail_pos3d,
                &e->ple_host_state,
                e->sc.final_hidden, &has_fh,
                e->mtp.enabled ? e->mtp.last_res_hc : NULL,
                e->mtp.enabled ? e->kv_i8.tail_buf[QW_NUM_QSA_LAYERS] : NULL,
                &has_mtp,
                e->ple_conv_state, e->gdn_states, e->gdn_conv_states, e->qsa_tail, e->stream) != 0) {
            fprintf(stderr, "qw_truncate(%d): qw_snapshot_restore_mrope(idx=%d, snap_pos=%d) failed (%s)\n",
                    n_tokens, snap_idx, snap_pos, cudaGetErrorString(cudaGetLastError()));
            return -1;
        }
        *e->h_rope_delta = e->rope_delta;
        if (cudaMemcpyAsync(e->d_rope_delta, e->h_rope_delta, sizeof(int),
                            cudaMemcpyHostToDevice, e->stream) != cudaSuccess ||
            cudaStreamSynchronize(e->stream) != cudaSuccess) {
            fprintf(stderr, "qw_truncate(%d): rope_delta sync failed (%s)\n",
                    n_tokens, cudaGetErrorString(cudaGetLastError()));
            return -1;
        }
        if (e->mtp.enabled) {
            e->mtp.kv_pos = (snap_pos > 0) ? (snap_pos - 1) : 0;
            e->mtp.gdn_bank = 0;
            (void)has_mtp;
        }
        e->lookup_streak = 0;
        qw_prompt_lookup_truncate(&e->lookup, e->token_history, snap_pos);
        if (e->opt.kv_dtype == QW_KV_INT8) {
            qw_kv_paged_sync_identity_seq0(&e->kv_i8, cur_pos, snap_pos);
        }
        qw_eng_store_pos(e, snap_pos);
        e->logits_valid = 0;
        e->h2d_pending = 0;
    } else {
        if (qw_eng_zero_recurrent_states(e) != 0) {
            fprintf(stderr, "qw_truncate(%d): zero_recurrent_states failed (%s)\n",
                    n_tokens, cudaGetErrorString(cudaGetLastError()));
            return -1;
        }
    }

    int replay_n = n_tokens - snap_pos;
    if (replay_n > 0) {
        /* Copy suffix to a temp buffer since prefill writes into token_history. */
        int32_t *suffix = (int32_t *)malloc((size_t)replay_n * sizeof(int32_t));
        if (!suffix) {
            fprintf(stderr, "qw_truncate(%d): malloc(%d) failed\n", n_tokens, replay_n);
            return -1;
        }
        memcpy(suffix, e->token_history + snap_pos, (size_t)replay_n * sizeof(int32_t));
        int rc = qw_eng_prefill_internal_cancellable(e, suffix, replay_n, 0, NULL);
        free(suffix);
        if (rc != 0) {
            fprintf(stderr, "qw_truncate(%d): replay prefill(snap_pos=%d, replay_n=%d) failed (rc=%d, cuda=%s)\n",
                    n_tokens, snap_pos, replay_n, rc, cudaGetErrorString(cudaGetLastError()));
            return -1;
        }
    } else if (has_fh) {
        if (qw_eng_recompute_logits_from_final_hidden(e) != 0) {
            fprintf(stderr, "qw_truncate(%d): recompute_logits_from_final_hidden failed (%s)\n",
                    n_tokens, cudaGetErrorString(cudaGetLastError()));
            return -1;
        }
    }
    return 0;
}

/* ======================= STAGE 8 VISION & MULTIMODAL API ======================= */

int qw_enable_vision(qw_engine *e, const char *weights_dir) {
    if (!e || !weights_dir) return -1;
    if (e->vision_enabled) return 0;
    if (qw_weights_load_vision(e->w, weights_dir) != 0) return -1;
    if (qw_vision_runtime_init(&e->vis_rt, &e->w->vision) != 0) {
        qw_weights_free_vision(e->w);
        return -1;
    }
    e->vision_enabled = 1;
    return 0;
}

int qw_vision_enabled(const qw_engine *e) {
    return (e && e->vision_enabled) ? 1 : 0;
}

int qw_rope_delta(const qw_engine *e) {
    return e ? e->rope_delta : 0;
}

int qw_encode_image(
    qw_engine *e,
    const uint16_t *patches_bf16,
    int grid_h,
    int grid_w,
    uint16_t *out_embeds_bf16
) {
    if (!e || !e->vision_enabled || !e->w->vision.loaded) return -1;
    if (!patches_bf16 || !out_embeds_bf16) return -1;
    return qw_vision_encode_bf16(
        &e->vis_rt, &e->w->vision, patches_bf16, grid_h, grid_w,
        out_embeds_bf16, NULL, e->stream);
}

int qw_prefill_multimodal_cancellable(
    qw_engine *e,
    const int32_t *tokens,
    int n,
    const uint16_t *vis_embeds,
    int n_vis_tokens,
    const int32_t *pos3d,
    int next_rope_delta,
    const volatile int *cancel_flag
) {
    if (!e || (n > 0 && !tokens) || n < 0 || n_vis_tokens < 0) return -1;
    if (n == 0) return 0;
    int pre_pos = qw_eng_load_pos(e);
    int pre_rope_delta = e->rope_delta;
    if (n > e->max_context - pre_pos) return -1;
    if (e->opt.kv_dtype != QW_KV_INT8 || !e->use_fast_prefill) {
        fprintf(stderr, "qw_prefill_multimodal: requires QW_KV_INT8 and fast prefill\n");
        return -1;
    }
    if (n_vis_tokens > 0 && !vis_embeds) return -1;
    if (cancel_flag && *cancel_flag) return QW_ERR_CANCELLED;
    if (!e->batch_mode) qw_eng_ensure_active_slot_unoccupied(e);

    /* Validate vision placeholder count up front before mutating any state. */
    const int img_tok_id = e->w->vision.loaded ? e->w->vision.cfg.image_token_id : 248056;
    int img_count = 0;
    for (int i = 0; i < n; i++) {
        if (tokens[i] < 0 || tokens[i] >= e->w->cfg.vocab_size) return -1;
        if (tokens[i] == img_tok_id) img_count++;
    }
    if (img_count != n_vis_tokens) {
        fprintf(stderr, "qw_prefill_multimodal: image token count %d != n_vis_tokens %d\n",
                img_count, n_vis_tokens);
        return -1;
    }

    if (cancel_flag != NULL && pre_pos > 0) {
        int snap_idx = qw_snapshot_find_valid_le(&e->snapshots, pre_pos, e->mtp.enabled, 1);
        if (snap_idx < 0 || e->snapshots.items[snap_idx].pos != pre_pos) {
            if (qw_save_snapshot(e) != 0) return -1;
        }
    }

    int max_chunk = QW_PREFILL_CHUNK;
    if (e->kv_i8.hot_blocks > 0 && e->kv_i8.hot_blocks < max_chunk / 4) {
        max_chunk = e->kv_i8.hot_blocks * 4;
        if (max_chunk < 1) max_chunk = 1;
    }

    int done = 0;
    int cur_slot = 0;
    int next_submitted = 0;
    int next_off = 0;
    int next_chunk = 0;
    int chunk_in_flight = 0;

    if (e->ple_async != NULL) {
        int first_chunk = (n > max_chunk) ? max_chunk : n;
        if (e->h2d_stage_pending[0]) {
            if (cudaEventSynchronize(e->h2d_stage_done[0]) != cudaSuccess) return -1;
            e->h2d_stage_pending[0] = 0;
        }
        if (e->h2d_pending) {
            if (cudaEventSynchronize(e->h2d_done) != cudaSuccess) return -1;
            e->h2d_pending = 0;
        }
        qw_ple_stage_req req;
        memset(&req, 0, sizeof(req));
        req.tokens = tokens;
        req.n_tokens = first_chunk;
        req.ple_state_in = e->ple_host_state;
        req.vis_embeds = vis_embeds;
        req.n_vis_avail = n_vis_tokens;
        req.vis_cursor_in = 0;
        req.img_tok_id = img_tok_id;
        req.pos3d = pos3d;
        if (qw_ple_async_submit(e->ple_async, 0, &req) != 0) return -1;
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
                    return rollback_cancelled_prefill(e, pre_pos, pre_rope_delta);
                }
            }

            int chunk = (next_submitted && next_off == done)
                ? next_chunk
                : (((n - done) > max_chunk) ? max_chunk : (n - done));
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
                int nc = ((n - after_done) > max_chunk) ? max_chunk : (n - after_done);
                if (e->h2d_stage_pending[nxt_slot]) {
                    if (cudaEventSynchronize(e->h2d_stage_done[nxt_slot]) != cudaSuccess) {
                        qw_ple_async_drain(e->ple_async);
                        return -1;
                    }
                    e->h2d_stage_pending[nxt_slot] = 0;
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

            if (qw_eng_step_chunk_staged_ex(e, 0, 0, tokens + done, sbuf, cur_slot, NULL, 0, NULL, NULL,
                                            chunk, is_last) != 0) {
                qw_ple_async_drain(e->ple_async);
                return -1;
            }
            if (cancel_flag != NULL) {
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
        int vis_cursor = 0;
        while (done < n) {
            if (cancel_flag && *cancel_flag) {
                return rollback_cancelled_prefill(e, pre_pos, pre_rope_delta);
            }
            int rem = n - done;
            int chunk = (rem > max_chunk) ? max_chunk : rem;
            int is_last = (done + chunk == n);
            const int32_t *pos_chunk = pos3d ? (pos3d + (size_t)done * 3u) : NULL;
            if (qw_eng_step_chunk_staged_ex(e, 0, 0, tokens + done, NULL, 0, vis_embeds, n_vis_tokens, &vis_cursor,
                                            pos_chunk, chunk, is_last) != 0) {
                return -1;
            }
            done += chunk;
        }
    }

    e->rope_delta = next_rope_delta;
    if (n_vis_tokens > 0 || next_rope_delta != 0) {
        e->has_vision = 1;
        e->seq[0].has_vision = 1;
    }
    *e->h_rope_delta = next_rope_delta;
    if (cudaMemcpyAsync(e->d_rope_delta, e->h_rope_delta, sizeof(int),
                        cudaMemcpyHostToDevice, e->stream) != cudaSuccess ||
        cudaStreamSynchronize(e->stream) != cudaSuccess) {
        return -1;
    }
    e->h2d_pending = 0;
    for (int st_i = 0; st_i < QW_PLE_STAGE_SLOTS; st_i++) e->h2d_stage_pending[st_i] = 0;
    return 0;
}

int qw_prefill_multimodal(
    qw_engine *e,
    const int32_t *tokens,
    int n,
    const uint16_t *vis_embeds,
    int n_vis_tokens,
    const int32_t *pos3d,
    int next_rope_delta
) {
    return qw_prefill_multimodal_cancellable(e, tokens, n, vis_embeds, n_vis_tokens, pos3d, next_rope_delta, NULL);
}
