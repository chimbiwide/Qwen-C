#include "engine_internal.h"
#include "kernels/dense_i8.h"
#include "kernels/qsa_i8.h"

#include <math.h>
#include <string.h>

static int is_stop_token_id(int32_t tok, const int32_t *stop_ids, int n_stop_ids) {
    for (int i = 0; i < n_stop_ids; i++) {
        if (stop_ids[i] == tok) return 1;
    }
    return 0;
}

static float engine_next_rand_u(qw_engine *e) {
    uint64_t r = qw_eng_splitmix64_next(&e->rng_state);
    return (float)((r >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

int qw_set_mtp_draft_steps(qw_engine *e, int n_draft_steps) {
    if (!e || n_draft_steps < 1 || n_draft_steps > QW_MTP_MAX_SELF_DRAFT) return -1;
    e->mtp.draft_steps = n_draft_steps;
    e->mtp.adaptive_prob = 0.0f;
    return 0;
}

int qw_set_mtp_adaptive(qw_engine *e, int max_draft_steps, float min_top1_prob) {
    if (!e || max_draft_steps < 1 || max_draft_steps > QW_MTP_MAX_SELF_DRAFT) return -1;
    if (!isfinite(min_top1_prob) || min_top1_prob < 0.0f || min_top1_prob >= 1.0f) return -1;
    e->mtp.draft_steps = max_draft_steps;
    e->mtp.adaptive_prob = min_top1_prob;
    return 0;
}

int qw_get_spec_stats(const qw_engine *e, qw_spec_stats *out) {
    if (!e || !out) return -1;
    *out = e->spec_stats;
    return 0;
}

int qw_reset_spec_stats(qw_engine *e) {
    if (!e) return -1;
    memset(&e->spec_stats, 0, sizeof(e->spec_stats));
    return 0;
}

int qw_set_prompt_lookup(qw_engine *e, int enable) {
    if (!e) return -1;
    e->prompt_lookup_enabled = (enable != 0) ? 1 : 0;
    return 0;
}

int qw_set_mtp_shortlist(qw_engine *e, int v_short) {
    if (!e || v_short < 0) return -1;
    if (!e->mtp.enabled) return 0;
    int new_v = (v_short > 0 && v_short < e->mtp.shortlist_tail_start) ? v_short : 0;
    if (new_v != e->mtp.shortlist_v) {
        int any_graph = (e->mtp.mtp_draft_graph != NULL);
        for (int b = 1; b <= QW_MAX_BATCH; b++) {
            if (e->batch.mtp_draft_graph[b] != NULL) any_graph = 1;
        }
        if (any_graph) {
            if (cudaStreamSynchronize(e->stream) != cudaSuccess) return -1;
            e->h2d_pending = 0;
            if (e->mtp.mtp_draft_graph) {
                cudaGraphExecDestroy(e->mtp.mtp_draft_graph);
                e->mtp.mtp_draft_graph = NULL;
            }
            for (int b = 1; b <= QW_MAX_BATCH; b++) {
                if (e->batch.mtp_draft_graph[b]) {
                    cudaGraphExecDestroy(e->batch.mtp_draft_graph[b]);
                    e->batch.mtp_draft_graph[b] = NULL;
                }
            }
        }
        e->mtp.shortlist_v = new_v;
    }
    return 0;
}

int qw_spec_step_masked(
    qw_engine *e,
    int32_t base_token,
    const qw_sampling *s,
    int max_new,
    const int32_t *stop_ids,
    int n_stop_ids,
    const uint32_t *static_mask,
    uint64_t static_mask_id,
    qw_spec_mask_cb mask_cb,
    void *mask_ctx,
    int32_t *out_tokens,
    int *out_n_tokens,
    int *out_drafted,
    int *out_accepted
) {
    if (!e || !out_tokens || !out_n_tokens || max_new <= 0 ||
        n_stop_ids < 0 || (n_stop_ids > 0 && !stop_ids)) {
        return -1;
    }
    int pos = qw_eng_load_pos(e);
    int V = e->w->cfg.vocab_size;
    if (base_token < 0 || base_token >= V || pos >= e->max_context) return -1;

    if (out_drafted) *out_drafted = 0;
    if (out_accepted) *out_accepted = 0;

    /* Fallback to single-token masked decode when MTP disabled, pos == 0, or only 1 token left. */
    int max_draft_cap = e->mtp.enabled ? (QW_MTP_MAX_VERIFY - 1) : 0;
    if (pos < 1 || max_new <= 1 || pos + 1 >= e->max_context) max_draft_cap = 0;
    if (max_draft_cap > max_new - 1) max_draft_cap = max_new - 1;
    if (pos + 1 + max_draft_cap > e->max_context) max_draft_cap = e->max_context - pos - 1;

    int D = e->mtp.enabled ? e->mtp.draft_steps : 0;
    if (e->mtp.adaptive_prob > 0.0f && pos >= 131072 && D > 1) D = 1;
    if (D > max_draft_cap) D = max_draft_cap;

    if (max_draft_cap <= 0 || D <= 0) {
        const uint32_t *row0_mask = static_mask;
        uint64_t row0_mask_id = static_mask_id;
        if (mask_cb != NULL) {
            row0_mask = NULL;
            row0_mask_id = 0ULL;
            if (mask_cb(mask_ctx, NULL, 0, &row0_mask, &row0_mask_id) != 0) return -1;
        }
        if (qw_decode(e, base_token) != 0) return -1;
        if (qw_sample_masked_cached(e, s, row0_mask, row0_mask_id, &out_tokens[0]) != 0) return -1;
        *out_n_tokens = 1;
        return 0;
    }

    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    float min_p = 0.0f;
    float presence_penalty = 0.0f;
    uint64_t seed = 0;
    if (s) {
        temperature = s->temperature;
        top_p = s->top_p;
        top_k = s->top_k;
        min_p = s->min_p;
        presence_penalty = s->presence_penalty;
        seed = s->seed;
    }

    if (!e->rng_seeded || (seed != 0 && seed != e->rng_seed_tag)) {
        e->rng_state = (seed != 0) ? seed : qw_eng_default_entropy_seed(e);
        e->rng_seed_tag = seed;
        e->rng_seeded = 1;
    }

    int is_greedy = !(temperature > 0.0f) || !isfinite(temperature) || top_k == 1
        || (isfinite(top_p) && top_p <= 0.0f);
    int use_pres = (presence_penalty != 0.0f);
    cudaStream_t st = e->stream;
    const qw_weights *w = e->w;
    const int v_short = e->mtp.shortlist_v;
    const int tail_start = e->mtp.shortlist_tail_start;

    if (e->h2d_pending) {
        if (cudaEventSynchronize(e->h2d_done) != cudaSuccess) return -1;
        e->h2d_pending = 0;
    }

    /* Evict any idle radix node whose identity blocks overlap this B=1 speculative burst. */
    if (e->opt.kv_dtype == QW_KV_INT8 && !e->batch_mode) {
        int lo_lb = (pos > 0) ? ((pos - 1) >> 2) : 0;
        int hi_lb = (pos + 1 + max_draft_cap + 3) >> 2;
        qw_eng_radix_prepare_b1_write(e, lo_lb, hi_lb);
    }

    /* ---------------- Phase A: Hybrid Prompt-Lookup + Fast Shortlist MTP Draft ---------------- */
    int32_t draft[QW_MTP_MAX_VERIFY - 1];
    float draft_q_prob[QW_MTP_MAX_VERIFY - 1];
    int draft_is_onehot[QW_MTP_MAX_VERIFY - 1];
    float adaptive_thresh = e->mtp.adaptive_prob;
    int want_adaptive = (D > 1 && adaptive_thresh > 0.0f);
    float last_conf = 1.0f;
    int D_eff = 0;
    int did_mtp_draft_0 = 0;
    int used_lookup_full = 0;
    int used_lookup_ext = 0;

    qw_ple_state ple_after[QW_MTP_MAX_VERIFY];
    qw_ple_state ple_cur = e->ple_host_state;
    int64_t ple_rows[QW_MTP_MAX_VERIFY * QW_PLE_HEADS];

    /* A.1: Try O(1) streak-aware prompt-lookup (up to 8-gram / K=7 drafts -> B=8 verify!) on suffix ending at base_token! */
    if (e->prompt_lookup_enabled && max_draft_cap >= 2 && pos >= 3) {
        int32_t sfx[8];
        int hist_take = (pos < 7) ? pos : 7;
        for (int k = 0; k < hist_take; k++) {
            sfx[k] = e->token_history[pos - hist_take + k];
        }
        sfx[hist_take] = base_token;
        int sfx_len = hist_take + 1;
        int match_n = 0;
        int k_pl = qw_prompt_lookup_match_streak(
            &e->lookup, e->token_history, pos,
            sfx, sfx_len, e->lookup_streak, 0,
            2, max_draft_cap, e->prompt_lookup_3gram_max_k,
            V, w->cfg.eos_token_id, stop_ids, n_stop_ids,
            draft, &match_n);
        if (k_pl >= 2 && static_mask != NULL) {
            if (mask_cb == NULL) {
                /* Uniform static mask across all rows (e.g. <think>): trim at first disallowed token. */
                int keep = 0;
                while (keep < k_pl && qw_eng_mask_bit_allowed(static_mask, draft[keep])) keep++;
                k_pl = keep;
            } else if (!qw_eng_mask_bit_allowed(static_mask, draft[0])) {
                /* Dynamic grammar: row-0 hint immediately rejects invalid prompt-lookup start. */
                k_pl = 0;
            }
        }
        if (k_pl >= 2) {
            for (int j = 0; j < k_pl; j++) {
                draft_q_prob[j] = 1.0f;
                draft_is_onehot[j] = 1;
            }
            D_eff = k_pl;
            used_lookup_full = 1;
        }
    }

    /* A.2: If prompt-lookup missed, run fast shortlist MTP draft_0, then try free prompt-lookup extension! */
    if (D_eff == 0) {
        if (!e->mtp.mtp_draft_graph && qw_eng_capture_mtp_draft_graph(e) != 0) return -1;

        /* Step 0: base_token is already verified -> permanently advances MTP KV from pos-1 to pos! */
        if (cudaMemcpyAsync(e->mtp.draft_in_hc, e->mtp.last_res_hc, 8192u * sizeof(uint16_t),
                            cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
            return -1;
        }
        memcpy(e->h_embed_one, w->host_embed_tokens + (size_t)base_token * 2048u, 2048u * sizeof(uint16_t));
        *e->mtp.h_mtp_pos = pos - 1;
        if (cudaGraphLaunch(e->mtp.mtp_draft_graph, st) != cudaSuccess) return -1;
        e->mtp.kv_pos = pos;
        did_mtp_draft_0 = 1;

        /* Overlap base_token embed copy + PLE hash/gather behind GPU mtp_draft_graph execution! */
        memcpy(e->mtp.h_embed_batch, e->h_embed_one, 2048u * sizeof(uint16_t));
        e->mtp.h_pos_vec[0] = pos;
        qw_ple_hash_tokens(
            &ple_cur, &base_token, 1,
            w->ple_multipliers, w->ple_head_vocab_sizes, w->ple_head_offsets,
            ple_rows);
        ple_after[0] = ple_cur;
        if (qw_ple_gather_fp8(w->host_ple_table, w->ple_table_rows, ple_rows, 1, e->mtp.h_ple_batch) != 0) {
            cudaStreamSynchronize(st);
            return -1;
        }

        if (is_greedy) {
            float margin = 0.0f;
            if (qw_sample_shortlist_greedy_gpu(
                    e->mtp.draft_logits, use_pres ? e->d_presence : NULL, -1, -1,
                    v_short, tail_start, V, presence_penalty, &e->sample_sc,
                    &draft[0], want_adaptive ? &margin : NULL, st) != cudaSuccess) {
                return -1;
            }
            if (want_adaptive) last_conf = 1.0f / (1.0f + expf(-margin));
            draft_q_prob[0] = 1.0f;
        } else {
            if (qw_sample_shortlist_dist_peek_gpu(
                    e->mtp.draft_logits, use_pres ? e->d_presence : NULL, -1, -1,
                    v_short, tail_start, V,
                    temperature, top_p, top_k, min_p, presence_penalty,
                    engine_next_rand_u(e), &e->sample_sc,
                    e->mtp.q_probs, &draft[0], &draft_q_prob[0],
                    want_adaptive ? &last_conf : NULL, st) != cudaSuccess) {
                return -1;
            }
        }
        draft_is_onehot[0] = 0;
        D_eff = 1;

        /* Lossless pruning: if draft[0] is disallowed by row-0 mask, keep D_eff=1 (never 1->0) and skip extra drafts. */
        int d0_allowed = qw_eng_mask_bit_allowed(static_mask, draft[0]);
        int d0_stop = is_stop_token_id(draft[0], stop_ids, n_stop_ids);
        if (e->prompt_lookup_enabled && d0_allowed && !d0_stop && max_draft_cap >= 2 && pos >= 2) {
            int32_t sfx[8];
            int hist_take = (pos < 6) ? pos : 6;
            for (int k = 0; k < hist_take; k++) {
                sfx[k] = e->token_history[pos - hist_take + k];
            }
            sfx[hist_take] = base_token;
            sfx[hist_take + 1] = draft[0];
            int sfx_len = hist_take + 2;
            int match_n = 0;
            int k_ext = qw_prompt_lookup_match_streak(
                &e->lookup, e->token_history, pos,
                sfx, sfx_len, e->lookup_streak, 1,
                1, max_draft_cap - 1, 0,
                V, w->cfg.eos_token_id, stop_ids, n_stop_ids,
                draft + 1, &match_n);
            if (k_ext >= 1 && static_mask != NULL && mask_cb == NULL) {
                int keep = 0;
                while (keep < k_ext && qw_eng_mask_bit_allowed(static_mask, draft[1 + keep])) keep++;
                k_ext = keep;
            }
            if (k_ext >= 1) {
                for (int j = 0; j < k_ext; j++) {
                    draft_q_prob[1 + j] = 1.0f;
                    draft_is_onehot[1 + j] = 1;
                }
                D_eff = 1 + k_ext;
                used_lookup_ext = 1;
            }
        }

        /* Steps 1..D-1: self-speculation chaining draft_out_hc; rollback MTP KV back to pos afterward. */
        if (!used_lookup_ext && D > 1 && d0_allowed && !d0_stop && (!want_adaptive || last_conf >= adaptive_thresh)) {
            uint16_t *mtp_tail_bak = e->mtp.qsa_tail_bak + (size_t)QW_NUM_QSA_LAYERS * (4u * 128u);
            int32_t *mtp_tp3_bak = e->mtp.qsa_tail_pos3d_bak + (size_t)QW_NUM_QSA_LAYERS * 3u;
            int32_t *mtp_tp3_cur = e->d_qsa_tail_pos3d + (size_t)QW_NUM_QSA_LAYERS * 3u;
            if (cudaMemcpyAsync(mtp_tail_bak, e->kv_i8.tail_buf[QW_NUM_QSA_LAYERS],
                                4u * 128u * sizeof(uint16_t), cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
                cudaMemcpyAsync(mtp_tp3_bak, mtp_tp3_cur, 3u * sizeof(int32_t),
                                cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                return -1;
            }
            for (int j = 1; j < D; j++) {
                int32_t prev_d = draft[j - 1];
                int32_t ex0 = use_pres ? draft[0] : -1;
                int32_t ex1 = (use_pres && j >= 2) ? draft[1] : -1;
                if (cudaMemcpyAsync(e->mtp.draft_in_hc, e->mtp.draft_out_hc, 8192u * sizeof(uint16_t),
                                    cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                    return -1;
                }
                memcpy(e->h_embed_one, w->host_embed_tokens + (size_t)prev_d * 2048u, 2048u * sizeof(uint16_t));
                *e->mtp.h_mtp_pos = pos - 1 + j;
                if (cudaGraphLaunch(e->mtp.mtp_draft_graph, st) != cudaSuccess) return -1;

                if (is_greedy) {
                    float margin = 0.0f;
                    int need_m = (want_adaptive && j + 1 < D);
                    if (qw_sample_shortlist_greedy_gpu(
                            e->mtp.draft_logits, use_pres ? e->d_presence : NULL, ex0, ex1,
                            v_short, tail_start, V, presence_penalty, &e->sample_sc,
                            &draft[j], need_m ? &margin : NULL, st) != cudaSuccess) {
                        return -1;
                    }
                    if (need_m) last_conf = 1.0f / (1.0f + expf(-margin));
                    draft_q_prob[j] = 1.0f;
                } else {
                    if (qw_sample_shortlist_dist_peek_gpu(
                            e->mtp.draft_logits, use_pres ? e->d_presence : NULL, ex0, ex1,
                            v_short, tail_start, V,
                            temperature, top_p, top_k, min_p, presence_penalty,
                            engine_next_rand_u(e), &e->sample_sc,
                            e->mtp.q_probs + (size_t)j * (size_t)V, &draft[j],
                            &draft_q_prob[j],
                            (want_adaptive && j + 1 < D) ? &last_conf : NULL, st) != cudaSuccess) {
                        return -1;
                    }
                }
                draft_is_onehot[j] = 0;
                D_eff = j + 1;
                if (is_stop_token_id(draft[j], stop_ids, n_stop_ids)) break;
                if (static_mask != NULL && mask_cb == NULL && !qw_eng_mask_bit_allowed(static_mask, draft[j])) break;
                if (want_adaptive && last_conf < adaptive_thresh) break;
            }
            if (cudaMemcpyAsync(e->kv_i8.tail_buf[QW_NUM_QSA_LAYERS], mtp_tail_bak,
                                4u * 128u * sizeof(uint16_t), cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
                cudaMemcpyAsync(mtp_tp3_cur, mtp_tp3_bak, 3u * sizeof(int32_t),
                                cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
                qw_kv_tiered_truncate_layer(&e->kv_i8, QW_NUM_QSA_LAYERS, pos - 1 + D_eff, pos, st) != 0) {
                return -1;
            }
        }
    }

    /* ---------------- Phase B: Split Bit-Exact Batched Trunk Verify (L0 overlapped with PLE!) ---------------- */
    int B = 1 + D_eff;
    int bank = e->mtp.gdn_bank;
    if ((!e->mtp.verify_graph_l0[bank][B] || !e->mtp.verify_graph_l1_39[bank][B]) &&
        qw_eng_capture_verify_graph(e, bank, B) != 0) {
        return -1;
    }

    int32_t batch_toks[QW_MTP_MAX_VERIFY];
    batch_toks[0] = base_token;
    for (int j = 0; j < D_eff; j++) batch_toks[1 + j] = draft[j];

    int b_start = did_mtp_draft_0 ? 1 : 0;
    for (int b = b_start; b < B; b++) {
        memcpy(e->mtp.h_embed_batch + (size_t)b * 2048u,
               w->host_embed_tokens + (size_t)batch_toks[b] * 2048u,
               2048u * sizeof(uint16_t));
        e->mtp.h_pos_vec[b] = pos + b;
        qw_ple_hash_tokens(
            &ple_cur, &batch_toks[b], 1,
            w->ple_multipliers, w->ple_head_vocab_sizes, w->ple_head_offsets,
            ple_rows + (size_t)b * QW_PLE_HEADS);
        ple_after[b] = ple_cur;
        for (int h = 0; h < QW_PLE_HEADS; h++) {
            int64_t r = ple_rows[(size_t)b * QW_PLE_HEADS + (size_t)h];
            if (r < 0 || r >= w->ple_table_rows) return -1;
        }
    }

    /* Launch Layer 0 immediately so host PLE gather for [b_start..B-1] overlaps behind GPU Layer 0! */
    if (cudaGraphLaunch(e->mtp.verify_graph_l0[bank][B], st) != cudaSuccess) {
        cudaStreamSynchronize(st);
        e->h2d_pending = 0;
        return -1;
    }

    if (B > b_start &&
        qw_ple_gather_fp8(w->host_ple_table, w->ple_table_rows,
                          ple_rows + (size_t)b_start * QW_PLE_HEADS, B - b_start,
                          e->mtp.h_ple_batch + (size_t)b_start * 2048u) != 0) {
        cudaStreamSynchronize(st);
        e->h2d_pending = 0;
        return -1;
    }

    if (cudaGraphLaunch(e->mtp.verify_graph_l1_39[bank][B], st) != cudaSuccess ||
        cudaEventRecord(e->h2d_done, st) != cudaSuccess) {
        cudaStreamSynchronize(st);
        e->h2d_pending = 0;
        return -1;
    }
    e->h2d_pending = 1;

    /* Overlapped behind GPU verify_graph_l1_39[B]: resolve & upload per-row constrained masks! */
    const uint32_t *d_masks[QW_MTP_MAX_VERIFY];
    for (int b = 0; b < QW_MTP_MAX_VERIFY; b++) d_masks[b] = NULL;
    int any_mask = 0;
    unsigned int used_mask_slots = 0u;
    if (mask_cb != NULL) {
        const uint32_t *h_masks[QW_MTP_MAX_VERIFY];
        uint64_t h_mids[QW_MTP_MAX_VERIFY];
        for (int b = 0; b < B; b++) {
            h_masks[b] = NULL;
            h_mids[b] = 0ULL;
        }
        if (mask_cb(mask_ctx, draft, D_eff, h_masks, h_mids) != 0) {
            cudaStreamSynchronize(st);
            e->h2d_pending = 0;
            return -1;
        }
        for (int b = 0; b < B; b++) {
            if (!h_masks[b]) continue;
            const uint32_t *reused = NULL;
            if (h_mids[b] == 0ULL) {
                for (int j = 0; j < b; j++) {
                    if (h_masks[j] == h_masks[b] && d_masks[j] != NULL) {
                        reused = d_masks[j];
                        break;
                    }
                }
            }
            if (reused != NULL) {
                d_masks[b] = reused;
            } else {
                int merr = 0;
                d_masks[b] = qw_eng_stage_allowed_mask_cached(
                    e, h_masks[b], h_mids[b], b, &used_mask_slots, st, &merr);
                if (merr != 0) {
                    cudaStreamSynchronize(st);
                    e->h2d_pending = 0;
                    return -1;
                }
            }
            any_mask = 1;
        }
    } else if (static_mask != NULL) {
        int merr = 0;
        const uint32_t *d_m0 = qw_eng_stage_allowed_mask_cached(
            e, static_mask, static_mask_id, 0, &used_mask_slots, st, &merr);
        if (merr != 0) {
            cudaStreamSynchronize(st);
            e->h2d_pending = 0;
            return -1;
        }
        for (int b = 0; b < B; b++) d_masks[b] = d_m0;
        any_mask = 1;
    }

    /* ---------------- Phase C: Exact Verification (Greedy or Single-Sync B=2..8 Stochastic, Masked) ---------------- */
    int n_acc_stat = 0;
    int n_commit_extra = 0;
    int n_out = 0;

    if (is_greedy) {
        int32_t argmax[QW_MTP_MAX_VERIFY];
        if (qw_sample_greedy_batch_masked_gpu(
                e->mtp.verify_logits, use_pres ? e->d_presence : NULL, draft,
                any_mask ? d_masks : NULL, B, V,
                presence_penalty, &e->sample_sc, argmax, st) != cudaSuccess) {
            return -1;
        }
        e->h2d_pending = 0;
        int hit_stop = 0;
        int hit_reject = 0;
        for (int j = 0; j < D_eff; j++) {
            if (argmax[j] == draft[j]) {
                out_tokens[j] = draft[j];
                n_acc_stat++;
                if (is_stop_token_id(draft[j], stop_ids, n_stop_ids)) {
                    n_out = j + 1;
                    n_commit_extra = j;
                    hit_stop = 1;
                    break;
                }
                n_commit_extra = j + 1;
            } else {
                out_tokens[j] = argmax[j];
                n_out = j + 1;
                n_commit_extra = j;
                hit_reject = 1;
                break;
            }
        }
        if (!hit_stop && !hit_reject) {
            out_tokens[D_eff] = argmax[D_eff];
            n_out = D_eff + 1;
            n_commit_extra = D_eff;
        }
    } else {
        int draft_is_stop[QW_MTP_MAX_VERIFY - 1];
        float rand_r[QW_MTP_MAX_VERIFY];
        uint64_t rng_after[QW_MTP_MAX_VERIFY];
        for (int j = 0; j < D_eff; j++) {
            draft_is_stop[j] = is_stop_token_id(draft[j], stop_ids, n_stop_ids);
        }
        for (int k = 0; k <= D_eff; k++) {
            rand_r[k] = engine_next_rand_u(e);
            rng_after[k] = e->rng_state;
        }
        int rng_consumed = 0;
        if (qw_sample_spec_verify_batch_masked_gpu(
                e->mtp.verify_logits,
                use_pres ? e->d_presence : NULL,
                use_pres ? e->mtp.d_temp_presence : NULL,
                any_mask ? d_masks : NULL,
                D_eff, V,
                temperature, top_p, top_k, min_p, presence_penalty,
                draft, draft_q_prob, draft_is_onehot, draft_is_stop,
                e->mtp.q_probs, (size_t)V,
                v_short, tail_start,
                rand_r, &e->sample_sc, e->mtp.p_prob,
                out_tokens, &n_out, &n_acc_stat, &n_commit_extra, &rng_consumed,
                st) != cudaSuccess) {
            return -1;
        }
        e->h2d_pending = 0;
        if (rng_consumed >= 1 && rng_consumed <= D_eff + 1) {
            e->rng_state = rng_after[rng_consumed - 1];
        }
    }

    /* Record speculative decoding telemetry (MTP vs prompt-lookup) and update lookup streak. */
    e->spec_stats.spec_steps++;
    if (used_lookup_full) e->spec_stats.lookup_full_hits++;
    if (used_lookup_ext) e->spec_stats.lookup_ext_hits++;
    int step_lookup_acc = 0;
    for (int j = 0; j < D_eff; j++) {
        if (draft_is_onehot[j]) {
            e->spec_stats.lookup_drafted++;
            if (j < n_acc_stat) {
                e->spec_stats.lookup_accepted++;
                step_lookup_acc++;
            }
        } else {
            e->spec_stats.mtp_drafted++;
            if (j < n_acc_stat) e->spec_stats.mtp_accepted++;
        }
    }
    if (step_lookup_acc > 0) {
        int next_st = e->lookup_streak + 1;
        e->lookup_streak = (next_st > 16) ? 16 : next_st;
    } else {
        e->lookup_streak = 0;
    }

    /* Single-launch GPU presence scatter for all emitted non-stop tokens (replaces up to 8x 1-byte memsets). */
    int32_t pres_toks[QW_MTP_MAX_VERIFY];
    int n_pres = 0;
    for (int k = 0; k < n_out; k++) {
        int32_t tok = out_tokens[k];
        if (!is_stop_token_id(tok, stop_ids, n_stop_ids) && tok >= 0 && tok < V) {
            pres_toks[n_pres++] = tok;
        }
    }
    if (n_pres > 0) {
        uint16_t *cnt_ptrs[QW_MTP_MAX_VERIFY];
        for (int k = 0; k < n_pres; k++) cnt_ptrs[k] = e->d_tok_counts;
        if (qw_set_presence_batch_fast(e->d_presence, pres_toks, n_pres, V, st) != cudaSuccess ||
            qw_inc_tok_counts_batch_gpu(cnt_ptrs, pres_toks, n_pres, V, st) != cudaSuccess) {
            return -1;
        }
    }

    /* ---------------- Phase D: Commit 1 + n_commit_extra Verified Tokens ---------------- */
    int n_committed = 1 + n_commit_extra;
    for (int k = 0; k < n_committed; k++) {
        e->token_history[pos + k] = batch_toks[k];
    }
    qw_prompt_lookup_advance(&e->lookup, e->token_history, pos + n_committed);
    e->ple_host_state = ple_after[n_committed - 1];

    if (n_committed < B) {
        if (qw_qsa_tail_restore_layers_ex(
                e->mtp.d_qsa_tail_ptrs, e->mtp.qsa_tail_bak, e->mtp.qsa_idxk_bak,
                e->d_qsa_tail_pos3d, e->mtp.qsa_tail_pos3d_bak,
                pos, e->rope_delta, n_committed, QW_NUM_QSA_LAYERS, st) != cudaSuccess) {
            return -1;
        }
        int first_clear = (pos + n_committed + QW_KV_BLOCK_TOKENS - 1) / QW_KV_BLOCK_TOKENS;
        int old_blocks = (pos + B + QW_KV_BLOCK_TOKENS - 1) / QW_KV_BLOCK_TOKENS;
        if (old_blocks > e->kv_i8.max_blocks) old_blocks = e->kv_i8.max_blocks;
        if (first_clear < old_blocks &&
            qw_kv_vram_slot_clear_layers_fast(
                e->kv_i8.d_vram_slot_ptrs, QW_NUM_QSA_LAYERS,
                first_clear, old_blocks - first_clear, st) != cudaSuccess) {
            return -1;
        }
    }

    int is_full_accept = (n_commit_extra == D_eff);
    if (did_mtp_draft_0) {
        cudaGraphExec_t cg = is_full_accept
            ? e->mtp.commit_graph_flip[n_commit_extra]
            : e->mtp.commit_graph[bank][n_commit_extra];
        if (!cg) {
            if (qw_eng_capture_commit_graph_ex(e, bank, n_commit_extra, 0, is_full_accept) != 0) {
                return -1;
            }
            cg = is_full_accept
                ? e->mtp.commit_graph_flip[n_commit_extra]
                : e->mtp.commit_graph[bank][n_commit_extra];
        }
        if (cudaGraphLaunch(cg, st) != cudaSuccess) {
            return -1;
        }
        if (n_commit_extra > 0) {
            e->mtp.kv_pos = pos + n_commit_extra;
        }
    } else {
        /* Prompt-lookup skipped Phase A MTP draft -> advance MTP KV for base_token + accepted drafts! */
        cudaGraphExec_t cg = is_full_accept
            ? e->mtp.commit_graph_full_flip[n_commit_extra]
            : e->mtp.commit_graph_full[bank][n_commit_extra];
        if (!cg) {
            if (qw_eng_capture_commit_graph_ex(e, bank, n_commit_extra, 1, is_full_accept) != 0) {
                return -1;
            }
            cg = is_full_accept
                ? e->mtp.commit_graph_full_flip[n_commit_extra]
                : e->mtp.commit_graph_full[bank][n_commit_extra];
        }
        *e->mtp.h_mtp_pos = pos - 1;
        if (cudaMemcpyAsync(e->mtp.d_mtp_pos, e->mtp.h_mtp_pos, sizeof(int),
                            cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaEventRecord(e->h2d_done, st) != cudaSuccess ||
            cudaGraphLaunch(cg, st) != cudaSuccess) {
            cudaStreamSynchronize(st);
            e->h2d_pending = 0;
            return -1;
        }
        e->h2d_pending = 1;
        e->mtp.kv_pos = pos + n_commit_extra;
    }
    if (is_full_accept) {
        e->mtp.gdn_bank = bank ^ 1;
    }

    if (e->opt.kv_dtype == QW_KV_INT8) {
        qw_kv_paged_sync_identity_seq0(&e->kv_i8, pos, pos + n_committed);
    }
    qw_eng_store_pos(e, pos + n_committed);
    e->live_logits = e->mtp.verify_logits + (size_t)n_commit_extra * (size_t)V;
    e->logits_valid = 1;
    *out_n_tokens = n_out;
    if (out_drafted) *out_drafted = D_eff;
    if (out_accepted) *out_accepted = n_acc_stat;
    return 0;
}

int qw_spec_step(
    qw_engine *e,
    int32_t base_token,
    const qw_sampling *s,
    int max_new,
    const int32_t *stop_ids,
    int n_stop_ids,
    int32_t *out_tokens,
    int *out_n_tokens,
    int *out_drafted,
    int *out_accepted
) {
    return qw_spec_step_masked(
        e, base_token, s, max_new, stop_ids, n_stop_ids,
        NULL, 0ULL, NULL, NULL,
        out_tokens, out_n_tokens, out_drafted, out_accepted);
}
