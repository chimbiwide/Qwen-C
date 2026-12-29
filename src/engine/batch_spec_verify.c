#include "engine_internal.h"

#include <string.h>

static int bsv_is_stop_tok(int32_t tok, const int32_t *stop_ids, int n_stop_ids) {
    for (int i = 0; i < n_stop_ids; i++) {
        if (stop_ids[i] == tok) return 1;
    }
    return 0;
}

static float bsv_seq_next_rand_u(qw_batch_seq *sq) {
    uint64_t r = qw_eng_splitmix64_next(&sq->rng_state);
    return (float)((r >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

static void bsv_apply_greedy_decision(
    int b,
    int has_draft_b,
    int32_t draft_b,
    int32_t tok0,
    int32_t tok1,
    const int32_t *stop_ids,
    int n_stop_ids,
    int32_t *out_tokens,
    int *out_counts,
    int *n_committed,
    int *accepted
) {
    if (!has_draft_b) {
        out_tokens[b * 2 + 0] = tok0;
        out_tokens[b * 2 + 1] = -1;
        out_counts[b] = 1;
        n_committed[b] = 1;
        accepted[b] = 0;
    } else if (tok0 == draft_b) {
        accepted[b] = 1;
        if (bsv_is_stop_tok(draft_b, stop_ids, n_stop_ids)) {
            out_tokens[b * 2 + 0] = draft_b;
            out_tokens[b * 2 + 1] = -1;
            out_counts[b] = 1;
            n_committed[b] = 1;
        } else {
            out_tokens[b * 2 + 0] = draft_b;
            out_tokens[b * 2 + 1] = tok1;
            out_counts[b] = 2;
            n_committed[b] = 2;
        }
    } else {
        out_tokens[b * 2 + 0] = tok0;
        out_tokens[b * 2 + 1] = -1;
        out_counts[b] = 1;
        n_committed[b] = 1;
        accepted[b] = 0;
    }
}

/* Overlapped on host while GPU spec_graph_l1_39 runs: invoke optional mask_cb & stage row-0/row-1 masks. */
static int bsv_stage_verify_masks(
    qw_engine *e,
    const qw_batch_spec_item *items,
    int n_items,
    const int *has_draft,
    const int32_t *draft,
    const int *seq_m0,
    int M,
    qw_batch_spec_mask_cb mask_cb,
    void *mask_ctx,
    const uint32_t *d_masks_out[QW_BATCH_SPEC_MAX_M],
    cudaStream_t st
) {
    for (int m = 0; m < QW_BATCH_SPEC_MAX_M; m++) d_masks_out[m] = NULL;

    const uint32_t *h_masks_r1[QW_MAX_BATCH];
    uint64_t h_mids_r1[QW_MAX_BATCH];
    int32_t draft_cb[QW_MAX_BATCH];
    int any_draft = 0;
    for (int b = 0; b < n_items; b++) {
        h_masks_r1[b] = NULL;
        h_mids_r1[b] = 0ULL;
        draft_cb[b] = has_draft[b] ? draft[b] : -1;
        if (has_draft[b]) any_draft = 1;
    }
    if (mask_cb != NULL && any_draft) {
        if (mask_cb(mask_ctx, n_items, draft_cb, h_masks_r1, h_mids_r1) != 0) {
            return -1;
        }
    }

    const uint32_t *h_row_masks[QW_BATCH_SPEC_MAX_M];
    uint64_t h_row_mids[QW_BATCH_SPEC_MAX_M];
    for (int m = 0; m < M; m++) {
        h_row_masks[m] = NULL;
        h_row_mids[m] = 0ULL;
    }
    for (int b = 0; b < n_items; b++) {
        int m0 = seq_m0[b];
        h_row_masks[m0] = items[b].mask_row0;
        h_row_mids[m0] = items[b].mask_id_row0;
        if (has_draft[b]) {
            if (mask_cb != NULL) {
                h_row_masks[m0 + 1] = h_masks_r1[b];
                h_row_mids[m0 + 1] = h_mids_r1[b];
            } else {
                h_row_masks[m0 + 1] = items[b].mask_row0;
                h_row_mids[m0 + 1] = items[b].mask_id_row0;
            }
        }
    }

    unsigned int used_slots = 0u;
    for (int m = 0; m < M; m++) {
        if (!h_row_masks[m]) continue;
        const uint32_t *reused = NULL;
        if (h_row_mids[m] == 0ULL) {
            for (int j = 0; j < m; j++) {
                if (h_row_masks[j] == h_row_masks[m] && d_masks_out[j] != NULL) {
                    reused = d_masks_out[j];
                    break;
                }
            }
        }
        if (reused != NULL) {
            d_masks_out[m] = reused;
        } else {
            int merr = 0;
            d_masks_out[m] = qw_eng_stage_allowed_mask_cached(
                e, h_row_masks[m], h_row_mids[m], m, &used_slots, st, &merr);
            if (merr != 0) return -1;
        }
    }
    return 0;
}

int qw_eng_batch_spec_verify_phase_c(
    qw_engine *e,
    const qw_batch_spec_item *items,
    int n_items,
    const int *is_greedy,
    const int *use_pres,
    const int *has_draft,
    const int *pruned_stoch_draft,
    const int32_t *draft,
    const float *draft_q_prob,
    const int *draft_is_onehot,
    const int *seq_m0,
    int M,
    const int32_t *stop_ids,
    int n_stop_ids,
    qw_batch_spec_mask_cb mask_cb,
    void *mask_ctx,
    int32_t *out_tokens,
    int *out_counts,
    int *n_committed,
    int *accepted,
    cudaStream_t st
) {
    const int V = e->w->cfg.vocab_size;
    const int v_short = e->mtp.shortlist_v;
    const int tail_start = e->mtp.shortlist_tail_start;

    const uint32_t *d_masks[QW_BATCH_SPEC_MAX_M];
    if (bsv_stage_verify_masks(e, items, n_items, has_draft, draft, seq_m0, M,
                               mask_cb, mask_ctx, d_masks, st) != 0) {
        cudaStreamSynchronize(st);
        e->h2d_pending = 0;
        return -1;
    }

    int all_greedy = 1;
    int any_draft_with_pres = 0;
    for (int b = 0; b < n_items; b++) {
        if (!is_greedy[b]) all_greedy = 0;
        if (has_draft[b] && use_pres[b]) any_draft_with_pres = 1;
        n_committed[b] = 1;
        accepted[b] = 0;
    }

    if (all_greedy && !any_draft_with_pres) {
        uint8_t *pres_ptrs[QW_BATCH_SPEC_MAX_M];
        qw_sample_batch_params sparams[QW_BATCH_SPEC_MAX_M];
        int32_t argmax_all[QW_BATCH_SPEC_MAX_M];
        for (int b = 0; b < n_items; b++) {
            int sid = items[b].seq_id;
            int nt = has_draft[b] ? 2 : 1;
            for (int step = 0; step < nt; step++) {
                int m = seq_m0[b] + step;
                pres_ptrs[m] = use_pres[b] ? e->seq[sid].d_presence : NULL;
                sparams[m].temperature = 0.0f;
                sparams[m].top_p = 1.0f;
                sparams[m].top_k = 0;
                sparams[m].min_p = 0.0f;
                sparams[m].presence_penalty = items[b].sampling.presence_penalty;
                sparams[m].rand_u = 0.0f;
                sparams[m].skip = 0;
            }
        }
        if (qw_sample_batch_gpu(
                e->mtp.verify_logits, pres_ptrs, d_masks, sparams,
                M, V, 0, &e->sample_sc, argmax_all, st) != cudaSuccess) {
            cudaStreamSynchronize(st);
            e->h2d_pending = 0;
            return -1;
        }
        e->h2d_pending = 0;
        for (int b = 0; b < n_items; b++) {
            int m0 = seq_m0[b];
            int32_t tok1 = has_draft[b] ? argmax_all[m0 + 1] : -1;
            bsv_apply_greedy_decision(
                b, has_draft[b], draft[b], argmax_all[m0], tok1,
                stop_ids, n_stop_ids, out_tokens, out_counts, n_committed, accepted);
        }
        return 0;
    }

    for (int b = 0; b < n_items; b++) {
        int sid = items[b].seq_id;
        qw_batch_seq *sq = &e->seq[sid];
        const qw_sampling *sp = &items[b].sampling;
        int m0 = seq_m0[b];
        const float *row0_logits = e->mtp.verify_logits + (size_t)m0 * (size_t)V;

        if (!has_draft[b]) {
            if (pruned_stoch_draft[b] && !is_greedy[b]) {
                float p_d = 0.0f;
                if (qw_sample_dist_peek_masked_gpu(
                        row0_logits, use_pres[b] ? sq->d_presence : NULL, d_masks[m0], V,
                        sp->temperature, sp->top_p, sp->top_k, sp->min_p, sp->presence_penalty,
                        0.0f, &e->sample_sc, e->mtp.p_prob, NULL, draft[b], &p_d, NULL, st) != cudaSuccess) {
                    cudaStreamSynchronize(st);
                    e->h2d_pending = 0;
                    return -1;
                }
                float u_acc = bsv_seq_next_rand_u(sq);
                float q_d = draft_q_prob[b];
                int acc = (q_d > 0.0f && (p_d >= q_d || (double)u_acc * (double)q_d < (double)p_d));
                if (acc) {
                    out_tokens[b * 2 + 0] = draft[b];
                    accepted[b] = 1;
                } else {
                    float u_res = bsv_seq_next_rand_u(sq);
                    const float *q_src = qw_eng_batch_spec_q_probs_dev(e, b);
                    int32_t res_tok = 0;
                    if (!q_src || qw_sample_residual_shortlist_gpu(
                            e->mtp.p_prob, q_src, V, v_short, tail_start,
                            u_res, &e->sample_sc, &res_tok, st) != cudaSuccess) {
                        cudaStreamSynchronize(st);
                        e->h2d_pending = 0;
                        return -1;
                    }
                    out_tokens[b * 2 + 0] = res_tok;
                    accepted[b] = 0;
                }
                out_tokens[b * 2 + 1] = -1;
                out_counts[b] = 1;
                n_committed[b] = 1;
            } else {
                float ru = is_greedy[b] ? 0.0f : bsv_seq_next_rand_u(sq);
                int32_t tok0 = 0;
                if (qw_sample_masked_gpu(
                        row0_logits, use_pres[b] ? sq->d_presence : NULL, d_masks[m0], V,
                        sp->temperature, sp->top_p, sp->top_k, sp->min_p, sp->presence_penalty,
                        ru, &e->sample_sc, &tok0, st) != cudaSuccess) {
                    cudaStreamSynchronize(st);
                    e->h2d_pending = 0;
                    return -1;
                }
                out_tokens[b * 2 + 0] = tok0;
                out_tokens[b * 2 + 1] = -1;
                out_counts[b] = 1;
                n_committed[b] = 1;
                accepted[b] = 0;
            }
        } else if (is_greedy[b]) {
            const uint32_t *bm[2] = { d_masks[m0], d_masks[m0 + 1] };
            int any_m = (bm[0] != NULL || bm[1] != NULL);
            int32_t argmax2[2];
            if (qw_sample_greedy_batch_masked_gpu(
                    row0_logits, use_pres[b] ? sq->d_presence : NULL, &draft[b],
                    any_m ? bm : NULL, 2, V, sp->presence_penalty,
                    &e->sample_sc, argmax2, st) != cudaSuccess) {
                cudaStreamSynchronize(st);
                e->h2d_pending = 0;
                return -1;
            }
            bsv_apply_greedy_decision(
                b, 1, draft[b], argmax2[0], argmax2[1],
                stop_ids, n_stop_ids, out_tokens, out_counts, n_committed, accepted);
        } else {
            const uint32_t *bm[2] = { d_masks[m0], d_masks[m0 + 1] };
            int any_m = (bm[0] != NULL || bm[1] != NULL);
            int d_stop[1] = { bsv_is_stop_tok(draft[b], stop_ids, n_stop_ids) };
            float rand_r[2];
            uint64_t rng_after[2];
            rand_r[0] = bsv_seq_next_rand_u(sq);
            rng_after[0] = sq->rng_state;
            rand_r[1] = bsv_seq_next_rand_u(sq);
            rng_after[1] = sq->rng_state;

            int32_t out2[2] = {-1, -1};
            int n_out = 0, n_acc = 0, n_extra = 0, rng_used = 0;
            const float *q_src = draft_is_onehot[b] ? NULL : qw_eng_batch_spec_q_probs_dev(e, b);
            if (qw_sample_spec_verify_batch_masked_gpu(
                    row0_logits,
                    use_pres[b] ? sq->d_presence : NULL,
                    use_pres[b] ? e->mtp.d_temp_presence : NULL,
                    any_m ? bm : NULL,
                    1, V,
                    sp->temperature, sp->top_p, sp->top_k, sp->min_p, sp->presence_penalty,
                    &draft[b], &draft_q_prob[b], &draft_is_onehot[b], d_stop,
                    q_src, (size_t)V, v_short, tail_start,
                    rand_r, &e->sample_sc, e->mtp.p_prob,
                    out2, &n_out, &n_acc, &n_extra, &rng_used, st) != cudaSuccess) {
                cudaStreamSynchronize(st);
                e->h2d_pending = 0;
                return -1;
            }
            if (rng_used >= 1 && rng_used <= 2) {
                sq->rng_state = rng_after[rng_used - 1];
            }
            out_tokens[b * 2 + 0] = out2[0];
            out_tokens[b * 2 + 1] = (n_out >= 2) ? out2[1] : -1;
            out_counts[b] = n_out;
            n_committed[b] = 1 + n_extra;
            accepted[b] = n_acc;
        }
    }
    e->h2d_pending = 0;
    return 0;
}
