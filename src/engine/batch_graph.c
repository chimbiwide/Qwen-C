#include "engine_internal.h"
#include "kernels/dense_i8.h"
#include "kernels/qsa_i8.h"

#include <stddef.h>
#include <stdlib.h>
#include <string.h>

int qw_eng_batch_alloc(qw_engine *e) {
    size_t v = (size_t)e->w->cfg.vocab_size;
    int n_qsa_l = e->mtp.enabled ? QW_KV_MAX_QSA_LAYERS : QW_KV_NUM_QSA_LAYERS;

    size_t bh_bytes = 0;
    qw_eng_pool_take(NULL, &bh_bytes, (size_t)QW_MAX_BATCH * 2048u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &bh_bytes, (size_t)QW_MAX_BATCH * 2048u);
    qw_eng_pool_take(NULL, &bh_bytes, sizeof(qw_batch_step_desc));
    qw_eng_pool_take(NULL, &bh_bytes, sizeof(qw_batch_spec_desc));
    bh_bytes = qw_eng_align256_sz(bh_bytes);

    size_t bd_bytes = 0;
    qw_eng_pool_take(NULL, &bd_bytes, (size_t)QW_MAX_BATCH * 2048u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &bd_bytes, sizeof(qw_batch_step_desc));
    qw_eng_pool_take(NULL, &bd_bytes, (size_t)QW_MAX_BATCH * 8192u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &bd_bytes, (size_t)(QW_MAX_BATCH - 1) * v * sizeof(float));
    if (!e->mtp.enabled) {
        qw_eng_pool_take(NULL, &bd_bytes, (size_t)QW_MAX_BATCH * v * sizeof(float));
    }
    for (int sid = 1; sid < e->max_batch; sid++) {
        qw_eng_pool_take(NULL, &bd_bytes, 8192u * 9u * sizeof(uint16_t));
        qw_eng_pool_take(NULL, &bd_bytes, (size_t)QW_KV_MAX_QSA_LAYERS * 3u * sizeof(int32_t));
        qw_eng_pool_take(NULL, &bd_bytes, 2048u * sizeof(uint16_t));
        qw_eng_pool_take(NULL, &bd_bytes, v);
        qw_eng_pool_take(NULL, &bd_bytes, v * sizeof(uint16_t));
        if (e->mtp.enabled) qw_eng_pool_take(NULL, &bd_bytes, 8192u * sizeof(uint16_t));
        qw_eng_pool_take(NULL, &bd_bytes, (size_t)QW_NUM_GDN_LAYERS * 32u * 128u * 128u * sizeof(float));
        qw_eng_pool_take(NULL, &bd_bytes, (size_t)QW_NUM_GDN_LAYERS * 8192u * 3u * sizeof(uint16_t));
        qw_eng_pool_take(NULL, &bd_bytes, (size_t)n_qsa_l * 4u * 128u * sizeof(uint16_t));
    }
    bd_bytes = qw_eng_align256_sz(bd_bytes);

    if (cudaHostAlloc((void **)&e->batch.h_slab, bh_bytes, cudaHostAllocDefault) != cudaSuccess ||
        qw_eng_alloc_dev((void **)&e->batch.slab, bd_bytes) != 0) {
        return -1;
    }
    size_t bho = 0;
    e->batch.h_embed     = (uint16_t *)qw_eng_pool_take(e->batch.h_slab, &bho, (size_t)QW_MAX_BATCH * 2048u * sizeof(uint16_t));
    e->batch.h_ple_fp8   = (uint8_t *)qw_eng_pool_take(e->batch.h_slab, &bho, (size_t)QW_MAX_BATCH * 2048u);
    e->batch.h_desc      = (qw_batch_step_desc *)qw_eng_pool_take(e->batch.h_slab, &bho, sizeof(qw_batch_step_desc));
    e->batch.h_spec_desc = (qw_batch_spec_desc *)qw_eng_pool_take(e->batch.h_slab, &bho, sizeof(qw_batch_spec_desc));

    size_t bdo = 0;
    e->batch.d_embed          = (uint16_t *)qw_eng_pool_take(e->batch.slab, &bdo, (size_t)QW_MAX_BATCH * 2048u * sizeof(uint16_t));
    e->batch.d_desc           = (qw_batch_step_desc *)qw_eng_pool_take(e->batch.slab, &bdo, sizeof(qw_batch_step_desc));
    e->batch.d_prev_res_hc    = (uint16_t *)qw_eng_pool_take(e->batch.slab, &bdo, (size_t)QW_MAX_BATCH * 8192u * sizeof(uint16_t));
    e->batch.extra_seq_logits = (float *)qw_eng_pool_take(e->batch.slab, &bdo, (size_t)(QW_MAX_BATCH - 1) * v * sizeof(float));
    if (e->mtp.enabled) {
        e->batch.logits_work = e->mtp.verify_logits;
        e->batch.owns_logits_work = 0;
    } else {
        e->batch.logits_work = (float *)qw_eng_pool_take(e->batch.slab, &bdo, (size_t)QW_MAX_BATCH * v * sizeof(float));
        e->batch.owns_logits_work = 0;
    }

    for (int sid = 1; sid < e->max_batch; sid++) {
        qw_batch_seq *sq = &e->seq[sid];
        sq->token_history = (int32_t *)malloc((size_t)e->max_context * sizeof(int32_t));
        if (!sq->token_history) {
            return -1;
        }
        sq->ple_conv_state   = (uint16_t *)qw_eng_pool_take(e->batch.slab, &bdo, 8192u * 9u * sizeof(uint16_t));
        sq->d_qsa_tail_pos3d = (int32_t *)qw_eng_pool_take(e->batch.slab, &bdo, (size_t)QW_KV_MAX_QSA_LAYERS * 3u * sizeof(int32_t));
        sq->final_hidden     = (uint16_t *)qw_eng_pool_take(e->batch.slab, &bdo, 2048u * sizeof(uint16_t));
        sq->d_presence       = (uint8_t *)qw_eng_pool_take(e->batch.slab, &bdo, v);
        sq->d_tok_counts     = (uint16_t *)qw_eng_pool_take(e->batch.slab, &bdo, v * sizeof(uint16_t));
        sq->last_res_hc      = e->mtp.enabled ? (uint16_t *)qw_eng_pool_take(e->batch.slab, &bdo, 8192u * sizeof(uint16_t)) : NULL;
        float *sg_base       = (float *)qw_eng_pool_take(e->batch.slab, &bdo, (size_t)QW_NUM_GDN_LAYERS * 32u * 128u * 128u * sizeof(float));
        uint16_t *sc_base    = (uint16_t *)qw_eng_pool_take(e->batch.slab, &bdo, (size_t)QW_NUM_GDN_LAYERS * 8192u * 3u * sizeof(uint16_t));
        uint16_t *st_base    = (uint16_t *)qw_eng_pool_take(e->batch.slab, &bdo, (size_t)n_qsa_l * 4u * 128u * sizeof(uint16_t));
        for (int i = 0; i < QW_NUM_GDN_LAYERS; i++) {
            sq->gdn_states[i] = sg_base + (size_t)i * (32u * 128u * 128u);
            sq->gdn_conv_states[i] = sc_base + (size_t)i * (8192u * 3u);
        }
        for (int l = 0; l < n_qsa_l; l++) {
            sq->qsa_tail[l] = st_base + (size_t)l * (4u * 128u);
        }
        sq->logits = e->batch.extra_seq_logits + (size_t)(sid - 1) * v;
        sq->live_logits = sq->logits;
        qw_ple_init(&sq->ple_host_state, e->w->cfg.eos_token_id);
    }
    return 0;
}

void qw_eng_batch_free(qw_engine *e) {
    if (!e) return;
    for (int b = 0; b <= QW_MAX_BATCH; b++) {
        if (e->batch.graph_l0[b]) cudaGraphExecDestroy(e->batch.graph_l0[b]);
        if (e->batch.graph_l1_39[b]) cudaGraphExecDestroy(e->batch.graph_l1_39[b]);
        if (e->batch.mtp_draft_graph[b]) cudaGraphExecDestroy(e->batch.mtp_draft_graph[b]);
    }
    for (int m = 0; m <= QW_MTP_MAX_VERIFY; m++) {
        if (e->batch.spec_graph_l0[m]) cudaGraphExecDestroy(e->batch.spec_graph_l0[m]);
        if (e->batch.spec_graph_l1_39[m]) cudaGraphExecDestroy(e->batch.spec_graph_l1_39[m]);
    }
    if (e->batch.h_slab) cudaFreeHost(e->batch.h_slab);
    cudaFree(e->batch.slab);
    for (int sid = 1; sid < QW_MAX_BATCH; sid++) {
        free(e->seq[sid].token_history);
    }
}

/* Collect currently open tail blocks (last 2 logical blocks) of all active batch seqs to protect from hot eviction. */
int qw_eng_batch_collect_pinned_blks(const qw_engine *e, int exclude_seq, int32_t *out_blks, int max_out) {
    int n = 0;
    for (int s = 0; s < e->max_batch; s++) {
        if (s == exclude_seq || !e->seq[s].active || e->seq[s].pos <= 0) continue;
        int cur_lb = (e->seq[s].pos - 1) >> 2;
        for (int lb = (cur_lb > 0 ? cur_lb - 1 : 0); lb <= cur_lb && n < max_out; lb++) {
            int32_t pb = e->kv_i8.blk_tables_host[s] ? e->kv_i8.blk_tables_host[s][lb] : -1;
            if (pb >= 0) out_blks[n++] = pb;
        }
    }
    return n;
}

static int batch_reset_seq_gpu(qw_engine *e, int seq_id) {
    qw_batch_seq *sq = &e->seq[seq_id];
    cudaStream_t st = e->stream;
    int n_qsa_l = e->mtp.enabled ? QW_KV_MAX_QSA_LAYERS : QW_KV_NUM_QSA_LAYERS;

    if (cudaMemsetAsync(sq->ple_conv_state, 0, 8192u * 9u * sizeof(uint16_t), st) != cudaSuccess ||
        cudaMemsetAsync(sq->d_qsa_tail_pos3d, 0, (size_t)QW_KV_MAX_QSA_LAYERS * 3u * sizeof(int32_t), st) != cudaSuccess ||
        cudaMemsetAsync(sq->d_presence, 0, (size_t)e->w->cfg.vocab_size, st) != cudaSuccess ||
        cudaMemsetAsync(sq->d_tok_counts, 0, (size_t)e->w->cfg.vocab_size * sizeof(uint16_t), st) != cudaSuccess ||
        cudaMemsetAsync(sq->gdn_states[0], 0, (size_t)QW_NUM_GDN_LAYERS * 32u * 128u * 128u * sizeof(float), st) != cudaSuccess ||
        cudaMemsetAsync(sq->gdn_conv_states[0], 0, (size_t)QW_NUM_GDN_LAYERS * 8192u * 3u * sizeof(uint16_t), st) != cudaSuccess) {
        return -1;
    }
    if (e->mtp.enabled && sq->last_res_hc &&
        cudaMemsetAsync(sq->last_res_hc, 0, 8192u * sizeof(uint16_t), st) != cudaSuccess) {
        return -1;
    }
    for (int l = 0; l < n_qsa_l; l++) {
        if (sq->qsa_tail[l] &&
            cudaMemsetAsync(sq->qsa_tail[l], 0, 4u * 128u * sizeof(uint16_t), st) != cudaSuccess) {
            return -1;
        }
    }
    sq->pos = 0;
    sq->rope_delta = 0;
    sq->has_vision = 0;
    sq->logits_valid = 0;
    sq->live_logits = sq->logits;
    sq->is_identity = (seq_id == 0) ? 1 : 0;
    sq->mtp_kv_pos = 0;
    sq->blk_table_synced_blks = 0;
    sq->rng_seeded = 0;
    qw_ple_init(&sq->ple_host_state, e->w->cfg.eos_token_id);
    return (cudaStreamSynchronize(st) == cudaSuccess) ? 0 : -1;
}

static int enqueue_batch_decode_layer_fast(
    qw_engine *e,
    int l,
    int gdn_i,
    int qsa_i,
    int B,
    cudaStream_t st
) {
    const qw_weights *w = e->w;
    const qw_layer_weights *lw = &w->layers[l];
    qw_scratch *s = &e->sc;
    const float eps = w->cfg.rms_norm_eps;
    const float theta = w->cfg.rope_theta;
    const int *d_seq_slots = (const int *)((const uint8_t *)e->batch.d_desc + offsetof(qw_batch_step_desc, seq_slot));

    if (qw_batch_hc_mix_from_xn_i8(
            s->hc_xn,
            lw->attn_hc.mix_down_i8.q, lw->attn_hc.mix_down_i8.scale,
            lw->attn_hc.mix_up_i8.q, lw->attn_hc.mix_up_i8.scale,
            lw->attn_hc.block_inject_i8.q, lw->attn_hc.block_inject_i8.scale,
            s->cur, s->inject, s->hc_lo, B, st) != cudaSuccess) {
        return -1;
    }

    if (!lw->is_qsa) {
        uint16_t *gdn_conv_slots[QW_BATCH_MAX];
        float *gdn_state_slots[QW_BATCH_MAX];
        for (int s_i = 0; s_i < QW_BATCH_MAX; s_i++) {
            gdn_conv_slots[s_i] = e->seq[s_i].gdn_conv_states[gdn_i];
            gdn_state_slots[s_i] = e->seq[s_i].gdn_states[gdn_i];
        }
        if (qw_gemv4_i8_gdn_conv1d_batch_desc_fast(
                lw->gdn.in_proj_qkv_i8.q, lw->gdn.in_proj_qkv_i8.scale, s->qkv_conv, 8192,
                lw->gdn.in_proj_z_i8.q, lw->gdn.in_proj_z_i8.scale, s->z, 4096,
                lw->gdn.in_proj_b_i8.q, lw->gdn.in_proj_b_i8.scale, s->b, 32,
                lw->gdn.in_proj_a_i8.q, lw->gdn.in_proj_a_i8.scale, s->a, 32,
                s->cur, B, 2048, lw->gdn.conv1d, gdn_conv_slots, d_seq_slots, st) != cudaSuccess ||
            qw_batch_gdn_recurrent_step(
                s->qkv_conv, s->b, s->a, lw->gdn.a_log, lw->gdn.dt_bias,
                gdn_state_slots, e->batch.d_desc, s->gdn_core, B, st) != cudaSuccess ||
            qw_batch_gdn_rmsnorm_gated(
                s->gdn_core, s->z, lw->gdn.norm, s->gdn_normed, B, eps, st) != cudaSuccess ||
            qw_batch_gemv_i8(
                lw->gdn.out_proj_i8.q, lw->gdn.out_proj_i8.scale, s->gdn_normed,
                s->branch_out, B, 2048, 4096, st) != cudaSuccess) {
            return -1;
        }
    } else {
        uint16_t *tail_slots[QW_BATCH_MAX];
        int32_t *tp3_slots[QW_BATCH_MAX];
        for (int s_i = 0; s_i < QW_BATCH_MAX; s_i++) {
            tail_slots[s_i] = e->seq[s_i].qsa_tail[qsa_i];
            tp3_slots[s_i] = e->seq[s_i].d_qsa_tail_pos3d + (size_t)qsa_i * 3u;
        }
        if (qw_batch_gemv4_i8(
                lw->qsa.q_proj_i8.q, lw->qsa.q_proj_i8.scale, s->qg, 8192,
                lw->qsa.k_proj_i8.q, lw->qsa.k_proj_i8.scale, s->k_raw, 512,
                lw->qsa.v_proj_i8.q, lw->qsa.v_proj_i8.scale, s->v_raw, 512,
                lw->qsa.idx_qk_proj_i8.q, lw->qsa.idx_qk_proj_i8.scale, s->idx_qk, 640,
                s->cur, B, 2048, st) != cudaSuccess ||
            qw_batch_qsa_prep_all_i8(
                s->qg, s->k_raw, s->v_raw, s->idx_qk,
                lw->qsa.q_norm, lw->qsa.k_norm, lw->qsa.idx_q_norm, lw->qsa.idx_k_norm,
                e->batch.d_desc, 0, e->kv_i8.hot_blocks, eps, theta,
                s->q, s->gate,
                e->kv_i8.vram_kv[qsa_i], e->kv_i8.host_kv_dev[qsa_i], e->kv_i8.vram_slot[qsa_i],
                s->iq, tail_slots, tp3_slots,
                e->kv_i8.pooled_k_q[qsa_i], e->kv_i8.pooled_k_s[qsa_i],
                B, st) != cudaSuccess ||
            qw_batch_qsa_indexer_score_and_topk_i8(
                s->iq, e->kv_i8.pooled_k_q[qsa_i], e->kv_i8.pooled_k_s[qsa_i],
                e->batch.d_desc, e->max_blocks, s->idx_scores,
                e->kv_i8.idx_hist_batch, e->kv_i8.idx_meta,
                e->kv_i8.idx_eq_blk, e->kv_i8.idx_eq_key,
                s->topk_idx, B, st) != cudaSuccess ||
            qw_qsa_attn_step_i8_batch_tiered(
                s->q, s->gate,
                e->kv_i8.vram_kv[qsa_i], e->kv_i8.host_kv_dev[qsa_i], e->kv_i8.vram_slot[qsa_i],
                s->topk_idx,
                e->kv_i8.cold_seen, e->kv_i8.cold_map, e->kv_i8.cold_list, e->kv_i8.cold_cnt, e->kv_i8.cold_stage,
                s->qsa_m_part, s->qsa_l_part, s->qsa_o_part,
                s->attn_gated, B, st) != cudaSuccess ||
            qw_batch_gemv_i8(
                lw->qsa.o_proj_i8.q, lw->qsa.o_proj_i8.scale, s->attn_gated,
                s->branch_out, B, 2048, 4096, st) != cudaSuccess) {
            return -1;
        }
    }

    if (qw_batch_hc_norm_scatter(
            s->res_hc, s->branch_out, s->inject, lw->mlp_hc.hc_norm, s->hc_xn, B, 1, eps, st) != cudaSuccess ||
        qw_batch_hc_mix_from_xn_i8(
            s->hc_xn,
            lw->mlp_hc.mix_down_i8.q, lw->mlp_hc.mix_down_i8.scale,
            lw->mlp_hc.mix_up_i8.q, lw->mlp_hc.mix_up_i8.scale,
            lw->mlp_hc.block_inject_i8.q, lw->mlp_hc.block_inject_i8.scale,
            s->cur, s->inject, s->hc_lo, B, st) != cudaSuccess ||
        qw_batch_moe_router_and_shared_gate_up_i8(
            s->cur,
            lw->moe.router_gate_i8.q, lw->moe.router_gate_i8.scale,
            lw->moe.shared_gate_i8.q, lw->moe.shared_gate_i8.scale,
            lw->moe.shared_up_i8.q, lw->moe.shared_up_i8.scale,
            lw->moe.shared_gate_inp_i8.q, lw->moe.shared_gate_inp_i8.scale,
            s->router_logits, s->sh_gate, s->sh_scalar, B, st) != cudaSuccess ||
        qw_batch_moe_topk_and_gate_up_nvfp4(
            s->cur, s->router_logits,
            lw->moe.gate_up.qdata, lw->moe.gate_up.scales, lw->moe.gate_up.tensor_scale,
            s->top_idx, s->top_w, s->exp_act, B, st) != cudaSuccess) {
        return -1;
    }

    if (l + 1 == w->cfg.ple_layer_idx) {
        /* Layer 0 MLP right before Layer 1 PLE: fuse scatter into MoE down (-1 standalone scatter launch). */
        if (qw_batch_moe_down_shared_i8_combine_hc_scatter(
                s->exp_act, s->top_idx, s->top_w,
                lw->moe.down.qdata, lw->moe.down.scales, lw->moe.down.tensor_scale,
                s->sh_gate, lw->moe.shared_down_i8.q, lw->moe.shared_down_i8.scale,
                s->sh_scalar, s->res_hc, s->inject, B, st) != cudaSuccess) {
            return -1;
        }
    } else {
        const uint16_t *next_norm = (l + 1 < QW_MAX_LAYERS)
            ? w->layers[l + 1].attn_hc.hc_norm
            : w->final_hc.hc_norm;
        if (qw_batch_moe_down_shared_i8_combine(
                s->exp_act, s->top_idx, s->top_w,
                lw->moe.down.qdata, lw->moe.down.scales, lw->moe.down.tensor_scale,
                s->sh_gate, lw->moe.shared_down_i8.q, lw->moe.shared_down_i8.scale,
                s->sh_scalar, s->branch_out, B, st) != cudaSuccess ||
            qw_batch_hc_norm_scatter(
                s->res_hc, s->branch_out, s->inject, next_norm, s->hc_xn, B, 1, eps, st) != cudaSuccess) {
            return -1;
        }
    }
    return 0;
}

int qw_eng_capture_batch_decode_graph(qw_engine *e, int B) {
    if (B < 1 || B > e->max_batch || e->max_batch <= 1) return -1;
    if (e->batch.graph_l0[B] && e->batch.graph_l1_39[B]) return 0;

    const qw_weights *w = e->w;
    qw_scratch *s = &e->sc;
    cudaStream_t st = e->stream;
    const float eps = w->cfg.rms_norm_eps;
    const int V = w->cfg.vocab_size;

    if (w->cfg.ple_layer_idx != 1 || w->layers[0].is_qsa) return -1;

    uint16_t *ple_conv_slots[QW_BATCH_MAX];
    uint16_t *final_hidden_slots[QW_BATCH_MAX];
    uint16_t *last_res_hc_slots[QW_BATCH_MAX];
    for (int s_i = 0; s_i < QW_BATCH_MAX; s_i++) {
        ple_conv_slots[s_i] = e->seq[s_i].ple_conv_state;
        final_hidden_slots[s_i] = e->seq[s_i].final_hidden;
        last_res_hc_slots[s_i] = e->seq[s_i].last_res_hc;
    }

    if (cudaStreamSynchronize(st) != cudaSuccess) return -1;
    e->h2d_pending = 0;
    for (int i = 0; i < QW_PLE_STAGE_SLOTS; i++) e->h2d_stage_pending[i] = 0;

    /* Split Graph 1 (L0): embed + desc H2D -> L0 so host PLE gathers overlap behind GPU Layer 0! */
    cudaGraph_t g0 = NULL;
    if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return -1;
    int rc0 = 0;
    if (cudaMemcpyAsync(e->batch.d_embed, e->batch.h_embed,
                        (size_t)B * 2048u * sizeof(uint16_t), cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(e->batch.d_desc, e->batch.h_desc,
                        sizeof(qw_batch_step_desc), cudaMemcpyHostToDevice, st) != cudaSuccess ||
        qw_batch_embed_repeat_hc(e->batch.d_embed, s->res_hc, B, st) != cudaSuccess ||
        qw_batch_hc_norm_scatter(s->res_hc, NULL, NULL, w->layers[0].attn_hc.hc_norm, s->hc_xn, B, 0, eps, st) != cudaSuccess ||
        enqueue_batch_decode_layer_fast(e, 0, 0, 0, B, st) != 0) {
        rc0 = -1;
    }
    if (cudaStreamEndCapture(st, &g0) != cudaSuccess || rc0 != 0 || !g0) {
        if (g0) cudaGraphDestroy(g0);
        return -1;
    }
    if (cudaGraphInstantiate(&e->batch.graph_l0[B], g0, 0) != cudaSuccess) {
        cudaGraphDestroy(g0);
        e->batch.graph_l0[B] = NULL;
        return -1;
    }
    cudaGraphDestroy(g0);

    /* Split Graph 2 (L1..39): ple_fp8 H2D -> L1 PLE -> L1..39 -> final HC -> lm_head -> MTP KV. */
    cudaGraph_t g1 = NULL;
    if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        cudaGraphExecDestroy(e->batch.graph_l0[B]);
        e->batch.graph_l0[B] = NULL;
        return -1;
    }
    int rc1 = 0;
    if (cudaMemcpyAsync(s->ple_fp8, e->batch.h_ple_fp8,
                        (size_t)B * 2048u, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        qw_batch_ple_step_i8(
            s->ple_fp8, s->res_hc,
            w->ple.key_proj_i8.q, w->ple.key_proj_i8.scale,
            w->ple.value_proj_i8.q, w->ple.value_proj_i8.scale,
            w->ple.norm_key, w->ple.norm_query, w->ple.norm_conv, w->ple.conv1d,
            ple_conv_slots, e->batch.d_desc, NULL,
            s->ple_emb, s->ple_key, s->ple_query, s->ple_val, s->ple_gated, s->ple_norm_conv,
            1, B, eps, st) != cudaSuccess ||
        qw_batch_hc_norm_scatter(s->res_hc, NULL, NULL, w->layers[1].attn_hc.hc_norm, s->hc_xn, B, 0, eps, st) != cudaSuccess) {
        rc1 = -1;
    }

    int gdn_i = 1;
    int qsa_i = 0;
    for (int l = 1; l < QW_MAX_LAYERS && rc1 == 0; l++) {
        if (enqueue_batch_decode_layer_fast(e, l, gdn_i, qsa_i, B, st) != 0) {
            rc1 = -1;
            break;
        }
        if (w->layers[l].is_qsa) qsa_i++;
        else gdn_i++;
    }

    if (rc1 == 0) {
        if (qw_batch_hc_mix_from_xn_i8(
                s->hc_xn,
                w->final_hc.mix_down_i8.q, w->final_hc.mix_down_i8.scale,
                w->final_hc.mix_up_i8.q, w->final_hc.mix_up_i8.scale,
                NULL, NULL, s->cur, NULL, s->hc_lo, B, st) != cudaSuccess ||
            qw_batch_scatter_final_hidden(s->cur, final_hidden_slots, e->batch.d_desc, B, st) != cudaSuccess ||
            qw_batch_gemv_i8_to_f32(
                w->lm_head_i8.q, w->lm_head_i8.scale, s->cur, e->batch.logits_work,
                B, V, 2048, st) != cudaSuccess) {
            rc1 = -1;
        }
    }

    /* Keep MTP layer-10 KV + last_res_hc warm for ALL B sequences so B=2..4 -> B=1 MTP resume is instant! */
    if (rc1 == 0 && e->mtp.enabled) {
        const qw_mtp_weights *m = &w->mtp;
        const qw_layer_weights *mlw = &m->layer;
        const int mq = QW_NUM_QSA_LAYERS;
        uint16_t *mtp_tail_slots[QW_BATCH_MAX];
        int32_t *mtp_tp3_slots[QW_BATCH_MAX];
        for (int s_i = 0; s_i < QW_BATCH_MAX; s_i++) {
            mtp_tail_slots[s_i] = e->seq[s_i].qsa_tail[mq];
            mtp_tp3_slots[s_i] = e->seq[s_i].d_qsa_tail_pos3d + (size_t)mq * 3u;
        }
        if (qw_batch_gather_res_hc(last_res_hc_slots, e->batch.d_desc, e->batch.d_prev_res_hc, B, st) != cudaSuccess ||
            qw_batch_scatter_res_hc(s->res_hc, last_res_hc_slots, e->batch.d_desc, B, st) != cudaSuccess ||
            qw_mtp_prep_input_i8_fast(
                e->batch.d_embed, e->batch.d_prev_res_hc,
                m->pre_fc_norm_embed, m->pre_fc_norm_hidden,
                m->fc_embedding_i8.q, m->fc_embedding_i8.scale,
                m->fc_hidden_i8.q, m->fc_hidden_i8.scale,
                s->res_hc, s->ple_emb, s->ple_key, s->ple_val,
                B, eps, st) != cudaSuccess ||
            qw_batch_hc_mix_i8(
                s->res_hc, mlw->attn_hc.hc_norm,
                mlw->attn_hc.mix_down_i8.q, mlw->attn_hc.mix_down_i8.scale,
                mlw->attn_hc.mix_up_i8.q, mlw->attn_hc.mix_up_i8.scale,
                mlw->attn_hc.block_inject_i8.q, mlw->attn_hc.block_inject_i8.scale,
                s->cur, s->inject, s->hc_xn, s->hc_lo, B, eps, st) != cudaSuccess ||
            qw_batch_gemv4_i8(
                mlw->qsa.k_proj_i8.q, mlw->qsa.k_proj_i8.scale, s->k_raw, 512,
                mlw->qsa.v_proj_i8.q, mlw->qsa.v_proj_i8.scale, s->v_raw, 512,
                mlw->qsa.idx_qk_proj_i8.q, mlw->qsa.idx_qk_proj_i8.scale, s->idx_qk, 640,
                NULL, NULL, NULL, 0,
                s->cur, B, 2048, st) != cudaSuccess ||
            qw_batch_qsa_prep_all_i8(
                NULL, s->k_raw, s->v_raw, s->idx_qk,
                NULL, mlw->qsa.k_norm, NULL, mlw->qsa.idx_k_norm,
                e->batch.d_desc, 1, e->kv_i8.hot_blocks, eps, m->rope_theta,
                NULL, NULL,
                e->kv_i8.vram_kv[mq], e->kv_i8.host_kv_dev[mq], e->kv_i8.vram_slot[mq],
                NULL, mtp_tail_slots, mtp_tp3_slots,
                e->kv_i8.pooled_k_q[mq], e->kv_i8.pooled_k_s[mq],
                B, st) != cudaSuccess) {
            rc1 = -1;
        }
    }

    if (cudaStreamEndCapture(st, &g1) != cudaSuccess || rc1 != 0 || !g1) {
        if (g1) cudaGraphDestroy(g1);
        cudaGraphExecDestroy(e->batch.graph_l0[B]);
        e->batch.graph_l0[B] = NULL;
        return -1;
    }
    if (cudaGraphInstantiate(&e->batch.graph_l1_39[B], g1, 0) != cudaSuccess) {
        cudaGraphDestroy(g1);
        cudaGraphExecDestroy(e->batch.graph_l0[B]);
        e->batch.graph_l0[B] = NULL;
        e->batch.graph_l1_39[B] = NULL;
        return -1;
    }
    cudaGraphDestroy(g1);
    return 0;
}

int qw_batch_max(const qw_engine *e) {
    return e ? e->max_batch : 0;
}

int qw_batch_active_count(const qw_engine *e) {
    if (!e) return 0;
    return atomic_load_explicit(&e->batch_active_cnt, memory_order_relaxed);
}

int qw_batch_adopt_active(qw_engine *e) {
    if (!e || e->opt.kv_dtype != QW_KV_INT8 || e->max_batch <= 0) return -1;
    if (e->seq[0].active) return 0;
    if (qw_eng_ensure_gdn_bank0(e) != 0 || cudaStreamSynchronize(e->stream) != cudaSuccess) return -1;
    e->h2d_pending = 0;
    for (int i = 0; i < QW_PLE_STAGE_SLOTS; i++) e->h2d_stage_pending[i] = 0;

    qw_eng_sync_seq0_from_primary(e);
    e->seq[0].is_identity = 1;
    e->seq[0].active = 1;

    int n_blks = (e->seq[0].pos > 0) ? ((e->seq[0].pos + QW_KV_BLOCK_TOKENS - 1) / QW_KV_BLOCK_TOKENS) : 0;
    if (n_blks > 0) {
        qw_kv_paged_sync_identity_seq0(&e->kv_i8, 0, e->seq[0].pos);
        if (qw_kv_paged_upload_table(&e->kv_i8, 0, 0, n_blks, e->stream) != 0 ||
            cudaStreamSynchronize(e->stream) != cudaSuccess) {
            e->seq[0].active = 0;
            return -1;
        }
    }
    e->seq[0].blk_table_synced_blks = n_blks;
    e->batch_mode = 1;
    atomic_fetch_add_explicit(&e->batch_active_cnt, 1, memory_order_relaxed);
    return 0;
}

int qw_batch_alloc_seq(qw_engine *e) {
    if (!e || e->opt.kv_dtype != QW_KV_INT8 || e->max_batch <= 0) return -1;
    int sid = -1;
    for (int i = 0; i < e->max_batch; i++) {
        if (!e->seq[i].active) {
            sid = i;
            break;
        }
    }
    if (sid < 0) return -1;

    if (cudaStreamSynchronize(e->stream) != cudaSuccess) return -1;
    e->h2d_pending = 0;
    for (int i = 0; i < QW_PLE_STAGE_SLOTS; i++) e->h2d_stage_pending[i] = 0;

    if (sid == 0 && atomic_load_explicit(&e->batch_active_cnt, memory_order_relaxed) == 0 && qw_eng_load_pos(e) > 0) {
        if (qw_engine_reset(e) != 0) return -1;
    } else if (batch_reset_seq_gpu(e, sid) != 0) {
        return -1;
    }

    if (sid == 0) {
        qw_eng_store_pos(e, 0);
        e->rope_delta = 0;
        e->logits_valid = 0;
        e->mtp.kv_pos = 0;
        e->mtp.gdn_bank = 0;
        e->lookup_streak = 0;
        qw_prompt_lookup_reset(&e->lookup);
        qw_snapshot_pool_clear(&e->snapshots);
        qw_ple_init(&e->ple_host_state, e->w->cfg.eos_token_id);
        e->seq[0].is_identity = 1;
        e->seq[0].blk_table_synced_blks = 0;
    }

    e->seq[sid].active = 1;
    e->batch_mode = 1;
    atomic_fetch_add_explicit(&e->batch_active_cnt, 1, memory_order_relaxed);
    return sid;
}

int qw_batch_free_seq(qw_engine *e, int seq_id) {
    if (!e || seq_id < 0 || seq_id >= e->max_batch || !e->seq[seq_id].active) return -1;
    if (cudaStreamSynchronize(e->stream) != cudaSuccess) return -1;
    e->h2d_pending = 0;
    for (int i = 0; i < QW_PLE_STAGE_SLOTS; i++) e->h2d_stage_pending[i] = 0;

    qw_batch_seq *sq = &e->seq[seq_id];
    int n_blks = (sq->pos > 0) ? ((sq->pos + QW_KV_BLOCK_TOKENS - 1) / QW_KV_BLOCK_TOKENS) : 0;
    if (n_blks > 0) {
        qw_kv_paged_free_seq_blocks(&e->kv_i8, seq_id, n_blks);
    }
    sq->active = 0;
    sq->pos = 0;
    sq->rope_delta = 0;
    sq->has_vision = 0;
    sq->logits_valid = 0;
    sq->live_logits = sq->logits;
    sq->mtp_kv_pos = 0;
    sq->blk_table_synced_blks = 0;
    sq->rng_seeded = 0;

    int prev = atomic_fetch_sub_explicit(&e->batch_active_cnt, 1, memory_order_relaxed);
    int remain = (prev > 0) ? (prev - 1) : 0;

    if (seq_id == 0) {
        qw_eng_store_pos(e, 0);
        e->rope_delta = 0;
        e->has_vision = 0;
        e->logits_valid = 0;
        e->mtp.kv_pos = 0;
        e->mtp.gdn_bank = 0;
        e->lookup_streak = 0;
        qw_prompt_lookup_reset(&e->lookup);
        qw_snapshot_pool_clear(&e->snapshots);
        qw_ple_init(&e->ple_host_state, e->w->cfg.eos_token_id);
        sq->is_identity = 1;
    }

    if (remain == 0) {
        e->batch_mode = 0;
        int rrc = (e->radix.n_nodes == 0 && e->kv_i8.n_phys_used == 0)
            ? qw_kv_tiered_reset(&e->kv_i8, e->stream)
            : qw_kv_tiered_reset_scratch(&e->kv_i8, e->stream);
        if (rrc != 0 || cudaStreamSynchronize(e->stream) != cudaSuccess) {
            return -1;
        }
    }
    return 0;
}

int qw_batch_seq_pos(const qw_engine *e, int seq_id) {
    if (!e || seq_id < 0 || seq_id >= e->max_batch) return -1;
    if (!e->batch_mode && seq_id == 0) return qw_eng_load_pos(e);
    return e->seq[seq_id].active ? e->seq[seq_id].pos : -1;
}

int qw_batch_seq_rope_delta(const qw_engine *e, int seq_id) {
    if (!e || seq_id < 0 || seq_id >= e->max_batch) return 0;
    if (!e->batch_mode && seq_id == 0) return e->rope_delta;
    return e->seq[seq_id].active ? e->seq[seq_id].rope_delta : 0;
}

int qw_batch_seq_reset_presence(qw_engine *e, int seq_id) {
    if (!e || seq_id < 0 || seq_id >= e->max_batch) return -1;
    if (!e->batch_mode && seq_id == 0) return qw_reset_presence(e);
    if (!e->seq[seq_id].active) return -1;
    e->seq[seq_id].rng_seeded = 0;
    if (seq_id == 0) e->rng_seeded = 0;
    size_t v = (size_t)e->w->cfg.vocab_size;
    return (cudaMemsetAsync(e->seq[seq_id].d_presence, 0, v, e->stream) == cudaSuccess &&
            cudaMemsetAsync(e->seq[seq_id].d_tok_counts, 0, v * sizeof(uint16_t), e->stream) == cudaSuccess)
        ? 0 : -1;
}

int qw_batch_seq_logits(qw_engine *e, int seq_id, float *out, int n_vocab) {
    if (!e || !out || seq_id < 0 || seq_id >= e->max_batch || n_vocab <= 0 || n_vocab > e->w->cfg.vocab_size) {
        return -1;
    }
    if (!e->batch_mode && seq_id == 0) return qw_logits(e, out, n_vocab);
    if (!e->seq[seq_id].active || !e->seq[seq_id].logits_valid) return -1;
    const float *src = e->seq[seq_id].live_logits ? e->seq[seq_id].live_logits : e->seq[seq_id].logits;
    if (cudaMemcpyAsync(out, src, (size_t)n_vocab * sizeof(float),
                        cudaMemcpyDeviceToHost, e->stream) != cudaSuccess ||
        cudaStreamSynchronize(e->stream) != cudaSuccess) {
        return -1;
    }
    e->h2d_pending = 0;
    return 0;
}

int32_t qw_batch_seq_phys_block(const qw_engine *e, int seq_id, int lb) {
    if (!e || e->opt.kv_dtype != QW_KV_INT8 || seq_id < 0 || seq_id >= e->max_batch ||
        lb < 0 || lb >= e->kv_i8.max_blocks || !e->kv_i8.blk_tables_host[seq_id]) {
        return -1;
    }
    return e->kv_i8.blk_tables_host[seq_id][lb];
}

int qw_batch_can_use_b1_fast(const qw_engine *e, int seq_id) {
    if (!e || seq_id != 0) return 0;
    if (!e->batch_mode) return 1;
    if (!e->seq[0].active) return 0;
    if (atomic_load_explicit(&e->batch_active_cnt, memory_order_relaxed) != 1) return 0;
    if (!e->seq[0].is_identity) return 0;
    if (e->mtp.enabled && e->seq[0].pos > 0 && e->seq[0].mtp_kv_pos != e->seq[0].pos - 1) return 0;
    int n_blks = (e->seq[0].pos > 0) ? ((e->seq[0].pos + QW_KV_BLOCK_TOKENS - 1) / QW_KV_BLOCK_TOKENS) : 0;
    if (n_blks > 0 && e->kv_i8.hot_blocks > 0 && e->kv_i8.phys_to_hot && e->kv_i8.blk_tables_host[0]) {
        int hot = e->kv_i8.hot_blocks;
        int first_hot = (n_blks > hot) ? (n_blks - hot) : 0;
        for (int lb = first_hot; lb < n_blks; lb++) {
            if (e->kv_i8.blk_tables_host[0][lb] != lb || e->kv_i8.phys_to_hot[lb] != (lb % hot)) {
                return 0;
            }
        }
    }
    return 1;
}

int qw_batch_release_to_b1_fast(qw_engine *e) {
    if (!e || !qw_batch_can_use_b1_fast(e, 0)) return -1;
    if (!e->batch_mode) return 0;
    if (cudaStreamSynchronize(e->stream) != cudaSuccess) return -1;
    e->h2d_pending = 0;
    for (int i = 0; i < QW_PLE_STAGE_SLOTS; i++) e->h2d_stage_pending[i] = 0;

    qw_eng_sync_primary_from_seq0(e);
    *e->h_rope_delta = e->rope_delta;
    if (cudaMemcpyAsync(e->d_rope_delta, e->h_rope_delta, sizeof(int),
                        cudaMemcpyHostToDevice, e->stream) != cudaSuccess ||
        cudaStreamSynchronize(e->stream) != cudaSuccess) {
        return -1;
    }
    qw_prompt_lookup_rebuild(&e->lookup, e->token_history, e->seq[0].pos);
    e->seq[0].active = 0;
    e->batch_mode = 0;
    atomic_store_explicit(&e->batch_active_cnt, 0, memory_order_relaxed);
    qw_eng_ensure_active_slot_unoccupied(e);
    return 0;
}
