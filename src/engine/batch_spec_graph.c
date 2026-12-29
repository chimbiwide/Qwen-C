#include "engine_internal.h"
#include "kernels/dense_i8.h"
#include "kernels/qsa_i8.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

/*
 * Zero-Extra-VRAM Device Scratch Layout inside existing e->mtp.slab:
 *   - e->mtp.spec_gdn_qkv_in   ([30, 7, 8192] u16 = 3,440,640 B):
 *       [0 .. 1,966,080)       : batched spec GDN conv save [30, 4, 8192] u16
 *       [1,966,080 .. 3,440,640): q_probs_slot[3] ([V] f32, 993,280 B for V=248,320 <= 1,474,560 B)
 *   - e->mtp.spec_gdn_qkv_conv ([30, 7, 8192] u16 = 3,440,640 B):
 *       [0 .. 1,966,080)       : batched spec GDN recurrent save [30, 4, 8192] u16
 *       [1,966,080 + 0)        : d_spec_desc (qw_batch_spec_desc, <= 512 B, 256B-aligned)
 *       [1,966,080 + 512)      : d_qsa_tail_bak_4seq ([10, 4, 4, 128] u16 = 40,960 B, 256B-aligned)
 *       [1,966,080 + 41472)    : d_qsa_tp3_bak_4seq ([10, 4, 3] i32 = 480 B, 256B-aligned)
 */
#define QW_BSPEC_SPEC_USED_U16 ((size_t)QW_NUM_GDN_LAYERS * (size_t)QW_BATCH_MAX * 8192u)
#define QW_BSPEC_TAIL_FREE_BYTES \
    ((size_t)QW_NUM_GDN_LAYERS * (size_t)(QW_MTP_MAX_VERIFY - 1 - QW_BATCH_MAX) * 8192u * sizeof(uint16_t))
#define QW_BSPEC_DESC_RESERVE_BYTES 512u
#define QW_BSPEC_QSA_TAIL_BAK_BYTES ((size_t)QW_KV_NUM_QSA_LAYERS * (size_t)QW_BATCH_MAX * 4u * 128u * sizeof(uint16_t))
#define QW_BSPEC_QSA_TP3_BAK_BYTES  ((size_t)QW_KV_NUM_QSA_LAYERS * (size_t)QW_BATCH_MAX * 3u * sizeof(int32_t))

_Static_assert(sizeof(qw_batch_spec_desc) <= QW_BSPEC_DESC_RESERVE_BYTES,
               "qw_batch_spec_desc must fit within 512B reserved scratch");
_Static_assert(QW_BSPEC_DESC_RESERVE_BYTES + QW_BSPEC_QSA_TAIL_BAK_BYTES + QW_BSPEC_QSA_TP3_BAK_BYTES
                   <= QW_BSPEC_TAIL_FREE_BYTES,
               "batched spec metadata + QSA tail backups must fit in unused spec_gdn_qkv_conv tail");

qw_batch_spec_desc *qw_eng_batch_spec_desc_dev(qw_engine *e) {
    uint8_t *base = (uint8_t *)(e->mtp.spec_gdn_qkv_conv + QW_BSPEC_SPEC_USED_U16);
    return (qw_batch_spec_desc *)base;
}

uint16_t *qw_eng_batch_spec_qsa_tail_bak_dev(qw_engine *e) {
    uint8_t *base = (uint8_t *)(e->mtp.spec_gdn_qkv_conv + QW_BSPEC_SPEC_USED_U16);
    return (uint16_t *)(base + QW_BSPEC_DESC_RESERVE_BYTES);
}

int32_t *qw_eng_batch_spec_qsa_tp3_bak_dev(qw_engine *e) {
    uint8_t *base = (uint8_t *)(e->mtp.spec_gdn_qkv_conv + QW_BSPEC_SPEC_USED_U16);
    return (int32_t *)(base + QW_BSPEC_DESC_RESERVE_BYTES + QW_BSPEC_QSA_TAIL_BAK_BYTES);
}

float *qw_eng_batch_spec_q_probs_dev(qw_engine *e, int item_b) {
    size_t V = (size_t)e->w->cfg.vocab_size;
    if (item_b >= 0 && item_b < QW_MTP_MAX_SELF_DRAFT) {
        return e->mtp.q_probs + (size_t)item_b * V;
    }
    if (item_b == QW_MTP_MAX_SELF_DRAFT && V * sizeof(float) <= QW_BSPEC_TAIL_FREE_BYTES) {
        return (float *)(e->mtp.spec_gdn_qkv_in + QW_BSPEC_SPEC_USED_U16);
    }
    return NULL;
}

/*
 * Capture batched MTP D=1 draft graph for B_d in [1..QW_MAX_BATCH]:
 *   - Uses e->batch.h_embed / h_desc (pos[d] = sq->pos - 1, rope_delta[d] = sq->rope_delta + 1),
 *   - Updates MTP Layer-10 KV in-place for all B_d sequences (permanent advance for verified base_token!),
 *   - Writes compact shortlist (or full) draft logits into e->mtp.verify_logits[0..B_d-1] with stride V.
 */
int qw_eng_capture_batch_mtp_draft_graph(qw_engine *e, int B_d) {
    if (!e || !e->mtp.enabled || B_d < 1 || B_d > e->max_batch || e->max_batch <= 1) return -1;
    if (e->batch.mtp_draft_graph[B_d]) return 0;

    const qw_weights *w = e->w;
    const qw_mtp_weights *m = &w->mtp;
    const qw_layer_weights *mlw = &m->layer;
    qw_scratch *s = &e->sc;
    cudaStream_t st = e->stream;
    const float eps = w->cfg.rms_norm_eps;
    const int V = w->cfg.vocab_size;
    const int mq = QW_NUM_QSA_LAYERS;

    uint16_t *last_res_hc_slots[QW_BATCH_MAX];
    uint16_t *mtp_tail_slots[QW_BATCH_MAX];
    int32_t *mtp_tp3_slots[QW_BATCH_MAX];
    for (int s_i = 0; s_i < QW_BATCH_MAX; s_i++) {
        last_res_hc_slots[s_i] = e->seq[s_i].last_res_hc;
        mtp_tail_slots[s_i] = e->seq[s_i].qsa_tail[mq];
        mtp_tp3_slots[s_i] = e->seq[s_i].d_qsa_tail_pos3d + (size_t)mq * 3u;
    }

    if (cudaStreamSynchronize(st) != cudaSuccess) return -1;
    e->h2d_pending = 0;

    cudaGraph_t g = NULL;
    if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return -1;

    int rc = 0;
    if (cudaMemcpyAsync(e->batch.d_embed, e->batch.h_embed,
                        (size_t)B_d * 2048u * sizeof(uint16_t), cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(e->batch.d_desc, e->batch.h_desc,
                        sizeof(qw_batch_step_desc), cudaMemcpyHostToDevice, st) != cudaSuccess ||
        qw_batch_gather_res_hc(last_res_hc_slots, e->batch.d_desc, e->batch.d_prev_res_hc, B_d, st) != cudaSuccess ||
        qw_mtp_prep_input_i8_fast(
            e->batch.d_embed, e->batch.d_prev_res_hc,
            m->pre_fc_norm_embed, m->pre_fc_norm_hidden,
            m->fc_embedding_i8.q, m->fc_embedding_i8.scale,
            m->fc_hidden_i8.q, m->fc_hidden_i8.scale,
            s->res_hc, s->ple_emb, s->ple_key, s->ple_val,
            B_d, eps, st) != cudaSuccess ||
        qw_batch_hc_mix_i8(
            s->res_hc, mlw->attn_hc.hc_norm,
            mlw->attn_hc.mix_down_i8.q, mlw->attn_hc.mix_down_i8.scale,
            mlw->attn_hc.mix_up_i8.q, mlw->attn_hc.mix_up_i8.scale,
            mlw->attn_hc.block_inject_i8.q, mlw->attn_hc.block_inject_i8.scale,
            s->cur, s->inject, s->hc_xn, s->hc_lo, B_d, eps, st) != cudaSuccess ||
        qw_batch_gemv4_i8(
            mlw->qsa.q_proj_i8.q, mlw->qsa.q_proj_i8.scale, s->qg, 8192,
            mlw->qsa.k_proj_i8.q, mlw->qsa.k_proj_i8.scale, s->k_raw, 512,
            mlw->qsa.v_proj_i8.q, mlw->qsa.v_proj_i8.scale, s->v_raw, 512,
            mlw->qsa.idx_qk_proj_i8.q, mlw->qsa.idx_qk_proj_i8.scale, s->idx_qk, 640,
            s->cur, B_d, 2048, st) != cudaSuccess ||
        qw_batch_qsa_prep_all_i8(
            s->qg, s->k_raw, s->v_raw, s->idx_qk,
            mlw->qsa.q_norm, mlw->qsa.k_norm, mlw->qsa.idx_q_norm, mlw->qsa.idx_k_norm,
            e->batch.d_desc, 0, e->kv_i8.hot_blocks, eps, m->rope_theta,
            s->q, s->gate,
            e->kv_i8.vram_kv[mq], e->kv_i8.host_kv_dev[mq], e->kv_i8.vram_slot[mq],
            s->iq, mtp_tail_slots, mtp_tp3_slots,
            e->kv_i8.pooled_k_q[mq], e->kv_i8.pooled_k_s[mq],
            B_d, st) != cudaSuccess ||
        qw_batch_qsa_indexer_score_and_topk_i8(
            s->iq, e->kv_i8.pooled_k_q[mq], e->kv_i8.pooled_k_s[mq],
            e->batch.d_desc, e->max_blocks, s->idx_scores,
            e->kv_i8.idx_hist_batch, e->kv_i8.idx_meta,
            e->kv_i8.idx_eq_blk, e->kv_i8.idx_eq_key,
            s->topk_idx, B_d, st) != cudaSuccess ||
        qw_qsa_attn_step_i8_batch_tiered(
            s->q, s->gate,
            e->kv_i8.vram_kv[mq], e->kv_i8.host_kv_dev[mq], e->kv_i8.vram_slot[mq],
            s->topk_idx,
            e->kv_i8.cold_seen, e->kv_i8.cold_map, e->kv_i8.cold_list, e->kv_i8.cold_cnt, e->kv_i8.cold_stage,
            s->qsa_m_part, s->qsa_l_part, s->qsa_o_part,
            s->attn_gated, B_d, st) != cudaSuccess ||
        qw_batch_gemv_i8(
            mlw->qsa.o_proj_i8.q, mlw->qsa.o_proj_i8.scale, s->attn_gated,
            s->branch_out, B_d, 2048, 4096, st) != cudaSuccess ||
        qw_batch_hc_norm_scatter(
            s->res_hc, s->branch_out, s->inject, mlw->mlp_hc.hc_norm, s->hc_xn, B_d, 1, eps, st) != cudaSuccess ||
        qw_batch_hc_mix_from_xn_i8(
            s->hc_xn,
            mlw->mlp_hc.mix_down_i8.q, mlw->mlp_hc.mix_down_i8.scale,
            mlw->mlp_hc.mix_up_i8.q, mlw->mlp_hc.mix_up_i8.scale,
            mlw->mlp_hc.block_inject_i8.q, mlw->mlp_hc.block_inject_i8.scale,
            s->cur, s->inject, s->hc_lo, B_d, st) != cudaSuccess ||
        qw_batch_moe_router_and_shared_gate_up_i8(
            s->cur,
            mlw->moe.router_gate_i8.q, mlw->moe.router_gate_i8.scale,
            mlw->moe.shared_gate_i8.q, mlw->moe.shared_gate_i8.scale,
            mlw->moe.shared_up_i8.q, mlw->moe.shared_up_i8.scale,
            mlw->moe.shared_gate_inp_i8.q, mlw->moe.shared_gate_inp_i8.scale,
            s->router_logits, s->sh_gate, s->sh_scalar, B_d, st) != cudaSuccess ||
        qw_batch_moe_topk_and_gate_up_nvfp4(
            s->cur, s->router_logits,
            mlw->moe.gate_up.qdata, mlw->moe.gate_up.scales, mlw->moe.gate_up.tensor_scale,
            s->top_idx, s->top_w, s->exp_act, B_d, st) != cudaSuccess ||
        qw_batch_moe_down_shared_i8_combine(
            s->exp_act, s->top_idx, s->top_w,
            mlw->moe.down.qdata, mlw->moe.down.scales, mlw->moe.down.tensor_scale,
            s->sh_gate, mlw->moe.shared_down_i8.q, mlw->moe.shared_down_i8.scale,
            s->sh_scalar, s->branch_out, B_d, st) != cudaSuccess ||
        qw_batch_hc_norm_scatter(
            s->res_hc, s->branch_out, s->inject, m->final_hc.hc_norm, s->hc_xn, B_d, 1, eps, st) != cudaSuccess ||
        qw_batch_hc_mix_from_xn_i8(
            s->hc_xn,
            m->final_hc.mix_down_i8.q, m->final_hc.mix_down_i8.scale,
            m->final_hc.mix_up_i8.q, m->final_hc.mix_up_i8.scale,
            NULL, NULL, s->cur, NULL, s->hc_lo, B_d, st) != cudaSuccess ||
        (m->has_draft_lmhead
            ? qw_batch_gemv_nvfp4_shortlist_to_f32(
                  m->lm_head_draft.qdata, m->lm_head_draft.scales, m->lm_head_draft.tensor_scale,
                  s->cur, e->mtp.verify_logits, (size_t)V, B_d,
                  e->mtp.shortlist_v, e->mtp.shortlist_tail_start, V, 2048, st)
            : qw_batch_gemv_i8_shortlist_to_f32(
                  w->lm_head_i8.q, w->lm_head_i8.scale,
                  s->cur, e->mtp.verify_logits, (size_t)V, B_d,
                  e->mtp.shortlist_v, e->mtp.shortlist_tail_start, V, 2048, st)) != cudaSuccess) {
        rc = -1;
    }

    if (cudaStreamEndCapture(st, &g) != cudaSuccess || rc != 0 || !g) {
        if (g) cudaGraphDestroy(g);
        return -1;
    }
    if (cudaGraphInstantiate(&e->batch.mtp_draft_graph[B_d], g, 0) != cudaSuccess) {
        cudaGraphDestroy(g);
        e->batch.mtp_draft_graph[B_d] = NULL;
        return -1;
    }
    cudaGraphDestroy(g);
    return 0;
}

static int enqueue_batch_spec_layer_fast(
    qw_engine *e,
    int l,
    int gdn_i,
    int qsa_i,
    int M,
    cudaStream_t st
) {
    const qw_weights *w = e->w;
    const qw_layer_weights *lw = &w->layers[l];
    qw_scratch *s = &e->sc;
    const float eps = w->cfg.rms_norm_eps;
    const float theta = w->cfg.rope_theta;
    const qw_batch_spec_desc *d_desc = qw_eng_batch_spec_desc_dev(e);

    if (qw_hc_mix_from_xn_i8_batch_fast(
            s->hc_xn,
            lw->attn_hc.mix_down_i8.q, lw->attn_hc.mix_down_i8.scale,
            lw->attn_hc.mix_up_i8.q, lw->attn_hc.mix_up_i8.scale,
            lw->attn_hc.block_inject_i8.q, lw->attn_hc.block_inject_i8.scale,
            s->cur, s->inject, s->hc_lo, M, st) != cudaSuccess) {
        return -1;
    }

    if (!lw->is_qsa) {
        uint16_t *gdn_conv_slots[QW_BATCH_MAX];
        float *gdn_state_slots[QW_BATCH_MAX];
        for (int s_i = 0; s_i < QW_BATCH_MAX; s_i++) {
            gdn_conv_slots[s_i] = e->seq[s_i].gdn_conv_states[gdn_i];
            gdn_state_slots[s_i] = e->seq[s_i].gdn_states[gdn_i];
        }
        uint16_t *sp_in = e->mtp.spec_gdn_qkv_in + (size_t)gdn_i * (size_t)QW_BATCH_MAX * 8192u;
        uint16_t *sp_cv = e->mtp.spec_gdn_qkv_conv + (size_t)gdn_i * (size_t)QW_BATCH_MAX * 8192u;
        uint16_t *sp_a  = e->mtp.spec_gdn_a + (size_t)gdn_i * (size_t)QW_BATCH_MAX * 32u;
        uint16_t *sp_b  = e->mtp.spec_gdn_b + (size_t)gdn_i * (size_t)QW_BATCH_MAX * 32u;
        if (qw_gemv4_i8_batch_fast(
                lw->gdn.in_proj_qkv_i8.q, lw->gdn.in_proj_qkv_i8.scale, s->qkv, 8192,
                lw->gdn.in_proj_z_i8.q, lw->gdn.in_proj_z_i8.scale, s->z, 4096,
                lw->gdn.in_proj_b_i8.q, lw->gdn.in_proj_b_i8.scale, s->b, 32,
                lw->gdn.in_proj_a_i8.q, lw->gdn.in_proj_a_i8.scale, s->a, 32,
                s->cur, M, 2048, st) != cudaSuccess ||
            qw_batch_spec_gdn_conv1d_step(
                s->qkv, lw->gdn.conv1d, gdn_conv_slots, d_desc, s->qkv_conv, sp_in, st) != cudaSuccess ||
            qw_batch_spec_gdn_recurrent_step(
                s->qkv_conv, s->b, s->a, lw->gdn.a_log, lw->gdn.dt_bias,
                gdn_state_slots, d_desc, s->gdn_core, sp_cv, sp_a, sp_b, st) != cudaSuccess ||
            qw_gdn_rmsnorm_gated_d128_batch_fast(
                s->gdn_core, s->z, lw->gdn.norm, s->gdn_normed, M, eps, st) != cudaSuccess ||
            qw_gemv_i8_batch_fast(
                lw->gdn.out_proj_i8.q, lw->gdn.out_proj_i8.scale, s->gdn_normed,
                s->branch_out, M, 2048, 4096, st) != cudaSuccess) {
            return -1;
        }
    } else {
        uint16_t *tail_slots[QW_BATCH_MAX];
        int32_t *tp3_slots[QW_BATCH_MAX];
        for (int s_i = 0; s_i < QW_BATCH_MAX; s_i++) {
            tail_slots[s_i] = e->seq[s_i].qsa_tail[qsa_i];
            tp3_slots[s_i] = e->seq[s_i].d_qsa_tail_pos3d + (size_t)qsa_i * 3u;
        }
        uint16_t *tail_bak = qw_eng_batch_spec_qsa_tail_bak_dev(e)
                           + (size_t)qsa_i * (size_t)QW_BATCH_MAX * (4u * 128u);
        int32_t *tp3_bak   = qw_eng_batch_spec_qsa_tp3_bak_dev(e)
                           + (size_t)qsa_i * (size_t)QW_BATCH_MAX * 3u;
        if (qw_gemv4_i8_batch_fast(
                lw->qsa.q_proj_i8.q, lw->qsa.q_proj_i8.scale, s->qg, 8192,
                lw->qsa.k_proj_i8.q, lw->qsa.k_proj_i8.scale, s->k_raw, 512,
                lw->qsa.v_proj_i8.q, lw->qsa.v_proj_i8.scale, s->v_raw, 512,
                lw->qsa.idx_qk_proj_i8.q, lw->qsa.idx_qk_proj_i8.scale, s->idx_qk, 640,
                s->cur, M, 2048, st) != cudaSuccess ||
            qw_batch_spec_qsa_prep_all_i8(
                s->qg, s->k_raw, s->v_raw, s->idx_qk,
                lw->qsa.q_norm, lw->qsa.k_norm, lw->qsa.idx_q_norm, lw->qsa.idx_k_norm,
                d_desc, 0, e->kv_i8.hot_blocks, eps, theta,
                s->q, s->gate,
                e->kv_i8.vram_kv[qsa_i], e->kv_i8.host_kv_dev[qsa_i], e->kv_i8.vram_slot[qsa_i],
                s->iq, tail_slots, tp3_slots, tail_bak, tp3_bak,
                e->kv_i8.pooled_k_q[qsa_i], e->kv_i8.pooled_k_s[qsa_i], st) != cudaSuccess ||
            qw_batch_spec_qsa_indexer_score_and_topk_i8(
                s->iq, e->kv_i8.pooled_k_q[qsa_i], e->kv_i8.pooled_k_s[qsa_i],
                d_desc, e->max_blocks, s->idx_scores,
                e->kv_i8.idx_hist_batch, e->kv_i8.idx_meta,
                e->kv_i8.idx_eq_blk, e->kv_i8.idx_eq_key,
                s->topk_idx, M, st) != cudaSuccess ||
            qw_qsa_attn_step_i8_batch_tiered(
                s->q, s->gate,
                e->kv_i8.vram_kv[qsa_i], e->kv_i8.host_kv_dev[qsa_i], e->kv_i8.vram_slot[qsa_i],
                s->topk_idx,
                e->kv_i8.cold_seen, e->kv_i8.cold_map, e->kv_i8.cold_list, e->kv_i8.cold_cnt, e->kv_i8.cold_stage,
                s->qsa_m_part, s->qsa_l_part, s->qsa_o_part,
                s->attn_gated, M, st) != cudaSuccess ||
            qw_gemv_i8_batch_fast(
                lw->qsa.o_proj_i8.q, lw->qsa.o_proj_i8.scale, s->attn_gated,
                s->branch_out, M, 2048, 4096, st) != cudaSuccess) {
            return -1;
        }
    }

    if (qw_hc_norm_scatter_batch_fast(
            s->res_hc, s->branch_out, s->inject, lw->mlp_hc.hc_norm, s->hc_xn, M, 1, eps, st) != cudaSuccess ||
        qw_hc_mix_from_xn_i8_batch_fast(
            s->hc_xn,
            lw->mlp_hc.mix_down_i8.q, lw->mlp_hc.mix_down_i8.scale,
            lw->mlp_hc.mix_up_i8.q, lw->mlp_hc.mix_up_i8.scale,
            lw->mlp_hc.block_inject_i8.q, lw->mlp_hc.block_inject_i8.scale,
            s->cur, s->inject, s->hc_lo, M, st) != cudaSuccess ||
        qw_moe_router_and_shared_gate_up_i8_batch_fast(
            s->cur,
            lw->moe.router_gate_i8.q, lw->moe.router_gate_i8.scale,
            lw->moe.shared_gate_i8.q, lw->moe.shared_gate_i8.scale,
            lw->moe.shared_up_i8.q, lw->moe.shared_up_i8.scale,
            lw->moe.shared_gate_inp_i8.q, lw->moe.shared_gate_inp_i8.scale,
            s->router_logits, s->sh_gate, s->sh_scalar, M, st) != cudaSuccess ||
        qw_moe_topk_and_gate_up_nvfp4_batch_fast(
            s->cur, s->router_logits,
            lw->moe.gate_up.qdata, lw->moe.gate_up.scales, lw->moe.gate_up.tensor_scale,
            s->top_idx, s->top_w, s->exp_act, M, st) != cudaSuccess) {
        return -1;
    }

    if (l + 1 == w->cfg.ple_layer_idx) {
        if (qw_moe_down_shared_i8_combine_hc_scatter_batch_fast(
                s->exp_act, s->top_idx, s->top_w,
                lw->moe.down.qdata, lw->moe.down.scales, lw->moe.down.tensor_scale,
                s->sh_gate, lw->moe.shared_down_i8.q, lw->moe.shared_down_i8.scale,
                s->sh_scalar, s->res_hc, s->inject, M, st) != cudaSuccess) {
            return -1;
        }
    } else {
        const uint16_t *next_norm = (l + 1 < QW_MAX_LAYERS)
            ? w->layers[l + 1].attn_hc.hc_norm
            : w->final_hc.hc_norm;
        if (qw_moe_down_shared_i8_combine_batch_fast(
                s->exp_act, s->top_idx, s->top_w,
                lw->moe.down.qdata, lw->moe.down.scales, lw->moe.down.tensor_scale,
                s->sh_gate, lw->moe.shared_down_i8.q, lw->moe.shared_down_i8.scale,
                s->sh_scalar, s->branch_out, M, st) != cudaSuccess ||
            qw_hc_norm_scatter_batch_fast(
                s->res_hc, s->branch_out, s->inject, next_norm, s->hc_xn, M, 1, eps, st) != cudaSuccess) {
            return -1;
        }
    }
    return 0;
}

/* Capture split L0 / L1..39 batched speculative trunk verify CUDA graphs for M in [1..8]. */
int qw_eng_capture_batch_spec_verify_graph(qw_engine *e, int M) {
    if (!e || !e->mtp.enabled || M < 1 || M > QW_MTP_MAX_VERIFY || e->max_batch <= 1) return -1;
    if (e->batch.spec_graph_l0[M] && e->batch.spec_graph_l1_39[M]) return 0;

    const qw_weights *w = e->w;
    qw_scratch *s = &e->sc;
    cudaStream_t st = e->stream;
    const float eps = w->cfg.rms_norm_eps;
    const int V = w->cfg.vocab_size;
    qw_batch_spec_desc *d_desc = qw_eng_batch_spec_desc_dev(e);

    if (w->cfg.ple_layer_idx != 1 || w->layers[0].is_qsa) return -1;
    if (cudaStreamSynchronize(st) != cudaSuccess) return -1;
    e->h2d_pending = 0;

    uint16_t *ple_conv_slots[QW_BATCH_MAX];
    for (int s_i = 0; s_i < QW_BATCH_MAX; s_i++) {
        ple_conv_slots[s_i] = e->seq[s_i].ple_conv_state;
    }

    /* Split Graph 1 (L0): embed + spec_desc H2D -> L0 so host PLE gather overlaps behind GPU L0! */
    cudaGraph_t g0 = NULL;
    if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return -1;
    int rc0 = 0;
    if (cudaMemcpyAsync(e->mtp.d_embed_batch, e->mtp.h_embed_batch,
                        (size_t)M * 2048u * sizeof(uint16_t), cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(d_desc, e->batch.h_spec_desc,
                        sizeof(qw_batch_spec_desc), cudaMemcpyHostToDevice, st) != cudaSuccess ||
        qw_embed_repeat_hc_batch_fast(e->mtp.d_embed_batch, s->res_hc, M, st) != cudaSuccess ||
        qw_hc_norm_scatter_batch_fast(
            s->res_hc, NULL, NULL, w->layers[0].attn_hc.hc_norm, s->hc_xn, M, 0, eps, st) != cudaSuccess ||
        enqueue_batch_spec_layer_fast(e, 0, 0, 0, M, st) != 0) {
        rc0 = -1;
    }
    if (cudaStreamEndCapture(st, &g0) != cudaSuccess || rc0 != 0 || !g0) {
        if (g0) cudaGraphDestroy(g0);
        return -1;
    }
    if (cudaGraphInstantiate(&e->batch.spec_graph_l0[M], g0, 0) != cudaSuccess) {
        cudaGraphDestroy(g0);
        e->batch.spec_graph_l0[M] = NULL;
        return -1;
    }
    cudaGraphDestroy(g0);

    /* Split Graph 2 (L1..39): ple_fp8 H2D -> L1 PLE -> L1..39 -> verify_res_hc -> final_hc -> lm_head. */
    cudaGraph_t g1 = NULL;
    if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        cudaGraphExecDestroy(e->batch.spec_graph_l0[M]);
        e->batch.spec_graph_l0[M] = NULL;
        return -1;
    }
    int rc1 = 0;
    if (cudaMemcpyAsync(s->ple_fp8, e->mtp.h_ple_batch,
                        (size_t)M * 2048u, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        qw_batch_spec_ple_step_i8(
            s->ple_fp8, s->res_hc,
            w->ple.key_proj_i8.q, w->ple.key_proj_i8.scale,
            w->ple.value_proj_i8.q, w->ple.value_proj_i8.scale,
            w->ple.norm_key, w->ple.norm_query, w->ple.norm_conv, w->ple.conv1d,
            ple_conv_slots, d_desc, e->mtp.spec_ple_norm_conv,
            s->ple_emb, s->ple_key, s->ple_query, s->ple_val, s->ple_gated, s->ple_norm_conv,
            M, eps, st) != cudaSuccess ||
        qw_hc_norm_scatter_batch_fast(
            s->res_hc, NULL, NULL, w->layers[1].attn_hc.hc_norm, s->hc_xn, M, 0, eps, st) != cudaSuccess) {
        rc1 = -1;
    }

    int gdn_i = 1;
    int qsa_i = 0;
    for (int l = 1; l < QW_MAX_LAYERS && rc1 == 0; l++) {
        if (enqueue_batch_spec_layer_fast(e, l, gdn_i, qsa_i, M, st) != 0) {
            rc1 = -1;
            break;
        }
        if (w->layers[l].is_qsa) qsa_i++;
        else gdn_i++;
    }

    if (rc1 == 0) {
        if (cudaMemcpyAsync(e->mtp.verify_res_hc, s->res_hc, (size_t)M * 8192u * sizeof(uint16_t),
                            cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
            qw_hc_mix_from_xn_i8_batch_fast(
                s->hc_xn,
                w->final_hc.mix_down_i8.q, w->final_hc.mix_down_i8.scale,
                w->final_hc.mix_up_i8.q, w->final_hc.mix_up_i8.scale,
                NULL, NULL, s->cur, NULL, s->hc_lo, M, st) != cudaSuccess ||
            qw_gemv_i8_to_f32_batch_fast(
                w->lm_head_i8.q, w->lm_head_i8.scale, s->cur, e->mtp.verify_logits,
                M, V, 2048, st) != cudaSuccess) {
            rc1 = -1;
        }
    }

    if (cudaStreamEndCapture(st, &g1) != cudaSuccess || rc1 != 0 || !g1) {
        if (g1) cudaGraphDestroy(g1);
        cudaGraphExecDestroy(e->batch.spec_graph_l0[M]);
        e->batch.spec_graph_l0[M] = NULL;
        return -1;
    }
    if (cudaGraphInstantiate(&e->batch.spec_graph_l1_39[M], g1, 0) != cudaSuccess) {
        cudaGraphDestroy(g1);
        cudaGraphExecDestroy(e->batch.spec_graph_l0[M]);
        e->batch.spec_graph_l0[M] = NULL;
        e->batch.spec_graph_l1_39[M] = NULL;
        return -1;
    }
    cudaGraphDestroy(g1);
    return 0;
}

/* Phase D: single batched MTP Layer-10 KV-only advance for all sequences needing 1 or 2 MTP tokens. */
int qw_eng_batch_spec_mtp_advance_kv(
    qw_engine *e,
    const qw_batch_spec_item *items,
    int n_items,
    const int *did_mtp_draft,
    const int *n_committed,
    const int32_t *draft,
    const int *seq_m0,
    cudaStream_t st
) {
    const qw_weights *w = e->w;
    const qw_mtp_weights *m = &w->mtp;
    const qw_layer_weights *mlw = &m->layer;
    qw_scratch *s = &e->sc;
    const int mq = QW_NUM_QSA_LAYERS;

    qw_batch_spec_desc *hd = e->batch.h_spec_desc;
    memset(hd, 0, sizeof(*hd));

    const uint16_t *prev_hc_ptrs[QW_BATCH_SPEC_MAX_M];
    for (int k = 0; k < QW_BATCH_SPEC_MAX_M; k++) prev_hc_ptrs[k] = NULL;

    int n_mtp_seqs = 0;
    int M_mtp = 0;

    for (int b = 0; b < n_items; b++) {
        int sid = items[b].seq_id;
        qw_batch_seq *sq = &e->seq[sid];
        int old_pos = sq->pos;
        if (old_pos <= 0) continue;
        if (!did_mtp_draft[b] && sq->mtp_kv_pos != old_pos - 1) continue;

        int nt_mtp = 0;
        int start_mtp_pos = 0;
        int32_t toks_mtp[2] = {-1, -1};
        const uint16_t *hc_mtp[2] = {NULL, NULL};

        if (did_mtp_draft[b]) {
            if (n_committed[b] == 2) {
                nt_mtp = 1;
                start_mtp_pos = old_pos;
                toks_mtp[0] = draft[b];
                hc_mtp[0] = e->mtp.verify_res_hc + (size_t)seq_m0[b] * 8192u;
            }
        } else {
            start_mtp_pos = old_pos - 1;
            toks_mtp[0] = items[b].token;
            hc_mtp[0] = sq->last_res_hc;
            if (n_committed[b] == 2) {
                nt_mtp = 2;
                toks_mtp[1] = draft[b];
                hc_mtp[1] = e->mtp.verify_res_hc + (size_t)seq_m0[b] * 8192u;
            } else {
                nt_mtp = 1;
            }
        }
        if (nt_mtp == 0) continue;

        hd->seq_slot[n_mtp_seqs] = sid;
        hd->seq_m0[n_mtp_seqs] = M_mtp;
        hd->seq_n_toks[n_mtp_seqs] = nt_mtp;
        hd->seq_pos[n_mtp_seqs] = start_mtp_pos;
        hd->seq_rope_delta[n_mtp_seqs] = sq->rope_delta + 1; /* exact MTP rope_offset = 1 */
        hd->seq_blk_table[n_mtp_seqs] = e->kv_i8.blk_tables_dev[sid];
        for (int step = 0; step < nt_mtp; step++) {
            int row = M_mtp + step;
            memcpy(e->mtp.h_embed_batch + (size_t)row * 2048u,
                   w->host_embed_tokens + (size_t)toks_mtp[step] * 2048u,
                   2048u * sizeof(uint16_t));
            prev_hc_ptrs[row] = hc_mtp[step];
            hd->tok_seq_slot[row] = sid;
            hd->tok_pos[row] = start_mtp_pos + step;
            hd->tok_rope_delta[row] = sq->rope_delta + 1;
            hd->tok_blk_table[row] = e->kv_i8.blk_tables_dev[sid];
        }
        M_mtp += nt_mtp;
        n_mtp_seqs++;
    }

    if (M_mtp == 0) return 0;

    hd->n_seqs = n_mtp_seqs;
    hd->M = M_mtp;
    qw_batch_spec_desc *d_desc = qw_eng_batch_spec_desc_dev(e);

    uint16_t *mtp_tail_slots[QW_BATCH_MAX];
    int32_t *mtp_tp3_slots[QW_BATCH_MAX];
    for (int s_i = 0; s_i < QW_BATCH_MAX; s_i++) {
        mtp_tail_slots[s_i] = e->seq[s_i].qsa_tail[mq];
        mtp_tp3_slots[s_i] = e->seq[s_i].d_qsa_tail_pos3d + (size_t)mq * 3u;
    }

    if (cudaMemcpyAsync(e->mtp.d_embed_batch, e->mtp.h_embed_batch,
                        (size_t)M_mtp * 2048u * sizeof(uint16_t), cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(d_desc, hd, sizeof(qw_batch_spec_desc), cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaEventRecord(e->h2d_done, st) != cudaSuccess) {
        return -1;
    }
    e->h2d_pending = 1;

    if (qw_batch_spec_gather_mtp_prev_hc(prev_hc_ptrs, s->hc_xn, M_mtp, st) != cudaSuccess ||
        qw_mtp_prep_input_i8_fast(
            e->mtp.d_embed_batch, s->hc_xn,
            m->pre_fc_norm_embed, m->pre_fc_norm_hidden,
            m->fc_embedding_i8.q, m->fc_embedding_i8.scale,
            m->fc_hidden_i8.q, m->fc_hidden_i8.scale,
            s->res_hc, s->ple_emb, s->ple_key, s->ple_val,
            M_mtp, w->cfg.rms_norm_eps, st) != cudaSuccess ||
        qw_hc_mix_i8_batch_fast(
            s->res_hc, mlw->attn_hc.hc_norm,
            mlw->attn_hc.mix_down_i8.q, mlw->attn_hc.mix_down_i8.scale,
            mlw->attn_hc.mix_up_i8.q, mlw->attn_hc.mix_up_i8.scale,
            mlw->attn_hc.block_inject_i8.q, mlw->attn_hc.block_inject_i8.scale,
            s->cur, s->inject, s->hc_xn, s->hc_lo, M_mtp, w->cfg.rms_norm_eps, st) != cudaSuccess ||
        qw_gemv4_i8_batch_fast(
            mlw->qsa.k_proj_i8.q, mlw->qsa.k_proj_i8.scale, s->k_raw, 512,
            mlw->qsa.v_proj_i8.q, mlw->qsa.v_proj_i8.scale, s->v_raw, 512,
            mlw->qsa.idx_qk_proj_i8.q, mlw->qsa.idx_qk_proj_i8.scale, s->idx_qk, 640,
            NULL, NULL, NULL, 0,
            s->cur, M_mtp, 2048, st) != cudaSuccess ||
        qw_batch_spec_qsa_prep_all_i8(
            NULL, s->k_raw, s->v_raw, s->idx_qk,
            NULL, mlw->qsa.k_norm, NULL, mlw->qsa.idx_k_norm,
            d_desc, 1, e->kv_i8.hot_blocks, w->cfg.rms_norm_eps, m->rope_theta,
            NULL, NULL,
            e->kv_i8.vram_kv[mq], e->kv_i8.host_kv_dev[mq], e->kv_i8.vram_slot[mq],
            NULL, mtp_tail_slots, mtp_tp3_slots, NULL, NULL,
            e->kv_i8.pooled_k_q[mq], e->kv_i8.pooled_k_s[mq], st) != cudaSuccess) {
        return -1;
    }
    return 0;
}
