#include "engine_internal.h"
#include "kernels/dense_i8.h"
#include "kernels/gdn_fast.h"
#include "kernels/gemm_tc.h"
#include "kernels/gemv_fast.h"
#include "kernels/hc_fast.h"
#include "kernels/moe_fast.h"
#include "kernels/ple_fast.h"
#include "kernels/prefill_ops.h"
#include "kernels/qsa_i8.h"
#include "kernels/qsa_prefill.h"

#include <string.h>

int qw_eng_mtp_alloc(qw_engine *e) {
    size_t v = (size_t)e->w->cfg.vocab_size;
    size_t max_ext = (size_t)(QW_MTP_MAX_VERIFY - 1);
    size_t mh_bytes = 0;
    qw_eng_pool_take(NULL, &mh_bytes, (size_t)QW_MTP_MAX_VERIFY * 2048u * 2u);
    qw_eng_pool_take(NULL, &mh_bytes, (size_t)QW_MTP_MAX_VERIFY * 2048u);
    qw_eng_pool_take(NULL, &mh_bytes, (size_t)QW_MTP_MAX_VERIFY * sizeof(int));
    qw_eng_pool_take(NULL, &mh_bytes, sizeof(int));
    mh_bytes = qw_eng_align256_sz(mh_bytes);

    size_t md_bytes = 0;
    qw_eng_pool_take(NULL, &md_bytes, (size_t)QW_MTP_MAX_VERIFY * 2048u * 2u);
    qw_eng_pool_take(NULL, &md_bytes, 2048u * 2u);
    qw_eng_pool_take(NULL, &md_bytes, (size_t)QW_MTP_MAX_VERIFY * sizeof(int));
    qw_eng_pool_take(NULL, &md_bytes, sizeof(int));
    qw_eng_pool_take(NULL, &md_bytes, 8192u * 2u);
    qw_eng_pool_take(NULL, &md_bytes, 8192u * 2u);
    qw_eng_pool_take(NULL, &md_bytes, 8192u * 2u);
    qw_eng_pool_take(NULL, &md_bytes, (size_t)QW_MTP_MAX_VERIFY * 8192u * 2u);
    qw_eng_pool_take(NULL, &md_bytes, (size_t)QW_MTP_MAX_VERIFY * v * sizeof(float));
    qw_eng_pool_take(NULL, &md_bytes, v * sizeof(float));
    qw_eng_pool_take(NULL, &md_bytes, (size_t)QW_MTP_MAX_SELF_DRAFT * v * sizeof(float));
    qw_eng_pool_take(NULL, &md_bytes, v * sizeof(float));
    qw_eng_pool_take(NULL, &md_bytes, (size_t)QW_NUM_GDN_LAYERS * max_ext * 8192u * 2u);
    qw_eng_pool_take(NULL, &md_bytes, (size_t)QW_NUM_GDN_LAYERS * max_ext * 8192u * 2u);
    qw_eng_pool_take(NULL, &md_bytes, (size_t)QW_NUM_GDN_LAYERS * max_ext * 32u * 2u);
    qw_eng_pool_take(NULL, &md_bytes, (size_t)QW_NUM_GDN_LAYERS * max_ext * 32u * 2u);
    qw_eng_pool_take(NULL, &md_bytes, max_ext * 8192u * 2u);
    qw_eng_pool_take(NULL, &md_bytes, (size_t)QW_KV_MAX_QSA_LAYERS * 4u * 128u * 2u);
    qw_eng_pool_take(NULL, &md_bytes, (size_t)QW_KV_MAX_QSA_LAYERS * (size_t)QW_MTP_MAX_VERIFY * 128u * 2u);
    qw_eng_pool_take(NULL, &md_bytes, (size_t)QW_KV_MAX_QSA_LAYERS * 3u * sizeof(int32_t));
    qw_eng_pool_take(NULL, &md_bytes, (size_t)QW_NUM_GDN_LAYERS * 32u * 128u * 128u * sizeof(float));
    qw_eng_pool_take(NULL, &md_bytes, (size_t)QW_NUM_GDN_LAYERS * 8192u * 3u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &md_bytes, 2u * (size_t)QW_NUM_GDN_LAYERS * sizeof(float *));
    qw_eng_pool_take(NULL, &md_bytes, 2u * (size_t)QW_NUM_GDN_LAYERS * sizeof(uint16_t *));
    qw_eng_pool_take(NULL, &md_bytes, (size_t)QW_NUM_GDN_LAYERS * sizeof(const uint16_t *));
    qw_eng_pool_take(NULL, &md_bytes, (size_t)QW_NUM_GDN_LAYERS * sizeof(const uint16_t *));
    qw_eng_pool_take(NULL, &md_bytes, (size_t)QW_KV_MAX_QSA_LAYERS * sizeof(uint16_t *));
    qw_eng_pool_take(NULL, &md_bytes, v);
    md_bytes = qw_eng_align256_sz(md_bytes);

    if (cudaHostAlloc((void **)&e->mtp.h_slab, mh_bytes, cudaHostAllocDefault) != cudaSuccess ||
        qw_eng_alloc_dev((void **)&e->mtp.slab, md_bytes) != 0) {
        return -1;
    }
    size_t mho = 0;
    e->mtp.h_embed_batch = (uint16_t *)qw_eng_pool_take(e->mtp.h_slab, &mho, (size_t)QW_MTP_MAX_VERIFY * 2048u * 2u);
    e->mtp.h_ple_batch   = (uint8_t *)qw_eng_pool_take(e->mtp.h_slab, &mho, (size_t)QW_MTP_MAX_VERIFY * 2048u);
    e->mtp.h_pos_vec     = (int *)qw_eng_pool_take(e->mtp.h_slab, &mho, (size_t)QW_MTP_MAX_VERIFY * sizeof(int));
    e->mtp.h_mtp_pos     = (int *)qw_eng_pool_take(e->mtp.h_slab, &mho, sizeof(int));

    size_t mdo = 0;
    e->mtp.d_embed_batch      = (uint16_t *)qw_eng_pool_take(e->mtp.slab, &mdo, (size_t)QW_MTP_MAX_VERIFY * 2048u * 2u);
    e->mtp.d_mtp_embed        = (uint16_t *)qw_eng_pool_take(e->mtp.slab, &mdo, 2048u * 2u);
    e->mtp.d_pos_vec          = (int *)qw_eng_pool_take(e->mtp.slab, &mdo, (size_t)QW_MTP_MAX_VERIFY * sizeof(int));
    e->mtp.d_mtp_pos          = (int *)qw_eng_pool_take(e->mtp.slab, &mdo, sizeof(int));
    e->mtp.last_res_hc        = (uint16_t *)qw_eng_pool_take(e->mtp.slab, &mdo, 8192u * 2u);
    e->mtp.draft_in_hc        = (uint16_t *)qw_eng_pool_take(e->mtp.slab, &mdo, 8192u * 2u);
    e->mtp.draft_out_hc       = (uint16_t *)qw_eng_pool_take(e->mtp.slab, &mdo, 8192u * 2u);
    e->mtp.verify_res_hc      = (uint16_t *)qw_eng_pool_take(e->mtp.slab, &mdo, (size_t)QW_MTP_MAX_VERIFY * 8192u * 2u);
    e->mtp.verify_logits      = (float *)qw_eng_pool_take(e->mtp.slab, &mdo, (size_t)QW_MTP_MAX_VERIFY * v * sizeof(float));
    e->mtp.draft_logits       = (float *)qw_eng_pool_take(e->mtp.slab, &mdo, v * sizeof(float));
    e->mtp.q_probs            = (float *)qw_eng_pool_take(e->mtp.slab, &mdo, (size_t)QW_MTP_MAX_SELF_DRAFT * v * sizeof(float));
    e->mtp.p_prob             = (float *)qw_eng_pool_take(e->mtp.slab, &mdo, v * sizeof(float));
    e->mtp.spec_gdn_qkv_in    = (uint16_t *)qw_eng_pool_take(e->mtp.slab, &mdo, (size_t)QW_NUM_GDN_LAYERS * max_ext * 8192u * 2u);
    e->mtp.spec_gdn_qkv_conv  = (uint16_t *)qw_eng_pool_take(e->mtp.slab, &mdo, (size_t)QW_NUM_GDN_LAYERS * max_ext * 8192u * 2u);
    e->mtp.spec_gdn_a         = (uint16_t *)qw_eng_pool_take(e->mtp.slab, &mdo, (size_t)QW_NUM_GDN_LAYERS * max_ext * 32u * 2u);
    e->mtp.spec_gdn_b         = (uint16_t *)qw_eng_pool_take(e->mtp.slab, &mdo, (size_t)QW_NUM_GDN_LAYERS * max_ext * 32u * 2u);
    e->mtp.spec_ple_norm_conv = (uint16_t *)qw_eng_pool_take(e->mtp.slab, &mdo, max_ext * 8192u * 2u);
    e->mtp.qsa_tail_bak       = (uint16_t *)qw_eng_pool_take(e->mtp.slab, &mdo, (size_t)QW_KV_MAX_QSA_LAYERS * 4u * 128u * 2u);
    e->mtp.qsa_idxk_bak       = (uint16_t *)qw_eng_pool_take(e->mtp.slab, &mdo, (size_t)QW_KV_MAX_QSA_LAYERS * (size_t)QW_MTP_MAX_VERIFY * 128u * 2u);
    e->mtp.qsa_tail_pos3d_bak = (int32_t *)qw_eng_pool_take(e->mtp.slab, &mdo, (size_t)QW_KV_MAX_QSA_LAYERS * 3u * sizeof(int32_t));
    float *gdn_alt_s_base     = (float *)qw_eng_pool_take(e->mtp.slab, &mdo, (size_t)QW_NUM_GDN_LAYERS * 32u * 128u * 128u * sizeof(float));
    uint16_t *gdn_alt_c_base  = (uint16_t *)qw_eng_pool_take(e->mtp.slab, &mdo, (size_t)QW_NUM_GDN_LAYERS * 8192u * 3u * sizeof(uint16_t));
    for (int i = 0; i < QW_NUM_GDN_LAYERS; i++) {
        e->mtp.gdn_states_alt[i] = gdn_alt_s_base + (size_t)i * (32u * 128u * 128u);
        e->mtp.gdn_conv_states_alt[i] = gdn_alt_c_base + (size_t)i * (8192u * 3u);
    }
    float **d_gsp_base        = (float **)qw_eng_pool_take(e->mtp.slab, &mdo, 2u * (size_t)QW_NUM_GDN_LAYERS * sizeof(float *));
    uint16_t **d_gcp_base     = (uint16_t **)qw_eng_pool_take(e->mtp.slab, &mdo, 2u * (size_t)QW_NUM_GDN_LAYERS * sizeof(uint16_t *));
    e->mtp.d_gdn_state_ptrs[0]= d_gsp_base;
    e->mtp.d_gdn_state_ptrs[1]= d_gsp_base + QW_NUM_GDN_LAYERS;
    e->mtp.d_gdn_conv_ptrs[0] = d_gcp_base;
    e->mtp.d_gdn_conv_ptrs[1] = d_gcp_base + QW_NUM_GDN_LAYERS;
    e->mtp.d_gdn_alog_ptrs    = (const uint16_t **)qw_eng_pool_take(e->mtp.slab, &mdo, (size_t)QW_NUM_GDN_LAYERS * sizeof(const uint16_t *));
    e->mtp.d_gdn_dt_ptrs      = (const uint16_t **)qw_eng_pool_take(e->mtp.slab, &mdo, (size_t)QW_NUM_GDN_LAYERS * sizeof(const uint16_t *));
    e->mtp.d_qsa_tail_ptrs    = (uint16_t **)qw_eng_pool_take(e->mtp.slab, &mdo, (size_t)QW_KV_MAX_QSA_LAYERS * sizeof(uint16_t *));
    e->mtp.d_temp_presence    = (uint8_t *)qw_eng_pool_take(e->mtp.slab, &mdo, v);

    const uint16_t *h_alog[QW_NUM_GDN_LAYERS];
    const uint16_t *h_dt[QW_NUM_GDN_LAYERS];
    int gi = 0;
    for (int l = 0; l < QW_MAX_LAYERS; l++) {
        if (!e->w->layers[l].is_qsa) {
            h_alog[gi] = e->w->layers[l].gdn.a_log;
            h_dt[gi] = e->w->layers[l].gdn.dt_bias;
            gi++;
        }
    }
    if (cudaMemcpy(e->mtp.d_gdn_state_ptrs[0], e->gdn_states, sizeof(e->gdn_states), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(e->mtp.d_gdn_state_ptrs[1], e->mtp.gdn_states_alt, sizeof(e->mtp.gdn_states_alt), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(e->mtp.d_gdn_conv_ptrs[0], e->gdn_conv_states, sizeof(e->gdn_conv_states), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(e->mtp.d_gdn_conv_ptrs[1], e->mtp.gdn_conv_states_alt, sizeof(e->mtp.gdn_conv_states_alt), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(e->mtp.d_gdn_alog_ptrs, h_alog, sizeof(h_alog), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(e->mtp.d_gdn_dt_ptrs, h_dt, sizeof(h_dt), cudaMemcpyHostToDevice) != cudaSuccess) {
        return -1;
    }
    return 0;
}

void qw_eng_mtp_free(qw_engine *e) {
    if (!e) return;
    if (e->mtp.mtp_draft_graph) cudaGraphExecDestroy(e->mtp.mtp_draft_graph);
    for (int bk = 0; bk < 2; bk++) {
        for (int b = 0; b <= QW_MTP_MAX_VERIFY; b++) {
            if (e->mtp.verify_graph_l0[bk][b]) cudaGraphExecDestroy(e->mtp.verify_graph_l0[bk][b]);
            if (e->mtp.verify_graph_l1_39[bk][b]) cudaGraphExecDestroy(e->mtp.verify_graph_l1_39[bk][b]);
        }
        for (int k = 0; k < QW_MTP_MAX_VERIFY; k++) {
            if (e->mtp.commit_graph[bk][k]) cudaGraphExecDestroy(e->mtp.commit_graph[bk][k]);
            if (e->mtp.commit_graph_full[bk][k]) cudaGraphExecDestroy(e->mtp.commit_graph_full[bk][k]);
        }
    }
    for (int k = 0; k < QW_MTP_MAX_VERIFY; k++) {
        if (e->mtp.commit_graph_flip[k]) cudaGraphExecDestroy(e->mtp.commit_graph_flip[k]);
        if (e->mtp.commit_graph_full_flip[k]) cudaGraphExecDestroy(e->mtp.commit_graph_full_flip[k]);
    }
    if (e->mtp.h_slab) cudaFreeHost(e->mtp.h_slab);
    cudaFree(e->mtp.slab);
}

int qw_eng_mtp_advance_kv_only_paged_ex(
    qw_engine *e,
    int seq_id,                      /* 0..max_batch-1 */
    int paged,                       /* 0 = legacy B=1 identity, 1 = paged blk_table[seq_id] */
    const int32_t *tokens,           /* optional if pinned_embeds != NULL */
    const uint16_t *pinned_embeds,   /* optional pinned [T, 2048] bf16 on host (zero-copy H2D!) */
    const uint16_t *prev_res_hc,     /* [T, 8192] bf16 on GPU */
    const int32_t *d_pos3d,          /* optional [T, 3] device M-RoPE positions */
    int mtp_start_pos,
    int T
) {
    if (!e->mtp.enabled || T <= 0) return 0;
    const qw_weights *w = e->w;
    const qw_mtp_weights *m = &w->mtp;
    const qw_layer_weights *mlw = &m->layer;
    qw_scratch *s = &e->sc;
    cudaStream_t st = e->stream;
    const float eps = w->cfg.rms_norm_eps;
    const float theta = m->rope_theta;
    const int qsa_i = QW_NUM_QSA_LAYERS; /* layer 10 */
    qw_batch_seq *sq = &e->seq[seq_id];
    uint16_t *tail_buf = paged ? sq->qsa_tail[qsa_i] : e->kv_i8.tail_buf[qsa_i];
    int32_t *d_tp3 = (paged ? sq->d_qsa_tail_pos3d : e->d_qsa_tail_pos3d) + (size_t)qsa_i * 3u;
    const int32_t *d_blk_table = paged ? e->kv_i8.blk_tables_dev[seq_id] : NULL;
    int seq_rope_delta = paged ? sq->rope_delta : e->rope_delta;

    uint16_t *d_emb = NULL;
    int use_small_unpaged = (!paged && T <= QW_MTP_MAX_VERIFY && d_pos3d == NULL && pinned_embeds == NULL);
    if (use_small_unpaged) {
        if (e->h2d_pending) {
            if (cudaEventSynchronize(e->h2d_done) != cudaSuccess) return -1;
            e->h2d_pending = 0;
        }
        for (int t = 0; t < T; t++) {
            const uint16_t *src = w->host_embed_tokens + (size_t)tokens[t] * 2048u;
            memcpy(e->mtp.h_embed_batch + (size_t)t * 2048u, src, 2048u * sizeof(uint16_t));
            e->mtp.h_pos_vec[t] = mtp_start_pos + t;
        }
        if (cudaMemcpyAsync(e->mtp.d_embed_batch, e->mtp.h_embed_batch,
                            (size_t)T * 2048u * sizeof(uint16_t), cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaMemcpyAsync(e->mtp.d_pos_vec, e->mtp.h_pos_vec,
                            (size_t)T * sizeof(int), cudaMemcpyHostToDevice, st) != cudaSuccess) {
            return -1;
        }
        d_emb = e->mtp.d_embed_batch;
    } else if (pinned_embeds != NULL) {
        /* Caller holds pinned_embeds valid until its staging slot's h2d event fires -> zero CPU copy & zero stall! */
        if (cudaMemcpyAsync(s->cur, pinned_embeds,
                            (size_t)T * 2048u * sizeof(uint16_t), cudaMemcpyHostToDevice, st) != cudaSuccess) {
            return -1;
        }
        d_emb = s->cur;
    } else {
        if (e->h2d_stage_pending[0]) {
            if (cudaEventSynchronize(e->h2d_stage_done[0]) != cudaSuccess) return -1;
            e->h2d_stage_pending[0] = 0;
        }
        if (e->h2d_pending) {
            if (cudaEventSynchronize(e->h2d_done) != cudaSuccess) return -1;
            e->h2d_pending = 0;
        }
        for (int t = 0; t < T; t++) {
            const uint16_t *src = w->host_embed_tokens + (size_t)tokens[t] * 2048u;
            memcpy(e->h_embed_hc + (size_t)t * 2048u, src, 2048u * sizeof(uint16_t));
        }
        if (cudaMemcpyAsync(s->cur, e->h_embed_hc,
                            (size_t)T * 2048u * sizeof(uint16_t), cudaMemcpyHostToDevice, st) != cudaSuccess) {
            return -1;
        }
        d_emb = s->cur;
    }

    /* 1. MtpLayerHC input fusion -> s->res_hc [T, 8192] */
    if (qw_mtp_prep_input_i8_fast(
            d_emb, prev_res_hc,
            m->pre_fc_norm_embed, m->pre_fc_norm_hidden,
            m->fc_embedding_i8.q, m->fc_embedding_i8.scale,
            m->fc_hidden_i8.q, m->fc_hidden_i8.scale,
            s->res_hc, s->ple_emb, s->ple_key, s->ple_val,
            T, eps, st) != cudaSuccess) {
        return -1;
    }

    /* 2. mtp.layers.0 attn_hc -> s->cur [T, 2048] + K/V/idx_qk -> update MTP KV & pool (rope_offset = 1!) */
    if (use_small_unpaged) {
        if (qw_hc_mix_i8_batch_fast(
                s->res_hc, mlw->attn_hc.hc_norm,
                mlw->attn_hc.mix_down_i8.q, mlw->attn_hc.mix_down_i8.scale,
                mlw->attn_hc.mix_up_i8.q, mlw->attn_hc.mix_up_i8.scale,
                mlw->attn_hc.block_inject_i8.q, mlw->attn_hc.block_inject_i8.scale,
                s->cur, s->inject, s->hc_xn, s->hc_lo, T, eps, st) != cudaSuccess ||
            qw_gemv4_i8_batch_fast(
                mlw->qsa.k_proj_i8.q, mlw->qsa.k_proj_i8.scale, s->k_raw, 512,
                mlw->qsa.v_proj_i8.q, mlw->qsa.v_proj_i8.scale, s->v_raw, 512,
                mlw->qsa.idx_qk_proj_i8.q, mlw->qsa.idx_qk_proj_i8.scale, s->idx_qk, 640,
                NULL, NULL, NULL, 0,
                s->cur, T, 2048, st) != cudaSuccess) {
            return -1;
        }
        if (qw_qsa_prep_all_i8_batch_fast(
                NULL, s->k_raw, s->v_raw, s->idx_qk,
                NULL, mlw->qsa.k_norm, NULL, mlw->qsa.idx_k_norm,
                e->mtp.d_pos_vec, e->d_rope_delta, 1, e->kv_i8.hot_blocks, eps, theta,
                NULL, NULL,
                e->kv_i8.vram_kv[qsa_i], e->kv_i8.host_kv_dev[qsa_i], e->kv_i8.vram_slot[qsa_i],
                NULL, tail_buf, d_tp3,
                e->kv_i8.pooled_k_q[qsa_i], e->kv_i8.pooled_k_s[qsa_i], T, st) != cudaSuccess) {
            return -1;
        }
    } else {
        int roff = 1 + seq_rope_delta;
        if (qw_hc_mix_chunk_i8_fast(
                s->res_hc, mlw->attn_hc.hc_norm,
                mlw->attn_hc.mix_down_i8.q, mlw->attn_hc.mix_down_i8.scale,
                mlw->attn_hc.mix_up_i8.q, mlw->attn_hc.mix_up_i8.scale,
                mlw->attn_hc.block_inject_i8.q, mlw->attn_hc.block_inject_i8.scale,
                s->cur, s->inject, s->hc_xn, s->hc_lo, s->hc_up, T, eps, st) != cudaSuccess ||
            qw_gemm_i8_tc(mlw->qsa.k_proj_i8.q, mlw->qsa.k_proj_i8.scale, s->cur, s->k_raw, T, 512, 2048, st) != cudaSuccess ||
            qw_gemm_i8_tc(mlw->qsa.v_proj_i8.q, mlw->qsa.v_proj_i8.scale, s->cur, s->v_raw, T, 512, 2048, st) != cudaSuccess ||
            qw_gemm_i8_tc(mlw->qsa.idx_qk_proj_i8.q, mlw->qsa.idx_qk_proj_i8.scale, s->cur, s->idx_qk, T, 640, 2048, st) != cudaSuccess) {
            return -1;
        }
        if (paged) {
            if (qw_qsa_pool_only_chunk_i8_paged_mrope(
                    s->idx_qk, mlw->qsa.idx_k_norm, mtp_start_pos, roff, d_pos3d, d_tp3, d_blk_table,
                    T, e->max_blocks, eps, theta,
                    tail_buf, e->kv_i8.pooled_k_q[qsa_i], e->kv_i8.pooled_k_s[qsa_i], st) != cudaSuccess ||
                qw_qsa_prep_kv_chunk_i8_paged_mrope(
                    NULL, s->k_raw, s->v_raw, NULL, mlw->qsa.k_norm,
                    mtp_start_pos, roff, d_pos3d, d_blk_table, T, e->kv_i8.hot_blocks, eps, theta,
                    NULL, NULL, e->kv_i8.vram_kv[qsa_i], e->kv_i8.host_kv_dev[qsa_i], e->kv_i8.vram_slot[qsa_i],
                    st) != cudaSuccess) {
                return -1;
            }
        } else {
            if (qw_qsa_pool_only_chunk_i8_fast_mrope(
                    s->idx_qk, mlw->qsa.idx_k_norm, mtp_start_pos, roff, d_pos3d, d_tp3,
                    T, e->max_blocks, eps, theta,
                    tail_buf, e->kv_i8.pooled_k_q[qsa_i], e->kv_i8.pooled_k_s[qsa_i], st) != cudaSuccess ||
                qw_qsa_prep_kv_chunk_i8_fast_mrope(
                    NULL, s->k_raw, s->v_raw, NULL, mlw->qsa.k_norm,
                    mtp_start_pos, roff, d_pos3d, T, e->kv_i8.hot_blocks, eps, theta,
                    NULL, NULL, e->kv_i8.vram_kv[qsa_i], e->kv_i8.host_kv_dev[qsa_i], e->kv_i8.vram_slot[qsa_i],
                    st) != cudaSuccess) {
                return -1;
            }
        }
    }

    if (pinned_embeds == NULL) {
        if (cudaEventRecord(e->h2d_done, st) != cudaSuccess) return -1;
        e->h2d_pending = 1;
    }
    if (!paged) {
        e->mtp.kv_pos = mtp_start_pos + T;
    } else {
        sq->mtp_kv_pos = mtp_start_pos + T;
        if (seq_id == 0) e->mtp.kv_pos = sq->mtp_kv_pos;
    }
    return 0;
}

int qw_eng_mtp_advance_kv_only(
    qw_engine *e,
    const int32_t *tokens,
    const uint16_t *prev_res_hc,
    int mtp_start_pos,
    int T
) {
    return qw_eng_mtp_advance_kv_only_paged_ex(e, 0, 0, tokens, NULL, prev_res_hc, NULL, mtp_start_pos, T);
}

int qw_eng_capture_mtp_draft_graph(qw_engine *e) {
    if (e->mtp.mtp_draft_graph) return 0;
    const qw_weights *w = e->w;
    const qw_mtp_weights *m = &w->mtp;
    const qw_layer_weights *mlw = &m->layer;
    qw_scratch *s = &e->sc;
    cudaStream_t st = e->stream;
    const float eps = w->cfg.rms_norm_eps;
    const float theta = m->rope_theta;
    const int qsa_i = QW_NUM_QSA_LAYERS;

    if (cudaStreamSynchronize(st) != cudaSuccess) return -1;
    e->h2d_pending = 0;

    cudaGraph_t g = NULL;
    if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return -1;

    int rc = 0;
    if (cudaMemcpyAsync(e->mtp.d_mtp_embed, e->h_embed_one, 2048u * sizeof(uint16_t),
                        cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(e->mtp.d_mtp_pos, e->mtp.h_mtp_pos, sizeof(int),
                        cudaMemcpyHostToDevice, st) != cudaSuccess ||
        qw_mtp_prep_input_i8_fast(
            e->mtp.d_mtp_embed, e->mtp.draft_in_hc,
            m->pre_fc_norm_embed, m->pre_fc_norm_hidden,
            m->fc_embedding_i8.q, m->fc_embedding_i8.scale,
            m->fc_hidden_i8.q, m->fc_hidden_i8.scale,
            s->res_hc, s->ple_emb, s->ple_key, s->ple_val,
            1, eps, st) != cudaSuccess ||
        qw_hc_mix_i8_fast(
            s->res_hc, mlw->attn_hc.hc_norm,
            mlw->attn_hc.mix_down_i8.q, mlw->attn_hc.mix_down_i8.scale,
            mlw->attn_hc.mix_up_i8.q, mlw->attn_hc.mix_up_i8.scale,
            mlw->attn_hc.block_inject_i8.q, mlw->attn_hc.block_inject_i8.scale,
            s->cur, s->inject, s->hc_xn, s->hc_lo, eps, st) != cudaSuccess ||
        qw_gemv4_i8_fast(
            mlw->qsa.q_proj_i8.q, mlw->qsa.q_proj_i8.scale, s->qg, 8192,
            mlw->qsa.k_proj_i8.q, mlw->qsa.k_proj_i8.scale, s->k_raw, 512,
            mlw->qsa.v_proj_i8.q, mlw->qsa.v_proj_i8.scale, s->v_raw, 512,
            mlw->qsa.idx_qk_proj_i8.q, mlw->qsa.idx_qk_proj_i8.scale, s->idx_qk, 640,
            s->cur, 2048, st) != cudaSuccess ||
        qw_qsa_prep_all_i8_fast_delta(
            s->qg, s->k_raw, s->v_raw, s->idx_qk,
            mlw->qsa.q_norm, mlw->qsa.k_norm, mlw->qsa.idx_q_norm, mlw->qsa.idx_k_norm,
            e->mtp.d_mtp_pos, e->d_rope_delta, 1, e->kv_i8.hot_blocks, eps, theta,
            s->q, s->gate,
            e->kv_i8.vram_kv[qsa_i], e->kv_i8.host_kv_dev[qsa_i], e->kv_i8.vram_slot[qsa_i],
            s->iq, e->kv_i8.tail_buf[qsa_i], e->d_qsa_tail_pos3d + (size_t)qsa_i * 3u,
            e->kv_i8.pooled_k_q[qsa_i], e->kv_i8.pooled_k_s[qsa_i],
            st) != cudaSuccess ||
        qw_qsa_indexer_score_and_topk_i8_fast(
            s->iq, e->kv_i8.pooled_k_q[qsa_i], e->kv_i8.pooled_k_s[qsa_i],
            e->mtp.d_mtp_pos, s->idx_scores,
            e->kv_i8.idx_hist11, e->kv_i8.idx_meta,
            e->kv_i8.idx_strict_blk, e->kv_i8.idx_eq_blk, e->kv_i8.idx_eq_key,
            s->topk_idx, st) != cudaSuccess ||
        qw_qsa_attn_step_i8_fast(
            s->q, s->gate,
            e->kv_i8.vram_kv[qsa_i], e->kv_i8.host_kv_dev[qsa_i], e->kv_i8.vram_slot[qsa_i],
            s->topk_idx, s->qsa_m_part, s->qsa_l_part, s->qsa_o_part,
            s->attn_gated, st) != cudaSuccess ||
        qw_gemv_i8_fast(
            mlw->qsa.o_proj_i8.q, mlw->qsa.o_proj_i8.scale, s->attn_gated,
            s->branch_out, 2048, 4096, st) != cudaSuccess ||
        qw_hc_scatter_add_and_norm_fast(
            s->res_hc, s->branch_out, s->inject, mlw->mlp_hc.hc_norm, s->hc_xn, eps, st) != cudaSuccess ||
        qw_hc_mix_from_xn_i8_fast(
            s->hc_xn,
            mlw->mlp_hc.mix_down_i8.q, mlw->mlp_hc.mix_down_i8.scale,
            mlw->mlp_hc.mix_up_i8.q, mlw->mlp_hc.mix_up_i8.scale,
            mlw->mlp_hc.block_inject_i8.q, mlw->mlp_hc.block_inject_i8.scale,
            s->cur, s->inject, s->hc_lo, st) != cudaSuccess ||
        qw_moe_router_and_shared_gate_up_i8_fast(
            s->cur,
            mlw->moe.router_gate_i8.q, mlw->moe.router_gate_i8.scale,
            mlw->moe.shared_gate_i8.q, mlw->moe.shared_gate_i8.scale,
            mlw->moe.shared_up_i8.q, mlw->moe.shared_up_i8.scale,
            mlw->moe.shared_gate_inp_i8.q, mlw->moe.shared_gate_inp_i8.scale,
            s->router_logits, s->sh_gate, s->sh_scalar, st) != cudaSuccess ||
        qw_moe_topk_and_gate_up_nvfp4_fast(
            s->cur, s->router_logits,
            mlw->moe.gate_up.qdata, mlw->moe.gate_up.scales, mlw->moe.gate_up.tensor_scale,
            s->top_idx, s->top_w, s->exp_act, st) != cudaSuccess ||
        qw_moe_down_shared_i8_combine_fast(
            s->exp_act, s->top_idx, s->top_w,
            mlw->moe.down.qdata, mlw->moe.down.scales, mlw->moe.down.tensor_scale,
            s->sh_gate, mlw->moe.shared_down_i8.q, mlw->moe.shared_down_i8.scale,
            s->sh_scalar, s->branch_out, st) != cudaSuccess ||
        qw_hc_scatter_add_and_norm_fast(
            s->res_hc, s->branch_out, s->inject, m->final_hc.hc_norm, s->hc_xn, eps, st) != cudaSuccess ||
        cudaMemcpyAsync(e->mtp.draft_out_hc, s->res_hc, 8192u * sizeof(uint16_t),
                        cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
        qw_hc_mix_from_xn_i8_fast(
            s->hc_xn,
            m->final_hc.mix_down_i8.q, m->final_hc.mix_down_i8.scale,
            m->final_hc.mix_up_i8.q, m->final_hc.mix_up_i8.scale,
            NULL, NULL, s->cur, NULL, s->hc_lo, st) != cudaSuccess ||
        (m->has_draft_lmhead
            ? qw_gemv_nvfp4_shortlist_to_f32_fast(
                  m->lm_head_draft.qdata, m->lm_head_draft.scales, m->lm_head_draft.tensor_scale,
                  s->cur, e->mtp.draft_logits,
                  e->mtp.shortlist_v, e->mtp.shortlist_tail_start, w->cfg.vocab_size, 2048, st)
            : qw_gemv_i8_shortlist_to_f32_fast(
                  w->lm_head_i8.q, w->lm_head_i8.scale, s->cur, e->mtp.draft_logits,
                  e->mtp.shortlist_v, e->mtp.shortlist_tail_start, w->cfg.vocab_size, 2048, st)) != cudaSuccess) {
        rc = -1;
    }

    if (cudaStreamEndCapture(st, &g) != cudaSuccess || rc != 0 || !g) {
        if (g) cudaGraphDestroy(g);
        return -1;
    }
    if (cudaGraphInstantiate(&e->mtp.mtp_draft_graph, g, 0) != cudaSuccess) {
        cudaGraphDestroy(g);
        e->mtp.mtp_draft_graph = NULL;
        return -1;
    }
    cudaGraphDestroy(g);
    return 0;
}

static int enqueue_verify_layer_fast(
    qw_engine *e,
    int bank,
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
    const size_t max_ext = (size_t)(QW_MTP_MAX_VERIFY - 1);
    const int alt = bank ^ 1;

    if (qw_hc_mix_from_xn_i8_batch_fast(
            s->hc_xn,
            lw->attn_hc.mix_down_i8.q, lw->attn_hc.mix_down_i8.scale,
            lw->attn_hc.mix_up_i8.q, lw->attn_hc.mix_up_i8.scale,
            lw->attn_hc.block_inject_i8.q, lw->attn_hc.block_inject_i8.scale,
            s->cur, s->inject, s->hc_lo, B, st) != cudaSuccess) {
        return -1;
    }

    if (!lw->is_qsa) {
        uint16_t *sp_in = e->mtp.spec_gdn_qkv_in + (size_t)gdn_i * max_ext * 8192u;
        uint16_t *sp_cv = e->mtp.spec_gdn_qkv_conv + (size_t)gdn_i * max_ext * 8192u;
        uint16_t *sp_a  = e->mtp.spec_gdn_a + (size_t)gdn_i * max_ext * 32u;
        uint16_t *sp_b  = e->mtp.spec_gdn_b + (size_t)gdn_i * max_ext * 32u;
        const uint16_t *conv_in = (bank == 0) ? e->gdn_conv_states[gdn_i] : e->mtp.gdn_conv_states_alt[gdn_i];
        uint16_t *conv_out      = (alt  == 0) ? e->gdn_conv_states[gdn_i] : e->mtp.gdn_conv_states_alt[gdn_i];
        const float *st_in      = (bank == 0) ? e->gdn_states[gdn_i]      : e->mtp.gdn_states_alt[gdn_i];
        float *st_out           = (alt  == 0) ? e->gdn_states[gdn_i]      : e->mtp.gdn_states_alt[gdn_i];
        if (qw_gemv4_i8_gdn_conv1d_verify_pingpong_fast(
                lw->gdn.in_proj_qkv_i8.q, lw->gdn.in_proj_qkv_i8.scale, s->qkv_conv, 8192,
                lw->gdn.in_proj_z_i8.q, lw->gdn.in_proj_z_i8.scale, s->z, 4096,
                lw->gdn.in_proj_b_i8.q, lw->gdn.in_proj_b_i8.scale, s->b, 32,
                lw->gdn.in_proj_a_i8.q, lw->gdn.in_proj_a_i8.scale, s->a, 32,
                s->cur, B, 2048, lw->gdn.conv1d, conv_in, conv_out, sp_in, st) != cudaSuccess ||
            qw_gdn_recurrent_verify_pingpong_fast(
                s->qkv_conv, s->b, s->a, lw->gdn.a_log, lw->gdn.dt_bias,
                st_in, st_out, s->gdn_core, sp_cv, sp_a, sp_b, B, st) != cudaSuccess ||
            qw_gdn_rmsnorm_gated_d128_batch_fast(
                s->gdn_core, s->z, lw->gdn.norm, s->gdn_normed, B, eps, st) != cudaSuccess ||
            qw_gemv_i8_batch_fast(
                lw->gdn.out_proj_i8.q, lw->gdn.out_proj_i8.scale, s->gdn_normed,
                s->branch_out, B, 2048, 4096, st) != cudaSuccess) {
            return -1;
        }
    } else {
        if (qw_gemv4_i8_batch_fast(
                lw->qsa.q_proj_i8.q, lw->qsa.q_proj_i8.scale, s->qg, 8192,
                lw->qsa.k_proj_i8.q, lw->qsa.k_proj_i8.scale, s->k_raw, 512,
                lw->qsa.v_proj_i8.q, lw->qsa.v_proj_i8.scale, s->v_raw, 512,
                lw->qsa.idx_qk_proj_i8.q, lw->qsa.idx_qk_proj_i8.scale, s->idx_qk, 640,
                s->cur, B, 2048, st) != cudaSuccess ||
            qw_qsa_tail_save_batch_ex(
                e->kv_i8.tail_buf[qsa_i], s->idx_qk,
                e->d_qsa_tail_pos3d + (size_t)qsa_i * 3u,
                e->mtp.qsa_tail_bak + (size_t)qsa_i * (4u * 128u),
                e->mtp.qsa_idxk_bak + (size_t)qsa_i * ((size_t)QW_MTP_MAX_VERIFY * 128u),
                e->mtp.qsa_tail_pos3d_bak + (size_t)qsa_i * 3u,
                B, st) != cudaSuccess) {
            return -1;
        }
        if (qw_qsa_prep_all_i8_batch_fast(
                s->qg, s->k_raw, s->v_raw, s->idx_qk,
                lw->qsa.q_norm, lw->qsa.k_norm, lw->qsa.idx_q_norm, lw->qsa.idx_k_norm,
                e->mtp.d_pos_vec, e->d_rope_delta, 0, e->kv_i8.hot_blocks, eps, theta,
                s->q, s->gate,
                e->kv_i8.vram_kv[qsa_i], e->kv_i8.host_kv_dev[qsa_i], e->kv_i8.vram_slot[qsa_i],
                s->iq, e->kv_i8.tail_buf[qsa_i],
                e->d_qsa_tail_pos3d + (size_t)qsa_i * 3u,
                e->kv_i8.pooled_k_q[qsa_i], e->kv_i8.pooled_k_s[qsa_i], B, st) != cudaSuccess ||
            qw_qsa_indexer_score_and_topk_i8_batch_fast(
                s->iq, e->kv_i8.pooled_k_q[qsa_i], e->kv_i8.pooled_k_s[qsa_i],
                e->mtp.d_pos_vec, e->max_blocks, s->idx_scores,
                e->kv_i8.idx_hist_batch, e->kv_i8.idx_meta,
                e->kv_i8.idx_strict_blk, e->kv_i8.idx_eq_blk, e->kv_i8.idx_eq_key,
                s->topk_idx, B, st) != cudaSuccess ||
            qw_qsa_attn_step_i8_batch_fast(
                s->q, s->gate,
                e->kv_i8.vram_kv[qsa_i], e->kv_i8.host_kv_dev[qsa_i], e->kv_i8.vram_slot[qsa_i],
                s->topk_idx,
                s->qsa_m_part, s->qsa_l_part, s->qsa_o_part,
                s->attn_gated, B, st) != cudaSuccess ||
            qw_gemv_i8_batch_fast(
                lw->qsa.o_proj_i8.q, lw->qsa.o_proj_i8.scale, s->attn_gated,
                s->branch_out, B, 2048, 4096, st) != cudaSuccess) {
            return -1;
        }
    }

    if (qw_hc_norm_scatter_batch_fast(
            s->res_hc, s->branch_out, s->inject, lw->mlp_hc.hc_norm, s->hc_xn, B, 1, eps, st) != cudaSuccess ||
        qw_hc_mix_from_xn_i8_batch_fast(
            s->hc_xn,
            lw->mlp_hc.mix_down_i8.q, lw->mlp_hc.mix_down_i8.scale,
            lw->mlp_hc.mix_up_i8.q, lw->mlp_hc.mix_up_i8.scale,
            lw->mlp_hc.block_inject_i8.q, lw->mlp_hc.block_inject_i8.scale,
            s->cur, s->inject, s->hc_lo, B, st) != cudaSuccess ||
        qw_moe_router_and_shared_gate_up_i8_batch_fast(
            s->cur,
            lw->moe.router_gate_i8.q, lw->moe.router_gate_i8.scale,
            lw->moe.shared_gate_i8.q, lw->moe.shared_gate_i8.scale,
            lw->moe.shared_up_i8.q, lw->moe.shared_up_i8.scale,
            lw->moe.shared_gate_inp_i8.q, lw->moe.shared_gate_inp_i8.scale,
            s->router_logits, s->sh_gate, s->sh_scalar, B, st) != cudaSuccess ||
        qw_moe_topk_and_gate_up_nvfp4_batch_fast(
            s->cur, s->router_logits,
            lw->moe.gate_up.qdata, lw->moe.gate_up.scales, lw->moe.gate_up.tensor_scale,
            s->top_idx, s->top_w, s->exp_act, B, st) != cudaSuccess) {
        return -1;
    }

    if (l + 1 == w->cfg.ple_layer_idx) {
        /* Layer 0 MLP right before Layer 1 PLE: fuse scatter into MoE down (-1 standalone scatter launch). */
        if (qw_moe_down_shared_i8_combine_hc_scatter_batch_fast(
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
        if (qw_moe_down_shared_i8_combine_batch_fast(
                s->exp_act, s->top_idx, s->top_w,
                lw->moe.down.qdata, lw->moe.down.scales, lw->moe.down.tensor_scale,
                s->sh_gate, lw->moe.shared_down_i8.q, lw->moe.shared_down_i8.scale,
                s->sh_scalar, s->branch_out, B, st) != cudaSuccess ||
            qw_hc_norm_scatter_batch_fast(
                s->res_hc, s->branch_out, s->inject, next_norm, s->hc_xn, B, 1, eps, st) != cudaSuccess) {
            return -1;
        }
    }
    return 0;
}

int qw_eng_capture_verify_graph(qw_engine *e, int bank, int B) {
    if (bank < 0 || bank > 1 || B < 2 || B > QW_MTP_MAX_VERIFY) return -1;
    if (e->mtp.verify_graph_l0[bank][B] && e->mtp.verify_graph_l1_39[bank][B]) return 0;

    const qw_weights *w = e->w;
    qw_scratch *s = &e->sc;
    cudaStream_t st = e->stream;
    const float eps = w->cfg.rms_norm_eps;

    if (w->cfg.ple_layer_idx != 1 || w->layers[0].is_qsa) return -1;
    if (cudaStreamSynchronize(st) != cudaSuccess) return -1;
    e->h2d_pending = 0;

    /* Split Graph 1 (L0): embed + pos_vec H2D -> L0 so host PLE gathers overlap behind Layer 0! */
    cudaGraph_t g0 = NULL;
    if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return -1;
    int rc0 = 0;
    if (cudaMemcpyAsync(e->mtp.d_embed_batch, e->mtp.h_embed_batch,
                        (size_t)B * 2048u * sizeof(uint16_t), cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(e->mtp.d_pos_vec, e->mtp.h_pos_vec,
                        (size_t)B * sizeof(int), cudaMemcpyHostToDevice, st) != cudaSuccess ||
        qw_embed_repeat_hc_batch_fast(e->mtp.d_embed_batch, s->res_hc, B, st) != cudaSuccess ||
        qw_hc_norm_scatter_batch_fast(s->res_hc, NULL, NULL, w->layers[0].attn_hc.hc_norm, s->hc_xn, B, 0, eps, st) != cudaSuccess ||
        enqueue_verify_layer_fast(e, bank, 0, 0, 0, B, st) != 0) {
        rc0 = -1;
    }
    if (cudaStreamEndCapture(st, &g0) != cudaSuccess || rc0 != 0 || !g0) {
        if (g0) cudaGraphDestroy(g0);
        return -1;
    }
    if (cudaGraphInstantiate(&e->mtp.verify_graph_l0[bank][B], g0, 0) != cudaSuccess) {
        cudaGraphDestroy(g0);
        e->mtp.verify_graph_l0[bank][B] = NULL;
        return -1;
    }
    cudaGraphDestroy(g0);

    /* Split Graph 2 (L1..39): ple_fp8 H2D -> L1 PLE -> L1..39 -> final HC -> lm_head. */
    cudaGraph_t g1 = NULL;
    if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        cudaGraphExecDestroy(e->mtp.verify_graph_l0[bank][B]);
        e->mtp.verify_graph_l0[bank][B] = NULL;
        return -1;
    }
    int rc1 = 0;
    if (cudaMemcpyAsync(s->ple_fp8, e->mtp.h_ple_batch,
                        (size_t)B * 2048u, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        qw_ple_verify_i8_batch_fast(
            s->ple_fp8, s->res_hc,
            w->ple.key_proj_i8.q, w->ple.key_proj_i8.scale,
            w->ple.value_proj_i8.q, w->ple.value_proj_i8.scale,
            w->ple.norm_key, w->ple.norm_query, w->ple.norm_conv, w->ple.conv1d,
            e->ple_conv_state, e->mtp.spec_ple_norm_conv,
            s->ple_emb, s->ple_key, s->ple_query, s->ple_val, s->ple_gated, s->ple_norm_conv,
            B, eps, st) != cudaSuccess ||
        qw_hc_norm_scatter_batch_fast(s->res_hc, NULL, NULL, w->layers[1].attn_hc.hc_norm, s->hc_xn, B, 0, eps, st) != cudaSuccess) {
        rc1 = -1;
    }
    int gdn_i = 1;
    int qsa_i = 0;
    for (int l = 1; l < QW_MAX_LAYERS && rc1 == 0; l++) {
        if (enqueue_verify_layer_fast(e, bank, l, gdn_i, qsa_i, B, st) != 0) {
            rc1 = -1;
            break;
        }
        if (w->layers[l].is_qsa) qsa_i++;
        else gdn_i++;
    }
    if (rc1 == 0) {
        if (cudaMemcpyAsync(e->mtp.verify_res_hc, s->res_hc, (size_t)B * 8192u * sizeof(uint16_t),
                            cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
            qw_hc_mix_from_xn_i8_batch_fast(
                s->hc_xn,
                w->final_hc.mix_down_i8.q, w->final_hc.mix_down_i8.scale,
                w->final_hc.mix_up_i8.q, w->final_hc.mix_up_i8.scale,
                NULL, NULL, s->cur, NULL, s->hc_lo, B, st) != cudaSuccess ||
            qw_gemv_i8_to_f32_batch_fast(
                w->lm_head_i8.q, w->lm_head_i8.scale, s->cur, e->mtp.verify_logits,
                B, w->cfg.vocab_size, 2048, st) != cudaSuccess) {
            rc1 = -1;
        }
    }
    if (cudaStreamEndCapture(st, &g1) != cudaSuccess || rc1 != 0 || !g1) {
        if (g1) cudaGraphDestroy(g1);
        cudaGraphExecDestroy(e->mtp.verify_graph_l0[bank][B]);
        e->mtp.verify_graph_l0[bank][B] = NULL;
        return -1;
    }
    if (cudaGraphInstantiate(&e->mtp.verify_graph_l1_39[bank][B], g1, 0) != cudaSuccess) {
        cudaGraphDestroy(g1);
        cudaGraphExecDestroy(e->mtp.verify_graph_l0[bank][B]);
        e->mtp.verify_graph_l0[bank][B] = NULL;
        e->mtp.verify_graph_l1_39[bank][B] = NULL;
        return -1;
    }
    cudaGraphDestroy(g1);
    return 0;
}

/*
 * Zero-copy captured Phase-D commit graph (supporting ping-pong GDN bank flip on full accept!):
 * - is_flip == 1 (full accept, n_commit_extra == D_eff >= 1): skips 126 MB GDN commit completely (0-byte bank flip!).
 * - is_flip == 0 (non-full accept, n_commit_extra < D_eff): commits n_gdn = 1 + n_extra tokens from S_0 on `bank`.
 * - is_full == 0: MTP KV already advanced for base_token in Phase A -> advances n_extra tokens.
 * - is_full == 1: Prompt-Lookup skipped Phase A MTP draft -> advances 1 + n_extra tokens.
 */
int qw_eng_capture_commit_graph_ex(qw_engine *e, int bank, int n_extra, int is_full, int is_flip) {
    if (bank < 0 || bank > 1 || n_extra < 0 || n_extra >= QW_MTP_MAX_VERIFY) return -1;
    if (!is_flip && n_extra >= QW_MTP_MAX_VERIFY - 1) return -1;
    if (is_flip && n_extra <= 0) return -1;

    cudaGraphExec_t *dst = is_flip
        ? (is_full ? &e->mtp.commit_graph_full_flip[n_extra] : &e->mtp.commit_graph_flip[n_extra])
        : (is_full ? &e->mtp.commit_graph_full[bank][n_extra] : &e->mtp.commit_graph[bank][n_extra]);
    if (*dst) return 0;

    const qw_weights *w = e->w;
    const qw_mtp_weights *m = &w->mtp;
    const qw_layer_weights *mlw = &m->layer;
    qw_scratch *s = &e->sc;
    cudaStream_t st = e->stream;
    const float eps = w->cfg.rms_norm_eps;
    const float theta = m->rope_theta;
    const int qsa_i = QW_NUM_QSA_LAYERS;

    if (cudaStreamSynchronize(st) != cudaSuccess) return -1;
    e->h2d_pending = 0;

    cudaGraph_t g = NULL;
    if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return -1;

    int rc = 0;
    if (!is_flip) {
        /* Ping-pong bank[cur] holds S_0 -> commit all n_committed = 1 + n_extra tokens on bank[cur]. */
        if (qw_gdn_commit_all_layers_fast(
                e->mtp.d_gdn_state_ptrs[bank], e->mtp.d_gdn_conv_ptrs[bank],
                e->mtp.spec_gdn_qkv_in, e->mtp.spec_gdn_qkv_conv,
                e->mtp.spec_gdn_a, e->mtp.spec_gdn_b,
                e->mtp.d_gdn_alog_ptrs, e->mtp.d_gdn_dt_ptrs,
                1 + n_extra, st) != cudaSuccess) {
            rc = -1;
        }
    }
    if (rc == 0 && n_extra > 0) {
        if (qw_ple_commit_conv_fast(e->mtp.spec_ple_norm_conv, e->ple_conv_state, n_extra, st) != cudaSuccess) {
            rc = -1;
        }
    }

    /* Preserve committed trunk final_hidden BEFORE MTP KV advance reuses s->cur! */
    if (rc == 0 &&
        cudaMemcpyAsync(s->final_hidden, s->cur + (size_t)n_extra * 2048u,
                        2048u * sizeof(uint16_t), cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        rc = -1;
    }

    if (rc == 0 && !is_full && n_extra > 0) {
        if (qw_mtp_prep_input_i8_fast(
                e->mtp.d_embed_batch + 2048u, e->mtp.verify_res_hc,
                m->pre_fc_norm_embed, m->pre_fc_norm_hidden,
                m->fc_embedding_i8.q, m->fc_embedding_i8.scale,
                m->fc_hidden_i8.q, m->fc_hidden_i8.scale,
                s->res_hc, s->ple_emb, s->ple_key, s->ple_val,
                n_extra, eps, st) != cudaSuccess ||
            qw_hc_mix_i8_batch_fast(
                s->res_hc, mlw->attn_hc.hc_norm,
                mlw->attn_hc.mix_down_i8.q, mlw->attn_hc.mix_down_i8.scale,
                mlw->attn_hc.mix_up_i8.q, mlw->attn_hc.mix_up_i8.scale,
                mlw->attn_hc.block_inject_i8.q, mlw->attn_hc.block_inject_i8.scale,
                s->cur, s->inject, s->hc_xn, s->hc_lo, n_extra, eps, st) != cudaSuccess ||
            qw_gemv4_i8_batch_fast(
                mlw->qsa.k_proj_i8.q, mlw->qsa.k_proj_i8.scale, s->k_raw, 512,
                mlw->qsa.v_proj_i8.q, mlw->qsa.v_proj_i8.scale, s->v_raw, 512,
                mlw->qsa.idx_qk_proj_i8.q, mlw->qsa.idx_qk_proj_i8.scale, s->idx_qk, 640,
                NULL, NULL, NULL, 0,
                s->cur, n_extra, 2048, st) != cudaSuccess) {
            rc = -1;
        }
        int32_t *d_tp3 = e->d_qsa_tail_pos3d + (size_t)qsa_i * 3u;
        if (rc == 0 &&
            qw_qsa_prep_all_i8_batch_fast(
                NULL, s->k_raw, s->v_raw, s->idx_qk,
                NULL, mlw->qsa.k_norm, NULL, mlw->qsa.idx_k_norm,
                e->mtp.d_pos_vec, e->d_rope_delta, 1, e->kv_i8.hot_blocks, eps, theta,
                NULL, NULL,
                e->kv_i8.vram_kv[qsa_i], e->kv_i8.host_kv_dev[qsa_i], e->kv_i8.vram_slot[qsa_i],
                NULL, e->kv_i8.tail_buf[qsa_i], d_tp3,
                e->kv_i8.pooled_k_q[qsa_i], e->kv_i8.pooled_k_s[qsa_i], n_extra, st) != cudaSuccess) {
            rc = -1;
        }
    } else if (rc == 0 && is_full) {
        const int n_tot = 1 + n_extra;
        /* Stage prev_res_hc[0..n_tot-1] = [last_res_hc, verify_res_hc[0..n_extra-1]] into dead s->hc_xn. */
        if (cudaMemcpyAsync(s->hc_xn, e->mtp.last_res_hc,
                            8192u * sizeof(uint16_t), cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
            rc = -1;
        }
        if (rc == 0 && n_extra > 0 &&
            cudaMemcpyAsync(s->hc_xn + 8192u, e->mtp.verify_res_hc,
                            (size_t)n_extra * 8192u * sizeof(uint16_t), cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
            rc = -1;
        }
        if (rc == 0 &&
            (qw_mtp_prep_input_i8_fast(
                 e->mtp.d_embed_batch, s->hc_xn,
                 m->pre_fc_norm_embed, m->pre_fc_norm_hidden,
                 m->fc_embedding_i8.q, m->fc_embedding_i8.scale,
                 m->fc_hidden_i8.q, m->fc_hidden_i8.scale,
                 s->res_hc, s->ple_emb, s->ple_key, s->ple_val,
                 n_tot, eps, st) != cudaSuccess ||
             qw_hc_mix_i8_batch_fast(
                 s->res_hc, mlw->attn_hc.hc_norm,
                 mlw->attn_hc.mix_down_i8.q, mlw->attn_hc.mix_down_i8.scale,
                 mlw->attn_hc.mix_up_i8.q, mlw->attn_hc.mix_up_i8.scale,
                 mlw->attn_hc.block_inject_i8.q, mlw->attn_hc.block_inject_i8.scale,
                 s->cur, s->inject, s->hc_xn, s->hc_lo, n_tot, eps, st) != cudaSuccess ||
             qw_gemv4_i8_batch_fast(
                 mlw->qsa.k_proj_i8.q, mlw->qsa.k_proj_i8.scale, s->k_raw, 512,
                 mlw->qsa.v_proj_i8.q, mlw->qsa.v_proj_i8.scale, s->v_raw, 512,
                 mlw->qsa.idx_qk_proj_i8.q, mlw->qsa.idx_qk_proj_i8.scale, s->idx_qk, 640,
                 NULL, NULL, NULL, 0,
                 s->cur, n_tot, 2048, st) != cudaSuccess)) {
            rc = -1;
        }
        int32_t *d_tp3 = e->d_qsa_tail_pos3d + (size_t)qsa_i * 3u;
        if (rc == 0 &&
            qw_qsa_prep_all_i8_batch_fast(
                NULL, s->k_raw, s->v_raw, s->idx_qk,
                NULL, mlw->qsa.k_norm, NULL, mlw->qsa.idx_k_norm,
                e->mtp.d_mtp_pos, e->d_rope_delta, 1, e->kv_i8.hot_blocks, eps, theta,
                NULL, NULL,
                e->kv_i8.vram_kv[qsa_i], e->kv_i8.host_kv_dev[qsa_i], e->kv_i8.vram_slot[qsa_i],
                NULL, e->kv_i8.tail_buf[qsa_i], d_tp3,
                e->kv_i8.pooled_k_q[qsa_i], e->kv_i8.pooled_k_s[qsa_i], n_tot, st) != cudaSuccess) {
            rc = -1;
        }
    }

    /* Live logits stay in-place at e->mtp.verify_logits[n_extra] (zero 1 MB D2D copy!). */
    if (rc == 0 &&
        cudaMemcpyAsync(e->mtp.last_res_hc, e->mtp.verify_res_hc + (size_t)n_extra * 8192u,
                        8192u * sizeof(uint16_t), cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        rc = -1;
    }

    if (cudaStreamEndCapture(st, &g) != cudaSuccess || rc != 0 || !g) {
        if (g) cudaGraphDestroy(g);
        return -1;
    }
    if (cudaGraphInstantiate(dst, g, 0) != cudaSuccess) {
        cudaGraphDestroy(g);
        *dst = NULL;
        return -1;
    }
    cudaGraphDestroy(g);
    return 0;
}
