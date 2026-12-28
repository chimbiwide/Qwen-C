#include "engine_internal.h"
#include "kernels/dense_i8.h"
#include "kernels/dequant.h"
#include "kernels/gdn.h"
#include "kernels/gdn_fast.h"
#include "kernels/gemv.h"
#include "kernels/gemv_fast.h"
#include "kernels/hc.h"
#include "kernels/hc_fast.h"
#include "kernels/moe.h"
#include "kernels/moe_fast.h"
#include "kernels/norm.h"
#include "kernels/ple.h"
#include "kernels/ple_fast.h"
#include "kernels/qsa.h"
#include "kernels/qsa_fast.h"
#include "kernels/qsa_i8.h"

#include <stdio.h>
#include <string.h>

void qw_engine_set_dumper(qw_engine *e, qw_dumper *d, int dump_from_pos, int dump_layers) {
    if (!e) return;
    if (e->owns_dumper && e->dumper) {
        qw_dumper_close(e->dumper);
    }
    e->dumper = d;
    e->dump_from_pos = dump_from_pos;
    e->dump_layers = dump_layers;
    e->owns_dumper = 0;
}

int qw_set_dump_dir(qw_engine *e, const char *dir) {
    if (!e) return -1;
    if (e->owns_dumper && e->dumper) {
        qw_dumper_close(e->dumper);
    }
    e->dumper = NULL;
    e->owns_dumper = 0;
    if (!dir) return 0;
    e->dumper = qw_dumper_open(dir);
    if (!e->dumper) return -1;
    e->dump_from_pos = 0;
    e->dump_layers = 1;
    e->owns_dumper = 1;
    return 0;
}

static int enqueue_decode_layer_fast(
    qw_engine *e,
    int l,
    int gdn_i,
    int qsa_i,
    cudaStream_t st
) {
    const qw_weights *w = e->w;
    const qw_layer_weights *lw = &w->layers[l];
    qw_scratch *s = &e->sc;
    const float eps = w->cfg.rms_norm_eps;
    const float theta = w->cfg.rope_theta;
    const int i8d = w->dense_is_int8;
    const int i8kv = (e->opt.kv_dtype == QW_KV_INT8);

    cudaError_t err = i8d
        ? qw_hc_mix_from_xn_i8_fast(
              s->hc_xn,
              lw->attn_hc.mix_down_i8.q, lw->attn_hc.mix_down_i8.scale,
              lw->attn_hc.mix_up_i8.q, lw->attn_hc.mix_up_i8.scale,
              lw->attn_hc.block_inject_i8.q, lw->attn_hc.block_inject_i8.scale,
              s->cur, s->inject, s->hc_lo, st)
        : qw_hc_mix_from_xn_fast(
              s->hc_xn, lw->attn_hc.mix_down, lw->attn_hc.mix_up, lw->attn_hc.block_inject,
              s->cur, s->inject, s->hc_lo, st);
    if (err != cudaSuccess) return -1;

    if (!lw->is_qsa) {
        if (i8d) {
            err = qw_gemv4_i8_gdn_conv1d_fast(
                lw->gdn.in_proj_qkv_i8.q, lw->gdn.in_proj_qkv_i8.scale, s->qkv_conv, 8192,
                lw->gdn.in_proj_z_i8.q, lw->gdn.in_proj_z_i8.scale, s->z, 4096,
                lw->gdn.in_proj_b_i8.q, lw->gdn.in_proj_b_i8.scale, s->b, 32,
                lw->gdn.in_proj_a_i8.q, lw->gdn.in_proj_a_i8.scale, s->a, 32,
                s->cur, 2048, lw->gdn.conv1d, e->gdn_conv_states[gdn_i], st);
            if (err != cudaSuccess ||
                qw_gdn_recurrent_step_fast(
                    s->qkv_conv, s->b, s->a, lw->gdn.a_log, lw->gdn.dt_bias,
                    e->gdn_states[gdn_i], s->gdn_core, st) != cudaSuccess ||
                qw_rmsnorm_gated_bf16_fast(s->gdn_core, s->z, lw->gdn.norm, s->gdn_normed, 32, 128, eps, st) != cudaSuccess ||
                qw_gemv_i8_fast(lw->gdn.out_proj_i8.q, lw->gdn.out_proj_i8.scale, s->gdn_normed, s->branch_out, 2048, 4096, st) != cudaSuccess) {
                return -1;
            }
        } else {
            err = qw_gemv4_bf16_fast(
                lw->gdn.in_proj_qkv, s->qkv, 8192,
                lw->gdn.in_proj_z, s->z, 4096,
                lw->gdn.in_proj_b, s->b, 32,
                lw->gdn.in_proj_a, s->a, 32,
                s->cur, 2048, st);
            if (err != cudaSuccess ||
                qw_gdn_conv1d_step_fast(s->qkv, lw->gdn.conv1d, e->gdn_conv_states[gdn_i], s->qkv_conv, st) != cudaSuccess ||
                qw_gdn_recurrent_step_fast(
                    s->qkv_conv, s->b, s->a, lw->gdn.a_log, lw->gdn.dt_bias,
                    e->gdn_states[gdn_i], s->gdn_core, st) != cudaSuccess ||
                qw_rmsnorm_gated_bf16_fast(s->gdn_core, s->z, lw->gdn.norm, s->gdn_normed, 32, 128, eps, st) != cudaSuccess ||
                qw_gemv_bf16_fast(lw->gdn.out_proj, s->gdn_normed, s->branch_out, 2048, 4096, st) != cudaSuccess) {
                return -1;
            }
        }
    } else {
        err = i8d
            ? qw_gemv4_i8_fast(
                  lw->qsa.q_proj_i8.q, lw->qsa.q_proj_i8.scale, s->qg, 8192,
                  lw->qsa.k_proj_i8.q, lw->qsa.k_proj_i8.scale, s->k_raw, 512,
                  lw->qsa.v_proj_i8.q, lw->qsa.v_proj_i8.scale, s->v_raw, 512,
                  lw->qsa.idx_qk_proj_i8.q, lw->qsa.idx_qk_proj_i8.scale, s->idx_qk, 640,
                  s->cur, 2048, st)
            : qw_gemv4_bf16_fast(
                  lw->qsa.q_proj, s->qg, 8192,
                  lw->qsa.k_proj, s->k_raw, 512,
                  lw->qsa.v_proj, s->v_raw, 512,
                  lw->qsa.idx_qk_proj, s->idx_qk, 640,
                  s->cur, 2048, st);
        if (err != cudaSuccess) return -1;

        if (i8kv) {
            if (qw_qsa_prep_all_i8_fast_delta(
                    s->qg, s->k_raw, s->v_raw, s->idx_qk,
                    lw->qsa.q_norm, lw->qsa.k_norm, lw->qsa.idx_q_norm, lw->qsa.idx_k_norm,
                    e->d_decode_pos, e->d_rope_delta, 0, e->kv_i8.hot_blocks, eps, theta,
                    s->q, s->gate,
                    e->kv_i8.vram_kv[qsa_i], e->kv_i8.host_kv_dev[qsa_i], e->kv_i8.vram_slot[qsa_i],
                    s->iq, e->kv_i8.tail_buf[qsa_i], e->d_qsa_tail_pos3d + (size_t)qsa_i * 3u,
                    e->kv_i8.pooled_k_q[qsa_i], e->kv_i8.pooled_k_s[qsa_i],
                    st) != cudaSuccess ||
                qw_qsa_indexer_score_and_topk_i8_fast(
                    s->iq, e->kv_i8.pooled_k_q[qsa_i], e->kv_i8.pooled_k_s[qsa_i],
                    e->d_decode_pos, s->idx_scores,
                    e->kv_i8.idx_hist11, e->kv_i8.idx_meta,
                    e->kv_i8.idx_strict_blk, e->kv_i8.idx_eq_blk, e->kv_i8.idx_eq_key,
                    s->topk_idx, st) != cudaSuccess ||
                qw_qsa_attn_step_i8_fast(
                    s->q, s->gate,
                    e->kv_i8.vram_kv[qsa_i], e->kv_i8.host_kv_dev[qsa_i], e->kv_i8.vram_slot[qsa_i],
                    s->topk_idx, s->qsa_m_part, s->qsa_l_part, s->qsa_o_part,
                    s->attn_gated, st) != cudaSuccess) {
                return -1;
            }
        } else {
            if (qw_qsa_prep_all_fast(
                    s->qg, s->k_raw, s->v_raw, s->idx_qk,
                    lw->qsa.q_norm, lw->qsa.k_norm, lw->qsa.idx_q_norm, lw->qsa.idx_k_norm,
                    e->d_decode_pos, eps, theta,
                    s->q, s->gate, e->qsa_k_cache[qsa_i], e->qsa_v_cache[qsa_i],
                    s->iq, e->qsa_tail[qsa_i], e->qsa_pooled_k[qsa_i], st) != cudaSuccess ||
                qw_qsa_indexer_score_and_topk_fast(
                    s->iq, e->qsa_pooled_k[qsa_i], e->d_decode_pos,
                    s->idx_scores, s->topk_idx, st) != cudaSuccess ||
                qw_qsa_attn_step_fast(
                    s->q, s->gate, e->qsa_k_cache[qsa_i], e->qsa_v_cache[qsa_i],
                    s->topk_idx, s->qsa_m_part, s->qsa_l_part, s->qsa_o_part,
                    s->attn_gated, st) != cudaSuccess) {
                return -1;
            }
        }
        err = i8d
            ? qw_gemv_i8_fast(lw->qsa.o_proj_i8.q, lw->qsa.o_proj_i8.scale, s->attn_gated, s->branch_out, 2048, 4096, st)
            : qw_gemv_bf16_fast(lw->qsa.o_proj, s->attn_gated, s->branch_out, 2048, 4096, st);
        if (err != cudaSuccess) return -1;
    }

    if (qw_hc_scatter_add_and_norm_fast(
            s->res_hc, s->branch_out, s->inject, lw->mlp_hc.hc_norm, s->hc_xn, eps, st) != cudaSuccess) {
        return -1;
    }
    err = i8d
        ? qw_hc_mix_from_xn_i8_fast(
              s->hc_xn,
              lw->mlp_hc.mix_down_i8.q, lw->mlp_hc.mix_down_i8.scale,
              lw->mlp_hc.mix_up_i8.q, lw->mlp_hc.mix_up_i8.scale,
              lw->mlp_hc.block_inject_i8.q, lw->mlp_hc.block_inject_i8.scale,
              s->cur, s->inject, s->hc_lo, st)
        : qw_hc_mix_from_xn_fast(
              s->hc_xn, lw->mlp_hc.mix_down, lw->mlp_hc.mix_up, lw->mlp_hc.block_inject,
              s->cur, s->inject, s->hc_lo, st);
    if (err != cudaSuccess) return -1;

    err = i8d
        ? qw_moe_router_and_shared_gate_up_i8_fast(
              s->cur,
              lw->moe.router_gate_i8.q, lw->moe.router_gate_i8.scale,
              lw->moe.shared_gate_i8.q, lw->moe.shared_gate_i8.scale,
              lw->moe.shared_up_i8.q, lw->moe.shared_up_i8.scale,
              lw->moe.shared_gate_inp_i8.q, lw->moe.shared_gate_inp_i8.scale,
              s->router_logits, s->sh_gate, s->sh_scalar, st)
        : qw_moe_router_and_shared_gate_up_fast(
              s->cur, lw->moe.router_gate, lw->moe.shared_gate, lw->moe.shared_up, lw->moe.shared_gate_inp,
              s->router_logits, s->sh_gate, s->sh_scalar, st);
    if (err != cudaSuccess ||
        qw_moe_topk_and_gate_up_nvfp4_fast(
            s->cur, s->router_logits,
            lw->moe.gate_up.qdata, lw->moe.gate_up.scales, lw->moe.gate_up.tensor_scale,
            s->top_idx, s->top_w, s->exp_act, st) != cudaSuccess) {
        return -1;
    }
    if (i8d && l + 1 == w->cfg.ple_layer_idx) {
        /* Layer 0 MLP right before Layer 1 PLE: fuse scatter directly into MoE down (-1 standalone scatter launch). */
        err = qw_moe_down_shared_i8_combine_hc_scatter_fast(
            s->exp_act, s->top_idx, s->top_w,
            lw->moe.down.qdata, lw->moe.down.scales, lw->moe.down.tensor_scale,
            s->sh_gate, lw->moe.shared_down_i8.q, lw->moe.shared_down_i8.scale,
            s->sh_scalar, s->inject, s->res_hc, st);
        if (err != cudaSuccess) return -1;
        return 0;
    }
    err = i8d
        ? qw_moe_down_shared_i8_combine_fast(
              s->exp_act, s->top_idx, s->top_w,
              lw->moe.down.qdata, lw->moe.down.scales, lw->moe.down.tensor_scale,
              s->sh_gate, lw->moe.shared_down_i8.q, lw->moe.shared_down_i8.scale,
              s->sh_scalar, s->branch_out, st)
        : qw_moe_down_shared_combine_fast(
              s->exp_act, s->top_idx, s->top_w,
              lw->moe.down.qdata, lw->moe.down.scales, lw->moe.down.tensor_scale,
              s->sh_gate, lw->moe.shared_down, s->sh_scalar, s->branch_out, st);
    if (err != cudaSuccess) return -1;

    if (l + 1 == w->cfg.ple_layer_idx) {
        if (qw_hc_scatter_add_naive(s->res_hc, s->branch_out, s->inject, st) != cudaSuccess) {
            return -1;
        }
    } else {
        const uint16_t *next_norm = (l + 1 < QW_MAX_LAYERS)
            ? w->layers[l + 1].attn_hc.hc_norm
            : w->final_hc.hc_norm;
        if (qw_hc_scatter_add_and_norm_fast(
                s->res_hc, s->branch_out, s->inject, next_norm, s->hc_xn, eps, st) != cudaSuccess) {
            return -1;
        }
    }
    return 0;
}

static int capture_decode_graphs(qw_engine *e) {
    if (e->graphs_ready) return 0;
    const qw_weights *w = e->w;
    qw_scratch *s = &e->sc;
    cudaStream_t st = e->stream;
    const float eps = w->cfg.rms_norm_eps;
    const int i8d = w->dense_is_int8;

    if (w->cfg.ple_layer_idx != 1 || w->layers[0].is_qsa) {
        return -1;
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) return -1;

    /* Graph 1: embed_one + decode_pos H2D -> broadcast -> Layer 0. */
    cudaGraph_t g0 = NULL;
    if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return -1;
    int rc0 = 0;
    if (cudaMemcpyAsync(s->embed_one, e->h_embed_one, 2048u * sizeof(uint16_t),
                        cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(e->d_decode_pos, e->h_decode_pos, sizeof(int),
                        cudaMemcpyHostToDevice, st) != cudaSuccess ||
        qw_broadcast_embed_fast(s->embed_one, s->res_hc, st) != cudaSuccess ||
        qw_hc_norm_fast(s->res_hc, w->layers[0].attn_hc.hc_norm, s->hc_xn, eps, st) != cudaSuccess ||
        enqueue_decode_layer_fast(e, 0, 0, 0, st) != 0) {
        rc0 = -1;
    }
    if (cudaStreamEndCapture(st, &g0) != cudaSuccess || rc0 != 0 || !g0) {
        if (g0) cudaGraphDestroy(g0);
        return -1;
    }
    if (cudaGraphInstantiate(&e->graph_l0, g0, 0) != cudaSuccess) {
        cudaGraphDestroy(g0);
        e->graph_l0 = NULL;
        return -1;
    }
    cudaGraphDestroy(g0);

    /* Graph 2: ple_fp8 H2D -> Layer 1 PLE -> Layers 1..39 -> final HC -> lm_head. */
    cudaGraph_t g1 = NULL;
    if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        cudaGraphExecDestroy(e->graph_l0);
        e->graph_l0 = NULL;
        return -1;
    }
    int rc1 = 0;
    if (cudaMemcpyAsync(s->ple_fp8, e->h_ple_fp8, 2048u, cudaMemcpyHostToDevice, st) != cudaSuccess) {
        rc1 = -1;
    }
    if (rc1 == 0) {
        cudaError_t ple_err = i8d
            ? qw_ple_step_i8_fast(
                  s->ple_fp8, s->res_hc,
                  w->ple.key_proj_i8.q, w->ple.key_proj_i8.scale,
                  w->ple.value_proj_i8.q, w->ple.value_proj_i8.scale,
                  w->ple.norm_key, w->ple.norm_query, w->ple.norm_conv, w->ple.conv1d,
                  e->ple_conv_state, NULL,
                  s->ple_emb, s->ple_key, s->ple_query, s->ple_val, s->ple_gated, s->ple_norm_conv,
                  1, eps, st)
            : qw_ple_step_fast(
                  s->ple_fp8, s->res_hc,
                  w->ple.key_proj, w->ple.value_proj,
                  w->ple.norm_key, w->ple.norm_query, w->ple.norm_conv, w->ple.conv1d,
                  e->ple_conv_state, NULL,
                  s->ple_emb, s->ple_key, s->ple_query, s->ple_val, s->ple_gated, s->ple_norm_conv,
                  1, eps, st);
        if (ple_err != cudaSuccess ||
            qw_hc_norm_fast(s->res_hc, w->layers[1].attn_hc.hc_norm, s->hc_xn, eps, st) != cudaSuccess) {
            rc1 = -1;
        }
    }
    int gdn_i = 1;
    int qsa_i = 0;
    for (int l = 1; l < QW_MAX_LAYERS && rc1 == 0; l++) {
        if (enqueue_decode_layer_fast(e, l, gdn_i, qsa_i, st) != 0) {
            rc1 = -1;
            break;
        }
        if (w->layers[l].is_qsa) qsa_i++;
        else gdn_i++;
    }
    if (rc1 == 0) {
        cudaError_t fh_err = i8d
            ? qw_hc_mix_from_xn_i8_fast(
                  s->hc_xn,
                  w->final_hc.mix_down_i8.q, w->final_hc.mix_down_i8.scale,
                  w->final_hc.mix_up_i8.q, w->final_hc.mix_up_i8.scale,
                  NULL, NULL, s->final_hidden, NULL, s->hc_lo, st)
            : qw_hc_mix_from_xn_fast(
                  s->hc_xn, w->final_hc.mix_down, w->final_hc.mix_up, NULL,
                  s->final_hidden, NULL, s->hc_lo, st);
        cudaError_t lm_err = (fh_err == cudaSuccess)
            ? (i8d
                ? qw_gemv_i8_to_f32_fast(
                      w->lm_head_i8.q, w->lm_head_i8.scale, s->final_hidden, s->logits, w->cfg.vocab_size, 2048, st)
                : qw_gemv_bf16_to_f32_fast(
                      w->lm_head, s->final_hidden, s->logits, w->cfg.vocab_size, 2048, st))
            : fh_err;
        if (lm_err != cudaSuccess) {
            rc1 = -1;
        }
    }
    if (cudaStreamEndCapture(st, &g1) != cudaSuccess || rc1 != 0 || !g1) {
        if (g1) cudaGraphDestroy(g1);
        cudaGraphExecDestroy(e->graph_l0);
        e->graph_l0 = NULL;
        return -1;
    }
    if (cudaGraphInstantiate(&e->graph_l1_39, g1, 0) != cudaSuccess) {
        cudaGraphDestroy(g1);
        cudaGraphExecDestroy(e->graph_l0);
        e->graph_l0 = NULL;
        e->graph_l1_39 = NULL;
        return -1;
    }
    cudaGraphDestroy(g1);

    e->graphs_ready = 1;
    return 0;
}

int qw_eng_step_one_token_fast_graph(qw_engine *e, int32_t token) {
    int pos = qw_eng_load_pos(e);
    if (token < 0 || token >= e->w->cfg.vocab_size || pos >= e->max_context) {
        return -1;
    }
    if (qw_eng_ensure_gdn_bank0(e) != 0) return -1;
    const qw_weights *w = e->w;

    if (e->h2d_stage_pending[0]) {
        if (cudaEventSynchronize(e->h2d_stage_done[0]) != cudaSuccess) return -1;
        e->h2d_stage_pending[0] = 0;
    }
    if (e->h2d_pending) {
        if (cudaEventSynchronize(e->h2d_done) != cudaSuccess) return -1;
        e->h2d_pending = 0;
    }
    if (!e->graphs_ready && capture_decode_graphs(e) != 0) {
        return -1;
    }

    /* Validate PLE row indices BEFORE mutating Layer 0 GPU state, keeping the gather overlapped. */
    qw_ple_state next_ple = e->ple_host_state;
    int64_t ple_rows[QW_PLE_HEADS];
    qw_ple_hash_tokens(
        &next_ple, &token, 1,
        w->ple_multipliers, w->ple_head_vocab_sizes, w->ple_head_offsets, ple_rows);
    for (int h = 0; h < QW_PLE_HEADS; h++) {
        if (ple_rows[h] < 0 || ple_rows[h] >= w->ple_table_rows) {
            return -1;
        }
    }

    /* Prepare Layer 0 inputs and launch graph_l0 immediately so GPU runs Layer 0 while CPU gathers PLE. */
    if (e->opt.kv_dtype == QW_KV_INT8 && !e->batch_mode) {
        int lo_lb = (e->mtp.enabled && pos > 0) ? ((pos - 1) >> 2) : (pos >> 2);
        qw_eng_radix_prepare_b1_write(e, lo_lb, (pos >> 2) + 1);
    }
    memcpy(e->h_embed_one, w->host_embed_tokens + (size_t)token * 2048u, 2048u * sizeof(uint16_t));
    *e->h_decode_pos = pos;

    if (cudaGraphLaunch(e->graph_l0, e->stream) != cudaSuccess) {
        e->logits_valid = 0;
        return -1;
    }

    /* Overlapped 2 KB host PLE gather while GPU executes Layer 0. */
    if (qw_ple_gather_fp8(w->host_ple_table, w->ple_table_rows, ple_rows, 1, e->h_ple_fp8) != 0) {
        cudaStreamSynchronize(e->stream);
        e->h2d_pending = 0;
        e->logits_valid = 0;
        return -1;
    }

    if (cudaGraphLaunch(e->graph_l1_39, e->stream) != cudaSuccess) {
        cudaStreamSynchronize(e->stream);
        e->h2d_pending = 0;
        e->logits_valid = 0;
        return -1;
    }

    if (e->mtp.enabled) {
        if (pos > 0) {
            /*
             * graph_l0/graph_l1_39 only read h_embed_one/h_decode_pos/h_ple_fp8, while
             * mtp_advance_kv_only(T=1) uses disjoint h_embed_batch/h_pos_vec (idle since sync above),
             * so keep h2d_pending=0 across the call to avoid stalling the CPU before MTP KV catch-up.
             */
            if (cudaMemcpyAsync(e->mtp.verify_res_hc, e->sc.res_hc, 8192u * sizeof(uint16_t),
                                cudaMemcpyDeviceToDevice, e->stream) != cudaSuccess ||
                qw_eng_mtp_advance_kv_only(e, &token, e->mtp.last_res_hc, pos - 1, 1) != 0 ||
                cudaMemcpyAsync(e->mtp.last_res_hc, e->mtp.verify_res_hc, 8192u * sizeof(uint16_t),
                                cudaMemcpyDeviceToDevice, e->stream) != cudaSuccess) {
                cudaStreamSynchronize(e->stream);
                e->h2d_pending = 0;
                e->logits_valid = 0;
                return -1;
            }
        } else {
            if (cudaMemcpyAsync(e->mtp.last_res_hc, e->sc.res_hc, 8192u * sizeof(uint16_t),
                                cudaMemcpyDeviceToDevice, e->stream) != cudaSuccess ||
                cudaEventRecord(e->h2d_done, e->stream) != cudaSuccess) {
                cudaStreamSynchronize(e->stream);
                e->h2d_pending = 0;
                e->logits_valid = 0;
                return -1;
            }
            e->h2d_pending = 1;
            e->mtp.kv_pos = 0;
        }
    } else {
        if (cudaEventRecord(e->h2d_done, e->stream) != cudaSuccess) {
            cudaStreamSynchronize(e->stream);
            e->h2d_pending = 0;
            e->logits_valid = 0;
            return -1;
        }
        e->h2d_pending = 1;
    }
    e->ple_host_state = next_ple;
    e->token_history[pos] = token;
    qw_prompt_lookup_advance(&e->lookup, e->token_history, pos + 1);
    if (e->opt.kv_dtype == QW_KV_INT8) {
        qw_kv_paged_sync_identity_seq0(&e->kv_i8, pos, pos + 1);
    }
    qw_eng_store_pos(e, pos + 1);
    e->live_logits = e->sc.logits;
    e->logits_valid = 1;
    return 0;
}

int qw_eng_step_one_token(qw_engine *e, int32_t token, int compute_logits) {
    int pos = qw_eng_load_pos(e);
    if (token < 0 || token >= e->w->cfg.vocab_size || pos >= e->max_context) {
        return -1;
    }
    if (qw_eng_ensure_gdn_bank0(e) != 0) return -1;
    const qw_weights *w = e->w;
    qw_scratch *s = &e->sc;
    cudaStream_t st = e->stream;
    const float eps = w->cfg.rms_norm_eps;
    const float theta = w->cfg.rope_theta;
    const int do_dump = (e->dumper != NULL && pos >= e->dump_from_pos);
    const int do_dump_layers = (do_dump && e->dump_layers);

    if (e->h2d_stage_pending[0]) {
        if (cudaEventSynchronize(e->h2d_stage_done[0]) != cudaSuccess) return -1;
        e->h2d_stage_pending[0] = 0;
    }
    if (e->h2d_pending) {
        if (cudaEventSynchronize(e->h2d_done) != cudaSuccess) return -1;
        e->h2d_pending = 0;
    }

    /* Prepare both host staging buffers before launching any H2D copy. */
    if (e->opt.kv_dtype == QW_KV_INT8 && !e->batch_mode) {
        int lo_lb = (e->mtp.enabled && pos > 0) ? ((pos - 1) >> 2) : (pos >> 2);
        qw_eng_radix_prepare_b1_write(e, lo_lb, (pos >> 2) + 1);
    }
    const uint16_t *emb = w->host_embed_tokens + (size_t)token * 2048u;
    for (int stream_i = 0; stream_i < 4; stream_i++) {
        memcpy(e->h_embed_hc + (size_t)stream_i * 2048u, emb, 2048u * sizeof(uint16_t));
    }
    qw_ple_state next_ple = e->ple_host_state;
    int64_t ple_rows[QW_PLE_HEADS];
    qw_ple_hash_tokens(
        &next_ple, &token, 1,
        w->ple_multipliers, w->ple_head_vocab_sizes, w->ple_head_offsets, ple_rows);
    if (qw_ple_gather_fp8(w->host_ple_table, w->ple_table_rows, ple_rows, 1, e->h_ple_fp8) != 0) {
        return -1;
    }

    if (cudaMemcpyAsync(s->res_hc, e->h_embed_hc, 8192u * sizeof(uint16_t),
                        cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(s->ple_fp8, e->h_ple_fp8, 2048u, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaEventRecord(e->h2d_done, st) != cudaSuccess) {
        cudaStreamSynchronize(st);
        return -1;
    }
    e->h2d_pending = 1;
    e->ple_host_state = next_ple;

    if (do_dump_layers) {
        if (cudaStreamSynchronize(st) != cudaSuccess) return -1;
        if (qw_dumper_append_bf16_gpu(e->dumper, "L00.in", "in", 0, s->res_hc, 8192, pos) != 0) return -1;
    }

    int gdn_i = 0;
    int qsa_i = 0;
    char tname[48];
    const int i8d = w->dense_is_int8;
    const int i8kv = (e->opt.kv_dtype == QW_KV_INT8);

    for (int l = 0; l < QW_MAX_LAYERS; l++) {
        const qw_layer_weights *lw = &w->layers[l];

        if (l == w->cfg.ple_layer_idx) {
            cudaError_t perr = qw_dequant_fp8_to_bf16_naive(s->ple_fp8, s->ple_emb, 2048u, st);
            if (perr == cudaSuccess) {
                perr = i8d
                    ? qw_ple_chunk_i8_naive(
                          s->ple_emb, s->res_hc,
                          w->ple.key_proj_i8.q, w->ple.key_proj_i8.scale,
                          w->ple.value_proj_i8.q, w->ple.value_proj_i8.scale,
                          w->ple.norm_key, w->ple.norm_query, w->ple.norm_conv, w->ple.conv1d,
                          e->ple_conv_state, s->ple_out,
                          s->ple_key, s->ple_query, s->ple_val, s->ple_gated, s->ple_norm_conv,
                          1, eps, st)
                    : qw_ple_step_naive(
                          s->ple_emb, s->res_hc,
                          w->ple.key_proj, w->ple.value_proj,
                          w->ple.norm_key, w->ple.norm_query, w->ple.norm_conv, w->ple.conv1d,
                          e->ple_conv_state, s->ple_out,
                          s->ple_key, s->ple_query, s->ple_val, s->ple_gated, s->ple_norm_conv,
                          eps, st);
            }
            if (perr != cudaSuccess) return -1;
            if (do_dump_layers) {
                if (cudaStreamSynchronize(st) != cudaSuccess) return -1;
                if (qw_dumper_append_bf16_gpu(e->dumper, "L01.ple", "ple", 1, s->ple_out, 8192, pos) != 0) return -1;
            }
            if (qw_add_bf16_inplace_naive(s->res_hc, s->ple_out, 8192, st) != cudaSuccess) return -1;
        }

        cudaError_t err = i8d
            ? qw_hc_mix_chunk_i8_naive(
                  s->res_hc, lw->attn_hc.hc_norm,
                  lw->attn_hc.mix_down_i8.q, lw->attn_hc.mix_down_i8.scale,
                  lw->attn_hc.mix_up_i8.q, lw->attn_hc.mix_up_i8.scale,
                  lw->attn_hc.block_inject_i8.q, lw->attn_hc.block_inject_i8.scale,
                  s->cur, s->inject, s->hc_xn, s->hc_lo, s->hc_up, 1, eps, st)
            : qw_hc_mix_naive(
                  s->res_hc, lw->attn_hc.hc_norm, lw->attn_hc.mix_down,
                  lw->attn_hc.mix_up, lw->attn_hc.block_inject,
                  s->cur, s->inject, s->hc_xn, s->hc_lo, s->hc_up, eps, st);
        if (err != cudaSuccess) return -1;

        if (!lw->is_qsa) {
            if (i8d) {
                if (qw_gemv_i8_naive(lw->gdn.in_proj_qkv_i8.q, lw->gdn.in_proj_qkv_i8.scale, s->cur, s->qkv, 8192, 2048, st) != cudaSuccess ||
                    qw_gemv_i8_naive(lw->gdn.in_proj_z_i8.q, lw->gdn.in_proj_z_i8.scale, s->cur, s->z, 4096, 2048, st) != cudaSuccess ||
                    qw_gemv_i8_naive(lw->gdn.in_proj_b_i8.q, lw->gdn.in_proj_b_i8.scale, s->cur, s->b, 32, 2048, st) != cudaSuccess ||
                    qw_gemv_i8_naive(lw->gdn.in_proj_a_i8.q, lw->gdn.in_proj_a_i8.scale, s->cur, s->a, 32, 2048, st) != cudaSuccess) {
                    return -1;
                }
            } else {
                if (qw_gemv_bf16_naive(lw->gdn.in_proj_qkv, s->cur, s->qkv, 8192, 2048, st) != cudaSuccess ||
                    qw_gemv_bf16_naive(lw->gdn.in_proj_z, s->cur, s->z, 4096, 2048, st) != cudaSuccess ||
                    qw_gemv_bf16_naive(lw->gdn.in_proj_b, s->cur, s->b, 32, 2048, st) != cudaSuccess ||
                    qw_gemv_bf16_naive(lw->gdn.in_proj_a, s->cur, s->a, 32, 2048, st) != cudaSuccess) {
                    return -1;
                }
            }
            if (qw_gdn_conv1d_step_naive(s->qkv, lw->gdn.conv1d, e->gdn_conv_states[gdn_i], s->qkv_conv, st) != cudaSuccess ||
                qw_gdn_recurrent_step_naive(
                    s->qkv_conv, s->b, s->a, lw->gdn.a_log, lw->gdn.dt_bias,
                    e->gdn_states[gdn_i], s->gdn_core, st) != cudaSuccess ||
                qw_rmsnorm_gated_bf16_naive(s->gdn_core, s->z, lw->gdn.norm, s->gdn_normed, 32, 128, eps, st) != cudaSuccess) {
                return -1;
            }
            err = i8d
                ? qw_gemv_i8_naive(lw->gdn.out_proj_i8.q, lw->gdn.out_proj_i8.scale, s->gdn_normed, s->branch_out, 2048, 4096, st)
                : qw_gemv_bf16_naive(lw->gdn.out_proj, s->gdn_normed, s->branch_out, 2048, 4096, st);
            if (err != cudaSuccess) return -1;
            gdn_i++;
        } else {
            err = i8d
                ? qw_gemv_i8_naive(lw->qsa.idx_qk_proj_i8.q, lw->qsa.idx_qk_proj_i8.scale, s->cur, s->idx_qk, 640, 2048, st)
                : qw_gemv_bf16_naive(lw->qsa.idx_qk_proj, s->cur, s->idx_qk, 640, 2048, st);
            if (err != cudaSuccess) return -1;
            err = i8kv
                ? qw_qsa_indexer_chunk_i8_naive_ex(
                      s->idx_qk, lw->qsa.idx_q_norm, lw->qsa.idx_k_norm,
                      pos, e->rope_delta, 1, e->max_blocks, eps, theta,
                      e->kv_i8.tail_buf[qsa_i], e->d_qsa_tail_pos3d + (size_t)qsa_i * 3u,
                      e->kv_i8.pooled_k_q[qsa_i], e->kv_i8.pooled_k_s[qsa_i],
                      s->iq, s->idx_scores, s->topk_idx, st)
                : qw_qsa_indexer_step_naive(
                      s->idx_qk, lw->qsa.idx_q_norm, lw->qsa.idx_k_norm,
                      pos, e->max_blocks, eps, theta,
                      e->qsa_tail[qsa_i], e->qsa_pooled_k[qsa_i],
                      s->iq, s->idx_scores, s->topk_idx, st);
            if (err != cudaSuccess) return -1;
            if (do_dump_layers) {
                if (cudaStreamSynchronize(st) != cudaSuccess) return -1;
                snprintf(tname, sizeof(tname), "L%02d.qsa_idx", l);
                if (qw_dumper_append_i32_gpu(e->dumper, tname, "qsa_idx", l, s->topk_idx, QW_QSA_TOPK_LEN, pos) != 0) return -1;
            }
            if (i8d) {
                if (qw_gemv_i8_naive(lw->qsa.q_proj_i8.q, lw->qsa.q_proj_i8.scale, s->cur, s->qg, 8192, 2048, st) != cudaSuccess ||
                    qw_gemv_i8_naive(lw->qsa.k_proj_i8.q, lw->qsa.k_proj_i8.scale, s->cur, s->k_raw, 512, 2048, st) != cudaSuccess ||
                    qw_gemv_i8_naive(lw->qsa.v_proj_i8.q, lw->qsa.v_proj_i8.scale, s->cur, s->v_raw, 512, 2048, st) != cudaSuccess) {
                    return -1;
                }
            } else {
                if (qw_gemv_bf16_naive(lw->qsa.q_proj, s->cur, s->qg, 8192, 2048, st) != cudaSuccess ||
                    qw_gemv_bf16_naive(lw->qsa.k_proj, s->cur, s->k_raw, 512, 2048, st) != cudaSuccess ||
                    qw_gemv_bf16_naive(lw->qsa.v_proj, s->cur, s->v_raw, 512, 2048, st) != cudaSuccess) {
                    return -1;
                }
            }
            if (i8kv) {
                if (qw_qsa_prep_kv_chunk_i8_naive_ex(
                        s->qg, s->k_raw, s->v_raw, lw->qsa.q_norm, lw->qsa.k_norm,
                        pos, e->rope_delta, 1, e->kv_i8.hot_blocks, eps, theta, s->q, s->gate,
                        e->kv_i8.vram_kv[qsa_i], e->kv_i8.host_kv_dev[qsa_i], e->kv_i8.vram_slot[qsa_i], st) != cudaSuccess ||
                    qw_qsa_attn_chunk_i8_naive(
                        s->q, s->gate,
                        e->kv_i8.vram_kv[qsa_i], e->kv_i8.host_kv_dev[qsa_i], e->kv_i8.vram_slot[qsa_i],
                        s->topk_idx, s->attn_gated, 1, st) != cudaSuccess) {
                    return -1;
                }
            } else {
                if (qw_qsa_prep_kv_step_naive(
                        s->qg, s->k_raw, s->v_raw, lw->qsa.q_norm, lw->qsa.k_norm,
                        pos, eps, theta, s->q, s->gate,
                        e->qsa_k_cache[qsa_i], e->qsa_v_cache[qsa_i], st) != cudaSuccess ||
                    qw_qsa_attn_step_naive(
                        s->q, s->gate, e->qsa_k_cache[qsa_i], e->qsa_v_cache[qsa_i],
                        s->topk_idx, s->attn_gated, st) != cudaSuccess) {
                    return -1;
                }
            }
            err = i8d
                ? qw_gemv_i8_naive(lw->qsa.o_proj_i8.q, lw->qsa.o_proj_i8.scale, s->attn_gated, s->branch_out, 2048, 4096, st)
                : qw_gemv_bf16_naive(lw->qsa.o_proj, s->attn_gated, s->branch_out, 2048, 4096, st);
            if (err != cudaSuccess) return -1;
            qsa_i++;
        }

        if (do_dump_layers) {
            if (cudaStreamSynchronize(st) != cudaSuccess) return -1;
            snprintf(tname, sizeof(tname), "L%02d.attn", l);
            if (qw_dumper_append_bf16_gpu(e->dumper, tname, "attn", l, s->branch_out, 2048, pos) != 0) return -1;
        }

        if (qw_hc_scatter_add_naive(s->res_hc, s->branch_out, s->inject, st) != cudaSuccess) return -1;

        err = i8d
            ? qw_hc_mix_chunk_i8_naive(
                  s->res_hc, lw->mlp_hc.hc_norm,
                  lw->mlp_hc.mix_down_i8.q, lw->mlp_hc.mix_down_i8.scale,
                  lw->mlp_hc.mix_up_i8.q, lw->mlp_hc.mix_up_i8.scale,
                  lw->mlp_hc.block_inject_i8.q, lw->mlp_hc.block_inject_i8.scale,
                  s->cur, s->inject, s->hc_xn, s->hc_lo, s->hc_up, 1, eps, st)
            : qw_hc_mix_naive(
                  s->res_hc, lw->mlp_hc.hc_norm, lw->mlp_hc.mix_down,
                  lw->mlp_hc.mix_up, lw->mlp_hc.block_inject,
                  s->cur, s->inject, s->hc_xn, s->hc_lo, s->hc_up, eps, st);
        if (err != cudaSuccess) return -1;

        err = i8d
            ? qw_gemv_i8_naive(lw->moe.router_gate_i8.q, lw->moe.router_gate_i8.scale, s->cur, s->router_logits, 256, 2048, st)
            : qw_gemv_bf16_naive(lw->moe.router_gate, s->cur, s->router_logits, 256, 2048, st);
        if (err != cudaSuccess || qw_moe_router_topk_naive(s->router_logits, s->top_idx, s->top_w, st) != cudaSuccess) {
            return -1;
        }
        if (do_dump_layers) {
            if (cudaStreamSynchronize(st) != cudaSuccess) return -1;
            snprintf(tname, sizeof(tname), "L%02d.router", l);
            if (qw_dumper_append_bf16_gpu(e->dumper, tname, "router", l, s->router_logits, 256, pos) != 0) return -1;
        }
        if (qw_moe_experts_nvfp4_naive(
                s->cur, s->top_idx, s->top_w,
                lw->moe.gate_up.qdata, lw->moe.gate_up.scales, lw->moe.gate_up.tensor_scale,
                lw->moe.down.qdata, lw->moe.down.scales, lw->moe.down.tensor_scale,
                s->exp_act, s->exp_out, s->moe_out, st) != cudaSuccess) {
            return -1;
        }
        err = i8d
            ? qw_moe_shared_and_add_chunk_i8_naive(
                  s->cur, s->moe_out,
                  lw->moe.shared_gate_i8.q, lw->moe.shared_gate_i8.scale,
                  lw->moe.shared_up_i8.q, lw->moe.shared_up_i8.scale,
                  lw->moe.shared_down_i8.q, lw->moe.shared_down_i8.scale,
                  lw->moe.shared_gate_inp_i8.q, lw->moe.shared_gate_inp_i8.scale,
                  s->sh_gate, s->sh_up, s->sh_down, s->sh_scalar, s->branch_out, 1, st)
            : qw_moe_shared_and_add_naive(
                  s->cur, s->moe_out,
                  lw->moe.shared_gate, lw->moe.shared_up, lw->moe.shared_down, lw->moe.shared_gate_inp,
                  s->sh_gate, s->sh_up, s->sh_down, s->sh_scalar, s->branch_out, st);
        if (err != cudaSuccess) return -1;
        if (do_dump_layers) {
            if (cudaStreamSynchronize(st) != cudaSuccess) return -1;
            snprintf(tname, sizeof(tname), "L%02d.mlp", l);
            if (qw_dumper_append_bf16_gpu(e->dumper, tname, "mlp", l, s->branch_out, 2048, pos) != 0) return -1;
        }

        if (qw_hc_scatter_add_naive(s->res_hc, s->branch_out, s->inject, st) != cudaSuccess) return -1;

        if (do_dump_layers) {
            if (cudaStreamSynchronize(st) != cudaSuccess) return -1;
            snprintf(tname, sizeof(tname), "L%02d.out", l);
            if (qw_dumper_append_bf16_gpu(e->dumper, tname, "out", l, s->res_hc, 8192, pos) != 0) return -1;
        }
    }

    if (compute_logits || do_dump) {
        cudaError_t err = i8d
            ? qw_hc_mix_chunk_i8_naive(
                  s->res_hc, w->final_hc.hc_norm,
                  w->final_hc.mix_down_i8.q, w->final_hc.mix_down_i8.scale,
                  w->final_hc.mix_up_i8.q, w->final_hc.mix_up_i8.scale,
                  NULL, NULL, s->final_hidden, NULL, s->hc_xn, s->hc_lo, s->hc_up, 1, eps, st)
            : qw_hc_mix_naive(
                  s->res_hc, w->final_hc.hc_norm, w->final_hc.mix_down, w->final_hc.mix_up, NULL,
                  s->final_hidden, NULL, s->hc_xn, s->hc_lo, s->hc_up, eps, st);
        if (err == cudaSuccess) {
            err = i8d
                ? qw_gemv_i8_to_f32_naive(w->lm_head_i8.q, w->lm_head_i8.scale, s->final_hidden, s->logits, w->cfg.vocab_size, 2048, st)
                : qw_gemv_bf16_to_f32_naive(w->lm_head, s->final_hidden, s->logits, w->cfg.vocab_size, 2048, st);
        }
        if (err != cudaSuccess) return -1;
        e->live_logits = s->logits;
        e->logits_valid = 1;
        if (do_dump) {
            if (cudaStreamSynchronize(st) != cudaSuccess) return -1;
            if (qw_dumper_append_bf16_gpu(e->dumper, "final_hidden", "final_hidden", QW_MAX_LAYERS,
                                          s->final_hidden, 2048, pos) != 0 ||
                qw_dumper_append_f32_gpu(e->dumper, "logits", "logits", QW_MAX_LAYERS + 1,
                                         s->logits, w->cfg.vocab_size, pos) != 0) {
                return -1;
            }
        }
    } else {
        e->logits_valid = 0;
    }

    if (e->mtp.enabled) {
        if (pos > 0) {
            if (cudaMemcpyAsync(e->mtp.verify_res_hc, s->res_hc, 8192u * sizeof(uint16_t),
                                cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
                qw_eng_mtp_advance_kv_only(e, &token, e->mtp.last_res_hc, pos - 1, 1) != 0 ||
                cudaMemcpyAsync(e->mtp.last_res_hc, e->mtp.verify_res_hc, 8192u * sizeof(uint16_t),
                                cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                return -1;
            }
        } else {
            if (cudaMemcpyAsync(e->mtp.last_res_hc, s->res_hc, 8192u * sizeof(uint16_t),
                                cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                return -1;
            }
            e->mtp.kv_pos = 0;
        }
    }

    e->token_history[pos] = token;
    qw_prompt_lookup_advance(&e->lookup, e->token_history, pos + 1);
    if (e->opt.kv_dtype == QW_KV_INT8) {
        qw_kv_paged_sync_identity_seq0(&e->kv_i8, pos, pos + 1);
    }
    qw_eng_store_pos(e, pos + 1);
    return 0;
}

int qw_decode(qw_engine *e, int32_t token) {
    if (!e) return -1;
    if (!e->batch_mode) qw_eng_ensure_active_slot_unoccupied(e);
    int pos = qw_eng_load_pos(e);
    if (e->use_fast_decode && (e->dumper == NULL || !e->dump_layers)) {
        if (qw_eng_step_one_token_fast_graph(e, token) != 0) return -1;
        if (e->dumper != NULL && pos >= e->dump_from_pos) {
            if (cudaStreamSynchronize(e->stream) != cudaSuccess) return -1;
            e->h2d_pending = 0;
            if (qw_dumper_append_bf16_gpu(e->dumper, "final_hidden", "final_hidden", QW_MAX_LAYERS,
                                          e->sc.final_hidden, 2048, pos) != 0 ||
                qw_dumper_append_f32_gpu(e->dumper, "logits", "logits", QW_MAX_LAYERS + 1,
                                         e->sc.logits, e->w->cfg.vocab_size, pos) != 0) {
                return -1;
            }
        }
        return 0;
    }
    if (qw_eng_step_one_token(e, token, 1) != 0) return -1;
    return (cudaStreamSynchronize(e->stream) == cudaSuccess) ? 0 : -1;
}

int qw_eng_recompute_logits_from_final_hidden(qw_engine *e) {
    cudaError_t err;
    if (e->w->dense_is_int8) {
        err = e->use_fast_decode
            ? qw_gemv_i8_to_f32_fast(e->w->lm_head_i8.q, e->w->lm_head_i8.scale, e->sc.final_hidden,
                                     e->sc.logits, e->w->cfg.vocab_size, 2048, e->stream)
            : qw_gemv_i8_to_f32_naive(e->w->lm_head_i8.q, e->w->lm_head_i8.scale, e->sc.final_hidden,
                                      e->sc.logits, e->w->cfg.vocab_size, 2048, e->stream);
    } else {
        err = e->use_fast_decode
            ? qw_gemv_bf16_to_f32_fast(e->w->lm_head, e->sc.final_hidden, e->sc.logits,
                                       e->w->cfg.vocab_size, 2048, e->stream)
            : qw_gemv_bf16_to_f32_naive(e->w->lm_head, e->sc.final_hidden, e->sc.logits,
                                        e->w->cfg.vocab_size, 2048, e->stream);
    }
    if (err != cudaSuccess) {
        e->logits_valid = 0;
        return -1;
    }
    e->live_logits = e->sc.logits;
    e->logits_valid = 1;
    return 0;
}
