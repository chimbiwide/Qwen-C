#include "engine_internal.h"
#include "kernels/dense_i8.h"
#include "kernels/dequant.h"
#include "kernels/gdn.h"
#include "kernels/gdn_fast.h"
#include "kernels/gdn_wy.h"
#include "kernels/gemm_naive.h"
#include "kernels/gemm_tc.h"
#include "kernels/gemv.h"
#include "kernels/gemv_fast.h"
#include "kernels/hc.h"
#include "kernels/hc_fast.h"
#include "kernels/moe.h"
#include "kernels/moe_chunk.h"
#include "kernels/moe_tc.h"
#include "kernels/norm.h"
#include "kernels/ple.h"
#include "kernels/ple_fast.h"
#include "kernels/prefill_ops.h"
#include "kernels/qsa.h"
#include "kernels/qsa_i8.h"
#include "kernels/qsa_prefill.h"

#include <string.h>

/*
 * Unified chunked prefill execution for 1 <= T <= QW_PREFILL_CHUNK tokens:
 * - paged == 0: legacy B=1 identity-mapped path (seq_id == 0, supports both INT8 & BF16 KV and fast/naive).
 * - paged == 1: continuous-batching paged path for any active seq_id in 0..3 on QW_KV_INT8!
 * - sbuf != NULL: consumes pre-staged pinned buffers from qw_ple_async slot `stage_slot` (zero CPU stall!).
 * - sbuf == NULL: stages synchronously into stage_slot 0.
 */
int qw_eng_step_chunk_staged_ex(
    qw_engine *e,
    int seq_id,
    int paged,
    const int32_t *tokens,
    const qw_ple_stage_buf *sbuf,
    int stage_slot,
    const uint16_t *vis_embeds_in,
    int n_vis_avail,
    int *vis_cursor_io,
    const int32_t *h_pos3d_in,
    int T,
    int compute_last_logits
) {
    qw_batch_seq *sq = &e->seq[seq_id];
    int start_pos = paged ? sq->pos : qw_eng_load_pos(e);
    if (T <= 0 || T > e->sc.max_chunk || T > e->max_context - start_pos) return -1;
    const qw_weights *w = e->w;
    qw_scratch *s = &e->sc;
    cudaStream_t st = e->stream;
    const float eps = w->cfg.rms_norm_eps;
    const float theta = w->cfg.rope_theta;
    const int img_tok_id = w->vision.loaded ? w->vision.cfg.image_token_id : 248056;

    const uint16_t *pinned_embed = NULL;
    const uint8_t *pinned_ple = NULL;
    const int32_t *pinned_pos3d = NULL;
    qw_ple_state next_ple = paged ? sq->ple_host_state : e->ple_host_state;
    int next_vis_cur = vis_cursor_io ? *vis_cursor_io : 0;

    if (sbuf != NULL) {
        if (sbuf->status != 0 || sbuf->n_tokens != T) return -1;
        pinned_embed = sbuf->h_embed;
        pinned_ple = sbuf->h_ple_fp8;
        pinned_pos3d = sbuf->has_pos3d ? sbuf->h_pos3d : NULL;
        next_ple = sbuf->ple_state_out;
        next_vis_cur = sbuf->vis_cursor_out;
    } else {
        if (stage_slot < 0 || stage_slot >= QW_PLE_STAGE_SLOTS) stage_slot = 0;
        for (int t = 0; t < T; t++) {
            if (tokens[t] < 0 || tokens[t] >= w->cfg.vocab_size) return -1;
        }
        if (e->h2d_stage_pending[stage_slot]) {
            if (cudaEventSynchronize(e->h2d_stage_done[stage_slot]) != cudaSuccess) return -1;
            e->h2d_stage_pending[stage_slot] = 0;
        }
        if (stage_slot == 0 && e->h2d_pending) {
            if (cudaEventSynchronize(e->h2d_done) != cudaSuccess) return -1;
            e->h2d_pending = 0;
        }
        for (int t = 0; t < T; t++) {
            const uint16_t *emb;
            if (vis_embeds_in != NULL && tokens[t] == img_tok_id) {
                if (next_vis_cur >= n_vis_avail) return -1;
                emb = vis_embeds_in + (size_t)next_vis_cur * 2048u;
                next_vis_cur++;
            } else {
                emb = w->host_embed_tokens + (size_t)tokens[t] * 2048u;
            }
            memcpy(e->h_embed_stage[stage_slot] + (size_t)t * 2048u, emb, 2048u * sizeof(uint16_t));
        }
        qw_ple_hash_tokens(
            &next_ple, tokens, T,
            w->ple_multipliers, w->ple_head_vocab_sizes, w->ple_head_offsets, e->h_ple_rows);
        if (qw_ple_gather_fp8(w->host_ple_table, w->ple_table_rows, e->h_ple_rows, T, e->h_ple_fp8_stage[stage_slot]) != 0) {
            return -1;
        }
        if (h_pos3d_in != NULL) {
            memcpy(e->h_pos3d_stage[stage_slot], h_pos3d_in, (size_t)T * 3u * sizeof(int32_t));
            pinned_pos3d = e->h_pos3d_stage[stage_slot];
        }
        pinned_embed = e->h_embed_stage[stage_slot];
        pinned_ple = e->h_ple_fp8_stage[stage_slot];
    }

    const int32_t *d_blk_table = NULL;
    int force_cold = 0;
    if (paged) {
        int start_lb = start_pos >> 2;
        int end_lb = (start_pos + T + 3) >> 2;
        int32_t pinned_blks[QW_MAX_BATCH * 4 + 4];
        int n_pinned = qw_eng_batch_collect_pinned_blks(e, -1, pinned_blks, QW_MAX_BATCH * 4);

        /* Defensive CoW before mutating a shared partial trunk block or MTP layer-10 tail block. */
        if ((start_pos & 3) != 0) {
            int32_t cur_pb = e->kv_i8.blk_tables_host[seq_id][start_lb];
            if (cur_pb >= 0 && e->kv_i8.phys_refcnt[cur_pb] > 1u) {
                if (qw_kv_paged_cow_block(&e->kv_i8, seq_id, start_lb, pinned_blks, n_pinned, st) != 0) {
                    return -1;
                }
                if (seq_id == 0) sq->is_identity = 0;
                pinned_blks[n_pinned++] = e->kv_i8.blk_tables_host[seq_id][start_lb];
            }
        } else if (e->mtp.enabled && start_pos > 0) {
            int mtp_lb = (start_pos - 1) >> 2;
            int32_t mpb = e->kv_i8.blk_tables_host[seq_id][mtp_lb];
            if (mpb >= 0 && e->kv_i8.phys_refcnt[mpb] > 1u) {
                if (qw_kv_paged_cow_block(&e->kv_i8, seq_id, mtp_lb, pinned_blks, n_pinned, st) != 0) {
                    return -1;
                }
                if (seq_id == 0) sq->is_identity = 0;
                pinned_blks[n_pinned++] = e->kv_i8.blk_tables_host[seq_id][mtp_lb];
            }
        }

        int pref_id = (seq_id == 0 && sq->is_identity);
        if (qw_kv_paged_ensure_range(&e->kv_i8, seq_id, start_lb, end_lb, pref_id,
                                     pinned_blks, n_pinned, st) != 0) {
            return -1;
        }
        if (sq->blk_table_synced_blks < start_lb) {
            if (qw_kv_paged_upload_table(&e->kv_i8, seq_id, sq->blk_table_synced_blks, start_lb, st) != 0) {
                return -1;
            }
        }
        if (end_lb > sq->blk_table_synced_blks) sq->blk_table_synced_blks = end_lb;
        if (seq_id == 0 && sq->is_identity) {
            for (int lb = start_lb; lb < end_lb; lb++) {
                int32_t pb = e->kv_i8.blk_tables_host[0][lb];
                if (pb != lb || (e->kv_i8.phys_to_hot[pb] >= 0 && e->kv_i8.phys_to_hot[pb] != (lb % e->kv_i8.hot_blocks))) {
                    sq->is_identity = 0;
                    break;
                }
            }
        }
        d_blk_table = e->kv_i8.blk_tables_dev[seq_id];
        force_cold = qw_kv_paged_seq_has_cold(&e->kv_i8, seq_id, end_lb);
    } else if (e->opt.kv_dtype == QW_KV_INT8) {
        int lo_lb = (e->mtp.enabled && start_pos > 0) ? ((start_pos - 1) >> 2) : (start_pos >> 2);
        int hi_lb = (start_pos + T + 3) >> 2;
        qw_eng_radix_prepare_b1_write(e, lo_lb, hi_lb);
    }

    const int32_t *d_pos3d_arg = NULL;
    if (pinned_pos3d != NULL) {
        if (cudaMemcpyAsync(e->d_pos3d, pinned_pos3d, (size_t)T * 3u * sizeof(int32_t),
                            cudaMemcpyHostToDevice, st) != cudaSuccess) {
            return -1;
        }
        d_pos3d_arg = e->d_pos3d;
    }

    if (cudaMemcpyAsync(s->cur, pinned_embed, (size_t)T * 2048u * sizeof(uint16_t),
                        cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(s->ple_fp8, pinned_ple, (size_t)T * 2048u, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        qw_embed_repeat_hc_chunk_fast(s->cur, s->res_hc, T, st) != cudaSuccess) {
        cudaStreamSynchronize(st);
        return -1;
    }
    if (!e->mtp.enabled) {
        if (cudaEventRecord(e->h2d_stage_done[stage_slot], st) != cudaSuccess) {
            cudaStreamSynchronize(st);
            return -1;
        }
        e->h2d_stage_pending[stage_slot] = 1;
    }

    if (!paged || seq_id == 0) {
        if (qw_eng_ensure_gdn_bank0(e) != 0) return -1;
    }

    uint16_t *ple_conv = paged ? sq->ple_conv_state : e->ple_conv_state;
    float *const *gdn_states = paged ? sq->gdn_states : e->gdn_states;
    uint16_t *const *gdn_convs = paged ? sq->gdn_conv_states : e->gdn_conv_states;
    int32_t *d_tail_pos3d_base = paged ? sq->d_qsa_tail_pos3d : e->d_qsa_tail_pos3d;
    int seq_rope_delta = paged ? sq->rope_delta : e->rope_delta;

    int gdn_i = 0;
    int qsa_i = 0;
    const int i8d = w->dense_is_int8;
    const int i8kv = (e->opt.kv_dtype == QW_KV_INT8);
    const int fast_pf = paged ? 1 : e->use_fast_prefill;
    const int use_w8a8 = (fast_pf && i8d && T >= 64 && qw_gemm_i8_tc_use_w8a8());
    int8_t *cur_q_buf = (int8_t *)s->hc_up;
    float *cur_s_buf = (float *)((uint8_t *)s->hc_up + (((size_t)T * 2048u + 255u) & ~(size_t)255u));
    int8_t *out_q_buf = (int8_t *)s->hc_up;
    float *out_s_buf = (float *)((uint8_t *)s->hc_up + (((size_t)T * 4096u + 255u) & ~(size_t)255u));
    int pending_scatter = 0;

    for (int l = 0; l < QW_MAX_LAYERS; l++) {
        const qw_layer_weights *lw = &w->layers[l];

        if (l == w->cfg.ple_layer_idx) {
            if (pending_scatter) {
                if (qw_hc_scatter_add_chunk_fast(s->res_hc, s->branch_out, s->inject, T, st) != cudaSuccess) {
                    return -1;
                }
                pending_scatter = 0;
            }
            cudaError_t perr = qw_dequant_fp8_to_bf16_naive(s->ple_fp8, s->ple_emb, (size_t)T * 2048u, st);
            if (perr == cudaSuccess) {
                if (fast_pf) {
                    perr = i8d
                        ? qw_ple_chunk_i8_fast(
                              s->ple_emb, s->res_hc,
                              w->ple.key_proj_i8.q, w->ple.key_proj_i8.scale,
                              w->ple.value_proj_i8.q, w->ple.value_proj_i8.scale,
                              w->ple.norm_key, w->ple.norm_query, w->ple.norm_conv, w->ple.conv1d,
                              ple_conv, s->ple_out,
                              s->ple_key, s->ple_query, s->ple_val, s->ple_gated, s->ple_norm_conv,
                              T, eps, st)
                        : qw_ple_chunk_bf16_fast(
                              s->ple_emb, s->res_hc,
                              w->ple.key_proj, w->ple.value_proj,
                              w->ple.norm_key, w->ple.norm_query, w->ple.norm_conv, w->ple.conv1d,
                              ple_conv, s->ple_out,
                              s->ple_key, s->ple_query, s->ple_val, s->ple_gated, s->ple_norm_conv,
                              T, eps, st);
                } else {
                    perr = i8d
                        ? qw_ple_chunk_i8_naive(
                              s->ple_emb, s->res_hc,
                              w->ple.key_proj_i8.q, w->ple.key_proj_i8.scale,
                              w->ple.value_proj_i8.q, w->ple.value_proj_i8.scale,
                              w->ple.norm_key, w->ple.norm_query, w->ple.norm_conv, w->ple.conv1d,
                              ple_conv, s->ple_out,
                              s->ple_key, s->ple_query, s->ple_val, s->ple_gated, s->ple_norm_conv,
                              T, eps, st)
                        : qw_ple_chunk_naive(
                              s->ple_emb, s->res_hc,
                              w->ple.key_proj, w->ple.value_proj,
                              w->ple.norm_key, w->ple.norm_query, w->ple.norm_conv, w->ple.conv1d,
                              ple_conv, s->ple_out,
                              s->ple_key, s->ple_query, s->ple_val, s->ple_gated, s->ple_norm_conv,
                              T, eps, st);
                }
            }
            if (perr != cudaSuccess ||
                qw_add_bf16_inplace_naive(s->res_hc, s->ple_out, T * 8192, st) != cudaSuccess) {
                return -1;
            }
        }

        cudaError_t err;
        if (fast_pf) {
            if (i8d) {
                err = qw_hc_mix_chunk_i8_fused(
                    s->res_hc,
                    pending_scatter ? s->branch_out : NULL,
                    pending_scatter ? s->inject : NULL,
                    lw->attn_hc.hc_norm,
                    lw->attn_hc.mix_down_i8.q, lw->attn_hc.mix_down_i8.scale,
                    lw->attn_hc.mix_up_i8.q, lw->attn_hc.mix_up_i8.scale,
                    lw->attn_hc.block_inject_i8.q, lw->attn_hc.block_inject_i8.scale,
                    s->cur, s->inject, s->hc_xn, s->hc_lo, s->hc_up,
                    use_w8a8 ? cur_q_buf : NULL,
                    use_w8a8 ? cur_s_buf : NULL,
                    T, eps, st);
                pending_scatter = 0;
            } else {
                err = qw_hc_mix_chunk_bf16_fast(
                    s->res_hc, lw->attn_hc.hc_norm, lw->attn_hc.mix_down,
                    lw->attn_hc.mix_up, lw->attn_hc.block_inject,
                    s->cur, s->inject, s->hc_xn, s->hc_lo, s->hc_up, T, eps, st);
            }
        } else {
            err = i8d
                ? qw_hc_mix_chunk_i8_naive(
                      s->res_hc, lw->attn_hc.hc_norm,
                      lw->attn_hc.mix_down_i8.q, lw->attn_hc.mix_down_i8.scale,
                      lw->attn_hc.mix_up_i8.q, lw->attn_hc.mix_up_i8.scale,
                      lw->attn_hc.block_inject_i8.q, lw->attn_hc.block_inject_i8.scale,
                      s->cur, s->inject, s->hc_xn, s->hc_lo, s->hc_up, T, eps, st)
                : qw_hc_mix_chunk_naive(
                      s->res_hc, lw->attn_hc.hc_norm, lw->attn_hc.mix_down,
                      lw->attn_hc.mix_up, lw->attn_hc.block_inject,
                      s->cur, s->inject, s->hc_xn, s->hc_lo, s->hc_up, T, eps, st);
        }
        if (err != cudaSuccess) return -1;

        if (!lw->is_qsa) {
            if (fast_pf) {
                if (i8d) {
                    if (use_w8a8) {
                        if (qw_gemm_i8_tc_preq(lw->gdn.in_proj_qkv_i8.q, lw->gdn.in_proj_qkv_i8.scale, cur_q_buf, cur_s_buf, s->qkv, T, 8192, 2048, st) != cudaSuccess ||
                            qw_gemm_i8_tc_preq(lw->gdn.in_proj_z_i8.q, lw->gdn.in_proj_z_i8.scale, cur_q_buf, cur_s_buf, s->z, T, 4096, 2048, st) != cudaSuccess ||
                            qw_gemm_i8_tc(lw->gdn.in_proj_b_i8.q, lw->gdn.in_proj_b_i8.scale, s->cur, s->b, T, 32, 2048, st) != cudaSuccess ||
                            qw_gemm_i8_tc(lw->gdn.in_proj_a_i8.q, lw->gdn.in_proj_a_i8.scale, s->cur, s->a, T, 32, 2048, st) != cudaSuccess) {
                            return -1;
                        }
                    } else if (qw_gemm_i8_tc(lw->gdn.in_proj_qkv_i8.q, lw->gdn.in_proj_qkv_i8.scale, s->cur, s->qkv, T, 8192, 2048, st) != cudaSuccess ||
                               qw_gemm_i8_tc(lw->gdn.in_proj_z_i8.q, lw->gdn.in_proj_z_i8.scale, s->cur, s->z, T, 4096, 2048, st) != cudaSuccess ||
                               qw_gemm_i8_tc(lw->gdn.in_proj_b_i8.q, lw->gdn.in_proj_b_i8.scale, s->cur, s->b, T, 32, 2048, st) != cudaSuccess ||
                               qw_gemm_i8_tc(lw->gdn.in_proj_a_i8.q, lw->gdn.in_proj_a_i8.scale, s->cur, s->a, T, 32, 2048, st) != cudaSuccess) {
                        return -1;
                    }
                } else {
                    if (qw_gemm_bf16_tc(lw->gdn.in_proj_qkv, s->cur, s->qkv, T, 8192, 2048, st) != cudaSuccess ||
                        qw_gemm_bf16_tc(lw->gdn.in_proj_z, s->cur, s->z, T, 4096, 2048, st) != cudaSuccess ||
                        qw_gemm_bf16_tc(lw->gdn.in_proj_b, s->cur, s->b, T, 32, 2048, st) != cudaSuccess ||
                        qw_gemm_bf16_tc(lw->gdn.in_proj_a, s->cur, s->a, T, 32, 2048, st) != cudaSuccess) {
                        return -1;
                    }
                }
                if (qw_gdn_conv1d_chunk_fast(s->qkv, lw->gdn.conv1d, gdn_convs[gdn_i], s->qkv_conv, T, st) != cudaSuccess ||
                    qw_gdn_wy_chunk_tc(
                        s->qkv_conv, s->b, s->a, lw->gdn.a_log, lw->gdn.dt_bias,
                        gdn_states[gdn_i], s->gdn_core, s->gdn_wy_ws, T, st) != cudaSuccess) {
                    return -1;
                }
                if (use_w8a8) {
                    err = qw_rmsnorm_gated_quant_g128_chunk_fast(
                        s->gdn_core, s->z, lw->gdn.norm, NULL, out_q_buf, out_s_buf, T, eps, st);
                    if (err == cudaSuccess) {
                        err = qw_gemm_i8_tc_preq(
                            lw->gdn.out_proj_i8.q, lw->gdn.out_proj_i8.scale,
                            out_q_buf, out_s_buf, s->branch_out, T, 2048, 4096, st);
                    }
                } else {
                    if (qw_rmsnorm_gated_chunk_fast(s->gdn_core, s->z, lw->gdn.norm, s->gdn_normed, T, eps, st) != cudaSuccess) {
                        return -1;
                    }
                    err = i8d
                        ? qw_gemm_i8_tc(lw->gdn.out_proj_i8.q, lw->gdn.out_proj_i8.scale, s->gdn_normed, s->branch_out, T, 2048, 4096, st)
                        : qw_gemm_bf16_tc(lw->gdn.out_proj, s->gdn_normed, s->branch_out, T, 2048, 4096, st);
                }
            } else {
                if (i8d) {
                    if (qw_gemm_i8_naive(lw->gdn.in_proj_qkv_i8.q, lw->gdn.in_proj_qkv_i8.scale, s->cur, s->qkv, T, 8192, 2048, st) != cudaSuccess ||
                        qw_gemm_i8_naive(lw->gdn.in_proj_z_i8.q, lw->gdn.in_proj_z_i8.scale, s->cur, s->z, T, 4096, 2048, st) != cudaSuccess ||
                        qw_gemm_i8_naive(lw->gdn.in_proj_b_i8.q, lw->gdn.in_proj_b_i8.scale, s->cur, s->b, T, 32, 2048, st) != cudaSuccess ||
                        qw_gemm_i8_naive(lw->gdn.in_proj_a_i8.q, lw->gdn.in_proj_a_i8.scale, s->cur, s->a, T, 32, 2048, st) != cudaSuccess) {
                        return -1;
                    }
                } else {
                    if (qw_gemm_bf16_naive(lw->gdn.in_proj_qkv, s->cur, s->qkv, T, 8192, 2048, st) != cudaSuccess ||
                        qw_gemm_bf16_naive(lw->gdn.in_proj_z, s->cur, s->z, T, 4096, 2048, st) != cudaSuccess ||
                        qw_gemm_bf16_naive(lw->gdn.in_proj_b, s->cur, s->b, T, 32, 2048, st) != cudaSuccess ||
                        qw_gemm_bf16_naive(lw->gdn.in_proj_a, s->cur, s->a, T, 32, 2048, st) != cudaSuccess) {
                        return -1;
                    }
                }
                if (qw_gdn_conv1d_chunk_naive(s->qkv, lw->gdn.conv1d, gdn_convs[gdn_i], s->qkv_conv, T, st) != cudaSuccess ||
                    qw_gdn_recurrent_chunk_naive(
                        s->qkv_conv, s->b, s->a, lw->gdn.a_log, lw->gdn.dt_bias,
                        gdn_states[gdn_i], s->gdn_core, T, st) != cudaSuccess ||
                    qw_rmsnorm_gated_bf16_naive(s->gdn_core, s->z, lw->gdn.norm, s->gdn_normed, T * 32, 128, eps, st) != cudaSuccess) {
                    return -1;
                }
                err = i8d
                    ? qw_gemm_i8_naive(lw->gdn.out_proj_i8.q, lw->gdn.out_proj_i8.scale, s->gdn_normed, s->branch_out, T, 2048, 4096, st)
                    : qw_gemm_bf16_naive(lw->gdn.out_proj, s->gdn_normed, s->branch_out, T, 2048, 4096, st);
            }
            if (err != cudaSuccess) return -1;
            gdn_i++;
        } else {
            uint16_t *tail_l = paged ? sq->qsa_tail[qsa_i] : (i8kv ? e->kv_i8.tail_buf[qsa_i] : e->qsa_tail[qsa_i]);
            int32_t *tp3_l = d_tail_pos3d_base + (size_t)qsa_i * 3u;

            if (fast_pf) {
                err = i8d
                    ? qw_gemm_i8_tc(lw->qsa.idx_qk_proj_i8.q, lw->qsa.idx_qk_proj_i8.scale, s->cur, s->idx_qk, T, 640, 2048, st)
                    : qw_gemm_bf16_tc(lw->qsa.idx_qk_proj, s->cur, s->idx_qk, T, 640, 2048, st);
            } else {
                err = i8d
                    ? qw_gemm_i8_naive(lw->qsa.idx_qk_proj_i8.q, lw->qsa.idx_qk_proj_i8.scale, s->cur, s->idx_qk, T, 640, 2048, st)
                    : qw_gemm_bf16_naive(lw->qsa.idx_qk_proj, s->cur, s->idx_qk, T, 640, 2048, st);
            }
            if (err != cudaSuccess) return -1;

            if (paged) {
                err = qw_qsa_indexer_chunk_i8_paged_mrope(
                    s->idx_qk, lw->qsa.idx_q_norm, lw->qsa.idx_k_norm,
                    start_pos, seq_rope_delta, d_pos3d_arg, tp3_l, d_blk_table,
                    T, e->max_blocks, eps, theta,
                    tail_l, e->kv_i8.pooled_k_q[qsa_i], e->kv_i8.pooled_k_s[qsa_i],
                    s->iq, s->idx_scores, e->kv_i8.idx_hist_batch, s->topk_idx, st);
            } else if (i8kv && fast_pf) {
                err = qw_qsa_indexer_chunk_i8_fast_mrope(
                    s->idx_qk, lw->qsa.idx_q_norm, lw->qsa.idx_k_norm,
                    start_pos, seq_rope_delta, d_pos3d_arg, tp3_l,
                    T, e->max_blocks, eps, theta,
                    tail_l, e->kv_i8.pooled_k_q[qsa_i], e->kv_i8.pooled_k_s[qsa_i],
                    s->iq, s->idx_scores, e->kv_i8.idx_hist_batch, s->topk_idx, st);
            } else {
                for (int sub = 0; sub < T && err == cudaSuccess; sub += QW_KV_IDX_BATCH_MAX) {
                    int sn = (T - sub > QW_KV_IDX_BATCH_MAX) ? QW_KV_IDX_BATCH_MAX : (T - sub);
                    err = i8kv
                        ? qw_qsa_indexer_chunk_i8_naive_ex(
                              s->idx_qk + (size_t)sub * 640u, lw->qsa.idx_q_norm, lw->qsa.idx_k_norm,
                              start_pos + sub, seq_rope_delta, sn, e->max_blocks, eps, theta,
                              tail_l, tp3_l,
                              e->kv_i8.pooled_k_q[qsa_i], e->kv_i8.pooled_k_s[qsa_i],
                              s->iq + (size_t)sub * 512u, s->idx_scores,
                              s->topk_idx + (size_t)sub * (size_t)QW_QSA_TOPK_LEN, st)
                        : qw_qsa_indexer_chunk_naive(
                              s->idx_qk + (size_t)sub * 640u, lw->qsa.idx_q_norm, lw->qsa.idx_k_norm,
                              start_pos + sub, sn, e->max_blocks, eps, theta,
                              tail_l, e->qsa_pooled_k[qsa_i],
                              s->iq + (size_t)sub * 512u, s->idx_scores,
                              s->topk_idx + (size_t)sub * (size_t)QW_QSA_TOPK_LEN, st);
                }
            }
            if (err != cudaSuccess) return -1;

            if (fast_pf) {
                if (i8d) {
                    if (use_w8a8) {
                        if (qw_gemm_i8_tc_preq(lw->qsa.q_proj_i8.q, lw->qsa.q_proj_i8.scale, cur_q_buf, cur_s_buf, s->qg, T, 8192, 2048, st) != cudaSuccess ||
                            qw_gemm_i8_tc_preq(lw->qsa.k_proj_i8.q, lw->qsa.k_proj_i8.scale, cur_q_buf, cur_s_buf, s->k_raw, T, 512, 2048, st) != cudaSuccess ||
                            qw_gemm_i8_tc_preq(lw->qsa.v_proj_i8.q, lw->qsa.v_proj_i8.scale, cur_q_buf, cur_s_buf, s->v_raw, T, 512, 2048, st) != cudaSuccess) {
                            return -1;
                        }
                    } else if (qw_gemm_i8_tc(lw->qsa.q_proj_i8.q, lw->qsa.q_proj_i8.scale, s->cur, s->qg, T, 8192, 2048, st) != cudaSuccess ||
                               qw_gemm_i8_tc(lw->qsa.k_proj_i8.q, lw->qsa.k_proj_i8.scale, s->cur, s->k_raw, T, 512, 2048, st) != cudaSuccess ||
                               qw_gemm_i8_tc(lw->qsa.v_proj_i8.q, lw->qsa.v_proj_i8.scale, s->cur, s->v_raw, T, 512, 2048, st) != cudaSuccess) {
                        return -1;
                    }
                } else {
                    if (qw_gemm_bf16_tc(lw->qsa.q_proj, s->cur, s->qg, T, 8192, 2048, st) != cudaSuccess ||
                        qw_gemm_bf16_tc(lw->qsa.k_proj, s->cur, s->k_raw, T, 512, 2048, st) != cudaSuccess ||
                        qw_gemm_bf16_tc(lw->qsa.v_proj, s->cur, s->v_raw, T, 512, 2048, st) != cudaSuccess) {
                        return -1;
                    }
                }
            } else {
                if (i8d) {
                    if (qw_gemm_i8_naive(lw->qsa.q_proj_i8.q, lw->qsa.q_proj_i8.scale, s->cur, s->qg, T, 8192, 2048, st) != cudaSuccess ||
                        qw_gemm_i8_naive(lw->qsa.k_proj_i8.q, lw->qsa.k_proj_i8.scale, s->cur, s->k_raw, T, 512, 2048, st) != cudaSuccess ||
                        qw_gemm_i8_naive(lw->qsa.v_proj_i8.q, lw->qsa.v_proj_i8.scale, s->cur, s->v_raw, T, 512, 2048, st) != cudaSuccess) {
                        return -1;
                    }
                } else {
                    if (qw_gemm_bf16_naive(lw->qsa.q_proj, s->cur, s->qg, T, 8192, 2048, st) != cudaSuccess ||
                        qw_gemm_bf16_naive(lw->qsa.k_proj, s->cur, s->k_raw, T, 512, 2048, st) != cudaSuccess ||
                        qw_gemm_bf16_naive(lw->qsa.v_proj, s->cur, s->v_raw, T, 512, 2048, st) != cudaSuccess) {
                        return -1;
                    }
                }
            }

            int qsa_prequant = 0;
            if (paged) {
                if (qw_qsa_prep_kv_chunk_i8_paged_mrope(
                        s->qg, s->k_raw, s->v_raw, lw->qsa.q_norm, lw->qsa.k_norm,
                        start_pos, seq_rope_delta, d_pos3d_arg, d_blk_table, T, e->kv_i8.hot_blocks,
                        eps, theta, s->q, s->gate,
                        e->kv_i8.vram_kv[qsa_i], e->kv_i8.host_kv_dev[qsa_i], e->kv_i8.vram_slot[qsa_i], st) != cudaSuccess) {
                    return -1;
                }
                if (use_w8a8) {
                    if (qw_qsa_attn_chunk_i8_paged_quant(
                            s->q, s->gate, &e->kv_i8, qsa_i, s->topk_idx,
                            NULL, out_q_buf, out_s_buf, start_pos, T, force_cold, st) != cudaSuccess) {
                        return -1;
                    }
                    qsa_prequant = 1;
                } else if (qw_qsa_attn_chunk_i8_paged(
                        s->q, s->gate, &e->kv_i8, qsa_i,
                        s->topk_idx, s->attn_gated, start_pos, T, force_cold, st) != cudaSuccess) {
                    return -1;
                }
            } else if (i8kv) {
                if (fast_pf) {
                    if (qw_qsa_prep_kv_chunk_i8_fast_mrope(
                            s->qg, s->k_raw, s->v_raw, lw->qsa.q_norm, lw->qsa.k_norm,
                            start_pos, seq_rope_delta, d_pos3d_arg, T, e->kv_i8.hot_blocks, eps, theta, s->q, s->gate,
                            e->kv_i8.vram_kv[qsa_i], e->kv_i8.host_kv_dev[qsa_i], e->kv_i8.vram_slot[qsa_i], st) != cudaSuccess) {
                        return -1;
                    }
                    if (use_w8a8) {
                        if (qw_qsa_attn_chunk_i8_paged_quant(
                                s->q, s->gate, &e->kv_i8, qsa_i, s->topk_idx,
                                NULL, out_q_buf, out_s_buf, start_pos, T, 0, st) != cudaSuccess) {
                            return -1;
                        }
                        qsa_prequant = 1;
                    } else if (qw_qsa_attn_chunk_i8_fast(
                            s->q, s->gate, &e->kv_i8, qsa_i,
                            s->topk_idx, s->attn_gated, start_pos, T, st) != cudaSuccess) {
                        return -1;
                    }
                } else {
                    if (qw_qsa_prep_kv_chunk_i8_naive_ex(
                            s->qg, s->k_raw, s->v_raw, lw->qsa.q_norm, lw->qsa.k_norm,
                            start_pos, seq_rope_delta, T, e->kv_i8.hot_blocks, eps, theta, s->q, s->gate,
                            e->kv_i8.vram_kv[qsa_i], e->kv_i8.host_kv_dev[qsa_i], e->kv_i8.vram_slot[qsa_i], st) != cudaSuccess ||
                        qw_qsa_attn_chunk_i8_naive(
                            s->q, s->gate,
                            e->kv_i8.vram_kv[qsa_i], e->kv_i8.host_kv_dev[qsa_i], e->kv_i8.vram_slot[qsa_i],
                            s->topk_idx, s->attn_gated, T, st) != cudaSuccess) {
                        return -1;
                    }
                }
            } else {
                if (qw_qsa_prep_kv_chunk_naive(
                        s->qg, s->k_raw, s->v_raw, lw->qsa.q_norm, lw->qsa.k_norm,
                        start_pos, T, eps, theta, s->q, s->gate,
                        e->qsa_k_cache[qsa_i], e->qsa_v_cache[qsa_i], st) != cudaSuccess ||
                    qw_qsa_attn_chunk_naive(
                        s->q, s->gate, e->qsa_k_cache[qsa_i], e->qsa_v_cache[qsa_i],
                        s->topk_idx, s->attn_gated, T, st) != cudaSuccess) {
                    return -1;
                }
            }
            if (fast_pf) {
                if (qsa_prequant) {
                    err = qw_gemm_i8_tc_preq(
                        lw->qsa.o_proj_i8.q, lw->qsa.o_proj_i8.scale,
                        out_q_buf, out_s_buf, s->branch_out, T, 2048, 4096, st);
                } else if (use_w8a8) {
                    err = qw_quant_bf16_to_i8_g128(s->attn_gated, out_q_buf, out_s_buf, T, 4096, st);
                    if (err == cudaSuccess) {
                        err = qw_gemm_i8_tc_preq(
                            lw->qsa.o_proj_i8.q, lw->qsa.o_proj_i8.scale,
                            out_q_buf, out_s_buf, s->branch_out, T, 2048, 4096, st);
                    }
                } else {
                    err = i8d
                        ? qw_gemm_i8_tc(lw->qsa.o_proj_i8.q, lw->qsa.o_proj_i8.scale, s->attn_gated, s->branch_out, T, 2048, 4096, st)
                        : qw_gemm_bf16_tc(lw->qsa.o_proj, s->attn_gated, s->branch_out, T, 2048, 4096, st);
                }
            } else {
                err = i8d
                    ? qw_gemm_i8_naive(lw->qsa.o_proj_i8.q, lw->qsa.o_proj_i8.scale, s->attn_gated, s->branch_out, T, 2048, 4096, st)
                    : qw_gemm_bf16_naive(lw->qsa.o_proj, s->attn_gated, s->branch_out, T, 2048, 4096, st);
            }
            if (err != cudaSuccess) return -1;
            qsa_i++;
        }

        if (fast_pf) {
            if (i8d) {
                err = qw_hc_mix_chunk_i8_fused(
                    s->res_hc, s->branch_out, s->inject, lw->mlp_hc.hc_norm,
                    lw->mlp_hc.mix_down_i8.q, lw->mlp_hc.mix_down_i8.scale,
                    lw->mlp_hc.mix_up_i8.q, lw->mlp_hc.mix_up_i8.scale,
                    lw->mlp_hc.block_inject_i8.q, lw->mlp_hc.block_inject_i8.scale,
                    s->cur, s->inject, s->hc_xn, s->hc_lo, s->hc_up,
                    use_w8a8 ? cur_q_buf : NULL,
                    use_w8a8 ? cur_s_buf : NULL,
                    T, eps, st);
            } else {
                if (qw_hc_scatter_add_chunk_fast(s->res_hc, s->branch_out, s->inject, T, st) != cudaSuccess) return -1;
                err = qw_hc_mix_chunk_bf16_fast(
                    s->res_hc, lw->mlp_hc.hc_norm, lw->mlp_hc.mix_down,
                    lw->mlp_hc.mix_up, lw->mlp_hc.block_inject,
                    s->cur, s->inject, s->hc_xn, s->hc_lo, s->hc_up, T, eps, st);
            }
            if (err != cudaSuccess) return -1;
            err = i8d
                ? qw_gemm_i8_tc(lw->moe.router_gate_i8.q, lw->moe.router_gate_i8.scale, s->cur, s->router_logits, T, 256, 2048, st)
                : qw_gemm_bf16_tc(lw->moe.router_gate, s->cur, s->router_logits, T, 256, 2048, st);
            if (err != cudaSuccess ||
                qw_moe_router_topk_chunk_fast(s->router_logits, s->top_idx, s->top_w, T, st) != cudaSuccess ||
                qw_moe_experts_nvfp4_chunk_tc(
                    s->cur, s->top_idx, s->top_w,
                    lw->moe.gate_up.qdata, lw->moe.gate_up.scales, lw->moe.gate_up.tensor_scale,
                    lw->moe.down.qdata, lw->moe.down.scales, lw->moe.down.tensor_scale,
                    s->exp_counts, s->exp_offsets, s->sorted_tok, s->sorted_slot, s->work_items,
                    s->exp_act, s->exp_out, s->moe_out, T, st) != cudaSuccess) {
                return -1;
            }
            if (use_w8a8) {
                err = qw_moe_shared_and_add_chunk_i8_preq(
                    s->cur, cur_q_buf, cur_s_buf, s->moe_out,
                    lw->moe.shared_gate_i8.q, lw->moe.shared_gate_i8.scale,
                    lw->moe.shared_up_i8.q, lw->moe.shared_up_i8.scale,
                    lw->moe.shared_down_i8.q, lw->moe.shared_down_i8.scale,
                    lw->moe.shared_gate_inp_i8.q, lw->moe.shared_gate_inp_i8.scale,
                    s->sh_gate, s->sh_up, s->sh_down, s->sh_scalar, s->branch_out, T, st);
            } else {
                err = i8d
                    ? qw_moe_shared_and_add_chunk_i8_fast(
                          s->cur, s->moe_out,
                          lw->moe.shared_gate_i8.q, lw->moe.shared_gate_i8.scale,
                          lw->moe.shared_up_i8.q, lw->moe.shared_up_i8.scale,
                          lw->moe.shared_down_i8.q, lw->moe.shared_down_i8.scale,
                          lw->moe.shared_gate_inp_i8.q, lw->moe.shared_gate_inp_i8.scale,
                          s->sh_gate, s->sh_up, s->sh_down, s->sh_scalar, s->branch_out, T, st)
                    : qw_moe_shared_and_add_chunk_bf16_fast(
                          s->cur, s->moe_out,
                          lw->moe.shared_gate, lw->moe.shared_up, lw->moe.shared_down, lw->moe.shared_gate_inp,
                          s->sh_gate, s->sh_up, s->sh_down, s->sh_scalar, s->branch_out, T, st);
            }
            if (err != cudaSuccess) return -1;
            if (i8d) {
                pending_scatter = 1;
            } else if (qw_hc_scatter_add_chunk_fast(s->res_hc, s->branch_out, s->inject, T, st) != cudaSuccess) {
                return -1;
            }
        } else {
            if (qw_hc_scatter_add_chunk_naive(s->res_hc, s->branch_out, s->inject, T, st) != cudaSuccess) return -1;
            err = i8d
                ? qw_hc_mix_chunk_i8_naive(
                      s->res_hc, lw->mlp_hc.hc_norm,
                      lw->mlp_hc.mix_down_i8.q, lw->mlp_hc.mix_down_i8.scale,
                      lw->mlp_hc.mix_up_i8.q, lw->mlp_hc.mix_up_i8.scale,
                      lw->mlp_hc.block_inject_i8.q, lw->mlp_hc.block_inject_i8.scale,
                      s->cur, s->inject, s->hc_xn, s->hc_lo, s->hc_up, T, eps, st)
                : qw_hc_mix_chunk_naive(
                      s->res_hc, lw->mlp_hc.hc_norm, lw->mlp_hc.mix_down,
                      lw->mlp_hc.mix_up, lw->mlp_hc.block_inject,
                      s->cur, s->inject, s->hc_xn, s->hc_lo, s->hc_up, T, eps, st);
            if (err != cudaSuccess) return -1;
            err = i8d
                ? qw_gemm_i8_naive(lw->moe.router_gate_i8.q, lw->moe.router_gate_i8.scale, s->cur, s->router_logits, T, 256, 2048, st)
                : qw_gemm_bf16_naive(lw->moe.router_gate, s->cur, s->router_logits, T, 256, 2048, st);
            if (err != cudaSuccess ||
                qw_moe_router_topk_chunk_naive(s->router_logits, s->top_idx, s->top_w, T, st) != cudaSuccess ||
                qw_moe_experts_nvfp4_chunk_naive(
                    s->cur, s->top_idx, s->top_w,
                    lw->moe.gate_up.qdata, lw->moe.gate_up.scales, lw->moe.gate_up.tensor_scale,
                    lw->moe.down.qdata, lw->moe.down.scales, lw->moe.down.tensor_scale,
                    s->exp_counts, s->exp_offsets, s->sorted_tok, s->sorted_slot,
                    s->exp_act, s->exp_out, s->moe_out, T, st) != cudaSuccess) {
                return -1;
            }
            err = i8d
                ? qw_moe_shared_and_add_chunk_i8_naive(
                      s->cur, s->moe_out,
                      lw->moe.shared_gate_i8.q, lw->moe.shared_gate_i8.scale,
                      lw->moe.shared_up_i8.q, lw->moe.shared_up_i8.scale,
                      lw->moe.shared_down_i8.q, lw->moe.shared_down_i8.scale,
                      lw->moe.shared_gate_inp_i8.q, lw->moe.shared_gate_inp_i8.scale,
                      s->sh_gate, s->sh_up, s->sh_down, s->sh_scalar, s->branch_out, T, st)
                : qw_moe_shared_and_add_chunk_naive(
                      s->cur, s->moe_out,
                      lw->moe.shared_gate, lw->moe.shared_up, lw->moe.shared_down, lw->moe.shared_gate_inp,
                      s->sh_gate, s->sh_up, s->sh_down, s->sh_scalar, s->branch_out, T, st);
            if (err != cudaSuccess ||
                qw_hc_scatter_add_chunk_naive(s->res_hc, s->branch_out, s->inject, T, st) != cudaSuccess) {
                return -1;
            }
        }
    }

    if (pending_scatter &&
        qw_hc_scatter_add_chunk_fast(s->res_hc, s->branch_out, s->inject, T, st) != cudaSuccess) {
        return -1;
    }

    uint16_t *dst_fh = paged ? sq->final_hidden : s->final_hidden;
    float *dst_logits = paged ? sq->logits : s->logits;
    if (compute_last_logits) {
        const uint16_t *last_res = s->res_hc + (size_t)(T - 1) * 8192u;
        cudaError_t err;
        if (e->use_fast_decode || paged) {
            err = i8d
                ? qw_hc_mix_i8_fast(
                      last_res, w->final_hc.hc_norm,
                      w->final_hc.mix_down_i8.q, w->final_hc.mix_down_i8.scale,
                      w->final_hc.mix_up_i8.q, w->final_hc.mix_up_i8.scale,
                      NULL, NULL, dst_fh, NULL, s->hc_xn, s->hc_lo, eps, st)
                : qw_hc_mix_fast(
                      last_res, w->final_hc.hc_norm, w->final_hc.mix_down, w->final_hc.mix_up, NULL,
                      dst_fh, NULL, s->hc_xn, s->hc_lo, eps, st);
            if (err == cudaSuccess) {
                err = i8d
                    ? qw_gemv_i8_to_f32_fast(
                          w->lm_head_i8.q, w->lm_head_i8.scale, dst_fh, dst_logits, w->cfg.vocab_size, 2048, st)
                    : qw_gemv_bf16_to_f32_fast(
                          w->lm_head, dst_fh, dst_logits, w->cfg.vocab_size, 2048, st);
            }
        } else {
            err = i8d
                ? qw_hc_mix_chunk_i8_naive(
                      last_res, w->final_hc.hc_norm,
                      w->final_hc.mix_down_i8.q, w->final_hc.mix_down_i8.scale,
                      w->final_hc.mix_up_i8.q, w->final_hc.mix_up_i8.scale,
                      NULL, NULL, dst_fh, NULL, s->hc_xn, s->hc_lo, s->hc_up, 1, eps, st)
                : qw_hc_mix_naive(
                      last_res, w->final_hc.hc_norm, w->final_hc.mix_down, w->final_hc.mix_up, NULL,
                      dst_fh, NULL, s->hc_xn, s->hc_lo, s->hc_up, eps, st);
            if (err == cudaSuccess) {
                err = i8d
                    ? qw_gemv_i8_to_f32_naive(
                          w->lm_head_i8.q, w->lm_head_i8.scale, dst_fh, dst_logits, w->cfg.vocab_size, 2048, st)
                    : qw_gemv_bf16_to_f32_naive(
                          w->lm_head, dst_fh, dst_logits, w->cfg.vocab_size, 2048, st);
            }
        }
        if (err != cudaSuccess) return -1;
        if (paged) { sq->live_logits = dst_logits; sq->logits_valid = 1; }
        if (!paged || seq_id == 0) { e->live_logits = dst_logits; e->logits_valid = 1; }
    } else {
        if (paged) sq->logits_valid = 0;
        if (!paged || seq_id == 0) e->logits_valid = 0;
    }

    if (e->mtp.enabled) {
        uint16_t *dst_last_res = paged ? sq->last_res_hc : e->mtp.last_res_hc;
        /* Keep MTP KV cache aligned at kv_pos = start_pos + T - 1 and save last trunk res_hc. */
        if (cudaMemcpyAsync(e->mtp.draft_out_hc, s->res_hc + (size_t)(T - 1) * 8192u,
                            8192u * sizeof(uint16_t), cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
            return -1;
        }
        if (start_pos == 0) {
            if (T > 1 && qw_eng_mtp_advance_kv_only_paged_ex(
                    e, seq_id, paged, tokens + 1,
                    pinned_embed + 2048u,
                    s->res_hc,
                    d_pos3d_arg ? (d_pos3d_arg + 3u) : NULL,
                    0, T - 1) != 0) {
                return -1;
            }
        } else {
            if (cudaMemcpyAsync(s->hc_xn, dst_last_res,
                                8192u * sizeof(uint16_t), cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                return -1;
            }
            if (T > 1 &&
                cudaMemcpyAsync(s->hc_xn + 8192u, s->res_hc,
                                (size_t)(T - 1) * 8192u * sizeof(uint16_t),
                                cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                return -1;
            }
            if (qw_eng_mtp_advance_kv_only_paged_ex(
                    e, seq_id, paged, tokens, pinned_embed, s->hc_xn, d_pos3d_arg, start_pos - 1, T) != 0) {
                return -1;
            }
        }
        if (cudaMemcpyAsync(dst_last_res, e->mtp.draft_out_hc,
                            8192u * sizeof(uint16_t), cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
            cudaEventRecord(e->h2d_stage_done[stage_slot], st) != cudaSuccess) {
            return -1;
        }
        e->h2d_stage_pending[stage_slot] = 1;
        if (paged) {
            sq->mtp_kv_pos = start_pos + T - 1;
            if (seq_id == 0) e->mtp.kv_pos = sq->mtp_kv_pos;
        } else {
            e->mtp.kv_pos = start_pos + T - 1;
        }
    }

    if (vis_cursor_io) *vis_cursor_io = next_vis_cur;
    if (paged) {
        sq->ple_host_state = next_ple;
        memcpy(sq->token_history + start_pos, tokens, (size_t)T * sizeof(int32_t));
        sq->pos = start_pos + T;
        if (seq_id == 0) {
            e->ple_host_state = next_ple;
            qw_prompt_lookup_advance(&e->lookup, e->token_history, start_pos + T);
            qw_eng_store_pos(e, start_pos + T);
        }
    } else {
        e->ple_host_state = next_ple;
        memcpy(e->token_history + start_pos, tokens, (size_t)T * sizeof(int32_t));
        qw_prompt_lookup_advance(&e->lookup, e->token_history, start_pos + T);
        if (i8kv) {
            qw_kv_paged_sync_identity_seq0(&e->kv_i8, start_pos, start_pos + T);
        }
        qw_eng_store_pos(e, start_pos + T);
    }
    return 0;
}
