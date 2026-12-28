#ifndef QWEN_KERNELS_MTP_FAST_H
#define QWEN_KERNELS_MTP_FAST_H

#include "../kv_tiered.h"

#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QW_MTP_MAX_VERIFY 8

/*
 * MTP input fusion (MtpLayerHC pre-block):
 *   en = rmsnorm(embed_in, pre_fc_norm_embed)           [T, 2048]
 *   hn = rmsnorm_grouped4(prev_res_hc, pre_fc_norm_hid) [T, 8192]
 *   ep = fc_embedding_i8 @ en                           [T, 2048]
 *   out_res_hc[t, s] = fc_hidden_i8 @ hn[t, s] + ep[t]  [T, 8192]
 * Supports both B=1..8 (fast batched INT8 GEMV) and T>8 (Stage 6 TC GEMM).
 */
cudaError_t qw_mtp_prep_input_i8_fast(
    const uint16_t *embed_in,           /* [T, 2048] bf16 */
    const uint16_t *prev_res_hc,        /* [T, 8192] bf16 */
    const uint16_t *pre_fc_norm_embed,  /* [2048] bf16 */
    const uint16_t *pre_fc_norm_hidden, /* [8192] bf16 */
    const int8_t *fc_embed_q,           /* [2048, 2048] i8 */
    const float *fc_embed_s,            /* [2048] f32 */
    const int8_t *fc_hidden_q,          /* [2048, 2048] i8 */
    const float *fc_hidden_s,           /* [2048] f32 */
    uint16_t *out_res_hc,               /* [T, 8192] bf16 */
    uint16_t *scratch_en,               /* [T, 2048] bf16 */
    uint16_t *scratch_hn,               /* [T, 8192] bf16 */
    uint16_t *scratch_ep,               /* [T, 2048] bf16 */
    int T,
    float eps,
    cudaStream_t stream
);

/* --- Bit-exact small-batch (1 <= B <= QW_MTP_MAX_VERIFY) trunk verification kernels --- */

cudaError_t qw_gemv_i8_batch_fast(
    const int8_t *W_q, const float *W_s,
    const uint16_t *X, uint16_t *Y_bf16,
    int B, int M, int K, cudaStream_t stream
);

cudaError_t qw_gemv_i8_to_f32_batch_fast(
    const int8_t *W_q, const float *W_s,
    const uint16_t *X, float *Y_f32,
    int B, int M, int K, cudaStream_t stream
);

cudaError_t qw_gemv4_i8_batch_fast(
    const int8_t *W0_q, const float *W0_s, uint16_t *Y0, int M0,
    const int8_t *W1_q, const float *W1_s, uint16_t *Y1, int M1,
    const int8_t *W2_q, const float *W2_s, uint16_t *Y2, int M2,
    const int8_t *W3_q, const float *W3_s, uint16_t *Y3, int M3,
    const uint16_t *X, int B, int K, cudaStream_t stream
);

cudaError_t qw_hc_norm_scatter_batch_fast(
    uint16_t *res_hc,            /* [B, 8192] */
    const uint16_t *branch,      /* [B, 2048] or NULL if do_scatter == 0 */
    const uint16_t *inject,      /* [B, 4] or NULL if do_scatter == 0 */
    const uint16_t *hc_norm,     /* [8192] */
    uint16_t *xn_out,            /* [B, 8192] */
    int B, int do_scatter, float eps, cudaStream_t stream
);

cudaError_t qw_hc_mix_from_xn_i8_batch_fast(
    const uint16_t *xn,
    const int8_t *mix_down_q, const float *mix_down_s,
    const int8_t *mix_up_q, const float *mix_up_s,
    const int8_t *block_inject_q, const float *block_inject_s,
    uint16_t *mixed_out,         /* [B, 2048] */
    uint16_t *inject_out,        /* [B, 4] or NULL */
    uint16_t *lo_buf,            /* [B, 256] */
    int B, cudaStream_t stream
);

cudaError_t qw_hc_mix_i8_batch_fast(
    const uint16_t *res_hc, const uint16_t *hc_norm,
    const int8_t *mix_down_q, const float *mix_down_s,
    const int8_t *mix_up_q, const float *mix_up_s,
    const int8_t *block_inject_q, const float *block_inject_s,
    uint16_t *mixed_out, uint16_t *inject_out,
    uint16_t *xn_buf, uint16_t *lo_buf,
    int B, float eps, cudaStream_t stream
);

cudaError_t qw_ple_verify_i8_batch_fast(
    const uint8_t *ple_fp8,      /* [B, 2048] */
    uint16_t *res_hc,            /* [B, 8192] (updated in-place with ple_out) */
    const int8_t *key_proj_q, const float *key_proj_s,
    const int8_t *value_proj_q, const float *value_proj_s,
    const uint16_t *norm_key, const uint16_t *norm_query,
    const uint16_t *norm_conv, const uint16_t *conv1d_w,
    uint16_t *conv_state,        /* [8192, 9] (updated to post-t=0 state) */
    uint16_t *spec_norm_conv,    /* [B-1, 8192] saved for commit */
    uint16_t *buf_emb,           /* [B, 2048] */
    uint16_t *buf_key,           /* [B, 8192] */
    uint16_t *buf_query,         /* [B, 8192] */
    uint16_t *buf_val,           /* [B, 2048] */
    uint16_t *buf_gated,         /* [B, 8192] */
    uint16_t *buf_norm_conv,     /* [B, 8192] */
    int B, float eps, cudaStream_t stream
);

cudaError_t qw_ple_commit_conv_fast(
    const uint16_t *spec_norm_conv, /* [n_extra, 8192] */
    uint16_t *conv_state,           /* [8192, 9] */
    int n_extra,                    /* 1..QW_MTP_MAX_VERIFY-1 */
    cudaStream_t stream
);

cudaError_t qw_gdn_conv1d_verify_batch_fast(
    const uint16_t *qkv_in,      /* [B, 8192] */
    const uint16_t *conv_w,      /* [8192, 4] */
    uint16_t *conv_state,        /* [8192, 3] (updated to post-t=0 state) */
    uint16_t *qkv_out,           /* [B, 8192] */
    uint16_t *spec_qkv_in,       /* [B-1, 8192] saved for commit */
    int B, cudaStream_t stream
);

cudaError_t qw_gdn_recurrent_verify_batch_fast(
    const uint16_t *qkv_conv,    /* [B, 8192] */
    const uint16_t *b,           /* [B, 32] */
    const uint16_t *a,           /* [B, 32] */
    const uint16_t *a_log,       /* [32] */
    const uint16_t *dt_bias,     /* [32] */
    float *state,                /* [32, 128, 128] (updated to post-t=0 S_1!) */
    uint16_t *core_out,          /* [B, 4096] */
    uint16_t *spec_qkv_conv,     /* [B-1, 8192] saved for commit */
    uint16_t *spec_a,            /* [B-1, 32] saved for commit */
    uint16_t *spec_b,            /* [B-1, 32] saved for commit */
    int B, cudaStream_t stream
);

cudaError_t qw_gdn_rmsnorm_gated_d128_batch_fast(
    const uint16_t *x,           /* [B, 4096] */
    const uint16_t *z,           /* [B, 4096] */
    const uint16_t *w,           /* [128] */
    uint16_t *out,               /* [B, 4096] */
    int B, float eps, cudaStream_t stream
);

/* Single-launch commit of ALL 30 GDN layers' recurrent state + conv state for n_extra (1..7) accepted drafts. */
cudaError_t qw_gdn_commit_all_layers_fast(
    float *const *d_gdn_state_ptrs,    /* device array [30] of state[32,128,128] ptrs */
    uint16_t *const *d_gdn_conv_ptrs,  /* device array [30] of conv_state[8192,3] ptrs */
    const uint16_t *spec_qkv_in_all,   /* [30, QW_MTP_MAX_VERIFY-1, 8192] */
    const uint16_t *spec_qkv_conv_all, /* [30, QW_MTP_MAX_VERIFY-1, 8192] */
    const uint16_t *spec_a_all,        /* [30, QW_MTP_MAX_VERIFY-1, 32] */
    const uint16_t *spec_b_all,        /* [30, QW_MTP_MAX_VERIFY-1, 32] */
    const uint16_t *const *d_a_log_ptrs,   /* device array [30] of a_log ptrs */
    const uint16_t *const *d_dt_bias_ptrs, /* device array [30] of dt_bias ptrs */
    int n_extra,
    cudaStream_t stream
);

cudaError_t qw_moe_router_and_shared_gate_up_i8_batch_fast(
    const uint16_t *cur,               /* [B, 2048] */
    const int8_t *router_gate_q, const float *router_gate_s,
    const int8_t *shared_gate_q, const float *shared_gate_s,
    const int8_t *shared_up_q, const float *shared_up_s,
    const int8_t *shared_gate_inp_q, const float *shared_gate_inp_s,
    uint16_t *router_logits_out,       /* [B, 256] */
    uint16_t *sh_act_out,              /* [B, 512] */
    uint16_t *sh_scalar_out,           /* [B] */
    int B, cudaStream_t stream
);

cudaError_t qw_moe_topk_and_gate_up_nvfp4_batch_fast(
    const uint16_t *x,                 /* [B, 2048] */
    const uint16_t *router_logits,     /* [B, 256] */
    const uint8_t *gu_qdata, const uint8_t *gu_scales, const float *gu_tscale,
    int32_t *top_idx_out,              /* [B, 8] */
    uint16_t *top_w_out,               /* [B, 8] */
    uint16_t *exp_act_out,             /* [B, 8, 512] */
    int B, cudaStream_t stream
);

cudaError_t qw_moe_down_shared_i8_combine_batch_fast(
    const uint16_t *exp_act,           /* [B, 8, 512] */
    const int32_t *top_idx,            /* [B, 8] */
    const uint16_t *top_w,             /* [B, 8] */
    const uint8_t *dn_qdata, const uint8_t *dn_scales, const float *dn_tscale,
    const uint16_t *sh_act,            /* [B, 512] */
    const int8_t *shared_down_q, const float *shared_down_s,
    const uint16_t *sh_scalar,         /* [B] */
    uint16_t *branch_out,              /* [B, 2048] */
    int B, cudaStream_t stream
);

/* Fused MLP-side MoE down+shared_down+combine + 0-ULP HC scatter-add into res_hc[B, 4, 2048]. */
cudaError_t qw_moe_down_shared_i8_combine_hc_scatter_batch_fast(
    const uint16_t *exp_act,           /* [B, 8, 512] */
    const int32_t *top_idx,            /* [B, 8] */
    const uint16_t *top_w,             /* [B, 8] */
    const uint8_t *dn_qdata, const uint8_t *dn_scales, const float *dn_tscale,
    const uint16_t *sh_act,            /* [B, 512] */
    const int8_t *shared_down_q, const float *shared_down_s,
    const uint16_t *sh_scalar,         /* [B] */
    uint16_t *res_hc,                  /* [B, 4, 2048] in-place */
    const uint16_t *inject,            /* [B, 4] */
    int B, cudaStream_t stream
);

/*
 * Batched B-token 1M QSA indexer scorer (reads pooled_k_q ONCE across all B tokens!) +
 * exact 11-bit top-512 selection for each token b = 0..B-1.
 */
cudaError_t qw_qsa_indexer_score_and_topk_i8_batch_fast(
    const uint16_t *iq_batch,          /* [B, 512] */
    const int8_t *pooled_k_q,          /* [max_blocks, 128] */
    const float *pooled_k_s,           /* [max_blocks] */
    const int *d_pos_vec,              /* [B] device positions pos+0 .. pos+B-1 */
    int max_blocks,
    float *scores_buf,                 /* [B, max_blocks] */
    uint32_t *idx_hist_batch,          /* [B, 2048] */
    uint32_t *idx_meta,                /* [8] */
    int32_t *idx_strict_blk,           /* [512] */
    int32_t *idx_eq_blk,               /* [65536] */
    uint32_t *idx_eq_key,              /* [65536] */
    int32_t *topk_indices_out,         /* [B, 2051] */
    int B, cudaStream_t stream
);

/* Save tail_buf[4, 128] + idx_k[B, 128] + optional tail_pos3d[3] for rollback on speculative rejection. */
cudaError_t qw_qsa_tail_save_batch_ex(
    const uint16_t *tail_buf,          /* [4, 128] */
    const uint16_t *idx_qk_batch,      /* [B, 640] */
    const int32_t *tail_pos3d,         /* optional [3] */
    uint16_t *tail_bak,                /* [4, 128] */
    uint16_t *idxk_bak,                /* [B, 128] */
    int32_t *tail_pos3d_bak,           /* optional [3] */
    int B, cudaStream_t stream
);

cudaError_t qw_qsa_tail_save_batch_fast(
    const uint16_t *tail_buf,          /* [4, 128] */
    const uint16_t *idx_qk_batch,      /* [B, 640] */
    uint16_t *tail_bak,                /* [4, 128] */
    uint16_t *idxk_bak,                /* [B, 128] */
    int B, cudaStream_t stream
);

/* Restore tail_buf (and optional tail_pos3d) from backup and replay accepted [0 .. n_accepted - 1] entries. */
cudaError_t qw_qsa_tail_restore_layers_ex(
    uint16_t *const *d_tail_ptrs,      /* device array [n_layers] of tail_buf ptrs */
    const uint16_t *tail_bak_all,      /* [n_layers, 4, 128] */
    const uint16_t *idxk_bak_all,      /* [n_layers, QW_MTP_MAX_VERIFY, 128] */
    int32_t *d_tail_pos3d_all,         /* optional [n_layers, 3] */
    const int32_t *tail_pos3d_bak_all, /* optional [n_layers, 3] */
    int start_pos,
    int rope_delta,
    int n_accepted,                    /* 1..B-1 */
    int n_layers,
    cudaStream_t stream
);

cudaError_t qw_qsa_tail_restore_layers_fast(
    uint16_t *const *d_tail_ptrs,      /* device array [n_layers] of tail_buf ptrs */
    const uint16_t *tail_bak_all,      /* [n_layers, 4, 128] */
    const uint16_t *idxk_bak_all,      /* [n_layers, QW_MTP_MAX_VERIFY, 128] */
    int start_pos,
    int n_accepted,                    /* 1..B-1 */
    int n_layers,
    cudaStream_t stream
);

/* Helper: populate res_hc[B, 8192] by repeating embed[B, 2048] across 4 HC streams in one launch. */
cudaError_t qw_embed_repeat_hc_batch_fast(
    const uint16_t *embed_batch,       /* [B, 2048] */
    uint16_t *res_hc_out,              /* [B, 8192] */
    int B, cudaStream_t stream
);

/* Stage 9C: NVFP4 group-16 GEMV -> FP32 logits (for lossless MTP draft lm_head). */
cudaError_t qw_gemv_nvfp4_to_f32_naive(
    const uint8_t *qdata,              /* [M, K/2] nvfp4_u8 */
    const uint8_t *scales,             /* [M, K/16] fp8_e4m3 */
    const float *tensor_scale,         /* [1] f32 */
    const uint16_t *x,                 /* [K] bf16 */
    float *y_out,                      /* [M] f32 */
    int M, int K, cudaStream_t stream
);

cudaError_t qw_gemv_nvfp4_to_f32_fast(
    const uint8_t *qdata,              /* [M, K/2] nvfp4_u8 */
    const uint8_t *scales,             /* [M, K/16] fp8_e4m3 */
    const float *tensor_scale,         /* [1] f32 */
    const uint16_t *x,                 /* [K] bf16 */
    float *y_out,                      /* [M] f32 */
    int M, int K, cudaStream_t stream
);

/*
 * Shortlist NVFP4 / INT8 draft lm_head GEMV -> compact FP32 logits y_out[0 .. v_eff - 1].
 * Scores ONLY rows [0 .. v_short) plus [tail_start .. vocab_size) (zero extra VRAM, zero repacking).
 * Compact index c maps to vocab token ID (c < v_short ? c : tail_start + (c - v_short)).
 * If v_short <= 0 or v_short >= tail_start, falls back to full [0 .. vocab_size).
 */
cudaError_t qw_gemv_nvfp4_shortlist_to_f32_fast(
    const uint8_t *qdata,
    const uint8_t *scales,
    const float *tensor_scale,
    const uint16_t *x,
    float *y_out,
    int v_short,
    int tail_start,
    int vocab_size,
    int K,
    cudaStream_t stream
);

cudaError_t qw_gemv_i8_shortlist_to_f32_fast(
    const int8_t *W_q,
    const float *W_s,
    const uint16_t *x,
    float *y_out,
    int v_short,
    int tail_start,
    int vocab_size,
    int K,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif

#endif
