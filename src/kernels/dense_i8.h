#ifndef QWEN_KERNELS_DENSE_I8_H
#define QWEN_KERNELS_DENSE_I8_H

#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* --- Naive twins (exact reference + Stage 5 chunked prefill before Stage 6 TC GEMM) --- */

cudaError_t qw_gemv_i8_naive(
    const int8_t *W_q,
    const float *W_scale,
    const uint16_t *x,
    uint16_t *y,
    int M,
    int K,
    cudaStream_t stream
);

cudaError_t qw_gemv_i8_to_f32_naive(
    const int8_t *W_q,
    const float *W_scale,
    const uint16_t *x,
    float *y,
    int M,
    int K,
    cudaStream_t stream
);

/* Chunked GEMM: Y[T, M] = (W_q[M, K] * W_scale[M]) @ X[T, K]^T */
cudaError_t qw_gemm_i8_naive(
    const int8_t *W_q,
    const float *W_scale,
    const uint16_t *X,
    uint16_t *Y,
    int T,
    int M,
    int K,
    cudaStream_t stream
);

cudaError_t qw_hc_mix_chunk_i8_naive(
    const uint16_t *res_hc,
    const uint16_t *hc_norm,
    const int8_t *mix_down_q, const float *mix_down_s,
    const int8_t *mix_up_q, const float *mix_up_s,
    const int8_t *block_inject_q, const float *block_inject_s,
    uint16_t *mixed_out,
    uint16_t *inject_out,
    uint16_t *xn_buf,
    uint16_t *lo_buf,
    uint16_t *up_buf,
    int T,
    float eps,
    cudaStream_t stream
);

cudaError_t qw_ple_chunk_i8_naive(
    const uint16_t *ple_emb,
    const uint16_t *res_hc,
    const int8_t *key_proj_q, const float *key_proj_s,
    const int8_t *value_proj_q, const float *value_proj_s,
    const uint16_t *norm_key,
    const uint16_t *norm_query,
    const uint16_t *norm_conv,
    const uint16_t *conv1d_w,
    uint16_t *conv_state,
    uint16_t *ple_out,
    uint16_t *buf_key,
    uint16_t *buf_query,
    uint16_t *buf_val,
    uint16_t *buf_gated,
    uint16_t *buf_norm_conv,
    int T,
    float eps,
    cudaStream_t stream
);

cudaError_t qw_moe_shared_and_add_chunk_i8_naive(
    const uint16_t *cur,
    const uint16_t *moe_out,
    const int8_t *shared_gate_q, const float *shared_gate_s,
    const int8_t *shared_up_q, const float *shared_up_s,
    const int8_t *shared_down_q, const float *shared_down_s,
    const int8_t *shared_gate_inp_q, const float *shared_gate_inp_s,
    uint16_t *sh_gate,
    uint16_t *sh_up,
    uint16_t *sh_down,
    uint16_t *sh_scalar,
    uint16_t *branch_out,
    int T,
    cudaStream_t stream
);

/* --- Fast Stage 5 INT8 decode kernels --- */

cudaError_t qw_gemv_i8_fast(
    const int8_t *W_q,
    const float *W_scale,
    const uint16_t *x,
    uint16_t *y,
    int M,
    int K,
    cudaStream_t stream
);

cudaError_t qw_gemv_i8_to_f32_fast(
    const int8_t *W_q,
    const float *W_scale,
    const uint16_t *x,
    float *y,
    int M,
    int K,
    cudaStream_t stream
);

cudaError_t qw_gemv2_i8_fast(
    const int8_t *W0_q, const float *W0_s, uint16_t *y0, int M0,
    const int8_t *W1_q, const float *W1_s, uint16_t *y1, int M1,
    const uint16_t *x, int K,
    cudaStream_t stream
);

cudaError_t qw_gemv4_i8_fast(
    const int8_t *W0_q, const float *W0_s, uint16_t *y0, int M0,
    const int8_t *W1_q, const float *W1_s, uint16_t *y1, int M1,
    const int8_t *W2_q, const float *W2_s, uint16_t *y2, int M2,
    const int8_t *W3_q, const float *W3_s, uint16_t *y3, int M3,
    const uint16_t *x, int K,
    cudaStream_t stream
);

/*
 * Fused GDN in_proj (qkv[8192], z[4096], b[32], a[32]) + depthwise causal conv1d (kernel=4, history=3) + SiLU:
 *   0-ULP bit-exact to qw_gemv4_i8_fast + qw_gdn_conv1d_step_fast, eliminating 30 launches/tok and s->qkv HBM traffic.
 */
cudaError_t qw_gemv4_i8_gdn_conv1d_fast(
    const int8_t *W0_q, const float *W0_s, uint16_t *y0_conv, int M0,
    const int8_t *W1_q, const float *W1_s, uint16_t *y1, int M1,
    const int8_t *W2_q, const float *W2_s, uint16_t *y2, int M2,
    const int8_t *W3_q, const float *W3_s, uint16_t *y3, int M3,
    const uint16_t *x, int K,
    const uint16_t *conv_w,
    uint16_t *conv_state,
    cudaStream_t stream
);

/*
 * Batched B=1..8 speculative-verify fused GDN in_proj + causal conv1d + SiLU (single-unpack, 0-ULP bit-exact):
 *   Updates conv_state to post-b=0 state and writes b=1..B-1 raw qkv inputs to spec_qkv_in for commit.
 */
cudaError_t qw_gemv4_i8_gdn_conv1d_verify_batch_fast(
    const int8_t *W0_q, const float *W0_s, uint16_t *Y0_conv, int M0,
    const int8_t *W1_q, const float *W1_s, uint16_t *Y1, int M1,
    const int8_t *W2_q, const float *W2_s, uint16_t *Y2, int M2,
    const int8_t *W3_q, const float *W3_s, uint16_t *Y3, int M3,
    const uint16_t *X, int B, int K,
    const uint16_t *conv_w,
    uint16_t *conv_state,
    uint16_t *spec_qkv_in,
    cudaStream_t stream
);

/*
 * Ping-pong B=1..8 speculative-verify fused GDN in_proj + causal conv1d + SiLU (0-ULP bit-exact):
 *   Reads initial conv state from conv_state_in (read-only!), writes post-(B-1) conv state to conv_state_out,
 *   and saves b = 0 .. B-2 raw qkv inputs into spec_qkv_in for non-full-accept commit.
 */
cudaError_t qw_gemv4_i8_gdn_conv1d_verify_pingpong_fast(
    const int8_t *W0_q, const float *W0_s, uint16_t *Y0_conv, int M0,
    const int8_t *W1_q, const float *W1_s, uint16_t *Y1, int M1,
    const int8_t *W2_q, const float *W2_s, uint16_t *Y2, int M2,
    const int8_t *W3_q, const float *W3_s, uint16_t *Y3, int M3,
    const uint16_t *X, int B, int K,
    const uint16_t *conv_w,
    const uint16_t *conv_state_in,
    uint16_t *conv_state_out,
    uint16_t *spec_qkv_in,
    cudaStream_t stream
);

/*
 * B=1 wave-balanced (410 CTAs = 5/SM) INT8 GEMV (M=2048, K=4096) with fused HC scatter-add epilogue:
 *   res_hc[s, row] += inject[s] * bf16(W[row] @ x) for s=0..3 (0-ULP bit-exact, zero branch_out HBM traffic!).
 */
cudaError_t qw_gemv_i8_hc_scatter_fast(
    const int8_t *W_q,
    const float *W_scale,
    const uint16_t *x,
    const uint16_t *inject,
    uint16_t *res_hc,
    int M,
    int K,
    cudaStream_t stream
);

/*
 * B=1 3-in-1 fused GDN rmsnorm_gated(32x128) + out_proj(2048x4096) + HC scatter-add (0-ULP bit-exact):
 *   Eliminates 30x rmsnorm_gated + 30x hc_norm_scatter launches and gdn_normed + branch_out HBM round-trips!
 */
cudaError_t qw_gdn_rmsnorm_gated_out_proj_hc_scatter_i8_fast(
    const uint16_t *gdn_core,
    const uint16_t *z,
    const uint16_t *norm_w,
    const int8_t *W_q,
    const float *W_scale,
    const uint16_t *inject,
    uint16_t *res_hc,
    float eps,
    cudaStream_t stream
);

/*
 * Batched B=1..8 wave-balanced (410 CTAs = 5/SM) INT8 GEMV (M=2048, K=4096) + fused HC scatter-add:
 *   Single-unpack across all B tokens (0-ULP bit-exact, zero branch_out HBM traffic!).
 */
cudaError_t qw_gemv_i8_hc_scatter_batch_fast(
    const int8_t *W_q,
    const float *W_scale,
    const uint16_t *X,
    const uint16_t *inject,
    uint16_t *res_hc,
    int B,
    int M,
    int K,
    cudaStream_t stream
);

/*
 * B=1 on-the-fly norm HC mix directly from res_hc (0-ULP bit-exact, eliminates hc_norm launch & hc_xn traffic):
 *   inv_rms_buf needs 16 bytes (4 floats; caller may reuse dead s->hc_xn).
 */
cudaError_t qw_hc_mix_from_res_i8_fast(
    const uint16_t *res_hc,
    const uint16_t *hc_norm,
    const int8_t *mix_down_q, const float *mix_down_s,
    const int8_t *mix_up_q, const float *mix_up_s,
    const int8_t *block_inject_q, const float *block_inject_s,
    uint16_t *mixed_out,
    uint16_t *inject_out,
    float *inv_rms_buf,
    uint16_t *lo_buf,
    float eps,
    cudaStream_t stream
);

/*
 * Batched B=1..8 on-the-fly norm HC mix directly from res_hc (0-ULP bit-exact, eliminates hc_norm & hc_xn traffic):
 *   inv_rms_buf needs B * 16 bytes (B * 4 floats; caller may reuse dead s->hc_xn).
 */
cudaError_t qw_hc_mix_from_res_i8_batch_fast(
    const uint16_t *res_hc,
    const uint16_t *hc_norm,
    const int8_t *mix_down_q, const float *mix_down_s,
    const int8_t *mix_up_q, const float *mix_up_s,
    const int8_t *block_inject_q, const float *block_inject_s,
    uint16_t *mixed_out,
    uint16_t *inject_out,
    float *inv_rms_buf,
    uint16_t *lo_buf,
    int B,
    float eps,
    cudaStream_t stream
);

/*
 * B=1 fused NVFP4 MoE down_proj + INT8 shared_down + HC scatter-add directly into res_hc (0-ULP bit-exact):
 *   Eliminates branch_out HBM traffic and all 40 mlp->next_attn hc_norm_scatter launches!
 */
cudaError_t qw_moe_down_shared_i8_combine_hc_scatter_fast(
    const uint16_t *exp_act,
    const int32_t *top_idx,
    const uint16_t *top_w,
    const uint8_t *dn_qdata,
    const uint8_t *dn_scales,
    const float *dn_tscale,
    const uint16_t *sh_act,
    const int8_t *shared_down_q,
    const float *shared_down_s,
    const uint16_t *sh_scalar,
    const uint16_t *inject,
    uint16_t *res_hc,
    cudaStream_t stream
);

/*
 * Continuous-batching B=1..4 fused GDN in_proj + per-seq causal conv1d + SiLU (0-ULP bit-exact):
 *   d_seq_slots points to device array [4] of physical slot IDs in [0..3] (e.g. d_desc->seq_slot).
 */
cudaError_t qw_gemv4_i8_gdn_conv1d_batch_desc_fast(
    const int8_t *W0_q, const float *W0_s, uint16_t *Y0_conv, int M0,
    const int8_t *W1_q, const float *W1_s, uint16_t *Y1, int M1,
    const int8_t *W2_q, const float *W2_s, uint16_t *Y2, int M2,
    const int8_t *W3_q, const float *W3_s, uint16_t *Y3, int M3,
    const uint16_t *X, int B, int K,
    const uint16_t *conv_w,
    uint16_t *const conv_state_slots[4],
    const int *d_seq_slots,
    cudaStream_t stream
);

/* Single-launch GPU scatter setting d_presence[h_tokens[i]] = 1 for up to 8 tokens (zero H2D memcpy). */
cudaError_t qw_set_presence_batch_fast(
    uint8_t *d_presence,
    const int32_t *h_tokens,
    int n_tokens,
    int vocab_size,
    cudaStream_t stream
);

/* Single-launch multi-layer clear setting d_vram_slot_ptrs[l][first_clear .. first_clear+n_clear-1] = -1. */
cudaError_t qw_kv_vram_slot_clear_layers_fast(
    int32_t *const *d_vram_slot_ptrs,
    int num_layers,
    int first_clear,
    int n_clear,
    cudaStream_t stream
);

cudaError_t qw_hc_mix_from_xn_i8_fast(
    const uint16_t *xn_buf,
    const int8_t *mix_down_q, const float *mix_down_s,
    const int8_t *mix_up_q, const float *mix_up_s,
    const int8_t *block_inject_q, const float *block_inject_s,
    uint16_t *mixed_out,
    uint16_t *inject_out,
    uint16_t *lo_buf,
    cudaStream_t stream
);

cudaError_t qw_hc_mix_i8_fast(
    const uint16_t *res_hc,
    const uint16_t *hc_norm,
    const int8_t *mix_down_q, const float *mix_down_s,
    const int8_t *mix_up_q, const float *mix_up_s,
    const int8_t *block_inject_q, const float *block_inject_s,
    uint16_t *mixed_out,
    uint16_t *inject_out,
    uint16_t *xn_buf,
    uint16_t *lo_buf,
    float eps,
    cudaStream_t stream
);

cudaError_t qw_moe_router_and_shared_gate_up_i8_fast(
    const uint16_t *cur,
    const int8_t *router_gate_q, const float *router_gate_s,
    const int8_t *shared_gate_q, const float *shared_gate_s,
    const int8_t *shared_up_q, const float *shared_up_s,
    const int8_t *shared_gate_inp_q, const float *shared_gate_inp_s,
    uint16_t *router_logits_out,
    uint16_t *sh_act_out,
    uint16_t *sh_scalar_out,
    cudaStream_t stream
);

cudaError_t qw_moe_down_shared_i8_combine_fast(
    const uint16_t *exp_act,
    const int32_t *top_idx,
    const uint16_t *top_w,
    const uint8_t *dn_qdata,
    const uint8_t *dn_scales,
    const float *dn_tscale,
    const uint16_t *sh_act,
    const int8_t *shared_down_q,
    const float *shared_down_s,
    const uint16_t *sh_scalar,
    uint16_t *branch_out,
    cudaStream_t stream
);

cudaError_t qw_ple_step_i8_fast(
    const uint8_t *ple_fp8,
    uint16_t *res_hc,
    const int8_t *key_proj_q, const float *key_proj_s,
    const int8_t *value_proj_q, const float *value_proj_s,
    const uint16_t *norm_key,
    const uint16_t *norm_query,
    const uint16_t *norm_conv,
    const uint16_t *conv1d_w,
    uint16_t *conv_state,
    uint16_t *ple_out,
    uint16_t *buf_emb,
    uint16_t *buf_key,
    uint16_t *buf_query,
    uint16_t *buf_val,
    uint16_t *buf_gated,
    uint16_t *buf_norm_conv,
    int add_to_res_hc,
    float eps,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif

#endif
