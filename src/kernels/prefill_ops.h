#ifndef QWEN_KERNELS_PREFILL_OPS_H
#define QWEN_KERNELS_PREFILL_OPS_H

#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Batched RMSNorm (1+w): x [T, groups, dim], w [groups, dim] (or [dim] if weight_shared). */
cudaError_t qw_rmsnorm_bf16_chunk_naive(
    const uint16_t *x,
    const uint16_t *w,
    uint16_t *out,
    int T,
    int groups,
    int dim,
    int weight_shared,
    float eps,
    cudaStream_t stream
);

/* Batched HC mix for T tokens: res_hc [T, 8192] -> mixed_out [T, 2048], optional inject_out [T, 4]. */
cudaError_t qw_hc_mix_chunk_naive(
    const uint16_t *res_hc,
    const uint16_t *hc_norm,
    const uint16_t *mix_down,
    const uint16_t *mix_up,
    const uint16_t *block_inject,
    uint16_t *mixed_out,
    uint16_t *inject_out,
    uint16_t *xn_buf,
    uint16_t *lo_buf,
    uint16_t *up_buf,
    int T,
    float eps,
    cudaStream_t stream
);

/* Batched HC scatter-add: res_hc [T, 8192] += branch [T, 2048] * inject [T, 4]. */
cudaError_t qw_hc_scatter_add_chunk_naive(
    uint16_t *res_hc,
    const uint16_t *branch,
    const uint16_t *inject,
    int T,
    cudaStream_t stream
);

/* Batched PLE layer for T tokens: emb_bf16 [T, 2048], res_hc [T, 8192] -> ple_out [T, 8192]. */
cudaError_t qw_ple_chunk_naive(
    const uint16_t *emb_bf16,
    const uint16_t *res_hc,
    const uint16_t *key_proj,
    const uint16_t *value_proj,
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

/* Single-launch T-step depthwise causal conv1d + SiLU for GDN: qkv_in/out [T, 8192]. */
cudaError_t qw_gdn_conv1d_chunk_naive(
    const uint16_t *qkv_in,
    const uint16_t *conv_w,
    uint16_t *conv_state,
    uint16_t *qkv_out,
    int T,
    cudaStream_t stream
);

/* Single-launch T-step exact FP32 GDN recurrence: qkv_conv [T, 8192], b/a [T, 32] -> core_out [T, 4096]. */
cudaError_t qw_gdn_recurrent_chunk_naive(
    const uint16_t *qkv_conv,
    const uint16_t *b,
    const uint16_t *a,
    const uint16_t *a_log,
    const uint16_t *dt_bias,
    float *state,
    uint16_t *core_out,
    int T,
    cudaStream_t stream
);

/* Batched QSA indexer over T tokens starting at start_pos. */
cudaError_t qw_qsa_indexer_chunk_naive(
    const uint16_t *idx_qk,
    const uint16_t *idx_q_norm,
    const uint16_t *idx_k_norm,
    int start_pos,
    int T,
    int max_blocks,
    float eps,
    float rope_theta,
    uint16_t *tail_buf,
    uint16_t *pooled_k_cache,
    uint16_t *iq_scratch,
    float *scores_buf,
    int32_t *topk_indices_out,
    cudaStream_t stream
);

/* Batched QSA Q/K/V prep (split q/gate, q_norm, k_norm, partial RoPE, store KV [start_pos..start_pos+T-1]). */
cudaError_t qw_qsa_prep_kv_chunk_naive(
    const uint16_t *qg_interleaved,
    const uint16_t *k_raw,
    const uint16_t *v_raw,
    const uint16_t *q_norm,
    const uint16_t *k_norm,
    int start_pos,
    int T,
    float eps,
    float rope_theta,
    uint16_t *q_out,
    uint16_t *gate_out,
    uint16_t *k_cache,
    uint16_t *v_cache,
    cudaStream_t stream
);

/* Batched QSA sparse GQA attention for T tokens: q/gate/attn_gated [T, 4096], topk_indices [T, 2051]. */
cudaError_t qw_qsa_attn_chunk_naive(
    const uint16_t *q,
    const uint16_t *gate,
    const uint16_t *k_cache,
    const uint16_t *v_cache,
    const int32_t *topk_indices,
    uint16_t *attn_gated_out,
    int T,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif

#endif
