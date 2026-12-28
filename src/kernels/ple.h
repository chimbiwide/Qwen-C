#ifndef QWEN_KERNELS_PLE_H
#define QWEN_KERNELS_PLE_H

#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Exact Qwen4MoeTextPLELayer.forward (modeling_qwen4_moe.py:912-990) for 1 token:
 *   key   = grouped_rmsnorm(key_proj @ emb, norm_key, 4, 2048)
 *   val   = value_proj @ emb
 *   query = grouped_rmsnorm(res_hc, norm_query, 4, 2048)
 *   dot_s = sum_d(key[s,d] * query[s,d]) / sqrt(2048)
 *   g_s   = sign(dot_s) * sqrt(max(|dot_s|, 1e-6))
 *   gated[s,d] = sigmoid(g_s) * val[d]
 *   conv_in = grouped_rmsnorm(gated, norm_conv, 4, 2048)
 *   conv_out = silu(dilated_causal_conv1d(conv_in, conv_state, conv_w, k=4, d=3))
 *   ple_out = gated + conv_out   (caller adds ple_out to res_hc)
 *
 * conv_state layout: [8192, 9] bf16, holding [x[t-9], ..., x[t-1]], updated in place.
 * Scratch buffers (device bf16):
 *   buf_key[8192], buf_query[8192], buf_val[2048], buf_gated[8192], buf_norm_conv[8192].
 */
cudaError_t qw_ple_step_naive(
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
    float eps,
    cudaStream_t stream
);

cudaError_t qw_add_bf16_inplace_naive(
    uint16_t *dst,
    const uint16_t *src,
    int n,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif

#endif
