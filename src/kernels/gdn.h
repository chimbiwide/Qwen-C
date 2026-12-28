#ifndef QWEN_KERNELS_GDN_H
#define QWEN_KERNELS_GDN_H

#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Depthwise causal conv1d (kernel=4, dilation=1) + SiLU for 1 token on 8192 channels.
 * conv_state layout: [8192, 3] bf16 holding [x[t-3], x[t-2], x[t-1]], updated in place.
 */
cudaError_t qw_gdn_conv1d_step_naive(
    const uint16_t *qkv_in,
    const uint16_t *conv_w,
    uint16_t *conv_state,
    uint16_t *qkv_out,
    cudaStream_t stream
);

/*
 * Exact torch_recurrent_gated_delta_rule (modeling_qwen4_moe.py:385-449, 559-575) for 1 token:
 *   qkv_conv [8192] = Q[16,128] | K[16,128] | V[32,128] (Q,K repeat-interleaved 2x to 32 heads)
 *   b [32] bf16, a [32] bf16, a_log [32] bf16, dt_bias [32] bf16
 *   state [32, 128, 128] f32 (indexed [vh, kd, vd]), updated in place
 *   core_out [32, 128] bf16
 */
cudaError_t qw_gdn_recurrent_step_naive(
    const uint16_t *qkv_conv,
    const uint16_t *b,
    const uint16_t *a,
    const uint16_t *a_log,
    const uint16_t *dt_bias,
    float *state,
    uint16_t *core_out,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif

#endif
