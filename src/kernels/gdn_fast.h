#ifndef QWEN_KERNELS_GDN_FAST_H
#define QWEN_KERNELS_GDN_FAST_H

#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Vectorized GDN depthwise causal conv1d step (kernel=4, history=3, channels=8192) + SiLU. */
cudaError_t qw_gdn_conv1d_step_fast(
    const uint16_t *qkv_in,
    const uint16_t *conv_w,
    uint16_t *conv_state,
    uint16_t *qkv_out,
    cudaStream_t stream
);

/* Single-pass register-tiled GDN recurrent step (reads & writes FP32 state [32,128,128] once). */
cudaError_t qw_gdn_recurrent_step_fast(
    const uint16_t *qkv_conv,
    const uint16_t *b,
    const uint16_t *a,
    const uint16_t *a_log,
    const uint16_t *dt_bias,
    float *state,
    uint16_t *core_out,
    cudaStream_t stream
);

/* Fast warp-per-head Gated RMSNorm (32 heads x 128 dim, plain weight w, sigmoid(z) gate). */
cudaError_t qw_rmsnorm_gated_bf16_fast(
    const uint16_t *x,
    const uint16_t *z,
    const uint16_t *w,
    uint16_t *out,
    int heads,
    int dim,
    float eps,
    cudaStream_t stream
);

/*
 * Ping-pong batched speculative-verify GDN recurrent step (B=1..8, 0-ULP bit-exact):
 *   Reads S_0 from state_in (read-only!), writes post-(B-1) S_B directly to state_out (alt bank!),
 *   and saves t = 0 .. B-2 inputs into spec_qkv_conv / spec_a / spec_b for non-full-accept commit.
 *   On full accept (n_committed == B), host flips the active GDN bank in 0 bytes (skipping 126 MB commit!).
 */
cudaError_t qw_gdn_recurrent_verify_pingpong_fast(
    const uint16_t *qkv_conv,
    const uint16_t *b,
    const uint16_t *a,
    const uint16_t *a_log,
    const uint16_t *dt_bias,
    const float *state_in,
    float *state_out,
    uint16_t *core_out,
    uint16_t *spec_qkv_conv,
    uint16_t *spec_a,
    uint16_t *spec_b,
    int B,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif

#endif
