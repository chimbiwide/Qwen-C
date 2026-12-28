#ifndef QWEN_KERNELS_PLE_FAST_H
#define QWEN_KERNELS_PLE_FAST_H

#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Fast PLE decode step (Layer 1 only):
 *   dequant FP8 -> fused key_proj + value_proj GEMV -> fast HC norm_key & norm_query ->
 *   PLE dot gate -> fast HC norm_conv -> dilated conv1d (kernel=4, dilation=3) -> ple_out.
 * If add_to_res_hc != 0, adds ple_out directly into res_hc in the same dilated-conv kernel
 * (and still writes ple_out if ple_out != NULL).
 */
cudaError_t qw_ple_step_fast(
    const uint8_t *ple_fp8,
    uint16_t *res_hc,
    const uint16_t *key_proj,
    const uint16_t *value_proj,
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
