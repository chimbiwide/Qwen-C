#ifndef QWEN_KERNELS_GEMV_H
#define QWEN_KERNELS_GEMV_H

#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* y[m] = sum_{k=0..K-1} W[m, k] * x[k] (fp32 accumulate, bf16 output). */
cudaError_t qw_gemv_bf16_naive(
    const uint16_t *W,
    const uint16_t *x,
    uint16_t *y,
    int M,
    int K,
    cudaStream_t stream
);

/* y[m] = sum_{k=0..K-1} W[m, k] * x[k] (fp32 accumulate, fp32 output). */
cudaError_t qw_gemv_bf16_to_f32_naive(
    const uint16_t *W,
    const uint16_t *x,
    float *y,
    int M,
    int K,
    cudaStream_t stream
);

/* Single NVFP4 matrix-vector multiply (group-16 FP8-E4M3 scales + scalar tensor_scale). */
cudaError_t qw_gemv_nvfp4_naive(
    const uint8_t *qdata,
    const uint8_t *scales,
    float tensor_scale,
    const uint16_t *x,
    uint16_t *y,
    int M,
    int K,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif

#endif
