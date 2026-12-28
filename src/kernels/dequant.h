#ifndef QWEN_KERNELS_DEQUANT_H
#define QWEN_KERNELS_DEQUANT_H

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

cudaError_t qw_dequant_fp8_to_f32_naive(
    const uint8_t *in,
    float *out,
    size_t n,
    cudaStream_t stream
);

cudaError_t qw_dequant_fp8_to_bf16_naive(
    const uint8_t *in,
    uint16_t *out,
    size_t n,
    cudaStream_t stream
);

cudaError_t qw_dequant_nvfp4_to_f32_naive(
    const uint8_t *qdata,
    const uint8_t *scales,
    const float *tensor_scale,
    float *out,
    int n_experts,
    int rows,
    int cols,
    cudaStream_t stream
);

cudaError_t qw_dequant_nvfp4_to_bf16_naive(
    const uint8_t *qdata,
    const uint8_t *scales,
    const float *tensor_scale,
    uint16_t *out,
    int n_experts,
    int rows,
    int cols,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif

#endif
