#ifndef QWEN_KERNELS_GEMM_NAIVE_H
#define QWEN_KERNELS_GEMM_NAIVE_H

#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Stage 3 naive shared-memory tiled BF16 GEMM (exact FP32 accumulation -> BF16):
 *   Y[t, m] = sum_k X[t, k] * W[m, k]
 *   W: [M, K] row-major BF16
 *   X: [T, K] row-major BF16
 *   Y: [T, M] row-major BF16
 */
cudaError_t qw_gemm_bf16_naive(
    const uint16_t *W,
    const uint16_t *X,
    uint16_t *Y,
    int T,
    int M,
    int K,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif

#endif
