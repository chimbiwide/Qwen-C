#ifndef QWEN_KERNELS_GEMV_FAST_H
#define QWEN_KERNELS_GEMV_FAST_H

#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Fast BF16 GEMV: y[M] = W[M, K] @ x[K] using uint4 streaming loads + smem-cached x. */
cudaError_t qw_gemv_bf16_fast(
    const uint16_t *W,
    const uint16_t *x,
    uint16_t *y,
    int M,
    int K,
    cudaStream_t stream
);

/* Fast BF16 -> FP32 GEMV (lm_head). */
cudaError_t qw_gemv_bf16_to_f32_fast(
    const uint16_t *W,
    const uint16_t *x,
    float *y,
    int M,
    int K,
    cudaStream_t stream
);

/* Fused 2-output BF16 GEMV sharing input x[K] (e.g., PLE key_proj + value_proj). */
cudaError_t qw_gemv2_bf16_fast(
    const uint16_t *W0, uint16_t *y0, int M0,
    const uint16_t *W1, uint16_t *y1, int M1,
    const uint16_t *x,
    int K,
    cudaStream_t stream
);

/* Fused 4-output BF16 GEMV sharing input x[K] (GDN qkv+z+b+a; QSA qg+k+v+idx_qk). */
cudaError_t qw_gemv4_bf16_fast(
    const uint16_t *W0, uint16_t *y0, int M0,
    const uint16_t *W1, uint16_t *y1, int M1,
    const uint16_t *W2, uint16_t *y2, int M2,
    const uint16_t *W3, uint16_t *y3, int M3,
    const uint16_t *x,
    int K,
    cudaStream_t stream
);

/* Broadcast a single 2048-BF16 embedding into 4 HC streams [8192]. */
cudaError_t qw_broadcast_embed_fast(
    const uint16_t *emb_in,
    uint16_t *res_hc_out,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif

#endif
