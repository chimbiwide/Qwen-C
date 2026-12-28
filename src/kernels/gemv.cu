#include "gemv.h"
#include "common.cuh"

/*
 * Naive warp-per-row BF16 GEMV: 8 warps (256 threads) per block -> 8 output rows per block.
 * Vectorized 4-BF16 (uint2) loads when K is a multiple of 4, clean scalar fallback otherwise.
 */
__global__ void gemv_bf16_kernel(
    const uint16_t * __restrict__ W,
    const uint16_t * __restrict__ x,
    uint16_t * __restrict__ y_bf16,
    float * __restrict__ y_f32,
    int M,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= M) return;

    const uint16_t *w_row = W + (size_t)row * (size_t)K;
    float acc = 0.0f;

    if ((K & 3) == 0 && ((((uintptr_t)w_row) | ((uintptr_t)x)) & 7u) == 0u) {
        int k4 = K >> 2;
        const uint2 *w4 = (const uint2 *)w_row;
        const uint2 *x4 = (const uint2 *)x;
        for (int i = lane; i < k4; i += 32) {
            uint2 wv = w4[i];
            uint2 xv = x4[i];
            acc += qw_bf16_to_f32((uint16_t)(wv.x & 0xFFFFu)) * qw_bf16_to_f32((uint16_t)(xv.x & 0xFFFFu));
            acc += qw_bf16_to_f32((uint16_t)(wv.x >> 16))     * qw_bf16_to_f32((uint16_t)(xv.x >> 16));
            acc += qw_bf16_to_f32((uint16_t)(wv.y & 0xFFFFu)) * qw_bf16_to_f32((uint16_t)(xv.y & 0xFFFFu));
            acc += qw_bf16_to_f32((uint16_t)(wv.y >> 16))     * qw_bf16_to_f32((uint16_t)(xv.y >> 16));
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            acc += qw_bf16_to_f32(w_row[k]) * qw_bf16_to_f32(x[k]);
        }
    }

    acc = warp_sum_f32(acc);
    if (lane == 0) {
        if (y_bf16) y_bf16[row] = qw_f32_to_bf16(acc);
        if (y_f32) y_f32[row] = acc;
    }
}

__global__ void gemv_nvfp4_kernel(
    const uint8_t * __restrict__ qdata,
    const uint8_t * __restrict__ scales,
    float tensor_scale,
    const uint16_t * __restrict__ x,
    uint16_t * __restrict__ y,
    int M,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= M) return;

    int n_groups = K >> 4;
    const uint8_t *q_row = qdata + (size_t)row * (size_t)(K >> 1);
    const uint8_t *s_row = scales + (size_t)row * (size_t)n_groups;
    float acc = 0.0f;

    /* Each lane processes one 16-element group per iteration. */
    for (int g = lane; g < n_groups; g += 32) {
        float eff_scale = qw_fp8_e4m3_to_f32(s_row[g]) * tensor_scale;
        const uint8_t *qg = q_row + (size_t)g * 8;
        const uint16_t *xg = x + (size_t)g * 16;
        float g_sum = 0.0f;
        for (int j = 0; j < 8; j++) {
            uint8_t packed = qg[j];
            float w0 = qw_fp4_e2m1_to_f32(packed & 0x0Fu);
            float w1 = qw_fp4_e2m1_to_f32(packed >> 4);
            g_sum += w0 * qw_bf16_to_f32(xg[2 * j]);
            g_sum += w1 * qw_bf16_to_f32(xg[2 * j + 1]);
        }
        acc += g_sum * eff_scale;
    }

    acc = warp_sum_f32(acc);
    if (lane == 0) {
        y[row] = qw_f32_to_bf16(acc);
    }
}

extern "C" cudaError_t qw_gemv_bf16_naive(
    const uint16_t *W,
    const uint16_t *x,
    uint16_t *y,
    int M,
    int K,
    cudaStream_t stream
) {
    if (M <= 0 || K <= 0) return cudaErrorInvalidValue;
    int blocks = (M + 7) / 8;
    gemv_bf16_kernel<<<blocks, 256, 0, stream>>>(W, x, y, NULL, M, K);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gemv_bf16_to_f32_naive(
    const uint16_t *W,
    const uint16_t *x,
    float *y,
    int M,
    int K,
    cudaStream_t stream
) {
    if (M <= 0 || K <= 0) return cudaErrorInvalidValue;
    int blocks = (M + 7) / 8;
    gemv_bf16_kernel<<<blocks, 256, 0, stream>>>(W, x, NULL, y, M, K);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gemv_nvfp4_naive(
    const uint8_t *qdata,
    const uint8_t *scales,
    float tensor_scale,
    const uint16_t *x,
    uint16_t *y,
    int M,
    int K,
    cudaStream_t stream
) {
    if (M <= 0 || K <= 0 || (K & 15) != 0) return cudaErrorInvalidValue;
    int blocks = (M + 7) / 8;
    gemv_nvfp4_kernel<<<blocks, 256, 0, stream>>>(qdata, scales, tensor_scale, x, y, M, K);
    return cudaGetLastError();
}
