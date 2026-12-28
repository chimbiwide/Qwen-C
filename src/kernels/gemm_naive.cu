#include "gemm_naive.h"
#include "common.cuh"
#include "gemv.h"

/*
 * Tiled FP32-accum BF16 GEMM: BM=64 (rows of W), BN=64 (tokens T), BK=16.
 * Block: 16x16 = 256 threads; each thread computes a 4x4 sub-tile in FP32.
 */
__global__ void gemm_bf16_tiled_kernel(
    const uint16_t * __restrict__ W,
    const uint16_t * __restrict__ X,
    uint16_t * __restrict__ Y,
    int T,
    int M,
    int K
) {
    const int tx = threadIdx.x; /* 0..15 -> covers 4 cols of M */
    const int ty = threadIdx.y; /* 0..15 -> covers 4 rows of T */
    const int tid = ty * 16 + tx;

    const int m0 = blockIdx.x * 64;
    const int t0 = blockIdx.y * 64;

    __shared__ float sW[16][68]; /* [k, m] padded to avoid bank conflicts */
    __shared__ float sX[16][68]; /* [k, t] */

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            acc[i][j] = 0.0f;
        }
    }

    for (int k0 = 0; k0 < K; k0 += 16) {
        /* Load 64x16 tile of W and 64x16 tile of X (4 elements per thread). */
        #pragma unroll
        for (int p = 0; p < 4; p++) {
            int idx = tid + p * 256; /* 0..1023 */
            int row = idx >> 4;      /* 0..63 */
            int kk = idx & 15;       /* 0..15 */
            int k = k0 + kk;

            int m = m0 + row;
            sW[kk][row] = (m < M && k < K) ? qw_bf16_to_f32(W[(size_t)m * (size_t)K + (size_t)k]) : 0.0f;

            int t = t0 + row;
            sX[kk][row] = (t < T && k < K) ? qw_bf16_to_f32(X[(size_t)t * (size_t)K + (size_t)k]) : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 16; kk++) {
            float xr[4];
            float wr[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) xr[i] = sX[kk][ty * 4 + i];
            #pragma unroll
            for (int j = 0; j < 4; j++) wr[j] = sW[kk][tx * 4 + j];

            #pragma unroll
            for (int i = 0; i < 4; i++) {
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    acc[i][j] = fmaf(xr[i], wr[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; i++) {
        int t = t0 + ty * 4 + i;
        if (t >= T) continue;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int m = m0 + tx * 4 + j;
            if (m < M) {
                Y[(size_t)t * (size_t)M + (size_t)m] = qw_f32_to_bf16(acc[i][j]);
            }
        }
    }
}

extern "C" cudaError_t qw_gemm_bf16_naive(
    const uint16_t *W,
    const uint16_t *X,
    uint16_t *Y,
    int T,
    int M,
    int K,
    cudaStream_t stream
) {
    if (T <= 0 || M <= 0 || K <= 0) return cudaErrorInvalidValue;
    if (T == 1) {
        return qw_gemv_bf16_naive(W, X, Y, M, K, stream);
    }
    dim3 block(16, 16);
    dim3 grid((M + 63) / 64, (T + 63) / 64);
    gemm_bf16_tiled_kernel<<<grid, block, 0, stream>>>(W, X, Y, T, M, K);
    return cudaGetLastError();
}
