#include "gemv_fast.h"
#include "common.cuh"
#include "gemv.h"

__device__ __forceinline__ float bf16_lo_f32(uint32_t u) {
    return __uint_as_float(u << 16);
}

__device__ __forceinline__ float bf16_hi_f32(uint32_t u) {
    return __uint_as_float(u & 0xFFFF0000u);
}

/* Dot 8 BF16 elements packed in uint4 against 8 FP32 elements in s_x[base..base+7]. */
__device__ __forceinline__ float dot8_u4_smem(uint4 wv, const float *s_x) {
    float4 x0 = *((const float4 *)(s_x));
    float4 x1 = *((const float4 *)(s_x + 4));
    float acc = 0.0f;
    acc = fmaf(bf16_lo_f32(wv.x), x0.x, acc);
    acc = fmaf(bf16_hi_f32(wv.x), x0.y, acc);
    acc = fmaf(bf16_lo_f32(wv.y), x0.z, acc);
    acc = fmaf(bf16_hi_f32(wv.y), x0.w, acc);
    acc = fmaf(bf16_lo_f32(wv.z), x1.x, acc);
    acc = fmaf(bf16_hi_f32(wv.z), x1.y, acc);
    acc = fmaf(bf16_lo_f32(wv.w), x1.z, acc);
    acc = fmaf(bf16_hi_f32(wv.w), x1.w, acc);
    return acc;
}

/*
 * Fast BF16 GEMV for K <= 4096, K % 8 == 0, 16-byte aligned rows:
 * - Caches x[K] in shared memory as FP32 (8 KB for K=2048, 16 KB for K=4096).
 * - Each warp computes ROWS_PER_WARP output rows using __ldcs uint4 streaming loads.
 */
template <int WARPS, int ROWS_PER_WARP, int OUT_F32>
__global__ void gemv_bf16_smem_kernel(
    const uint16_t * __restrict__ W,
    const uint16_t * __restrict__ x,
    uint16_t * __restrict__ y_bf16,
    float * __restrict__ y_f32,
    int M,
    int K
) {
    extern __shared__ float s_x[];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int k8 = K >> 3;

    const uint4 *x8 = (const uint4 *)x;
    for (int i = tid; i < k8; i += WARPS * 32) {
        uint4 xv = x8[i];
        int base = i << 3;
        s_x[base + 0] = bf16_lo_f32(xv.x);
        s_x[base + 1] = bf16_hi_f32(xv.x);
        s_x[base + 2] = bf16_lo_f32(xv.y);
        s_x[base + 3] = bf16_hi_f32(xv.y);
        s_x[base + 4] = bf16_lo_f32(xv.z);
        s_x[base + 5] = bf16_hi_f32(xv.z);
        s_x[base + 6] = bf16_lo_f32(xv.w);
        s_x[base + 7] = bf16_hi_f32(xv.w);
    }
    __syncthreads();

    int row_base = (blockIdx.x * WARPS + warp_id) * ROWS_PER_WARP;
    if (row_base >= M) return;

    if (ROWS_PER_WARP == 2 && row_base + 1 < M) {
        const uint4 *w0 = (const uint4 *)(W + (size_t)row_base * (size_t)K);
        const uint4 *w1 = (const uint4 *)(W + (size_t)(row_base + 1) * (size_t)K);
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (int i = lane; i < k8; i += 32) {
            const float *xp = s_x + (i << 3);
            uint4 v0 = __ldcs(w0 + i);
            uint4 v1 = __ldcs(w1 + i);
            float4 x0 = *((const float4 *)(xp));
            float4 x1 = *((const float4 *)(xp + 4));
            acc0 = fmaf(bf16_lo_f32(v0.x), x0.x, acc0);
            acc0 = fmaf(bf16_hi_f32(v0.x), x0.y, acc0);
            acc0 = fmaf(bf16_lo_f32(v0.y), x0.z, acc0);
            acc0 = fmaf(bf16_hi_f32(v0.y), x0.w, acc0);
            acc0 = fmaf(bf16_lo_f32(v0.z), x1.x, acc0);
            acc0 = fmaf(bf16_hi_f32(v0.z), x1.y, acc0);
            acc0 = fmaf(bf16_lo_f32(v0.w), x1.z, acc0);
            acc0 = fmaf(bf16_hi_f32(v0.w), x1.w, acc0);

            acc1 = fmaf(bf16_lo_f32(v1.x), x0.x, acc1);
            acc1 = fmaf(bf16_hi_f32(v1.x), x0.y, acc1);
            acc1 = fmaf(bf16_lo_f32(v1.y), x0.z, acc1);
            acc1 = fmaf(bf16_hi_f32(v1.y), x0.w, acc1);
            acc1 = fmaf(bf16_lo_f32(v1.z), x1.x, acc1);
            acc1 = fmaf(bf16_hi_f32(v1.z), x1.y, acc1);
            acc1 = fmaf(bf16_lo_f32(v1.w), x1.z, acc1);
            acc1 = fmaf(bf16_hi_f32(v1.w), x1.w, acc1);
        }
        acc0 = warp_sum_f32(acc0);
        acc1 = warp_sum_f32(acc1);
        if (lane == 0) {
            if (OUT_F32) {
                y_f32[row_base] = acc0;
                y_f32[row_base + 1] = acc1;
            } else {
                y_bf16[row_base] = qw_f32_to_bf16(acc0);
                y_bf16[row_base + 1] = qw_f32_to_bf16(acc1);
            }
        }
    } else {
        for (int r = 0; r < ROWS_PER_WARP; r++) {
            int row = row_base + r;
            if (row >= M) break;
            const uint4 *wr = (const uint4 *)(W + (size_t)row * (size_t)K);
            float acc = 0.0f;
            for (int i = lane; i < k8; i += 32) {
                acc += dot8_u4_smem(__ldcs(wr + i), s_x + (i << 3));
            }
            acc = warp_sum_f32(acc);
            if (lane == 0) {
                if (OUT_F32) {
                    y_f32[row] = acc;
                } else {
                    y_bf16[row] = qw_f32_to_bf16(acc);
                }
            }
        }
    }
}

/* Fused multi-output BF16 GEMV (2 or 4 matrices sharing the same input vector x[K]). */
template <int WARPS, int N_MATS>
__global__ void gemv_multi_bf16_smem_kernel(
    const uint16_t * __restrict__ W0, uint16_t * __restrict__ y0, int M0,
    const uint16_t * __restrict__ W1, uint16_t * __restrict__ y1, int M1,
    const uint16_t * __restrict__ W2, uint16_t * __restrict__ y2, int M2,
    const uint16_t * __restrict__ W3, uint16_t * __restrict__ y3, int M3,
    const uint16_t * __restrict__ x,
    int K
) {
    extern __shared__ float s_x[];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int k8 = K >> 3;

    const uint4 *x8 = (const uint4 *)x;
    for (int i = tid; i < k8; i += WARPS * 32) {
        uint4 xv = x8[i];
        int base = i << 3;
        s_x[base + 0] = bf16_lo_f32(xv.x);
        s_x[base + 1] = bf16_hi_f32(xv.x);
        s_x[base + 2] = bf16_lo_f32(xv.y);
        s_x[base + 3] = bf16_hi_f32(xv.y);
        s_x[base + 4] = bf16_lo_f32(xv.z);
        s_x[base + 5] = bf16_hi_f32(xv.z);
        s_x[base + 6] = bf16_lo_f32(xv.w);
        s_x[base + 7] = bf16_hi_f32(xv.w);
    }
    __syncthreads();

    int g_row = blockIdx.x * WARPS + warp_id;
    const uint16_t *W = NULL;
    uint16_t *y = NULL;
    int row = 0;

    if (g_row < M0) {
        W = W0; y = y0; row = g_row;
    } else if (g_row < M0 + M1) {
        W = W1; y = y1; row = g_row - M0;
    } else if (N_MATS == 4 && g_row < M0 + M1 + M2) {
        W = W2; y = y2; row = g_row - (M0 + M1);
    } else if (N_MATS == 4 && g_row < M0 + M1 + M2 + M3) {
        W = W3; y = y3; row = g_row - (M0 + M1 + M2);
    } else {
        return;
    }

    const uint4 *wr = (const uint4 *)(W + (size_t)row * (size_t)K);
    float acc = 0.0f;
    for (int i = lane; i < k8; i += 32) {
        acc += dot8_u4_smem(__ldcs(wr + i), s_x + (i << 3));
    }
    acc = warp_sum_f32(acc);
    if (lane == 0) {
        y[row] = qw_f32_to_bf16(acc);
    }
}

__global__ void broadcast_embed_kernel(
    const uint16_t * __restrict__ emb_in,
    uint16_t * __restrict__ res_hc_out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 256) return; /* 256 uint4s = 2048 BF16s */
    uint4 v = ((const uint4 *)emb_in)[i];
    uint4 *dst = (uint4 *)res_hc_out;
    dst[0 * 256 + i] = v;
    dst[1 * 256 + i] = v;
    dst[2 * 256 + i] = v;
    dst[3 * 256 + i] = v;
}

/* Zero-smem L1-cached BF16 GEMV for K=4096 (8 KB x fits 16x in L1, 100% occupancy!). */
template <int WARPS>
__global__ void gemv_bf16_l1_kernel(
    const uint16_t * __restrict__ W,
    const uint16_t * __restrict__ x,
    uint16_t * __restrict__ y_bf16,
    int M,
    int K
) {
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * WARPS + warp_id;
    if (row >= M) return;

    int k8 = K >> 3;
    const uint4 *wr = (const uint4 *)(W + (size_t)row * (size_t)K);
    const uint4 *x8 = (const uint4 *)x;

    float acc = 0.0f;
    for (int i = lane; i < k8; i += 32) {
        uint4 wv = __ldcs(wr + i);
        uint4 xv = x8[i];
        acc = fmaf(bf16_lo_f32(wv.x), bf16_lo_f32(xv.x), acc);
        acc = fmaf(bf16_hi_f32(wv.x), bf16_hi_f32(xv.x), acc);
        acc = fmaf(bf16_lo_f32(wv.y), bf16_lo_f32(xv.y), acc);
        acc = fmaf(bf16_hi_f32(wv.y), bf16_hi_f32(xv.y), acc);
        acc = fmaf(bf16_lo_f32(wv.z), bf16_lo_f32(xv.z), acc);
        acc = fmaf(bf16_hi_f32(wv.z), bf16_hi_f32(xv.z), acc);
        acc = fmaf(bf16_lo_f32(wv.w), bf16_lo_f32(xv.w), acc);
        acc = fmaf(bf16_hi_f32(wv.w), bf16_hi_f32(xv.w), acc);
    }
    acc = warp_sum_f32(acc);
    if (lane == 0) y_bf16[row] = qw_f32_to_bf16(acc);
}

static int is_u4_aligned(const void *p) {
    return (((uintptr_t)p) & 15u) == 0u;
}

extern "C" cudaError_t qw_gemv_bf16_fast(
    const uint16_t *W,
    const uint16_t *x,
    uint16_t *y,
    int M,
    int K,
    cudaStream_t stream
) {
    if (M <= 0 || K <= 0) return cudaErrorInvalidValue;
    if ((K & 7) != 0 || K > 4096 || !is_u4_aligned(W) || !is_u4_aligned(x)) {
        return qw_gemv_bf16_naive(W, x, y, M, K, stream);
    }

    size_t smem = (size_t)K * sizeof(float);
    if (M >= 4096) {
        const int warps = 8;
        const int rpw = 2;
        int blocks = (M + warps * rpw - 1) / (warps * rpw);
        gemv_bf16_smem_kernel<warps, rpw, 0><<<blocks, warps * 32, smem, stream>>>(W, x, y, NULL, M, K);
    } else if (K >= 4096 && M >= 1024) {
        const int warps = 4;
        int blocks = (M + warps - 1) / warps;
        gemv_bf16_l1_kernel<warps><<<blocks, warps * 32, 0, stream>>>(W, x, y, M, K);
    } else {
        const int warps = 4;
        const int rpw = 1;
        int blocks = (M + warps * rpw - 1) / (warps * rpw);
        gemv_bf16_smem_kernel<warps, rpw, 0><<<blocks, warps * 32, smem, stream>>>(W, x, y, NULL, M, K);
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gemv_bf16_to_f32_fast(
    const uint16_t *W,
    const uint16_t *x,
    float *y,
    int M,
    int K,
    cudaStream_t stream
) {
    if (M <= 0 || K <= 0) return cudaErrorInvalidValue;
    if ((K & 7) != 0 || K > 4096 || !is_u4_aligned(W) || !is_u4_aligned(x)) {
        return qw_gemv_bf16_to_f32_naive(W, x, y, M, K, stream);
    }

    size_t smem = (size_t)K * sizeof(float);
    const int warps = 8;
    const int rpw = 2;
    int blocks = (M + warps * rpw - 1) / (warps * rpw);
    gemv_bf16_smem_kernel<warps, rpw, 1><<<blocks, warps * 32, smem, stream>>>(W, x, NULL, y, M, K);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gemv2_bf16_fast(
    const uint16_t *W0, uint16_t *y0, int M0,
    const uint16_t *W1, uint16_t *y1, int M1,
    const uint16_t *x,
    int K,
    cudaStream_t stream
) {
    if (M0 <= 0 || M1 <= 0 || K <= 0) return cudaErrorInvalidValue;
    if ((K & 7) != 0 || K > 4096 || !is_u4_aligned(W0) || !is_u4_aligned(W1) || !is_u4_aligned(x)) {
        cudaError_t err = qw_gemv_bf16_naive(W0, x, y0, M0, K, stream);
        if (err != cudaSuccess) return err;
        return qw_gemv_bf16_naive(W1, x, y1, M1, K, stream);
    }
    int tot = M0 + M1;
    const int warps = 8;
    int blocks = (tot + warps - 1) / warps;
    size_t smem = (size_t)K * sizeof(float);
    gemv_multi_bf16_smem_kernel<warps, 2><<<blocks, warps * 32, smem, stream>>>(
        W0, y0, M0, W1, y1, M1, NULL, NULL, 0, NULL, NULL, 0, x, K);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gemv4_bf16_fast(
    const uint16_t *W0, uint16_t *y0, int M0,
    const uint16_t *W1, uint16_t *y1, int M1,
    const uint16_t *W2, uint16_t *y2, int M2,
    const uint16_t *W3, uint16_t *y3, int M3,
    const uint16_t *x,
    int K,
    cudaStream_t stream
) {
    if (M0 <= 0 || M1 <= 0 || M2 <= 0 || M3 <= 0 || K <= 0) return cudaErrorInvalidValue;
    if ((K & 7) != 0 || K > 4096 ||
        !is_u4_aligned(W0) || !is_u4_aligned(W1) ||
        !is_u4_aligned(W2) || !is_u4_aligned(W3) || !is_u4_aligned(x)) {
        cudaError_t err = qw_gemv_bf16_naive(W0, x, y0, M0, K, stream);
        if (err != cudaSuccess) return err;
        err = qw_gemv_bf16_naive(W1, x, y1, M1, K, stream);
        if (err != cudaSuccess) return err;
        err = qw_gemv_bf16_naive(W2, x, y2, M2, K, stream);
        if (err != cudaSuccess) return err;
        return qw_gemv_bf16_naive(W3, x, y3, M3, K, stream);
    }
    int tot = M0 + M1 + M2 + M3;
    const int warps = 8;
    int blocks = (tot + warps - 1) / warps;
    size_t smem = (size_t)K * sizeof(float);
    gemv_multi_bf16_smem_kernel<warps, 4><<<blocks, warps * 32, smem, stream>>>(
        W0, y0, M0, W1, y1, M1, W2, y2, M2, W3, y3, M3, x, K);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_broadcast_embed_fast(
    const uint16_t *emb_in,
    uint16_t *res_hc_out,
    cudaStream_t stream
) {
    if (!emb_in || !res_hc_out || !is_u4_aligned(emb_in) || !is_u4_aligned(res_hc_out)) {
        return cudaErrorInvalidValue;
    }
    broadcast_embed_kernel<<<1, 256, 0, stream>>>(emb_in, res_hc_out);
    return cudaGetLastError();
}
