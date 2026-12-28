#include "dense_internal.cuh"

/* ======================= NAIVE TWINS & CHUNK PREFILL ======================= */

template <int OUT_F32>
__global__ void gemv_i8_naive_kernel(
    const int8_t * __restrict__ W_q,
    const float * __restrict__ W_s,
    const uint16_t * __restrict__ x,
    uint16_t * __restrict__ y_bf16,
    float * __restrict__ y_f32,
    int M,
    int K
) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_global >= M) return;

    const int8_t *w_row = W_q + (size_t)warp_global * (size_t)K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        acc = fmaf((float)w_row[k], qw_bf16_to_f32(x[k]), acc);
    }
    acc = warp_sum_f32(acc);
    if (lane == 0) {
        float val = acc * W_s[warp_global];
        if (OUT_F32) y_f32[warp_global] = val;
        else y_bf16[warp_global] = qw_f32_to_bf16(val);
    }
}

__global__ void gemm_i8_naive_kernel(
    const int8_t * __restrict__ W_q,
    const float * __restrict__ W_s,
    const uint16_t * __restrict__ X,
    uint16_t * __restrict__ Y,
    int T,
    int M,
    int K
) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (m >= M || t >= T) return;

    const int8_t *w_row = W_q + (size_t)m * (size_t)K;
    const uint16_t *x_row = X + (size_t)t * (size_t)K;
    float acc = 0.0f;
    if ((K & 15) == 0 && (((uintptr_t)w_row & 15u) == 0u) && (((uintptr_t)x_row & 15u) == 0u)) {
        const uint4 *w16 = (const uint4 *)w_row;
        const uint4 *x8 = (const uint4 *)x_row;
        int k16 = K >> 4;
        for (int i = 0; i < k16; i++) {
            acc += qw_dot16_i8_bf16u4(w16[i], x8[i * 2], x8[i * 2 + 1]);
        }
    } else {
        for (int k = 0; k < K; k++) {
            acc = fmaf((float)w_row[k], qw_bf16_to_f32(x_row[k]), acc);
        }
    }
    Y[(size_t)t * (size_t)M + (size_t)m] = qw_f32_to_bf16(acc * W_s[m]);
}

/* ======================= FAST STAGE 5 INT8 GEMV KERNELS ======================= */

/*
 * Fast INT8 GEMV for K <= 4096, K % 16 == 0:
 * Caches x[K] in smem as FP32 (8 KB for K=2048, 16 KB for K=4096).
 * Each warp computes ROWS_PER_WARP output rows using __ldcs uint4 (16 INT8s/load) + PRMT magic bias.
 */
template <int WARPS, int ROWS_PER_WARP, int OUT_F32>
__global__ void gemv_i8_smem_kernel(
    const int8_t * __restrict__ W_q,
    const float * __restrict__ W_s,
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
    int k16 = K >> 4;

    const uint4 *x8 = (const uint4 *)x;
    for (int i = tid; i < k8; i += WARPS * 32) {
        uint4 xv = x8[i];
        int base = i << 3;
        s_x[base + 0] = qw_bf16_lo(xv.x);
        s_x[base + 1] = qw_bf16_hi(xv.x);
        s_x[base + 2] = qw_bf16_lo(xv.y);
        s_x[base + 3] = qw_bf16_hi(xv.y);
        s_x[base + 4] = qw_bf16_lo(xv.z);
        s_x[base + 5] = qw_bf16_hi(xv.z);
        s_x[base + 6] = qw_bf16_lo(xv.w);
        s_x[base + 7] = qw_bf16_hi(xv.w);
    }
    __syncthreads();

    int row_base = (blockIdx.x * WARPS + warp_id) * ROWS_PER_WARP;
    if (row_base >= M) return;

    if (ROWS_PER_WARP == 2 && row_base + 1 < M) {
        const uint4 *w0 = (const uint4 *)(W_q + (size_t)row_base * (size_t)K);
        const uint4 *w1 = (const uint4 *)(W_q + (size_t)(row_base + 1) * (size_t)K);
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (int i = lane; i < k16; i += 32) {
            const float *xp = s_x + (i << 4);
            uint4 q0 = __ldcs(w0 + i);
            uint4 q1 = __ldcs(w1 + i);
            float4 x0 = *((const float4 *)(xp));
            float4 x1 = *((const float4 *)(xp + 4));
            float4 x2 = *((const float4 *)(xp + 8));
            float4 x3 = *((const float4 *)(xp + 12));
            acc0 += qw_dot4_i8_f32(q0.x, x0.x, x0.y, x0.z, x0.w)
                  + qw_dot4_i8_f32(q0.y, x1.x, x1.y, x1.z, x1.w)
                  + qw_dot4_i8_f32(q0.z, x2.x, x2.y, x2.z, x2.w)
                  + qw_dot4_i8_f32(q0.w, x3.x, x3.y, x3.z, x3.w);
            acc1 += qw_dot4_i8_f32(q1.x, x0.x, x0.y, x0.z, x0.w)
                  + qw_dot4_i8_f32(q1.y, x1.x, x1.y, x1.z, x1.w)
                  + qw_dot4_i8_f32(q1.z, x2.x, x2.y, x2.z, x2.w)
                  + qw_dot4_i8_f32(q1.w, x3.x, x3.y, x3.z, x3.w);
        }
        acc0 = warp_sum_f32(acc0);
        acc1 = warp_sum_f32(acc1);
        if (lane == 0) {
            float v0 = acc0 * W_s[row_base];
            float v1 = acc1 * W_s[row_base + 1];
            if (OUT_F32) {
                y_f32[row_base] = v0;
                y_f32[row_base + 1] = v1;
            } else {
                y_bf16[row_base] = qw_f32_to_bf16(v0);
                y_bf16[row_base + 1] = qw_f32_to_bf16(v1);
            }
        }
    } else {
        for (int r = 0; r < ROWS_PER_WARP; r++) {
            int row = row_base + r;
            if (row >= M) break;
            const uint4 *wr = (const uint4 *)(W_q + (size_t)row * (size_t)K);
            float acc = 0.0f;
            for (int i = lane; i < k16; i += 32) {
                acc += qw_dot16_i8_smem(__ldcs(wr + i), s_x + (i << 4));
            }
            acc = warp_sum_f32(acc);
            if (lane == 0) {
                float v = acc * W_s[row];
                if (OUT_F32) y_f32[row] = v;
                else y_bf16[row] = qw_f32_to_bf16(v);
            }
        }
    }
}

/* Zero-smem L1-cached INT8 GEMV for K=4096 (out_proj / o_proj, 4 warps/block = 512 blocks, 2x MLP). */
template <int WARPS>
__global__ void gemv_i8_l1_kernel(
    const int8_t * __restrict__ W_q,
    const float * __restrict__ W_s,
    const uint16_t * __restrict__ x,
    uint16_t * __restrict__ y_bf16,
    int M,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * WARPS + warp_id;
    if (row >= M) return;

    int k16 = K >> 4;
    const uint4 *wr = (const uint4 *)(W_q + (size_t)row * (size_t)K);
    const uint4 *x8 = (const uint4 *)x;

    float acc = 0.0f;
    int i = lane;
    for (; i + 96 < k16; i += 128) {
        uint4 q0 = __ldcs(wr + i);
        uint4 q1 = __ldcs(wr + i + 32);
        uint4 q2 = __ldcs(wr + i + 64);
        uint4 q3 = __ldcs(wr + i + 96);
        uint4 xa0 = __ldg(x8 + i * 2),          xb0 = __ldg(x8 + i * 2 + 1);
        uint4 xa1 = __ldg(x8 + (i + 32) * 2),   xb1 = __ldg(x8 + (i + 32) * 2 + 1);
        uint4 xa2 = __ldg(x8 + (i + 64) * 2),   xb2 = __ldg(x8 + (i + 64) * 2 + 1);
        uint4 xa3 = __ldg(x8 + (i + 96) * 2),   xb3 = __ldg(x8 + (i + 96) * 2 + 1);
        acc += qw_dot16_i8_bf16u4(q0, xa0, xb0);
        acc += qw_dot16_i8_bf16u4(q1, xa1, xb1);
        acc += qw_dot16_i8_bf16u4(q2, xa2, xb2);
        acc += qw_dot16_i8_bf16u4(q3, xa3, xb3);
    }
    for (; i < k16; i += 32) {
        uint4 q0 = __ldcs(wr + i);
        acc += qw_dot16_i8_bf16u4(q0, __ldg(x8 + i * 2), __ldg(x8 + i * 2 + 1));
    }
    acc = warp_sum_f32(acc);
    if (lane == 0) {
        y_bf16[row] = qw_f32_to_bf16(acc * W_s[row]);
    }
}

/*
 * Fused 2-way or 4-way INT8 GEMV sharing compact BF16 smem-cached x[K] (4 KB at K=2048 -> 100%
 * 48-warp/SM occupancy at WARPS=8) with ROWS_PER_WARP=2 (2x weight MLP, 2x fewer smem & unpack ops).
 */
template <int WARPS, int N_MATS>
__global__ void gemv_multi_i8_smem_kernel(
    const int8_t * __restrict__ W0_q, const float * __restrict__ W0_s, uint16_t * __restrict__ y0, int M0,
    const int8_t * __restrict__ W1_q, const float * __restrict__ W1_s, uint16_t * __restrict__ y1, int M1,
    const int8_t * __restrict__ W2_q, const float * __restrict__ W2_s, uint16_t * __restrict__ y2, int M2,
    const int8_t * __restrict__ W3_q, const float * __restrict__ W3_s, uint16_t * __restrict__ y3, int M3,
    const uint16_t * __restrict__ x,
    int K
) {
    extern __shared__ uint4 s_x8[];
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int k8 = K >> 3;
    int k16 = K >> 4;

    const uint4 *x8 = (const uint4 *)x;
    for (int i = tid; i < k8; i += WARPS * 32) {
        s_x8[i] = x8[i];
    }
    __syncthreads();

    int g0 = (blockIdx.x * WARPS + warp_id) * 2;
    int M01 = M0 + M1;
    int M012 = M01 + (N_MATS > 2 ? M2 : 0);
    int M_tot = M012 + (N_MATS > 3 ? M3 : 0);
    if (g0 >= M_tot) return;

    const int8_t *Wq = NULL;
    const float *Ws = NULL;
    uint16_t *y = NULL;
    int row = 0;
    int m_rem = 0;

    if (g0 < M0) {
        Wq = W0_q; Ws = W0_s; y = y0; row = g0; m_rem = M0 - g0;
    } else if (g0 < M01) {
        Wq = W1_q; Ws = W1_s; y = y1; row = g0 - M0; m_rem = M01 - g0;
    } else if (N_MATS > 2 && g0 < M012) {
        Wq = W2_q; Ws = W2_s; y = y2; row = g0 - M01; m_rem = M012 - g0;
    } else {
        Wq = W3_q; Ws = W3_s; y = y3; row = g0 - M012; m_rem = M_tot - g0;
    }

    if (m_rem >= 2) {
        const uint4 *w0 = (const uint4 *)(Wq + (size_t)row * (size_t)K);
        const uint4 *w1 = (const uint4 *)(Wq + (size_t)(row + 1) * (size_t)K);
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (int i = lane; i < k16; i += 32) {
            uint4 q0 = __ldcs(w0 + i);
            uint4 q1 = __ldcs(w1 + i);
            uint4 xa = s_x8[i * 2];
            uint4 xb = s_x8[i * 2 + 1];
            acc0 += qw_dot16_i8_bf16u4(q0, xa, xb);
            acc1 += qw_dot16_i8_bf16u4(q1, xa, xb);
        }
        acc0 = warp_sum_f32(acc0);
        acc1 = warp_sum_f32(acc1);
        if (lane == 0) {
            y[row] = qw_f32_to_bf16(acc0 * Ws[row]);
            y[row + 1] = qw_f32_to_bf16(acc1 * Ws[row + 1]);
        }
    } else {
        for (int r = 0; r < 2; r++) {
            int g = g0 + r;
            if (g >= M_tot) break;
            if (g < M0) { Wq = W0_q; Ws = W0_s; y = y0; row = g; }
            else if (g < M01) { Wq = W1_q; Ws = W1_s; y = y1; row = g - M0; }
            else if (N_MATS > 2 && g < M012) { Wq = W2_q; Ws = W2_s; y = y2; row = g - M01; }
            else { Wq = W3_q; Ws = W3_s; y = y3; row = g - M012; }
            const uint4 *wr = (const uint4 *)(Wq + (size_t)row * (size_t)K);
            float acc = 0.0f;
            for (int i = lane; i < k16; i += 32) {
                acc += qw_dot16_i8_bf16u4(__ldcs(wr + i), s_x8[i * 2], s_x8[i * 2 + 1]);
            }
            acc = warp_sum_f32(acc);
            if (lane == 0) {
                y[row] = qw_f32_to_bf16(acc * Ws[row]);
            }
        }
    }
}

/*
 * Wave-balanced B=1 INT8 GEMV (K=4096, M=2048 -> 410 CTAs x 160t = exact 5 CTAs/SM!) + HC scatter-add.
 */
template <int WARPS>
__global__ void gemv_i8_l1_hc_scatter_kernel(
    const int8_t * __restrict__ W_q,
    const float * __restrict__ W_s,
    const uint16_t * __restrict__ x,
    const uint16_t * __restrict__ inject,
    uint16_t * __restrict__ res_hc,
    int M,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * WARPS + warp_id;
    if (row >= M) return;

    int k16 = K >> 4;
    const uint4 *wr = (const uint4 *)(W_q + (size_t)row * (size_t)K);
    const uint4 *x8 = (const uint4 *)x;

    float acc = 0.0f;
    int i = lane;
    for (; i + 96 < k16; i += 128) {
        uint4 q0 = __ldcs(wr + i);
        uint4 q1 = __ldcs(wr + i + 32);
        uint4 q2 = __ldcs(wr + i + 64);
        uint4 q3 = __ldcs(wr + i + 96);
        uint4 xa0 = __ldg(x8 + i * 2),          xb0 = __ldg(x8 + i * 2 + 1);
        uint4 xa1 = __ldg(x8 + (i + 32) * 2),   xb1 = __ldg(x8 + (i + 32) * 2 + 1);
        uint4 xa2 = __ldg(x8 + (i + 64) * 2),   xb2 = __ldg(x8 + (i + 64) * 2 + 1);
        uint4 xa3 = __ldg(x8 + (i + 96) * 2),   xb3 = __ldg(x8 + (i + 96) * 2 + 1);
        acc += qw_dot16_i8_bf16u4(q0, xa0, xb0);
        acc += qw_dot16_i8_bf16u4(q1, xa1, xb1);
        acc += qw_dot16_i8_bf16u4(q2, xa2, xb2);
        acc += qw_dot16_i8_bf16u4(q3, xa3, xb3);
    }
    for (; i < k16; i += 32) {
        uint4 q0 = __ldcs(wr + i);
        acc += qw_dot16_i8_bf16u4(q0, __ldg(x8 + i * 2), __ldg(x8 + i * 2 + 1));
    }
    acc = warp_sum_f32(acc);
    float b_val = 0.0f;
    if (lane == 0) {
        b_val = qw_bf16_to_f32(qw_f32_to_bf16(acc * W_s[row]));
    }
    b_val = __shfl_sync(0xFFFFFFFFu, b_val, 0);
    if (lane < 4) {
        int s = lane;
        float inj = qw_bf16_to_f32(inject[s]);
        size_t off = (size_t)s * 2048u + (size_t)row;
        float v = qw_bf16_to_f32(res_hc[off]);
        uint16_t prod = qw_f32_to_bf16(b_val * inj);
        res_hc[off] = qw_f32_to_bf16(v + qw_bf16_to_f32(prod));
    }
}

/*
 * Wave-balanced batched B=1..8 INT8 GEMV (M=2048, K=4096 -> 410 CTAs x 160t = exact 5 CTAs/SM!) + HC scatter-add:
 *   Single-unpack across all B tokens with 0-ULP (((d0+d1)+d2)+d3) accumulation order and zero branch_out traffic.
 */
template <int B>
__global__ void gemv_i8_hc_scatter_batch_kernel(
    const int8_t * __restrict__ W_q,
    const float * __restrict__ W_s,
    const uint16_t * __restrict__ X,
    const uint16_t * __restrict__ inject,
    uint16_t * __restrict__ res_hc,
    int M,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 5 + warp_id;
    if (row >= M) return;

    int k16 = K >> 4;
    const uint4 *wr = (const uint4 *)(W_q + (size_t)row * (size_t)K);
    float acc[B];
    #pragma unroll
    for (int b = 0; b < B; b++) acc[b] = 0.0f;

    for (int i = lane; i < k16; i += 32) {
        uint4 q4 = __ldcs(wr + i);
        float p[B];
        float w0, w1, w2, w3, w4, w5, w6, w7;
        qw_unpack4_i8(q4.x, w0, w1, w2, w3);
        qw_unpack4_i8(q4.y, w4, w5, w6, w7);
        #pragma unroll
        for (int b = 0; b < B; b++) {
            const uint4 *x8 = (const uint4 *)(X + (size_t)b * (size_t)K);
            uint4 xa = __ldg(x8 + i * 2);
            float d0 = qw_dot4_pre(w0, w1, w2, w3, qw_bf16_lo(xa.x), qw_bf16_hi(xa.x), qw_bf16_lo(xa.y), qw_bf16_hi(xa.y));
            float d1 = qw_dot4_pre(w4, w5, w6, w7, qw_bf16_lo(xa.z), qw_bf16_hi(xa.z), qw_bf16_lo(xa.w), qw_bf16_hi(xa.w));
            p[b] = d0 + d1;
        }
        qw_unpack4_i8(q4.z, w0, w1, w2, w3);
        qw_unpack4_i8(q4.w, w4, w5, w6, w7);
        #pragma unroll
        for (int b = 0; b < B; b++) {
            const uint4 *x8 = (const uint4 *)(X + (size_t)b * (size_t)K);
            uint4 xb = __ldg(x8 + i * 2 + 1);
            p[b] += qw_dot4_pre(w0, w1, w2, w3, qw_bf16_lo(xb.x), qw_bf16_hi(xb.x), qw_bf16_lo(xb.y), qw_bf16_hi(xb.y));
            p[b] += qw_dot4_pre(w4, w5, w6, w7, qw_bf16_lo(xb.z), qw_bf16_hi(xb.z), qw_bf16_lo(xb.w), qw_bf16_hi(xb.w));
            acc[b] += p[b];
        }
    }

    float sc = W_s[row];
    #pragma unroll
    for (int b = 0; b < B; b++) {
        float tot = warp_sum_f32(acc[b]);
        float b_val = 0.0f;
        if (lane == 0) {
            b_val = qw_bf16_to_f32(qw_f32_to_bf16(tot * sc));
        }
        b_val = __shfl_sync(0xFFFFFFFFu, b_val, 0);
        if (lane < 4) {
            int s = lane;
            float inj = qw_bf16_to_f32(inject[(size_t)b * 4u + (size_t)s]);
            size_t off = (size_t)b * 8192u + (size_t)s * 2048u + (size_t)row;
            float v = qw_bf16_to_f32(res_hc[off]);
            uint16_t prod = qw_f32_to_bf16(b_val * inj);
            res_hc[off] = qw_f32_to_bf16(v + qw_bf16_to_f32(prod));
        }
    }
}

/* ======================= C EXPORTS ======================= */

extern "C" cudaError_t qw_gemv_i8_naive(
    const int8_t *W_q, const float *W_scale, const uint16_t *x, uint16_t *y,
    int M, int K, cudaStream_t stream
) {
    int warps_per_block = 4;
    int blocks = (M + warps_per_block - 1) / warps_per_block;
    gemv_i8_naive_kernel<0><<<blocks, warps_per_block * 32, 0, stream>>>(W_q, W_scale, x, y, NULL, M, K);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gemv_i8_to_f32_naive(
    const int8_t *W_q, const float *W_scale, const uint16_t *x, float *y,
    int M, int K, cudaStream_t stream
) {
    int warps_per_block = 4;
    int blocks = (M + warps_per_block - 1) / warps_per_block;
    gemv_i8_naive_kernel<1><<<blocks, warps_per_block * 32, 0, stream>>>(W_q, W_scale, x, NULL, y, M, K);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gemm_i8_naive(
    const int8_t *W_q, const float *W_scale, const uint16_t *X, uint16_t *Y,
    int T, int M, int K, cudaStream_t stream
) {
    if (T == 1) {
        return qw_gemv_i8_naive(W_q, W_scale, X, Y, M, K, stream);
    }
    dim3 block(256);
    dim3 grid((M + 255) / 256, T);
    gemm_i8_naive_kernel<<<grid, block, 0, stream>>>(W_q, W_scale, X, Y, T, M, K);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gemv_i8_fast(
    const int8_t *W_q, const float *W_scale, const uint16_t *x, uint16_t *y,
    int M, int K, cudaStream_t stream
) {
    if ((K & 15) != 0 || (((uintptr_t)W_q & 15u) != 0u) || (((uintptr_t)x & 15u) != 0u)) {
        return qw_gemv_i8_naive(W_q, W_scale, x, y, M, K, stream);
    }
    if (K == 4096) {
        int blocks = (M + 4) / 5; /* M=2048 -> 410 = 5 * 82 SMs (100% SM wave balance, 25 warps/SM!) */
        gemv_i8_l1_kernel<5><<<blocks, 160, 0, stream>>>(W_q, W_scale, x, y, M, K);
        return cudaGetLastError();
    }
    if (K <= 4096) {
        size_t smem = (size_t)K * sizeof(float);
        if (M >= 4096) {
            int blocks = (M + 15) / 16;
            gemv_i8_smem_kernel<8, 2, 0><<<blocks, 256, smem, stream>>>(W_q, W_scale, x, y, NULL, M, K);
        } else {
            int blocks = (M + 3) / 4;
            gemv_i8_smem_kernel<4, 1, 0><<<blocks, 128, smem, stream>>>(W_q, W_scale, x, y, NULL, M, K);
        }
        return cudaGetLastError();
    }
    return qw_gemv_i8_naive(W_q, W_scale, x, y, M, K, stream);
}

extern "C" cudaError_t qw_gemv_i8_to_f32_fast(
    const int8_t *W_q, const float *W_scale, const uint16_t *x, float *y,
    int M, int K, cudaStream_t stream
) {
    if ((K & 15) != 0 || K > 4096 || (((uintptr_t)W_q & 15u) != 0u) || (((uintptr_t)x & 15u) != 0u)) {
        return qw_gemv_i8_to_f32_naive(W_q, W_scale, x, y, M, K, stream);
    }
    size_t smem = (size_t)K * sizeof(float);
    int blocks = (M + 15) / 16;
    gemv_i8_smem_kernel<8, 2, 1><<<blocks, 256, smem, stream>>>(W_q, W_scale, x, NULL, y, M, K);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gemv2_i8_fast(
    const int8_t *W0_q, const float *W0_s, uint16_t *y0, int M0,
    const int8_t *W1_q, const float *W1_s, uint16_t *y1, int M1,
    const uint16_t *x, int K, cudaStream_t stream
) {
    if ((K & 15) != 0 || K > 4096 || (((uintptr_t)x & 15u) != 0u) ||
        (((uintptr_t)W0_q & 15u) != 0u) || (((uintptr_t)W1_q & 15u) != 0u)) {
        cudaError_t e = qw_gemv_i8_naive(W0_q, W0_s, x, y0, M0, K, stream);
        if (e != cudaSuccess) return e;
        return qw_gemv_i8_naive(W1_q, W1_s, x, y1, M1, K, stream);
    }
    int tot = M0 + M1;
    int blocks = (tot + 15) / 16;
    size_t smem = (size_t)K * sizeof(uint16_t);
    gemv_multi_i8_smem_kernel<8, 2><<<blocks, 256, smem, stream>>>(
        W0_q, W0_s, y0, M0, W1_q, W1_s, y1, M1, NULL, NULL, NULL, 0, NULL, NULL, NULL, 0, x, K);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gemv4_i8_fast(
    const int8_t *W0_q, const float *W0_s, uint16_t *y0, int M0,
    const int8_t *W1_q, const float *W1_s, uint16_t *y1, int M1,
    const int8_t *W2_q, const float *W2_s, uint16_t *y2, int M2,
    const int8_t *W3_q, const float *W3_s, uint16_t *y3, int M3,
    const uint16_t *x, int K, cudaStream_t stream
) {
    if ((K & 15) != 0 || K > 4096 || (((uintptr_t)x & 15u) != 0u) ||
        (((uintptr_t)W0_q & 15u) != 0u) || (((uintptr_t)W1_q & 15u) != 0u) ||
        (((uintptr_t)W2_q & 15u) != 0u) || (((uintptr_t)W3_q & 15u) != 0u)) {
        cudaError_t e = qw_gemv_i8_naive(W0_q, W0_s, x, y0, M0, K, stream);
        if (e != cudaSuccess) return e;
        e = qw_gemv_i8_naive(W1_q, W1_s, x, y1, M1, K, stream);
        if (e != cudaSuccess) return e;
        e = qw_gemv_i8_naive(W2_q, W2_s, x, y2, M2, K, stream);
        if (e != cudaSuccess) return e;
        return qw_gemv_i8_naive(W3_q, W3_s, x, y3, M3, K, stream);
    }
    int tot = M0 + M1 + M2 + M3;
    int blocks = (tot + 15) / 16;
    size_t smem = (size_t)K * sizeof(uint16_t);
    gemv_multi_i8_smem_kernel<8, 4><<<blocks, 256, smem, stream>>>(
        W0_q, W0_s, y0, M0, W1_q, W1_s, y1, M1, W2_q, W2_s, y2, M2, W3_q, W3_s, y3, M3, x, K);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gemv_i8_hc_scatter_fast(
    const int8_t *W_q, const float *W_scale, const uint16_t *x,
    const uint16_t *inject, uint16_t *res_hc,
    int M, int K, cudaStream_t stream
) {
    if (M <= 0 || K <= 0 || (K & 15) != 0 || !W_q || !W_scale || !x || !inject || !res_hc) {
        return cudaErrorInvalidValue;
    }
    int blocks = (M + 4) / 5; /* M=2048 -> 410 = 5 * 82 SMs (100% wave balance) */
    gemv_i8_l1_hc_scatter_kernel<5><<<blocks, 160, 0, stream>>>(W_q, W_scale, x, inject, res_hc, M, K);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gemv_i8_hc_scatter_batch_fast(
    const int8_t *W_q, const float *W_scale, const uint16_t *X,
    const uint16_t *inject, uint16_t *res_hc,
    int B, int M, int K, cudaStream_t stream
) {
    if (B <= 0 || B > 8 || M <= 0 || K <= 0 || (K & 15) != 0 ||
        !W_q || !W_scale || !X || !inject || !res_hc) {
        return cudaErrorInvalidValue;
    }
    if (B == 1) {
        return qw_gemv_i8_hc_scatter_fast(W_q, W_scale, X, inject, res_hc, M, K, stream);
    }
    int blocks = (M + 4) / 5;
    switch (B) {
        case 2: gemv_i8_hc_scatter_batch_kernel<2><<<blocks, 160, 0, stream>>>(W_q, W_scale, X, inject, res_hc, M, K); break;
        case 3: gemv_i8_hc_scatter_batch_kernel<3><<<blocks, 160, 0, stream>>>(W_q, W_scale, X, inject, res_hc, M, K); break;
        case 4: gemv_i8_hc_scatter_batch_kernel<4><<<blocks, 160, 0, stream>>>(W_q, W_scale, X, inject, res_hc, M, K); break;
        case 5: gemv_i8_hc_scatter_batch_kernel<5><<<blocks, 160, 0, stream>>>(W_q, W_scale, X, inject, res_hc, M, K); break;
        case 6: gemv_i8_hc_scatter_batch_kernel<6><<<blocks, 160, 0, stream>>>(W_q, W_scale, X, inject, res_hc, M, K); break;
        case 7: gemv_i8_hc_scatter_batch_kernel<7><<<blocks, 160, 0, stream>>>(W_q, W_scale, X, inject, res_hc, M, K); break;
        case 8: gemv_i8_hc_scatter_batch_kernel<8><<<blocks, 160, 0, stream>>>(W_q, W_scale, X, inject, res_hc, M, K); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
