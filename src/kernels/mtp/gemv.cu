#include "mtp_internal.cuh"

/* ======================= 1. BIT-EXACT SMALL-BATCH INT8 GEMV ======================= */

/*
 * High-throughput wave-exact persistent smem-cached batched INT8 GEMV:
 *   Stages X[B, K] as BF16 uint4 in smem (4 KB * B) with WARPS=8, ROWS_PER_WARP=2.
 *   B=1..4: __launch_bounds__(256, 4) -> <=64 regs (4-6 CTAs/SM = 32-48 warps/SM), persistent rp_start..rp_end.
 *   B=5..8: 192 threads/CTA (6 warps x 2 rows/warp), __launch_bounds__(192, 3) -> 3 CTAs/SM, 0 spills!
 */
template <int B, int OUT_F32>
__global__ void __launch_bounds__(256, 4) gemv_i8_batch_smem_kernel(
    const int8_t * __restrict__ W_q,
    const float * __restrict__ W_s,
    const uint16_t * __restrict__ X,
    uint16_t * __restrict__ Y_bf16,
    float * __restrict__ Y_f32,
    int M,
    int K
) {
    extern __shared__ uint4 s_x8[];
    int tid = threadIdx.x; /* 0..255 */
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int k8 = K >> 3;
    int k16 = K >> 4;
    int bk8 = B * k8;

    const uint4 *xg = (const uint4 *)X;
    for (int i = tid; i < bk8; i += 256) {
        s_x8[i] = xg[i];
    }
    __syncthreads();

    size_t total_pairs = ((size_t)M + 1u) >> 1;
    size_t rp_start = ((size_t)blockIdx.x * total_pairs) / (size_t)gridDim.x;
    size_t rp_end = ((size_t)(blockIdx.x + 1) * total_pairs) / (size_t)gridDim.x;

    for (size_t rp = rp_start + (size_t)warp_id; rp < rp_end; rp += 8u) {
        int row0 = (int)(rp << 1);
        if (row0 + 1 < M) {
            const uint4 *w0 = (const uint4 *)(W_q + (size_t)row0 * (size_t)K);
            const uint4 *w1 = (const uint4 *)(W_q + (size_t)(row0 + 1) * (size_t)K);
            float acc0[B], acc1[B];
            #pragma unroll
            for (int b = 0; b < B; b++) { acc0[b] = 0.0f; acc1[b] = 0.0f; }

            for (int i = lane; i < k16; i += 32) {
                uint4 q0 = __ldcs(w0 + i);
                uint4 q1 = __ldcs(w1 + i);
                mtp_dot16_i8_bf16smem_pair<B>(q0, q1, s_x8, k8, i, acc0, acc1);
            }

            float sc0 = W_s[row0];
            float sc1 = W_s[row0 + 1];
            #pragma unroll
            for (int b = 0; b < B; b++) {
                float t0 = warp_sum_f32(acc0[b]);
                float t1 = warp_sum_f32(acc1[b]);
                if (lane == 0) {
                    float v0 = t0 * sc0;
                    float v1 = t1 * sc1;
                    size_t base = (size_t)b * (size_t)M + (size_t)row0;
                    if (OUT_F32) { Y_f32[base] = v0; Y_f32[base + 1] = v1; }
                    else { Y_bf16[base] = qw_f32_to_bf16(v0); Y_bf16[base + 1] = qw_f32_to_bf16(v1); }
                }
            }
        } else {
            const uint4 *wr = (const uint4 *)(W_q + (size_t)row0 * (size_t)K);
            float acc[B];
            #pragma unroll
            for (int b = 0; b < B; b++) acc[b] = 0.0f;
            for (int i = lane; i < k16; i += 32) {
                uint4 q4 = __ldcs(wr + i);
                mtp_dot16_i8_bf16smem_single<B>(q4, s_x8, k8, i, acc);
            }
            float sc = W_s[row0];
            #pragma unroll
            for (int b = 0; b < B; b++) {
                float tot = warp_sum_f32(acc[b]);
                if (lane == 0) {
                    float v = tot * sc;
                    if (OUT_F32) Y_f32[(size_t)b * (size_t)M + (size_t)row0] = v;
                    else Y_bf16[(size_t)b * (size_t)M + (size_t)row0] = qw_f32_to_bf16(v);
                }
            }
        }
    }
}

/*
 * 0-ULP bit-exact persistent smem-cached batched INT8 GEMV for B=5..8:
 *   192 threads/CTA (6 warps x 2 rows/warp, __launch_bounds__(192, 3) -> 3 CTAs/SM, 0 spills!).
 */
template <int B, int OUT_F32>
__global__ void __launch_bounds__(192, 3) gemv_i8_batch_smem_large_kernel(
    const int8_t * __restrict__ W_q,
    const float * __restrict__ W_s,
    const uint16_t * __restrict__ X,
    uint16_t * __restrict__ Y_bf16,
    float * __restrict__ Y_f32,
    int M,
    int K
) {
    extern __shared__ uint4 s_x8[];
    int tid = threadIdx.x; /* 0..191 */
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int k8 = K >> 3;
    int k16 = K >> 4;
    int bk8 = B * k8;

    const uint4 *xg = (const uint4 *)X;
    for (int i = tid; i < bk8; i += 192) {
        s_x8[i] = xg[i];
    }
    __syncthreads();

    size_t total_pairs = ((size_t)M + 1u) >> 1;
    size_t rp_start = ((size_t)blockIdx.x * total_pairs) / (size_t)gridDim.x;
    size_t rp_end = ((size_t)(blockIdx.x + 1) * total_pairs) / (size_t)gridDim.x;

    for (size_t rp = rp_start + (size_t)warp_id; rp < rp_end; rp += 6u) {
        int row0 = (int)(rp << 1);
        if (row0 + 1 < M) {
            const uint4 *w0 = (const uint4 *)(W_q + (size_t)row0 * (size_t)K);
            const uint4 *w1 = (const uint4 *)(W_q + (size_t)(row0 + 1) * (size_t)K);
            float acc0[B], acc1[B];
            #pragma unroll
            for (int b = 0; b < B; b++) { acc0[b] = 0.0f; acc1[b] = 0.0f; }

            for (int i = lane; i < k16; i += 32) {
                uint4 q0 = __ldcs(w0 + i);
                uint4 q1 = __ldcs(w1 + i);
                mtp_dot16_i8_bf16smem_pair<B>(q0, q1, s_x8, k8, i, acc0, acc1);
            }

            float sc0 = W_s[row0];
            float sc1 = W_s[row0 + 1];
            #pragma unroll
            for (int b = 0; b < B; b++) {
                float t0 = warp_sum_f32(acc0[b]);
                float t1 = warp_sum_f32(acc1[b]);
                if (lane == 0) {
                    float v0 = t0 * sc0;
                    float v1 = t1 * sc1;
                    size_t base = (size_t)b * (size_t)M + (size_t)row0;
                    if (OUT_F32) { Y_f32[base] = v0; Y_f32[base + 1] = v1; }
                    else { Y_bf16[base] = qw_f32_to_bf16(v0); Y_bf16[base + 1] = qw_f32_to_bf16(v1); }
                }
            }
        } else {
            const uint4 *wr = (const uint4 *)(W_q + (size_t)row0 * (size_t)K);
            float acc[B];
            #pragma unroll
            for (int b = 0; b < B; b++) acc[b] = 0.0f;
            for (int i = lane; i < k16; i += 32) {
                uint4 q4 = __ldcs(wr + i);
                mtp_dot16_i8_bf16smem_single<B>(q4, s_x8, k8, i, acc);
            }
            float sc = W_s[row0];
            #pragma unroll
            for (int b = 0; b < B; b++) {
                float tot = warp_sum_f32(acc[b]);
                if (lane == 0) {
                    float v = tot * sc;
                    if (OUT_F32) Y_f32[(size_t)b * (size_t)M + (size_t)row0] = v;
                    else Y_bf16[(size_t)b * (size_t)M + (size_t)row0] = qw_f32_to_bf16(v);
                }
            }
        }
    }
}

/* Wave-balanced zero-smem L1-cached batched INT8 GEMV for M=2048 (out_proj / o_proj / fc_embed):
 * 5 warps/CTA (160t -> 410 CTAs = exact 5 CTAs/SM = 25 warps/SM, 0% wave tail!), 1 row/warp + 2x prefetch! */
template <int B, int OUT_F32>
__global__ void gemv_i8_batch_kernel(
    const int8_t * __restrict__ W_q,
    const float * __restrict__ W_s,
    const uint16_t * __restrict__ X,
    uint16_t * __restrict__ Y_bf16,
    float * __restrict__ Y_f32,
    int M,
    int K
) {
    int warp_id = threadIdx.x >> 5; /* 0..4 */
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 5 + warp_id;
    if (row >= M) return;

    int k16 = K >> 4;
    const uint4 *wr = (const uint4 *)(W_q + (size_t)row * (size_t)K);
    float acc[B];
    #pragma unroll
    for (int b = 0; b < B; b++) acc[b] = 0.0f;

    int i = lane;
    for (; i + 32 < k16; i += 64) {
        uint4 q0 = __ldcs(wr + i);
        uint4 q1 = __ldcs(wr + i + 32);
        mtp_dot16_i8_bf16ldg_single<B>(q0, X, K, i, acc);
        mtp_dot16_i8_bf16ldg_single<B>(q1, X, K, i + 32, acc);
    }
    if (i < k16) {
        uint4 q0 = __ldcs(wr + i);
        mtp_dot16_i8_bf16ldg_single<B>(q0, X, K, i, acc);
    }

    float sc = W_s[row];
    #pragma unroll
    for (int b = 0; b < B; b++) {
        float tot = warp_sum_f32(acc[b]);
        if (lane == 0) {
            float v = tot * sc;
            if (OUT_F32) Y_f32[(size_t)b * (size_t)M + (size_t)row] = v;
            else Y_bf16[(size_t)b * (size_t)M + (size_t)row] = qw_f32_to_bf16(v);
        }
    }
}

/* Wave-balanced single-unpack L1-cached batched INT8 GEMV for B in 5..8 (160t -> 410 CTAs = 25 warps/SM, 0 spills). */
template <int B, int OUT_F32>
__global__ void gemv_i8_batch_large_kernel(
    const int8_t * __restrict__ W_q,
    const float * __restrict__ W_s,
    const uint16_t * __restrict__ X,
    uint16_t * __restrict__ Y_bf16,
    float * __restrict__ Y_f32,
    int M,
    int K
) {
    int warp_id = threadIdx.x >> 5; /* 0..4 */
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 5 + warp_id;
    if (row >= M) return;

    int k16 = K >> 4;
    const uint4 *wr = (const uint4 *)(W_q + (size_t)row * (size_t)K);
    float acc[B];
    #pragma unroll
    for (int b = 0; b < B; b++) acc[b] = 0.0f;

    for (int i = lane; i < k16; i += 32) {
        uint4 q0 = __ldcs(wr + i);
        mtp_dot16_i8_bf16ldg_single<B>(q0, X, K, i, acc);
    }

    float sc = W_s[row];
    #pragma unroll
    for (int b = 0; b < B; b++) {
        float tot = warp_sum_f32(acc[b]);
        if (lane == 0) {
            float v = tot * sc;
            if (OUT_F32) Y_f32[(size_t)b * (size_t)M + (size_t)row] = v;
            else Y_bf16[(size_t)b * (size_t)M + (size_t)row] = qw_f32_to_bf16(v);
        }
    }
}

/* Wave-exact persistent smem-cached fused 4-matrix batched INT8 GEMV (B=1..4: <=64 regs -> 4 CTAs/SM = 32 warps/SM!). */
template <int B>
__global__ void __launch_bounds__(256, 4) gemv4_i8_batch_smem_kernel(
    const int8_t * __restrict__ W0_q, const float * __restrict__ W0_s, uint16_t * __restrict__ Y0, int M0,
    const int8_t * __restrict__ W1_q, const float * __restrict__ W1_s, uint16_t * __restrict__ Y1, int M1,
    const int8_t * __restrict__ W2_q, const float * __restrict__ W2_s, uint16_t * __restrict__ Y2, int M2,
    const int8_t * __restrict__ W3_q, const float * __restrict__ W3_s, uint16_t * __restrict__ Y3, int M3,
    const uint16_t * __restrict__ X,
    int K
) {
    extern __shared__ uint4 s_x8[];
    int tid = threadIdx.x; /* 0..255 */
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int k8 = K >> 3;
    int k16 = K >> 4;
    int bk8 = B * k8;

    const uint4 *xg = (const uint4 *)X;
    for (int i = tid; i < bk8; i += 256) {
        s_x8[i] = xg[i];
    }
    __syncthreads();

    int M01 = M0 + M1;
    int M012 = M01 + M2;
    int M_tot = M012 + M3;
    size_t total_pairs = ((size_t)M_tot + 1u) >> 1;
    size_t rp_start = ((size_t)blockIdx.x * total_pairs) / (size_t)gridDim.x;
    size_t rp_end = ((size_t)(blockIdx.x + 1) * total_pairs) / (size_t)gridDim.x;

    for (size_t rp = rp_start + (size_t)warp_id; rp < rp_end; rp += 8u) {
        int g0 = (int)(rp << 1);
        int g1 = g0 + 1;
        const int8_t *Wq0;
        int row0;
        if (g0 < M0) { Wq0 = W0_q; row0 = g0; }
        else if (g0 < M01) { Wq0 = W1_q; row0 = g0 - M0; }
        else if (g0 < M012) { Wq0 = W2_q; row0 = g0 - M01; }
        else { Wq0 = W3_q; row0 = g0 - M012; }

        if (g1 < M_tot) {
            const int8_t *Wq1;
            int row1;
            if (g1 < M0) { Wq1 = W0_q; row1 = g1; }
            else if (g1 < M01) { Wq1 = W1_q; row1 = g1 - M0; }
            else if (g1 < M012) { Wq1 = W2_q; row1 = g1 - M01; }
            else { Wq1 = W3_q; row1 = g1 - M012; }

            const uint4 *w0 = (const uint4 *)(Wq0 + (size_t)row0 * (size_t)K);
            const uint4 *w1 = (const uint4 *)(Wq1 + (size_t)row1 * (size_t)K);
            float acc0[B], acc1[B];
            #pragma unroll
            for (int b = 0; b < B; b++) { acc0[b] = 0.0f; acc1[b] = 0.0f; }

            for (int i = lane; i < k16; i += 32) {
                uint4 q0 = __ldcs(w0 + i);
                uint4 q1 = __ldcs(w1 + i);
                mtp_dot16_i8_bf16smem_pair<B>(q0, q1, s_x8, k8, i, acc0, acc1);
            }

            /* Resolve scales & outputs AFTER K-loop -> drops B=4 from 72 -> <=64 regs (4 CTAs/SM = 32 warps/SM!). */
            const float *Ws0, *Ws1;
            uint16_t *Y0p, *Y1p;
            int M_loc0, M_loc1;
            if (g0 < M0) { Ws0 = W0_s; Y0p = Y0; M_loc0 = M0; row0 = g0; }
            else if (g0 < M01) { Ws0 = W1_s; Y0p = Y1; M_loc0 = M1; row0 = g0 - M0; }
            else if (g0 < M012) { Ws0 = W2_s; Y0p = Y2; M_loc0 = M2; row0 = g0 - M01; }
            else { Ws0 = W3_s; Y0p = Y3; M_loc0 = M3; row0 = g0 - M012; }

            if (g1 < M0) { Ws1 = W0_s; Y1p = Y0; M_loc1 = M0; row1 = g1; }
            else if (g1 < M01) { Ws1 = W1_s; Y1p = Y1; M_loc1 = M1; row1 = g1 - M0; }
            else if (g1 < M012) { Ws1 = W2_s; Y1p = Y2; M_loc1 = M2; row1 = g1 - M01; }
            else { Ws1 = W3_s; Y1p = Y3; M_loc1 = M3; row1 = g1 - M012; }

            float sc0 = Ws0[row0];
            float sc1 = Ws1[row1];
            #pragma unroll
            for (int b = 0; b < B; b++) {
                float t0 = warp_sum_f32(acc0[b]);
                float t1 = warp_sum_f32(acc1[b]);
                if (lane == 0) {
                    Y0p[(size_t)b * (size_t)M_loc0 + (size_t)row0] = qw_f32_to_bf16(t0 * sc0);
                    Y1p[(size_t)b * (size_t)M_loc1 + (size_t)row1] = qw_f32_to_bf16(t1 * sc1);
                }
            }
        } else {
            const uint4 *wr = (const uint4 *)(Wq0 + (size_t)row0 * (size_t)K);
            float acc[B];
            #pragma unroll
            for (int b = 0; b < B; b++) acc[b] = 0.0f;
            for (int i = lane; i < k16; i += 32) {
                uint4 q4 = __ldcs(wr + i);
                mtp_dot16_i8_bf16smem_single<B>(q4, s_x8, k8, i, acc);
            }
            const float *Ws0;
            uint16_t *Y0p;
            int M_loc0;
            if (g0 < M0) { Ws0 = W0_s; Y0p = Y0; M_loc0 = M0; row0 = g0; }
            else if (g0 < M01) { Ws0 = W1_s; Y0p = Y1; M_loc0 = M1; row0 = g0 - M0; }
            else if (g0 < M012) { Ws0 = W2_s; Y0p = Y2; M_loc0 = M2; row0 = g0 - M01; }
            else { Ws0 = W3_s; Y0p = Y3; M_loc0 = M3; row0 = g0 - M012; }

            float sc = Ws0[row0];
            #pragma unroll
            for (int b = 0; b < B; b++) {
                float tot = warp_sum_f32(acc[b]);
                if (lane == 0) {
                    Y0p[(size_t)b * (size_t)M_loc0 + (size_t)row0] = qw_f32_to_bf16(tot * sc);
                }
            }
        }
    }
}

/* 0-ULP bit-exact persistent smem-cached fused 4-matrix batched INT8 GEMV for B=5..8 (192t, 3 CTAs/SM, 0 spills!). */
template <int B>
__global__ void __launch_bounds__(192, 3) gemv4_i8_batch_smem_large_kernel(
    const int8_t * __restrict__ W0_q, const float * __restrict__ W0_s, uint16_t * __restrict__ Y0, int M0,
    const int8_t * __restrict__ W1_q, const float * __restrict__ W1_s, uint16_t * __restrict__ Y1, int M1,
    const int8_t * __restrict__ W2_q, const float * __restrict__ W2_s, uint16_t * __restrict__ Y2, int M2,
    const int8_t * __restrict__ W3_q, const float * __restrict__ W3_s, uint16_t * __restrict__ Y3, int M3,
    const uint16_t * __restrict__ X,
    int K
) {
    extern __shared__ uint4 s_x8[];
    int tid = threadIdx.x; /* 0..191 */
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int k8 = K >> 3;
    int k16 = K >> 4;
    int bk8 = B * k8;

    const uint4 *xg = (const uint4 *)X;
    for (int i = tid; i < bk8; i += 192) {
        s_x8[i] = xg[i];
    }
    __syncthreads();

    int M01 = M0 + M1;
    int M012 = M01 + M2;
    int M_tot = M012 + M3;
    size_t total_pairs = ((size_t)M_tot + 1u) >> 1;
    size_t rp_start = ((size_t)blockIdx.x * total_pairs) / (size_t)gridDim.x;
    size_t rp_end = ((size_t)(blockIdx.x + 1) * total_pairs) / (size_t)gridDim.x;

    for (size_t rp = rp_start + (size_t)warp_id; rp < rp_end; rp += 6u) {
        int g0 = (int)(rp << 1);
        int g1 = g0 + 1;
        const int8_t *Wq0;
        int row0;
        if (g0 < M0) { Wq0 = W0_q; row0 = g0; }
        else if (g0 < M01) { Wq0 = W1_q; row0 = g0 - M0; }
        else if (g0 < M012) { Wq0 = W2_q; row0 = g0 - M01; }
        else { Wq0 = W3_q; row0 = g0 - M012; }

        if (g1 < M_tot) {
            const int8_t *Wq1;
            int row1;
            if (g1 < M0) { Wq1 = W0_q; row1 = g1; }
            else if (g1 < M01) { Wq1 = W1_q; row1 = g1 - M0; }
            else if (g1 < M012) { Wq1 = W2_q; row1 = g1 - M01; }
            else { Wq1 = W3_q; row1 = g1 - M012; }

            const uint4 *w0 = (const uint4 *)(Wq0 + (size_t)row0 * (size_t)K);
            const uint4 *w1 = (const uint4 *)(Wq1 + (size_t)row1 * (size_t)K);
            float acc0[B], acc1[B];
            #pragma unroll
            for (int b = 0; b < B; b++) { acc0[b] = 0.0f; acc1[b] = 0.0f; }

            for (int i = lane; i < k16; i += 32) {
                uint4 q0 = __ldcs(w0 + i);
                uint4 q1 = __ldcs(w1 + i);
                mtp_dot16_i8_bf16smem_pair<B>(q0, q1, s_x8, k8, i, acc0, acc1);
            }

            const float *Ws0, *Ws1;
            uint16_t *Y0p, *Y1p;
            int M_loc0, M_loc1;
            if (g0 < M0) { Ws0 = W0_s; Y0p = Y0; M_loc0 = M0; row0 = g0; }
            else if (g0 < M01) { Ws0 = W1_s; Y0p = Y1; M_loc0 = M1; row0 = g0 - M0; }
            else if (g0 < M012) { Ws0 = W2_s; Y0p = Y2; M_loc0 = M2; row0 = g0 - M01; }
            else { Ws0 = W3_s; Y0p = Y3; M_loc0 = M3; row0 = g0 - M012; }

            if (g1 < M0) { Ws1 = W0_s; Y1p = Y0; M_loc1 = M0; row1 = g1; }
            else if (g1 < M01) { Ws1 = W1_s; Y1p = Y1; M_loc1 = M1; row1 = g1 - M0; }
            else if (g1 < M012) { Ws1 = W2_s; Y1p = Y2; M_loc1 = M2; row1 = g1 - M01; }
            else { Ws1 = W3_s; Y1p = Y3; M_loc1 = M3; row1 = g1 - M012; }

            float sc0 = Ws0[row0];
            float sc1 = Ws1[row1];
            #pragma unroll
            for (int b = 0; b < B; b++) {
                float t0 = warp_sum_f32(acc0[b]);
                float t1 = warp_sum_f32(acc1[b]);
                if (lane == 0) {
                    Y0p[(size_t)b * (size_t)M_loc0 + (size_t)row0] = qw_f32_to_bf16(t0 * sc0);
                    Y1p[(size_t)b * (size_t)M_loc1 + (size_t)row1] = qw_f32_to_bf16(t1 * sc1);
                }
            }
        } else {
            const uint4 *wr = (const uint4 *)(Wq0 + (size_t)row0 * (size_t)K);
            float acc[B];
            #pragma unroll
            for (int b = 0; b < B; b++) acc[b] = 0.0f;
            for (int i = lane; i < k16; i += 32) {
                uint4 q4 = __ldcs(wr + i);
                mtp_dot16_i8_bf16smem_single<B>(q4, s_x8, k8, i, acc);
            }
            const float *Ws0;
            uint16_t *Y0p;
            int M_loc0;
            if (g0 < M0) { Ws0 = W0_s; Y0p = Y0; M_loc0 = M0; row0 = g0; }
            else if (g0 < M01) { Ws0 = W1_s; Y0p = Y1; M_loc0 = M1; row0 = g0 - M0; }
            else if (g0 < M012) { Ws0 = W2_s; Y0p = Y2; M_loc0 = M2; row0 = g0 - M01; }
            else { Ws0 = W3_s; Y0p = Y3; M_loc0 = M3; row0 = g0 - M012; }

            float sc = Ws0[row0];
            #pragma unroll
            for (int b = 0; b < B; b++) {
                float tot = warp_sum_f32(acc[b]);
                if (lane == 0) {
                    Y0p[(size_t)b * (size_t)M_loc0 + (size_t)row0] = qw_f32_to_bf16(tot * sc);
                }
            }
        }
    }
}

/* Zero-smem L1-cached fused 4-matrix batched INT8 GEMV fallback (K > 2048 or unaligned, single unpack). */
template <int B>
__global__ void gemv4_i8_batch_kernel(
    const int8_t * __restrict__ W0_q, const float * __restrict__ W0_s, uint16_t * __restrict__ Y0, int M0,
    const int8_t * __restrict__ W1_q, const float * __restrict__ W1_s, uint16_t * __restrict__ Y1, int M1,
    const int8_t * __restrict__ W2_q, const float * __restrict__ W2_s, uint16_t * __restrict__ Y2, int M2,
    const int8_t * __restrict__ W3_q, const float * __restrict__ W3_s, uint16_t * __restrict__ Y3, int M3,
    const uint16_t * __restrict__ X,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = blockIdx.x * 4 + warp_id;
    int M01 = M0 + M1;
    int M012 = M01 + M2;
    int M_tot = M012 + M3;
    if (g >= M_tot) return;

    const int8_t *Wq;
    const float *Ws;
    uint16_t *Y;
    int M_loc;
    int row;
    if (g < M0) {
        Wq = W0_q; Ws = W0_s; Y = Y0; M_loc = M0; row = g;
    } else if (g < M01) {
        Wq = W1_q; Ws = W1_s; Y = Y1; M_loc = M1; row = g - M0;
    } else if (g < M012) {
        Wq = W2_q; Ws = W2_s; Y = Y2; M_loc = M2; row = g - M01;
    } else {
        Wq = W3_q; Ws = W3_s; Y = Y3; M_loc = M3; row = g - M012;
    }

    int k16 = K >> 4;
    const uint4 *wr = (const uint4 *)(Wq + (size_t)row * (size_t)K);
    float acc[B];
    #pragma unroll
    for (int b = 0; b < B; b++) acc[b] = 0.0f;

    for (int i = lane; i < k16; i += 32) {
        uint4 q4 = __ldcs(wr + i);
        mtp_dot16_i8_bf16ldg_single<B>(q4, X, K, i, acc);
    }

    float sc = Ws[row];
    #pragma unroll
    for (int b = 0; b < B; b++) {
        float tot = warp_sum_f32(acc[b]);
        if (lane == 0) {
            Y[(size_t)b * (size_t)M_loc + (size_t)row] = qw_f32_to_bf16(tot * sc);
        }
    }
}

static void mtp_gemv_configure_smem_carveout_once(void) {
    static int configured = 0;
    if (configured) return;
    configured = 1;
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    (void)cudaThreadExchangeStreamCaptureMode(&mode);
    /* 100 KB smem carveout on sm_86 for high-occupancy batched GEMV kernels. */
    cudaFuncSetAttribute(gemv_i8_batch_smem_kernel<3, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_i8_batch_smem_kernel<4, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_i8_batch_smem_kernel<3, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_i8_batch_smem_kernel<4, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv4_i8_batch_smem_kernel<3>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv4_i8_batch_smem_kernel<4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);

    cudaFuncSetAttribute(gemv_i8_batch_smem_large_kernel<5, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_i8_batch_smem_large_kernel<6, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_i8_batch_smem_large_kernel<7, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_i8_batch_smem_large_kernel<8, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_i8_batch_smem_large_kernel<5, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_i8_batch_smem_large_kernel<6, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_i8_batch_smem_large_kernel<7, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_i8_batch_smem_large_kernel<8, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv4_i8_batch_smem_large_kernel<5>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv4_i8_batch_smem_large_kernel<6>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv4_i8_batch_smem_large_kernel<7>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv4_i8_batch_smem_large_kernel<8>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaThreadExchangeStreamCaptureMode(&mode);
}

extern "C" cudaError_t qw_gemv_i8_batch_fast(
    const int8_t *W_q, const float *W_s, const uint16_t *X, uint16_t *Y_bf16,
    int B, int M, int K, cudaStream_t stream
) {
    if (B <= 0 || B > QW_MTP_MAX_VERIFY || M <= 0 || K <= 0 || (K & 15) != 0) return cudaErrorInvalidValue;
    if (M >= 4096 && K <= 2048 && (((uintptr_t)W_q & 15u) == 0u) && (((uintptr_t)X & 15u) == 0u)) {
        int blocks = (B <= 4) ? ((M + 15) / 16) : ((M + 11) / 12);
        if (M < 32768) {
            int max_b = (B <= 4) ? 328 : 246;
            if (blocks > max_b) blocks = max_b;
        }
        size_t smem = (size_t)B * (size_t)K * sizeof(uint16_t);
        if (B >= 3) mtp_gemv_configure_smem_carveout_once();
        switch (B) {
            case 1: gemv_i8_batch_smem_kernel<1, 0><<<blocks, 256, smem, stream>>>(W_q, W_s, X, Y_bf16, NULL, M, K); break;
            case 2: gemv_i8_batch_smem_kernel<2, 0><<<blocks, 256, smem, stream>>>(W_q, W_s, X, Y_bf16, NULL, M, K); break;
            case 3: gemv_i8_batch_smem_kernel<3, 0><<<blocks, 256, smem, stream>>>(W_q, W_s, X, Y_bf16, NULL, M, K); break;
            case 4: gemv_i8_batch_smem_kernel<4, 0><<<blocks, 256, smem, stream>>>(W_q, W_s, X, Y_bf16, NULL, M, K); break;
            case 5: gemv_i8_batch_smem_large_kernel<5, 0><<<blocks, 192, smem, stream>>>(W_q, W_s, X, Y_bf16, NULL, M, K); break;
            case 6: gemv_i8_batch_smem_large_kernel<6, 0><<<blocks, 192, smem, stream>>>(W_q, W_s, X, Y_bf16, NULL, M, K); break;
            case 7: gemv_i8_batch_smem_large_kernel<7, 0><<<blocks, 192, smem, stream>>>(W_q, W_s, X, Y_bf16, NULL, M, K); break;
            case 8: gemv_i8_batch_smem_large_kernel<8, 0><<<blocks, 192, smem, stream>>>(W_q, W_s, X, Y_bf16, NULL, M, K); break;
            default: return cudaErrorInvalidValue;
        }
        return cudaGetLastError();
    }
    int blocks = (M + 4) / 5;
    switch (B) {
        case 1: gemv_i8_batch_kernel<1, 0><<<blocks, 160, 0, stream>>>(W_q, W_s, X, Y_bf16, NULL, M, K); break;
        case 2: gemv_i8_batch_kernel<2, 0><<<blocks, 160, 0, stream>>>(W_q, W_s, X, Y_bf16, NULL, M, K); break;
        case 3: gemv_i8_batch_kernel<3, 0><<<blocks, 160, 0, stream>>>(W_q, W_s, X, Y_bf16, NULL, M, K); break;
        case 4: gemv_i8_batch_kernel<4, 0><<<blocks, 160, 0, stream>>>(W_q, W_s, X, Y_bf16, NULL, M, K); break;
        case 5: gemv_i8_batch_large_kernel<5, 0><<<blocks, 160, 0, stream>>>(W_q, W_s, X, Y_bf16, NULL, M, K); break;
        case 6: gemv_i8_batch_large_kernel<6, 0><<<blocks, 160, 0, stream>>>(W_q, W_s, X, Y_bf16, NULL, M, K); break;
        case 7: gemv_i8_batch_large_kernel<7, 0><<<blocks, 160, 0, stream>>>(W_q, W_s, X, Y_bf16, NULL, M, K); break;
        case 8: gemv_i8_batch_large_kernel<8, 0><<<blocks, 160, 0, stream>>>(W_q, W_s, X, Y_bf16, NULL, M, K); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gemv_i8_to_f32_batch_fast(
    const int8_t *W_q, const float *W_s, const uint16_t *X, float *Y_f32,
    int B, int M, int K, cudaStream_t stream
) {
    if (B <= 0 || B > QW_MTP_MAX_VERIFY || M <= 0 || K <= 0 || (K & 15) != 0) return cudaErrorInvalidValue;
    if (M >= 4096 && K <= 2048 && (((uintptr_t)W_q & 15u) == 0u) && (((uintptr_t)X & 15u) == 0u)) {
        int blocks = (B <= 4) ? ((M + 15) / 16) : ((M + 11) / 12);
        if (M < 32768) {
            int max_b = (B <= 4) ? 328 : 246;
            if (blocks > max_b) blocks = max_b;
        }
        size_t smem = (size_t)B * (size_t)K * sizeof(uint16_t);
        if (B >= 3) mtp_gemv_configure_smem_carveout_once();
        switch (B) {
            case 1: gemv_i8_batch_smem_kernel<1, 1><<<blocks, 256, smem, stream>>>(W_q, W_s, X, NULL, Y_f32, M, K); break;
            case 2: gemv_i8_batch_smem_kernel<2, 1><<<blocks, 256, smem, stream>>>(W_q, W_s, X, NULL, Y_f32, M, K); break;
            case 3: gemv_i8_batch_smem_kernel<3, 1><<<blocks, 256, smem, stream>>>(W_q, W_s, X, NULL, Y_f32, M, K); break;
            case 4: gemv_i8_batch_smem_kernel<4, 1><<<blocks, 256, smem, stream>>>(W_q, W_s, X, NULL, Y_f32, M, K); break;
            case 5: gemv_i8_batch_smem_large_kernel<5, 1><<<blocks, 192, smem, stream>>>(W_q, W_s, X, NULL, Y_f32, M, K); break;
            case 6: gemv_i8_batch_smem_large_kernel<6, 1><<<blocks, 192, smem, stream>>>(W_q, W_s, X, NULL, Y_f32, M, K); break;
            case 7: gemv_i8_batch_smem_large_kernel<7, 1><<<blocks, 192, smem, stream>>>(W_q, W_s, X, NULL, Y_f32, M, K); break;
            case 8: gemv_i8_batch_smem_large_kernel<8, 1><<<blocks, 192, smem, stream>>>(W_q, W_s, X, NULL, Y_f32, M, K); break;
            default: return cudaErrorInvalidValue;
        }
        return cudaGetLastError();
    }
    int blocks = (M + 4) / 5;
    switch (B) {
        case 1: gemv_i8_batch_kernel<1, 1><<<blocks, 160, 0, stream>>>(W_q, W_s, X, NULL, Y_f32, M, K); break;
        case 2: gemv_i8_batch_kernel<2, 1><<<blocks, 160, 0, stream>>>(W_q, W_s, X, NULL, Y_f32, M, K); break;
        case 3: gemv_i8_batch_kernel<3, 1><<<blocks, 160, 0, stream>>>(W_q, W_s, X, NULL, Y_f32, M, K); break;
        case 4: gemv_i8_batch_kernel<4, 1><<<blocks, 160, 0, stream>>>(W_q, W_s, X, NULL, Y_f32, M, K); break;
        case 5: gemv_i8_batch_large_kernel<5, 1><<<blocks, 160, 0, stream>>>(W_q, W_s, X, NULL, Y_f32, M, K); break;
        case 6: gemv_i8_batch_large_kernel<6, 1><<<blocks, 160, 0, stream>>>(W_q, W_s, X, NULL, Y_f32, M, K); break;
        case 7: gemv_i8_batch_large_kernel<7, 1><<<blocks, 160, 0, stream>>>(W_q, W_s, X, NULL, Y_f32, M, K); break;
        case 8: gemv_i8_batch_large_kernel<8, 1><<<blocks, 160, 0, stream>>>(W_q, W_s, X, NULL, Y_f32, M, K); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gemv4_i8_batch_fast(
    const int8_t *W0_q, const float *W0_s, uint16_t *Y0, int M0,
    const int8_t *W1_q, const float *W1_s, uint16_t *Y1, int M1,
    const int8_t *W2_q, const float *W2_s, uint16_t *Y2, int M2,
    const int8_t *W3_q, const float *W3_s, uint16_t *Y3, int M3,
    const uint16_t *X, int B, int K, cudaStream_t stream
) {
    if (B <= 0 || B > QW_MTP_MAX_VERIFY || K <= 0 || K > 4096 || (K & 15) != 0) return cudaErrorInvalidValue;
    int M_tot = M0 + M1 + M2 + M3;
    if (M_tot <= 0) return cudaErrorInvalidValue;
    int aligned = (K <= 2048) && (((uintptr_t)X & 15u) == 0u) &&
                  (M0 == 0 || ((uintptr_t)W0_q & 15u) == 0u) &&
                  (M1 == 0 || ((uintptr_t)W1_q & 15u) == 0u) &&
                  (M2 == 0 || ((uintptr_t)W2_q & 15u) == 0u) &&
                  (M3 == 0 || ((uintptr_t)W3_q & 15u) == 0u);
    if (aligned) {
        int blocks = (B <= 4) ? ((M_tot + 15) / 16) : ((M_tot + 11) / 12);
        if (M_tot < 32768) {
            int max_b = (B <= 4) ? 328 : 246;
            if (blocks > max_b) blocks = max_b;
        }
        size_t smem = (size_t)B * (size_t)K * sizeof(uint16_t);
        if (B >= 3) mtp_gemv_configure_smem_carveout_once();
        switch (B) {
            case 1: gemv4_i8_batch_smem_kernel<1><<<blocks, 256, smem, stream>>>(W0_q, W0_s, Y0, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K); break;
            case 2: gemv4_i8_batch_smem_kernel<2><<<blocks, 256, smem, stream>>>(W0_q, W0_s, Y0, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K); break;
            case 3: gemv4_i8_batch_smem_kernel<3><<<blocks, 256, smem, stream>>>(W0_q, W0_s, Y0, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K); break;
            case 4: gemv4_i8_batch_smem_kernel<4><<<blocks, 256, smem, stream>>>(W0_q, W0_s, Y0, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K); break;
            case 5: gemv4_i8_batch_smem_large_kernel<5><<<blocks, 192, smem, stream>>>(W0_q, W0_s, Y0, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K); break;
            case 6: gemv4_i8_batch_smem_large_kernel<6><<<blocks, 192, smem, stream>>>(W0_q, W0_s, Y0, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K); break;
            case 7: gemv4_i8_batch_smem_large_kernel<7><<<blocks, 192, smem, stream>>>(W0_q, W0_s, Y0, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K); break;
            case 8: gemv4_i8_batch_smem_large_kernel<8><<<blocks, 192, smem, stream>>>(W0_q, W0_s, Y0, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K); break;
            default: return cudaErrorInvalidValue;
        }
        return cudaGetLastError();
    }
    int blocks = (M_tot + 3) / 4;
    switch (B) {
        case 1: gemv4_i8_batch_kernel<1><<<blocks, 128, 0, stream>>>(W0_q, W0_s, Y0, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K); break;
        case 2: gemv4_i8_batch_kernel<2><<<blocks, 128, 0, stream>>>(W0_q, W0_s, Y0, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K); break;
        case 3: gemv4_i8_batch_kernel<3><<<blocks, 128, 0, stream>>>(W0_q, W0_s, Y0, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K); break;
        case 4: gemv4_i8_batch_kernel<4><<<blocks, 128, 0, stream>>>(W0_q, W0_s, Y0, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K); break;
        case 5: gemv4_i8_batch_kernel<5><<<blocks, 128, 0, stream>>>(W0_q, W0_s, Y0, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K); break;
        case 6: gemv4_i8_batch_kernel<6><<<blocks, 128, 0, stream>>>(W0_q, W0_s, Y0, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K); break;
        case 7: gemv4_i8_batch_kernel<7><<<blocks, 128, 0, stream>>>(W0_q, W0_s, Y0, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K); break;
        case 8: gemv4_i8_batch_kernel<8><<<blocks, 128, 0, stream>>>(W0_q, W0_s, Y0, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
