#ifndef QWEN_KERNELS_MTP_INTERNAL_CUH
#define QWEN_KERNELS_MTP_INTERNAL_CUH

#include "mtp_fast.h"
#include "common.cuh"
#include "common/bf16.cuh"
#include "common/quant_i8.cuh"
#include "common/quant_nvfp4.cuh"
#include "common/rope.cuh"
#include "dense_i8.h"
#include "dequant.h"
#include "gemm_tc.h"
#include "qsa.h"

#include <cuda_fp16.h>
#include <math.h>
#include <string.h>

#define MTP_QIDX_EQ_CAP 65536

template <int B>
__device__ __forceinline__ void mtp_dot16_i8_bf16u4_multi(
    uint4 q4, const uint4 *xa, const uint4 *xb, float *acc
) {
    float p[B];
    float w0, w1, w2, w3;
    qw_unpack4_i8(q4.x, w0, w1, w2, w3);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        p[b] = qw_dot4_pre(w0, w1, w2, w3, qw_bf16_lo(xa[b].x), qw_bf16_hi(xa[b].x), qw_bf16_lo(xa[b].y), qw_bf16_hi(xa[b].y));
    }
    qw_unpack4_i8(q4.y, w0, w1, w2, w3);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        p[b] += qw_dot4_pre(w0, w1, w2, w3, qw_bf16_lo(xa[b].z), qw_bf16_hi(xa[b].z), qw_bf16_lo(xa[b].w), qw_bf16_hi(xa[b].w));
    }
    qw_unpack4_i8(q4.z, w0, w1, w2, w3);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        p[b] += qw_dot4_pre(w0, w1, w2, w3, qw_bf16_lo(xb[b].x), qw_bf16_hi(xb[b].x), qw_bf16_lo(xb[b].y), qw_bf16_hi(xb[b].y));
    }
    qw_unpack4_i8(q4.w, w0, w1, w2, w3);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        p[b] += qw_dot4_pre(w0, w1, w2, w3, qw_bf16_lo(xb[b].z), qw_bf16_hi(xb[b].z), qw_bf16_lo(xb[b].w), qw_bf16_hi(xb[b].w));
        acc[b] += p[b];
    }
}

/*
 * Single-unpack 16 INT8 weights x 2 rows against B tokens in smem (BF16 uint4):
 *   Unpacks q0 and q1 ONCE for all B=1..8 tokens AND shares BF16->FP32 conversion of X across
 *   both rows, keeping live X registers at 1 uint4 (zero spills, 0-ULP bit-exact to B=1!).
 */
template <int B>
__device__ __forceinline__ void mtp_dot16_i8_bf16smem_pair(
    uint4 q0, uint4 q1,
    const uint4 * __restrict__ s_x8, int k8, int i,
    float *acc0, float *acc1
) {
    float p0[B], p1[B];
    float a0, a1, a2, a3, a4, a5, a6, a7;
    float b0, b1, b2, b3, b4, b5, b6, b7;

    qw_unpack4_i8(q0.x, a0, a1, a2, a3);
    qw_unpack4_i8(q0.y, a4, a5, a6, a7);
    qw_unpack4_i8(q1.x, b0, b1, b2, b3);
    qw_unpack4_i8(q1.y, b4, b5, b6, b7);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        uint4 xa = s_x8[b * k8 + i * 2];
        float x0 = qw_bf16_lo(xa.x), x1 = qw_bf16_hi(xa.x);
        float x2 = qw_bf16_lo(xa.y), x3 = qw_bf16_hi(xa.y);
        float x4 = qw_bf16_lo(xa.z), x5 = qw_bf16_hi(xa.z);
        float x6 = qw_bf16_lo(xa.w), x7 = qw_bf16_hi(xa.w);
        p0[b] = qw_dot4_pre(a0, a1, a2, a3, x0, x1, x2, x3)
              + qw_dot4_pre(a4, a5, a6, a7, x4, x5, x6, x7);
        p1[b] = qw_dot4_pre(b0, b1, b2, b3, x0, x1, x2, x3)
              + qw_dot4_pre(b4, b5, b6, b7, x4, x5, x6, x7);
    }

    qw_unpack4_i8(q0.z, a0, a1, a2, a3);
    qw_unpack4_i8(q0.w, a4, a5, a6, a7);
    qw_unpack4_i8(q1.z, b0, b1, b2, b3);
    qw_unpack4_i8(q1.w, b4, b5, b6, b7);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        uint4 xb = s_x8[b * k8 + i * 2 + 1];
        float x0 = qw_bf16_lo(xb.x), x1 = qw_bf16_hi(xb.x);
        float x2 = qw_bf16_lo(xb.y), x3 = qw_bf16_hi(xb.y);
        float x4 = qw_bf16_lo(xb.z), x5 = qw_bf16_hi(xb.z);
        float x6 = qw_bf16_lo(xb.w), x7 = qw_bf16_hi(xb.w);
        p0[b] += qw_dot4_pre(a0, a1, a2, a3, x0, x1, x2, x3);
        p0[b] += qw_dot4_pre(a4, a5, a6, a7, x4, x5, x6, x7);
        acc0[b] += p0[b];
        p1[b] += qw_dot4_pre(b0, b1, b2, b3, x0, x1, x2, x3);
        p1[b] += qw_dot4_pre(b4, b5, b6, b7, x4, x5, x6, x7);
        acc1[b] += p1[b];
    }
}

template <int B>
__device__ __forceinline__ void mtp_dot16_i8_bf16smem_single(
    uint4 q4, const uint4 * __restrict__ s_x8, int k8, int i, float *acc
) {
    float p[B];
    float w0, w1, w2, w3, w4, w5, w6, w7;
    qw_unpack4_i8(q4.x, w0, w1, w2, w3);
    qw_unpack4_i8(q4.y, w4, w5, w6, w7);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        uint4 xa = s_x8[b * k8 + i * 2];
        p[b] = qw_dot4_pre(w0, w1, w2, w3, qw_bf16_lo(xa.x), qw_bf16_hi(xa.x), qw_bf16_lo(xa.y), qw_bf16_hi(xa.y))
             + qw_dot4_pre(w4, w5, w6, w7, qw_bf16_lo(xa.z), qw_bf16_hi(xa.z), qw_bf16_lo(xa.w), qw_bf16_hi(xa.w));
    }
    qw_unpack4_i8(q4.z, w0, w1, w2, w3);
    qw_unpack4_i8(q4.w, w4, w5, w6, w7);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        uint4 xb = s_x8[b * k8 + i * 2 + 1];
        p[b] += qw_dot4_pre(w0, w1, w2, w3, qw_bf16_lo(xb.x), qw_bf16_hi(xb.x), qw_bf16_lo(xb.y), qw_bf16_hi(xb.y));
        p[b] += qw_dot4_pre(w4, w5, w6, w7, qw_bf16_lo(xb.z), qw_bf16_hi(xb.z), qw_bf16_lo(xb.w), qw_bf16_hi(xb.w));
        acc[b] += p[b];
    }
}

template <int B>
__device__ __forceinline__ void mtp_dot16_i8_bf16ldg_single(
    uint4 q4, const uint16_t * __restrict__ X, int K, int i, float *acc
) {
    float p[B];
    float w0, w1, w2, w3, w4, w5, w6, w7;
    qw_unpack4_i8(q4.x, w0, w1, w2, w3);
    qw_unpack4_i8(q4.y, w4, w5, w6, w7);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        const uint4 *x8 = (const uint4 *)(X + (size_t)b * (size_t)K);
        uint4 xa = __ldg(x8 + i * 2);
        p[b] = qw_dot4_pre(w0, w1, w2, w3, qw_bf16_lo(xa.x), qw_bf16_hi(xa.x), qw_bf16_lo(xa.y), qw_bf16_hi(xa.y))
             + qw_dot4_pre(w4, w5, w6, w7, qw_bf16_lo(xa.z), qw_bf16_hi(xa.z), qw_bf16_lo(xa.w), qw_bf16_hi(xa.w));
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

template <int B>
__device__ __forceinline__ void mtp_dot16_i8_bf16ldg_pair(
    uint4 q0, uint4 q1, const uint16_t * __restrict__ X, int K, int i, float *acc0, float *acc1
) {
    float p0[B], p1[B];
    float a0, a1, a2, a3, a4, a5, a6, a7;
    float b0, b1, b2, b3, b4, b5, b6, b7;
    qw_unpack4_i8(q0.x, a0, a1, a2, a3);
    qw_unpack4_i8(q0.y, a4, a5, a6, a7);
    qw_unpack4_i8(q1.x, b0, b1, b2, b3);
    qw_unpack4_i8(q1.y, b4, b5, b6, b7);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        const uint4 *x8 = (const uint4 *)(X + (size_t)b * (size_t)K);
        uint4 xa = __ldg(x8 + i * 2);
        float x0 = qw_bf16_lo(xa.x), x1 = qw_bf16_hi(xa.x);
        float x2 = qw_bf16_lo(xa.y), x3 = qw_bf16_hi(xa.y);
        float x4 = qw_bf16_lo(xa.z), x5 = qw_bf16_hi(xa.z);
        float x6 = qw_bf16_lo(xa.w), x7 = qw_bf16_hi(xa.w);
        p0[b] = qw_dot4_pre(a0, a1, a2, a3, x0, x1, x2, x3)
              + qw_dot4_pre(a4, a5, a6, a7, x4, x5, x6, x7);
        p1[b] = qw_dot4_pre(b0, b1, b2, b3, x0, x1, x2, x3)
              + qw_dot4_pre(b4, b5, b6, b7, x4, x5, x6, x7);
    }
    qw_unpack4_i8(q0.z, a0, a1, a2, a3);
    qw_unpack4_i8(q0.w, a4, a5, a6, a7);
    qw_unpack4_i8(q1.z, b0, b1, b2, b3);
    qw_unpack4_i8(q1.w, b4, b5, b6, b7);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        const uint4 *x8 = (const uint4 *)(X + (size_t)b * (size_t)K);
        uint4 xb = __ldg(x8 + i * 2 + 1);
        float x0 = qw_bf16_lo(xb.x), x1 = qw_bf16_hi(xb.x);
        float x2 = qw_bf16_lo(xb.y), x3 = qw_bf16_hi(xb.y);
        float x4 = qw_bf16_lo(xb.z), x5 = qw_bf16_hi(xb.z);
        float x6 = qw_bf16_lo(xb.w), x7 = qw_bf16_hi(xb.w);
        p0[b] += qw_dot4_pre(a0, a1, a2, a3, x0, x1, x2, x3);
        p0[b] += qw_dot4_pre(a4, a5, a6, a7, x4, x5, x6, x7);
        acc0[b] += p0[b];
        p1[b] += qw_dot4_pre(b0, b1, b2, b3, x0, x1, x2, x3);
        p1[b] += qw_dot4_pre(b4, b5, b6, b7, x4, x5, x6, x7);
        acc1[b] += p1[b];
    }
}

/* Single-unpack 16 INT8 weights against B tokens in bank-conflict-free s_sh[B][2][32] (uint4 BF16, 32 lanes/row). */
template <int B>
__device__ __forceinline__ void mtp_dot16_i8_s_sh_w32(
    uint4 q4, const uint4 * __restrict__ s_sh, int lane, float *acc
) {
    float p[B];
    float w0, w1, w2, w3, w4, w5, w6, w7;
    qw_unpack4_i8(q4.x, w0, w1, w2, w3);
    qw_unpack4_i8(q4.y, w4, w5, w6, w7);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        uint4 xa = s_sh[b * 64 + lane];
        p[b] = qw_dot4_pre(w0, w1, w2, w3, qw_bf16_lo(xa.x), qw_bf16_hi(xa.x), qw_bf16_lo(xa.y), qw_bf16_hi(xa.y))
             + qw_dot4_pre(w4, w5, w6, w7, qw_bf16_lo(xa.z), qw_bf16_hi(xa.z), qw_bf16_lo(xa.w), qw_bf16_hi(xa.w));
    }
    qw_unpack4_i8(q4.z, w0, w1, w2, w3);
    qw_unpack4_i8(q4.w, w4, w5, w6, w7);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        uint4 xb = s_sh[b * 64 + 32 + lane];
        p[b] += qw_dot4_pre(w0, w1, w2, w3, qw_bf16_lo(xb.x), qw_bf16_hi(xb.x), qw_bf16_lo(xb.y), qw_bf16_hi(xb.y));
        p[b] += qw_dot4_pre(w4, w5, w6, w7, qw_bf16_lo(xb.z), qw_bf16_hi(xb.z), qw_bf16_lo(xb.w), qw_bf16_hi(xb.w));
        acc[b] = p[b];
    }
}

__device__ __forceinline__ float mtp_dot16_nvfp4_prmt_h2(uint32_t q0, uint32_t q1, const __half2 * __restrict__ xh) {
    __half2 w0, w1, w2, w3;
    qw_fp4x4_to_half2x2(q0, &w0, &w1);
    qw_fp4x4_to_half2x2(q0 >> 16, &w2, &w3);
    __half2 acc0 = __hmul2(w0, xh[0]);
    acc0 = __hfma2(w1, xh[1], acc0);
    acc0 = __hfma2(w2, xh[2], acc0);
    acc0 = __hfma2(w3, xh[3], acc0);

    qw_fp4x4_to_half2x2(q1, &w0, &w1);
    qw_fp4x4_to_half2x2(q1 >> 16, &w2, &w3);
    __half2 acc1 = __hmul2(w0, xh[4]);
    acc1 = __hfma2(w1, xh[5], acc1);
    acc1 = __hfma2(w2, xh[6], acc1);
    acc1 = __hfma2(w3, xh[7], acc1);

    float2 f0 = __half22float2(acc0);
    float2 f1 = __half22float2(acc1);
    return (f0.x + f0.y) + (f1.x + f1.y);
}

/* Shared QSA indexer helpers used by qsa_score.cu and qsa_topk.cu */
template <int HIST_BINS>
__device__ __forceinline__ uint32_t mtp_find_win_bin(
    const uint32_t * __restrict__ hist,
    int tid,
    uint32_t *s_wsum,
    uint32_t *s_win_out
) {
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = 255 - tid;
    uint32_t carr[8];
    uint32_t t_sum;
    int base_bin;
    int per_t;
    if (HIST_BINS == 2048) {
        per_t = 8;
        base_bin = g << 3;
        carr[0] = hist[base_bin + 7];
        carr[1] = hist[base_bin + 6];
        carr[2] = hist[base_bin + 5];
        carr[3] = hist[base_bin + 4];
        carr[4] = hist[base_bin + 3];
        carr[5] = hist[base_bin + 2];
        carr[6] = hist[base_bin + 1];
        carr[7] = (g == 0) ? 0u : hist[base_bin + 0];
        t_sum = carr[0] + carr[1] + carr[2] + carr[3] + carr[4] + carr[5] + carr[6] + carr[7];
    } else {
        per_t = 4;
        base_bin = g << 2;
        carr[0] = hist[base_bin + 3];
        carr[1] = hist[base_bin + 2];
        carr[2] = hist[base_bin + 1];
        carr[3] = (g == 0) ? 0u : hist[base_bin + 0];
        t_sum = carr[0] + carr[1] + carr[2] + carr[3];
    }

    uint32_t w_incl = t_sum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t n = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
        if (lane >= off) w_incl += n;
    }
    if (lane == 31) s_wsum[warp] = w_incl;
    if (tid == 0) *s_win_out = 0u;
    __syncthreads();

    uint32_t warp_base = 0u;
    #pragma unroll
    for (int w = 0; w < 8; w++) {
        if (w < warp) warp_base += s_wsum[w];
    }
    uint32_t incl = warp_base + w_incl;
    uint32_t excl = incl - t_sum;
    if (excl < (uint32_t)QW_QSA_BUDGET_BLOCKS && incl >= (uint32_t)QW_QSA_BUDGET_BLOCKS) {
        uint32_t acc = excl;
        uint32_t win = 0u;
        for (int j = 0; j < per_t; j++) {
            if (acc + carr[j] >= (uint32_t)QW_QSA_BUDGET_BLOCKS) {
                win = (uint32_t)(base_bin + (per_t - 1) - j);
                break;
            }
            acc += carr[j];
        }
        *s_win_out = win;
    }
    __syncthreads();
    return *s_win_out;
}

__device__ __forceinline__ float mtp_eval_idx_dp4a(
    int4 kv, float ks,
    int4 q0, int4 q1, int4 q2, int4 q3,
    float qs0, float qs1, float qs2, float qs3,
    uint32_t qmask
) {
    int d0 = __dp4a(q0.x, kv.x, 0);
    d0 = __dp4a(q0.y, kv.y, d0);
    d0 = __dp4a(q0.z, kv.z, d0);
    d0 = __dp4a(q0.w, kv.w, d0);

    int d1 = __dp4a(q1.x, kv.x, 0);
    d1 = __dp4a(q1.y, kv.y, d1);
    d1 = __dp4a(q1.z, kv.z, d1);
    d1 = __dp4a(q1.w, kv.w, d1);

    int d2 = __dp4a(q2.x, kv.x, 0);
    d2 = __dp4a(q2.y, kv.y, d2);
    d2 = __dp4a(q2.z, kv.z, d2);
    d2 = __dp4a(q2.w, kv.w, d2);

    int d3 = __dp4a(q3.x, kv.x, 0);
    d3 = __dp4a(q3.y, kv.y, d3);
    d3 = __dp4a(q3.z, kv.z, d3);
    d3 = __dp4a(q3.w, kv.w, d3);

    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        d0 += __shfl_down_sync(qmask, d0, off, 8);
        d1 += __shfl_down_sync(qmask, d1, off, 8);
        d2 += __shfl_down_sync(qmask, d2, off, 8);
        d3 += __shfl_down_sync(qmask, d3, off, 8);
    }
    return (fmaxf((float)d0 * qs0, 0.0f) + fmaxf((float)d1 * qs1, 0.0f)
          + fmaxf((float)d2 * qs2, 0.0f) + fmaxf((float)d3 * qs3, 0.0f)) * ks;
}

namespace qw_mtp_detail {

/* qsa_score.cu -> qsa_topk.cu */
cudaError_t launch_idx_score_and_compact(
    const uint16_t *iq_batch,
    const int8_t *pooled_k_q,
    const float *pooled_k_s,
    const int *d_pos_vec,
    int max_blocks,
    float *scores_buf,
    uint32_t *idx_hist_batch,
    uint32_t *idx_meta,
    int32_t *idx_eq_blk,
    uint32_t *idx_eq_key,
    int32_t *topk_indices_out,
    int B,
    cudaStream_t stream
);

} /* namespace qw_mtp_detail */

#endif
