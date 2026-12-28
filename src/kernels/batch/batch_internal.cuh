#ifndef QWEN_KERNELS_BATCH_INTERNAL_CUH
#define QWEN_KERNELS_BATCH_INTERNAL_CUH

#include "batch_decode.h"
#include "common.cuh"
#include "common/bf16.cuh"
#include "common/quant_i8.cuh"
#include "common/quant_nvfp4.cuh"
#include "common/rope.cuh"
#include "dense_i8.h"
#include "dequant.h"
#include "qsa.h"

#include <cuda_fp16.h>
#include <math.h>
#include <string.h>

#define BD_QIDX_EQ_CAP 65536

struct bd_ptr4_u16 { uint16_t *p[QW_BATCH_MAX]; };
struct bd_ptr4_f32 { float *p[QW_BATCH_MAX]; };
struct bd_ptr4_i32 { int32_t *p[QW_BATCH_MAX]; };

template <int B>
__device__ __forceinline__ void bd_dot16_i8_bf16smem_pair(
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
__device__ __forceinline__ void bd_dot16_i8_bf16smem_single(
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
__device__ __forceinline__ void bd_dot16_i8_bf16ldg_single(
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
__device__ __forceinline__ void bd_dot16_i8_bf16ldg_pair(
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

template <int B>
__device__ __forceinline__ void bd_dot16_i8_s_sh_w32(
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

#endif
