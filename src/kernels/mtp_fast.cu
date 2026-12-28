#include "mtp_fast.h"
#include "common.cuh"
#include "dense_i8.h"
#include "dequant.h"
#include "gemm_tc.h"
#include "qsa.h"

#include <cuda_fp16.h>
#include <math.h>
#include <string.h>

__device__ __forceinline__ float mtp_bf16_lo(uint32_t u) {
    return __uint_as_float(u << 16);
}

__device__ __forceinline__ float mtp_bf16_hi(uint32_t u) {
    return __uint_as_float(u & 0xFFFF0000u);
}

__device__ __forceinline__ uint32_t mtp_pack_bf16x2(uint16_t lo, uint16_t hi) {
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

__device__ __forceinline__ void mtp_unpack4_i8(uint32_t q32, float &w0, float &w1, float &w2, float &w3) {
    uint32_t u = q32 ^ 0x80808080u;
    w0 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7650u)) - 8388736.0f;
    w1 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7651u)) - 8388736.0f;
    w2 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7652u)) - 8388736.0f;
    w3 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7653u)) - 8388736.0f;
}

__device__ __forceinline__ float mtp_dot4_pre(float w0, float w1, float w2, float w3, float x0, float x1, float x2, float x3) {
    float acc = w0 * x0;
    acc = fmaf(w1, x1, acc);
    acc = fmaf(w2, x2, acc);
    acc = fmaf(w3, x3, acc);
    return acc;
}

__device__ __forceinline__ float mtp_dot4_i8_f32(uint32_t q32, float x0, float x1, float x2, float x3) {
    float w0, w1, w2, w3;
    mtp_unpack4_i8(q32, w0, w1, w2, w3);
    return mtp_dot4_pre(w0, w1, w2, w3, x0, x1, x2, x3);
}

template <int B>
__device__ __forceinline__ void mtp_dot16_i8_bf16u4_multi(
    uint4 q4, const uint4 *xa, const uint4 *xb, float *acc
) {
    float p[B];
    float w0, w1, w2, w3;
    mtp_unpack4_i8(q4.x, w0, w1, w2, w3);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        p[b] = mtp_dot4_pre(w0, w1, w2, w3, mtp_bf16_lo(xa[b].x), mtp_bf16_hi(xa[b].x), mtp_bf16_lo(xa[b].y), mtp_bf16_hi(xa[b].y));
    }
    mtp_unpack4_i8(q4.y, w0, w1, w2, w3);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        p[b] += mtp_dot4_pre(w0, w1, w2, w3, mtp_bf16_lo(xa[b].z), mtp_bf16_hi(xa[b].z), mtp_bf16_lo(xa[b].w), mtp_bf16_hi(xa[b].w));
    }
    mtp_unpack4_i8(q4.z, w0, w1, w2, w3);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        p[b] += mtp_dot4_pre(w0, w1, w2, w3, mtp_bf16_lo(xb[b].x), mtp_bf16_hi(xb[b].x), mtp_bf16_lo(xb[b].y), mtp_bf16_hi(xb[b].y));
    }
    mtp_unpack4_i8(q4.w, w0, w1, w2, w3);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        p[b] += mtp_dot4_pre(w0, w1, w2, w3, mtp_bf16_lo(xb[b].z), mtp_bf16_hi(xb[b].z), mtp_bf16_lo(xb[b].w), mtp_bf16_hi(xb[b].w));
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

    mtp_unpack4_i8(q0.x, a0, a1, a2, a3);
    mtp_unpack4_i8(q0.y, a4, a5, a6, a7);
    mtp_unpack4_i8(q1.x, b0, b1, b2, b3);
    mtp_unpack4_i8(q1.y, b4, b5, b6, b7);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        uint4 xa = s_x8[b * k8 + i * 2];
        float x0 = mtp_bf16_lo(xa.x), x1 = mtp_bf16_hi(xa.x);
        float x2 = mtp_bf16_lo(xa.y), x3 = mtp_bf16_hi(xa.y);
        float x4 = mtp_bf16_lo(xa.z), x5 = mtp_bf16_hi(xa.z);
        float x6 = mtp_bf16_lo(xa.w), x7 = mtp_bf16_hi(xa.w);
        p0[b] = mtp_dot4_pre(a0, a1, a2, a3, x0, x1, x2, x3)
              + mtp_dot4_pre(a4, a5, a6, a7, x4, x5, x6, x7);
        p1[b] = mtp_dot4_pre(b0, b1, b2, b3, x0, x1, x2, x3)
              + mtp_dot4_pre(b4, b5, b6, b7, x4, x5, x6, x7);
    }

    mtp_unpack4_i8(q0.z, a0, a1, a2, a3);
    mtp_unpack4_i8(q0.w, a4, a5, a6, a7);
    mtp_unpack4_i8(q1.z, b0, b1, b2, b3);
    mtp_unpack4_i8(q1.w, b4, b5, b6, b7);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        uint4 xb = s_x8[b * k8 + i * 2 + 1];
        float x0 = mtp_bf16_lo(xb.x), x1 = mtp_bf16_hi(xb.x);
        float x2 = mtp_bf16_lo(xb.y), x3 = mtp_bf16_hi(xb.y);
        float x4 = mtp_bf16_lo(xb.z), x5 = mtp_bf16_hi(xb.z);
        float x6 = mtp_bf16_lo(xb.w), x7 = mtp_bf16_hi(xb.w);
        p0[b] += mtp_dot4_pre(a0, a1, a2, a3, x0, x1, x2, x3);
        p0[b] += mtp_dot4_pre(a4, a5, a6, a7, x4, x5, x6, x7);
        acc0[b] += p0[b];
        p1[b] += mtp_dot4_pre(b0, b1, b2, b3, x0, x1, x2, x3);
        p1[b] += mtp_dot4_pre(b4, b5, b6, b7, x4, x5, x6, x7);
        acc1[b] += p1[b];
    }
}

template <int B>
__device__ __forceinline__ void mtp_dot16_i8_bf16smem_single(
    uint4 q4, const uint4 * __restrict__ s_x8, int k8, int i, float *acc
) {
    float p[B];
    float w0, w1, w2, w3, w4, w5, w6, w7;
    mtp_unpack4_i8(q4.x, w0, w1, w2, w3);
    mtp_unpack4_i8(q4.y, w4, w5, w6, w7);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        uint4 xa = s_x8[b * k8 + i * 2];
        p[b] = mtp_dot4_pre(w0, w1, w2, w3, mtp_bf16_lo(xa.x), mtp_bf16_hi(xa.x), mtp_bf16_lo(xa.y), mtp_bf16_hi(xa.y))
             + mtp_dot4_pre(w4, w5, w6, w7, mtp_bf16_lo(xa.z), mtp_bf16_hi(xa.z), mtp_bf16_lo(xa.w), mtp_bf16_hi(xa.w));
    }
    mtp_unpack4_i8(q4.z, w0, w1, w2, w3);
    mtp_unpack4_i8(q4.w, w4, w5, w6, w7);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        uint4 xb = s_x8[b * k8 + i * 2 + 1];
        p[b] += mtp_dot4_pre(w0, w1, w2, w3, mtp_bf16_lo(xb.x), mtp_bf16_hi(xb.x), mtp_bf16_lo(xb.y), mtp_bf16_hi(xb.y));
        p[b] += mtp_dot4_pre(w4, w5, w6, w7, mtp_bf16_lo(xb.z), mtp_bf16_hi(xb.z), mtp_bf16_lo(xb.w), mtp_bf16_hi(xb.w));
        acc[b] += p[b];
    }
}

template <int B>
__device__ __forceinline__ void mtp_dot16_i8_bf16ldg_single(
    uint4 q4, const uint16_t * __restrict__ X, int K, int i, float *acc
) {
    float p[B];
    float w0, w1, w2, w3, w4, w5, w6, w7;
    mtp_unpack4_i8(q4.x, w0, w1, w2, w3);
    mtp_unpack4_i8(q4.y, w4, w5, w6, w7);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        const uint4 *x8 = (const uint4 *)(X + (size_t)b * (size_t)K);
        uint4 xa = __ldg(x8 + i * 2);
        p[b] = mtp_dot4_pre(w0, w1, w2, w3, mtp_bf16_lo(xa.x), mtp_bf16_hi(xa.x), mtp_bf16_lo(xa.y), mtp_bf16_hi(xa.y))
             + mtp_dot4_pre(w4, w5, w6, w7, mtp_bf16_lo(xa.z), mtp_bf16_hi(xa.z), mtp_bf16_lo(xa.w), mtp_bf16_hi(xa.w));
    }
    mtp_unpack4_i8(q4.z, w0, w1, w2, w3);
    mtp_unpack4_i8(q4.w, w4, w5, w6, w7);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        const uint4 *x8 = (const uint4 *)(X + (size_t)b * (size_t)K);
        uint4 xb = __ldg(x8 + i * 2 + 1);
        p[b] += mtp_dot4_pre(w0, w1, w2, w3, mtp_bf16_lo(xb.x), mtp_bf16_hi(xb.x), mtp_bf16_lo(xb.y), mtp_bf16_hi(xb.y));
        p[b] += mtp_dot4_pre(w4, w5, w6, w7, mtp_bf16_lo(xb.z), mtp_bf16_hi(xb.z), mtp_bf16_lo(xb.w), mtp_bf16_hi(xb.w));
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
    mtp_unpack4_i8(q0.x, a0, a1, a2, a3);
    mtp_unpack4_i8(q0.y, a4, a5, a6, a7);
    mtp_unpack4_i8(q1.x, b0, b1, b2, b3);
    mtp_unpack4_i8(q1.y, b4, b5, b6, b7);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        const uint4 *x8 = (const uint4 *)(X + (size_t)b * (size_t)K);
        uint4 xa = __ldg(x8 + i * 2);
        float x0 = mtp_bf16_lo(xa.x), x1 = mtp_bf16_hi(xa.x);
        float x2 = mtp_bf16_lo(xa.y), x3 = mtp_bf16_hi(xa.y);
        float x4 = mtp_bf16_lo(xa.z), x5 = mtp_bf16_hi(xa.z);
        float x6 = mtp_bf16_lo(xa.w), x7 = mtp_bf16_hi(xa.w);
        p0[b] = mtp_dot4_pre(a0, a1, a2, a3, x0, x1, x2, x3)
              + mtp_dot4_pre(a4, a5, a6, a7, x4, x5, x6, x7);
        p1[b] = mtp_dot4_pre(b0, b1, b2, b3, x0, x1, x2, x3)
              + mtp_dot4_pre(b4, b5, b6, b7, x4, x5, x6, x7);
    }
    mtp_unpack4_i8(q0.z, a0, a1, a2, a3);
    mtp_unpack4_i8(q0.w, a4, a5, a6, a7);
    mtp_unpack4_i8(q1.z, b0, b1, b2, b3);
    mtp_unpack4_i8(q1.w, b4, b5, b6, b7);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        const uint4 *x8 = (const uint4 *)(X + (size_t)b * (size_t)K);
        uint4 xb = __ldg(x8 + i * 2 + 1);
        float x0 = mtp_bf16_lo(xb.x), x1 = mtp_bf16_hi(xb.x);
        float x2 = mtp_bf16_lo(xb.y), x3 = mtp_bf16_hi(xb.y);
        float x4 = mtp_bf16_lo(xb.z), x5 = mtp_bf16_hi(xb.z);
        float x6 = mtp_bf16_lo(xb.w), x7 = mtp_bf16_hi(xb.w);
        p0[b] += mtp_dot4_pre(a0, a1, a2, a3, x0, x1, x2, x3);
        p0[b] += mtp_dot4_pre(a4, a5, a6, a7, x4, x5, x6, x7);
        acc0[b] += p0[b];
        p1[b] += mtp_dot4_pre(b0, b1, b2, b3, x0, x1, x2, x3);
        p1[b] += mtp_dot4_pre(b4, b5, b6, b7, x4, x5, x6, x7);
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
    mtp_unpack4_i8(q4.x, w0, w1, w2, w3);
    mtp_unpack4_i8(q4.y, w4, w5, w6, w7);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        uint4 xa = s_sh[b * 64 + lane];
        p[b] = mtp_dot4_pre(w0, w1, w2, w3, mtp_bf16_lo(xa.x), mtp_bf16_hi(xa.x), mtp_bf16_lo(xa.y), mtp_bf16_hi(xa.y))
             + mtp_dot4_pre(w4, w5, w6, w7, mtp_bf16_lo(xa.z), mtp_bf16_hi(xa.z), mtp_bf16_lo(xa.w), mtp_bf16_hi(xa.w));
    }
    mtp_unpack4_i8(q4.z, w0, w1, w2, w3);
    mtp_unpack4_i8(q4.w, w4, w5, w6, w7);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        uint4 xb = s_sh[b * 64 + 32 + lane];
        p[b] += mtp_dot4_pre(w0, w1, w2, w3, mtp_bf16_lo(xb.x), mtp_bf16_hi(xb.x), mtp_bf16_lo(xb.y), mtp_bf16_hi(xb.y));
        p[b] += mtp_dot4_pre(w4, w5, w6, w7, mtp_bf16_lo(xb.z), mtp_bf16_hi(xb.z), mtp_bf16_lo(xb.w), mtp_bf16_hi(xb.w));
        acc[b] = p[b];
    }
}

/* Single-unpack 16 INT8 weights against B tokens in bank-conflict-free s_sh[B][4][16] (uint4 BF16). */
template <int B>
__device__ __forceinline__ void mtp_dot16_i8_s_sh_multi(
    uint4 q4, const uint4 * __restrict__ s_sh, int seg_base, int hl, float *acc
) {
    float p[B];
    float w0, w1, w2, w3, w4, w5, w6, w7;
    mtp_unpack4_i8(q4.x, w0, w1, w2, w3);
    mtp_unpack4_i8(q4.y, w4, w5, w6, w7);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        uint4 xa = s_sh[b * 64 + seg_base * 16 + hl];
        p[b] = mtp_dot4_pre(w0, w1, w2, w3, mtp_bf16_lo(xa.x), mtp_bf16_hi(xa.x), mtp_bf16_lo(xa.y), mtp_bf16_hi(xa.y))
             + mtp_dot4_pre(w4, w5, w6, w7, mtp_bf16_lo(xa.z), mtp_bf16_hi(xa.z), mtp_bf16_lo(xa.w), mtp_bf16_hi(xa.w));
    }
    mtp_unpack4_i8(q4.z, w0, w1, w2, w3);
    mtp_unpack4_i8(q4.w, w4, w5, w6, w7);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        uint4 xb = s_sh[b * 64 + (seg_base + 1) * 16 + hl];
        p[b] += mtp_dot4_pre(w0, w1, w2, w3, mtp_bf16_lo(xb.x), mtp_bf16_hi(xb.x), mtp_bf16_lo(xb.y), mtp_bf16_hi(xb.y));
        p[b] += mtp_dot4_pre(w4, w5, w6, w7, mtp_bf16_lo(xb.z), mtp_bf16_hi(xb.z), mtp_bf16_lo(xb.w), mtp_bf16_hi(xb.w));
        acc[b] += p[b];
    }
}

__device__ __forceinline__ float mtp_dot16_i8_bf16u4(uint4 q4, uint4 xa, uint4 xb) {
    float acc = mtp_dot4_i8_f32(q4.x, mtp_bf16_lo(xa.x), mtp_bf16_hi(xa.x), mtp_bf16_lo(xa.y), mtp_bf16_hi(xa.y));
    acc += mtp_dot4_i8_f32(q4.y, mtp_bf16_lo(xa.z), mtp_bf16_hi(xa.z), mtp_bf16_lo(xa.w), mtp_bf16_hi(xa.w));
    acc += mtp_dot4_i8_f32(q4.z, mtp_bf16_lo(xb.x), mtp_bf16_hi(xb.x), mtp_bf16_lo(xb.y), mtp_bf16_hi(xb.y));
    acc += mtp_dot4_i8_f32(q4.w, mtp_bf16_lo(xb.z), mtp_bf16_hi(xb.z), mtp_bf16_lo(xb.w), mtp_bf16_hi(xb.w));
    return acc;
}

__device__ __forceinline__ float mtp_dot16_i8_smem(uint4 q4, const float *xp) {
    float4 x0 = *((const float4 *)(xp));
    float4 x1 = *((const float4 *)(xp + 4));
    float4 x2 = *((const float4 *)(xp + 8));
    float4 x3 = *((const float4 *)(xp + 12));
    float acc = mtp_dot4_i8_f32(q4.x, x0.x, x0.y, x0.z, x0.w);
    acc += mtp_dot4_i8_f32(q4.y, x1.x, x1.y, x1.z, x1.w);
    acc += mtp_dot4_i8_f32(q4.z, x2.x, x2.y, x2.z, x2.w);
    acc += mtp_dot4_i8_f32(q4.w, x3.x, x3.y, x3.z, x3.w);
    return acc;
}

__device__ __forceinline__ float mtp_fp8_e4m3_fast(uint8_t code) {
    uint32_t s = ((uint32_t)code & 0x80u) << 24;
    uint32_t a = (uint32_t)code & 0x7Fu;
    float sub = (__uint_as_float(0x4B000000u | a) - 8388608.0f) * (1.0f / 512.0f);
    float norm = __uint_as_float((a + 960u) << 20);
    float v = (a < 8u) ? sub : norm;
    if (a == 0x7Fu) v = __uint_as_float(0x7FC00000u);
    return __uint_as_float(__float_as_uint(v) | s);
}

__device__ __forceinline__ void mtp_fp4x4_to_half2x2(uint32_t q16, __half2 *h01, __half2 *h23) {
    uint32_t sel = q16 & 0x7777u;
    uint32_t mags = __byte_perm(0x3E3C3800u, 0x46444240u, sel);
    uint32_t p01 = __byte_perm(0u, mags, 0x5040u);
    uint32_t p23 = __byte_perm(0u, mags, 0x7060u);
    uint32_t s01 = ((q16 & 0x0008u) << 12) | ((q16 & 0x0080u) << 24);
    uint32_t s23 = ((q16 & 0x0800u) << 4)  | ((q16 & 0x8000u) << 16);
    uint32_t r01 = p01 | s01;
    uint32_t r23 = p23 | s23;
    memcpy(h01, &r01, sizeof(__half2));
    memcpy(h23, &r23, sizeof(__half2));
}

__device__ __forceinline__ float mtp_dot16_nvfp4_prmt_h2(uint32_t q0, uint32_t q1, const __half2 * __restrict__ xh) {
    __half2 w0, w1, w2, w3;
    mtp_fp4x4_to_half2x2(q0, &w0, &w1);
    mtp_fp4x4_to_half2x2(q0 >> 16, &w2, &w3);
    __half2 acc0 = __hmul2(w0, xh[0]);
    acc0 = __hfma2(w1, xh[1], acc0);
    acc0 = __hfma2(w2, xh[2], acc0);
    acc0 = __hfma2(w3, xh[3], acc0);

    mtp_fp4x4_to_half2x2(q1, &w0, &w1);
    mtp_fp4x4_to_half2x2(q1 >> 16, &w2, &w3);
    __half2 acc1 = __hmul2(w0, xh[4]);
    acc1 = __hfma2(w1, xh[5], acc1);
    acc1 = __hfma2(w2, xh[6], acc1);
    acc1 = __hfma2(w3, xh[7], acc1);

    float2 f0 = __half22float2(acc0);
    float2 f1 = __half22float2(acc1);
    return (f0.x + f0.y) + (f1.x + f1.y);
}

__device__ __forceinline__ float mtp_dot16_nvfp4_prmt_h2_a16(uint32_t q0, uint32_t q1, const __half2 * __restrict__ xh) {
    uint4 x0 = *((const uint4 *)xh);
    uint4 x1 = *((const uint4 *)(xh + 4));
    __half2 xh0, xh1, xh2, xh3, xh4, xh5, xh6, xh7;
    memcpy(&xh0, &x0.x, sizeof(__half2));
    memcpy(&xh1, &x0.y, sizeof(__half2));
    memcpy(&xh2, &x0.z, sizeof(__half2));
    memcpy(&xh3, &x0.w, sizeof(__half2));
    memcpy(&xh4, &x1.x, sizeof(__half2));
    memcpy(&xh5, &x1.y, sizeof(__half2));
    memcpy(&xh6, &x1.z, sizeof(__half2));
    memcpy(&xh7, &x1.w, sizeof(__half2));

    __half2 w0, w1, w2, w3;
    mtp_fp4x4_to_half2x2(q0, &w0, &w1);
    mtp_fp4x4_to_half2x2(q0 >> 16, &w2, &w3);
    __half2 acc0 = __hmul2(w0, xh0);
    acc0 = __hfma2(w1, xh1, acc0);
    acc0 = __hfma2(w2, xh2, acc0);
    acc0 = __hfma2(w3, xh3, acc0);

    mtp_fp4x4_to_half2x2(q1, &w0, &w1);
    mtp_fp4x4_to_half2x2(q1 >> 16, &w2, &w3);
    __half2 acc1 = __hmul2(w0, xh4);
    acc1 = __hfma2(w1, xh5, acc1);
    acc1 = __hfma2(w2, xh6, acc1);
    acc1 = __hfma2(w3, xh7, acc1);

    float2 f0 = __half22float2(acc0);
    float2 f1 = __half22float2(acc1);
    return (f0.x + f0.y) + (f1.x + f1.y);
}

__device__ __forceinline__ void mtp_decode_fp4x16_h2(
    uint32_t q0, uint32_t q1,
    __half2 &w0, __half2 &w1, __half2 &w2, __half2 &w3,
    __half2 &w4, __half2 &w5, __half2 &w6, __half2 &w7
) {
    mtp_fp4x4_to_half2x2(q0, &w0, &w1);
    mtp_fp4x4_to_half2x2(q0 >> 16, &w2, &w3);
    mtp_fp4x4_to_half2x2(q1, &w4, &w5);
    mtp_fp4x4_to_half2x2(q1 >> 16, &w6, &w7);
}

__device__ __forceinline__ float mtp_dot16_pre_h2_u4(
    __half2 w0, __half2 w1, __half2 w2, __half2 w3,
    __half2 w4, __half2 w5, __half2 w6, __half2 w7,
    uint4 x0, uint4 x1
) {
    __half2 xh0, xh1, xh2, xh3, xh4, xh5, xh6, xh7;
    memcpy(&xh0, &x0.x, sizeof(__half2));
    memcpy(&xh1, &x0.y, sizeof(__half2));
    memcpy(&xh2, &x0.z, sizeof(__half2));
    memcpy(&xh3, &x0.w, sizeof(__half2));
    memcpy(&xh4, &x1.x, sizeof(__half2));
    memcpy(&xh5, &x1.y, sizeof(__half2));
    memcpy(&xh6, &x1.z, sizeof(__half2));
    memcpy(&xh7, &x1.w, sizeof(__half2));

    __half2 acc0 = __hmul2(w0, xh0);
    acc0 = __hfma2(w1, xh1, acc0);
    acc0 = __hfma2(w2, xh2, acc0);
    acc0 = __hfma2(w3, xh3, acc0);

    __half2 acc1 = __hmul2(w4, xh4);
    acc1 = __hfma2(w5, xh5, acc1);
    acc1 = __hfma2(w6, xh6, acc1);
    acc1 = __hfma2(w7, xh7, acc1);

    float2 f0 = __half22float2(acc0);
    float2 f1 = __half22float2(acc1);
    return (f0.x + f0.y) + (f1.x + f1.y);
}

__device__ __forceinline__ float mtp_dot16_pre_h2_a16(
    __half2 w0, __half2 w1, __half2 w2, __half2 w3,
    __half2 w4, __half2 w5, __half2 w6, __half2 w7,
    const __half2 * __restrict__ xh
) {
    uint4 x0 = *((const uint4 *)xh);
    uint4 x1 = *((const uint4 *)(xh + 4));
    return mtp_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, x0, x1);
}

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

/* ======================= 2. MTP INPUT FUSION (MtpLayerHC) ======================= */

/*
 * Computes out_res_hc[t, s, row] = bf16(bf16(fc_hidden[row] @ hn[t, s]) + ep[t, row])
 * reading & unpacking fc_hidden ONCE across all 4*B streams (1 <= B <= 4 -> 4..16 vectors)!
 */
template <int B>
__global__ void mtp_fc_hidden_add_batch_kernel(
    const int8_t * __restrict__ fc_hid_q,
    const float * __restrict__ fc_hid_s,
    const uint16_t * __restrict__ hn,      /* [B, 4, 2048] */
    const uint16_t * __restrict__ ep,      /* [B, 2048] */
    uint16_t * __restrict__ out_res_hc     /* [B, 4, 2048] */
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= 2048) return;

    const uint4 *wr = (const uint4 *)(fc_hid_q + (size_t)row * 2048u);
    float acc[B * 4];
    #pragma unroll
    for (int v = 0; v < B * 4; v++) acc[v] = 0.0f;

    for (int i = lane; i < 128; i += 32) {
        uint4 q4 = __ldcs(wr + i);
        uint4 xa[B * 4], xb[B * 4];
        #pragma unroll
        for (int v = 0; v < B * 4; v++) {
            const uint4 *x8 = (const uint4 *)(hn + (size_t)v * 2048u);
            xa[v] = x8[i * 2];
            xb[v] = x8[i * 2 + 1];
        }
        mtp_dot16_i8_bf16u4_multi<B * 4>(q4, xa, xb, acc);
    }

    float sc = fc_hid_s[row];
    #pragma unroll
    for (int b = 0; b < B; b++) {
        float ep_f = qw_bf16_to_f32(ep[(size_t)b * 2048u + (size_t)row]);
        #pragma unroll
        for (int s = 0; s < 4; s++) {
            float tot = warp_sum_f32(acc[b * 4 + s]);
            if (lane == 0) {
                float hf = qw_bf16_to_f32(qw_f32_to_bf16(tot * sc));
                out_res_hc[((size_t)b * 4u + (size_t)s) * 2048u + (size_t)row] = qw_f32_to_bf16(hf + ep_f);
            }
        }
    }
}

template <int B>
__global__ void mtp_fc_hidden_add_batch_large_kernel(
    const int8_t * __restrict__ fc_hid_q,
    const float * __restrict__ fc_hid_s,
    const uint16_t * __restrict__ hn,      /* [B, 4, 2048] */
    const uint16_t * __restrict__ ep,      /* [B, 2048] */
    uint16_t * __restrict__ out_res_hc     /* [B, 4, 2048] */
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= 2048) return;

    const uint4 *wr = (const uint4 *)(fc_hid_q + (size_t)row * 2048u);
    float acc[B * 4];
    #pragma unroll
    for (int v = 0; v < B * 4; v++) acc[v] = 0.0f;

    for (int i = lane; i < 128; i += 32) {
        uint4 q4 = __ldcs(wr + i);
        float w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15;
        mtp_unpack4_i8(q4.x, w0, w1, w2, w3);
        mtp_unpack4_i8(q4.y, w4, w5, w6, w7);
        mtp_unpack4_i8(q4.z, w8, w9, w10, w11);
        mtp_unpack4_i8(q4.w, w12, w13, w14, w15);
        #pragma unroll
        for (int v = 0; v < B * 4; v++) {
            const uint4 *x8 = (const uint4 *)(hn + (size_t)v * 2048u);
            uint4 xa = __ldg(x8 + i * 2);
            uint4 xb = __ldg(x8 + i * 2 + 1);
            float p = mtp_dot4_pre(w0, w1, w2, w3, mtp_bf16_lo(xa.x), mtp_bf16_hi(xa.x), mtp_bf16_lo(xa.y), mtp_bf16_hi(xa.y))
                    + mtp_dot4_pre(w4, w5, w6, w7, mtp_bf16_lo(xa.z), mtp_bf16_hi(xa.z), mtp_bf16_lo(xa.w), mtp_bf16_hi(xa.w));
            p += mtp_dot4_pre(w8, w9, w10, w11, mtp_bf16_lo(xb.x), mtp_bf16_hi(xb.x), mtp_bf16_lo(xb.y), mtp_bf16_hi(xb.y));
            p += mtp_dot4_pre(w12, w13, w14, w15, mtp_bf16_lo(xb.z), mtp_bf16_hi(xb.z), mtp_bf16_lo(xb.w), mtp_bf16_hi(xb.w));
            acc[v] += p;
        }
    }

    float sc = fc_hid_s[row];
    #pragma unroll
    for (int b = 0; b < B; b++) {
        float ep_f = qw_bf16_to_f32(ep[(size_t)b * 2048u + (size_t)row]);
        #pragma unroll
        for (int s = 0; s < 4; s++) {
            float tot = warp_sum_f32(acc[b * 4 + s]);
            if (lane == 0) {
                float hf = qw_bf16_to_f32(qw_f32_to_bf16(tot * sc));
                out_res_hc[((size_t)b * 4u + (size_t)s) * 2048u + (size_t)row] = qw_f32_to_bf16(hf + ep_f);
            }
        }
    }
}

__global__ void mtp_add_ep_chunk_kernel(
    uint16_t * __restrict__ out_res_hc, /* [T, 4, 2048] */
    const uint16_t * __restrict__ ep,   /* [T, 2048] */
    int T
) {
    int t = blockIdx.y;
    int i8 = blockIdx.x * blockDim.x + threadIdx.x; /* 0..1023 */
    if (t >= T || i8 >= 1024) return;
    int d8 = i8 & 255;
    uint4 *hp = (uint4 *)(out_res_hc + (size_t)t * 8192u) + i8;
    const uint4 *ep_p = (const uint4 *)(ep + (size_t)t * 2048u) + d8;
    uint4 hv = *hp;
    uint4 ev = *ep_p;
    uint32_t harr[4] = {hv.x, hv.y, hv.z, hv.w};
    uint32_t earr[4] = {ev.x, ev.y, ev.z, ev.w};
    uint32_t oarr[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        uint16_t o0 = qw_f32_to_bf16(mtp_bf16_lo(harr[j]) + mtp_bf16_lo(earr[j]));
        uint16_t o1 = qw_f32_to_bf16(mtp_bf16_hi(harr[j]) + mtp_bf16_hi(earr[j]));
        oarr[j] = mtp_pack_bf16x2(o0, o1);
    }
    *hp = make_uint4(oarr[0], oarr[1], oarr[2], oarr[3]);
}

/* ======================= 3. BIT-EXACT BATCHED HYPER-CONNECTIONS ======================= */

template <int DO_SCATTER>
__global__ void hc_norm_scatter_batch_kernel(
    uint16_t *res_hc,
    const uint16_t * __restrict__ branch,
    const uint16_t * __restrict__ inject,
    const uint16_t * __restrict__ hc_norm,
    uint16_t *xn_out,
    float eps
) {
    int s = blockIdx.x; /* 0..3 */
    int b = blockIdx.y; /* 0..B-1 */
    int tid = threadIdx.x; /* 0..255 */
    if (s >= 4) return;

    /* Hoist hc_norm HBM load to line 1 to overlap latency with scatter-add + sum_sq barriers! */
    uint4 wv = __ldcs(((const uint4 *)(hc_norm + (size_t)s * 2048u)) + tid);
    uint4 *res4 = (uint4 *)(res_hc + (size_t)b * 8192u + (size_t)s * 2048u);
    uint4 rv = res4[tid];

    float v[8] = {
        mtp_bf16_lo(rv.x), mtp_bf16_hi(rv.x),
        mtp_bf16_lo(rv.y), mtp_bf16_hi(rv.y),
        mtp_bf16_lo(rv.z), mtp_bf16_hi(rv.z),
        mtp_bf16_lo(rv.w), mtp_bf16_hi(rv.w)
    };

    if (DO_SCATTER) {
        float inj = qw_bf16_to_f32(inject[(size_t)b * 4u + (size_t)s]);
        uint4 bv = ((const uint4 *)(branch + (size_t)b * 2048u))[tid];
        float bv_f[8] = {
            mtp_bf16_lo(bv.x), mtp_bf16_hi(bv.x),
            mtp_bf16_lo(bv.y), mtp_bf16_hi(bv.y),
            mtp_bf16_lo(bv.z), mtp_bf16_hi(bv.z),
            mtp_bf16_lo(bv.w), mtp_bf16_hi(bv.w)
        };
        uint16_t r16[8];
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            uint16_t prod = qw_f32_to_bf16(bv_f[j] * inj);
            r16[j] = qw_f32_to_bf16(v[j] + qw_bf16_to_f32(prod));
            v[j] = qw_bf16_to_f32(r16[j]);
        }
        res4[tid] = make_uint4(
            mtp_pack_bf16x2(r16[0], r16[1]), mtp_pack_bf16x2(r16[2], r16[3]),
            mtp_pack_bf16x2(r16[4], r16[5]), mtp_pack_bf16x2(r16[6], r16[7]));
    }

    float sum_sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; j++) sum_sq = fmaf(v[j], v[j], sum_sq);

    __shared__ float smem[8];
    int lane = tid & 31;
    int warp = tid >> 5;
    sum_sq = warp_sum_f32(sum_sq);
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();

    if (warp == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = warp_sum_f32(tot);
        if (lane == 0) smem[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();

    float inv_rms = smem[0];
    float w[8] = {
        mtp_bf16_lo(wv.x), mtp_bf16_hi(wv.x),
        mtp_bf16_lo(wv.y), mtp_bf16_hi(wv.y),
        mtp_bf16_lo(wv.z), mtp_bf16_hi(wv.z),
        mtp_bf16_lo(wv.w), mtp_bf16_hi(wv.w)
    };
    uint16_t o16[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        o16[j] = qw_f32_to_bf16((v[j] * inv_rms) * (1.0f + w[j]));
    }
    ((uint4 *)(xn_out + (size_t)b * 8192u + (size_t)s * 2048u))[tid] = make_uint4(
        mtp_pack_bf16x2(o16[0], o16[1]), mtp_pack_bf16x2(o16[2], o16[3]),
        mtp_pack_bf16x2(o16[4], o16[5]), mtp_pack_bf16x2(o16[6], o16[7]));
}

template <int B>
__global__ void hc_down_inject_i8_batch_kernel(
    const uint16_t * __restrict__ xn,
    const int8_t * __restrict__ mix_down_q,
    const float * __restrict__ mix_down_s,
    const int8_t * __restrict__ block_inject_q,
    const float * __restrict__ block_inject_s,
    uint16_t * __restrict__ lo_out,
    uint16_t * __restrict__ inject_out
) {
    int row = blockIdx.x;
    int tid = threadIdx.x; /* 0..255 */
    int lane = tid & 31;
    int warp = tid >> 5;

    const uint4 *w_row = (row < 256)
        ? (const uint4 *)(mix_down_q + (size_t)row * 8192u)
        : (const uint4 *)(block_inject_q + (size_t)(row - 256) * 8192u);
    uint4 q0 = __ldcs(w_row + tid);
    uint4 q1 = __ldcs(w_row + tid + 256);

    __shared__ float smem[B][8];
    float acc[B];
    #pragma unroll
    for (int b = 0; b < B; b++) acc[b] = 0.0f;
    mtp_dot16_i8_bf16ldg_single<B>(q0, xn, 8192, tid, acc);
    mtp_dot16_i8_bf16ldg_single<B>(q1, xn, 8192, tid + 256, acc);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        float t = warp_sum_f32(acc[b]);
        if (lane == 0) smem[b][warp] = t;
    }
    __syncthreads();

    if (warp < B) {
        float sc = (row < 256) ? mix_down_s[row] : block_inject_s[row - 256];
        int b = warp;
        float tot = (lane < 8) ? smem[b][lane] : 0.0f;
        tot = warp_sum_f32(tot);
        if (lane == 0) {
            uint16_t raw = qw_f32_to_bf16(tot * sc);
            uint16_t scaled = qw_f32_to_bf16(qw_bf16_to_f32(raw) * 0.25f);
            if (row < 256) {
                lo_out[(size_t)b * 256u + (size_t)row] = bf16_silu(scaled);
            } else {
                uint16_t sig = bf16_sigmoid(scaled);
                inject_out[(size_t)b * 4u + (size_t)(row - 256)] = qw_f32_to_bf16(2.0f * qw_bf16_to_f32(sig));
            }
        }
    }
}

template <int B>
__global__ void hc_down_inject_i8_batch_large_kernel(
    const uint16_t * __restrict__ xn,
    const int8_t * __restrict__ mix_down_q,
    const float * __restrict__ mix_down_s,
    const int8_t * __restrict__ block_inject_q,
    const float * __restrict__ block_inject_s,
    uint16_t * __restrict__ lo_out,
    uint16_t * __restrict__ inject_out
) {
    int row = blockIdx.x;
    int tid = threadIdx.x; /* 0..255 */
    int lane = tid & 31;
    int warp = tid >> 5;

    const uint4 *w_row = (row < 256)
        ? (const uint4 *)(mix_down_q + (size_t)row * 8192u)
        : (const uint4 *)(block_inject_q + (size_t)(row - 256) * 8192u);
    uint4 q0 = __ldcs(w_row + tid);
    uint4 q1 = __ldcs(w_row + tid + 256);

    __shared__ float smem[B][8];
    float acc[B];
    #pragma unroll
    for (int b = 0; b < B; b++) acc[b] = 0.0f;
    mtp_dot16_i8_bf16ldg_single<B>(q0, xn, 8192, tid, acc);
    mtp_dot16_i8_bf16ldg_single<B>(q1, xn, 8192, tid + 256, acc);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        float t = warp_sum_f32(acc[b]);
        if (lane == 0) smem[b][warp] = t;
    }
    __syncthreads();

    if (warp < B) {
        float sc = (row < 256) ? mix_down_s[row] : block_inject_s[row - 256];
        int b = warp;
        float tot = (lane < 8) ? smem[b][lane] : 0.0f;
        tot = warp_sum_f32(tot);
        if (lane == 0) {
            uint16_t raw = qw_f32_to_bf16(tot * sc);
            uint16_t scaled = qw_f32_to_bf16(qw_bf16_to_f32(raw) * 0.25f);
            if (row < 256) {
                lo_out[(size_t)b * 256u + (size_t)row] = bf16_silu(scaled);
            } else {
                uint16_t sig = bf16_sigmoid(scaled);
                inject_out[(size_t)b * 4u + (size_t)(row - 256)] = qw_f32_to_bf16(2.0f * qw_bf16_to_f32(sig));
            }
        }
    }
}

/*
 * Wave-balanced batched INT8 HC mix_up [8192, 256] + sigmoid * xn + mean:
 *   1 warp (4 quarter-warps of 8 lanes, 1 per stream s=0..3) per channel d, 2 warps (64 threads)
 *   per CTA -> 1,024 CTAs across 82 SMs (96.1% SM wave balance in 1 wave at 24-26 warps/SM).
 */
template <int B>
__global__ void hc_up_gate_mean_i8_batch_kernel(
    const uint16_t * __restrict__ lo,
    const int8_t * __restrict__ mix_up_q,
    const float * __restrict__ mix_up_s,
    const uint16_t * __restrict__ xn,
    uint16_t * __restrict__ mixed_out
) {
    int tid = threadIdx.x; /* 0..63 */
    int warp = tid >> 5;   /* 0..1 */
    int lane = tid & 31;
    int s = lane >> 3;     /* 0..3 -> stream */
    int ql = lane & 7;     /* 0..7 -> 2 uint4s (32 INT8s) per lane */
    uint32_t qmask = 0xFFu << (s * 8);
    int d = blockIdx.x * 2 + warp;
    if (d >= 2048) return;

    size_t row = (size_t)s * 2048u + (size_t)d;
    const uint4 *wr = (const uint4 *)(mix_up_q + row * 256u);
    uint4 q0 = __ldcs(wr + ql);
    uint4 q1 = __ldcs(wr + ql + 8);

    float a0[B], a1[B];
    #pragma unroll
    for (int b = 0; b < B; b++) { a0[b] = 0.0f; a1[b] = 0.0f; }
    mtp_dot16_i8_bf16ldg_single<B>(q0, lo, 256, ql, a0);
    mtp_dot16_i8_bf16ldg_single<B>(q1, lo, 256, ql + 8, a1);

    float ms = (ql == 0) ? mix_up_s[row] : 0.0f;
    #pragma unroll
    for (int b = 0; b < B; b++) {
        float a = a0[b] + a1[b];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            a += __shfl_down_sync(qmask, a, off, 8);
        }
        float pf = 0.0f;
        if (ql == 0) {
            uint16_t g = bf16_sigmoid(qw_f32_to_bf16(a * ms));
            uint16_t prod = qw_f32_to_bf16(qw_bf16_to_f32(g) * qw_bf16_to_f32(xn[(size_t)b * 8192u + row]));
            pf = qw_bf16_to_f32(prod);
        }
        float p1 = __shfl_sync(0xFFFFFFFFu, pf, 8);
        float p2 = __shfl_sync(0xFFFFFFFFu, pf, 16);
        float p3 = __shfl_sync(0xFFFFFFFFu, pf, 24);
        if (lane == 0) {
            mixed_out[(size_t)b * 2048u + (size_t)d] = qw_f32_to_bf16((((pf + p1) + p2) + p3) * 0.25f);
        }
    }
}

template <int B>
__global__ void hc_up_gate_mean_i8_batch_large_kernel(
    const uint16_t * __restrict__ lo,
    const int8_t * __restrict__ mix_up_q,
    const float * __restrict__ mix_up_s,
    const uint16_t * __restrict__ xn,
    uint16_t * __restrict__ mixed_out
) {
    int tid = threadIdx.x; /* 0..63 */
    int warp = tid >> 5;   /* 0..1 */
    int lane = tid & 31;
    int s = lane >> 3;     /* 0..3 -> stream */
    int ql = lane & 7;     /* 0..7 -> 2 uint4s (32 INT8s) per lane */
    uint32_t qmask = 0xFFu << (s * 8);
    int d = blockIdx.x * 2 + warp;
    if (d >= 2048) return;

    size_t row = (size_t)s * 2048u + (size_t)d;
    const uint4 *wr = (const uint4 *)(mix_up_q + row * 256u);
    uint4 q0 = __ldcs(wr + ql);
    uint4 q1 = __ldcs(wr + ql + 8);
    float ms = (ql == 0) ? mix_up_s[row] : 0.0f;

    float a0[B], a1[B];
    #pragma unroll
    for (int b = 0; b < B; b++) { a0[b] = 0.0f; a1[b] = 0.0f; }
    mtp_dot16_i8_bf16ldg_single<B>(q0, lo, 256, ql, a0);
    mtp_dot16_i8_bf16ldg_single<B>(q1, lo, 256, ql + 8, a1);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        float a = a0[b] + a1[b];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            a += __shfl_down_sync(qmask, a, off, 8);
        }
        float pf = 0.0f;
        if (ql == 0) {
            uint16_t g = bf16_sigmoid(qw_f32_to_bf16(a * ms));
            uint16_t prod = qw_f32_to_bf16(qw_bf16_to_f32(g) * qw_bf16_to_f32(xn[(size_t)b * 8192u + row]));
            pf = qw_bf16_to_f32(prod);
        }
        float p1 = __shfl_sync(0xFFFFFFFFu, pf, 8);
        float p2 = __shfl_sync(0xFFFFFFFFu, pf, 16);
        float p3 = __shfl_sync(0xFFFFFFFFu, pf, 24);
        if (lane == 0) {
            mixed_out[(size_t)b * 2048u + (size_t)d] = qw_f32_to_bf16((((pf + p1) + p2) + p3) * 0.25f);
        }
    }
}

/* ======================= 4. BIT-EXACT BATCHED PLE VERIFY & COMMIT ======================= */

__global__ void ple_gate_batch_kernel(
    const uint16_t * __restrict__ key_normed,
    const uint16_t * __restrict__ query_normed,
    const uint16_t * __restrict__ val,
    uint16_t * __restrict__ gated_out
) {
    int s = blockIdx.x; /* 0..3 */
    int b = blockIdx.y; /* 0..B-1 */
    int tid = threadIdx.x; /* 0..255 */
    if (s >= 4) return;

    uint4 kv = ((const uint4 *)(key_normed + (size_t)b * 8192u + (size_t)s * 2048u))[tid];
    uint4 qv = ((const uint4 *)(query_normed + (size_t)b * 8192u + (size_t)s * 2048u))[tid];
    float dot = 0.0f;
    dot += qw_bf16_to_f32(qw_f32_to_bf16(mtp_bf16_lo(kv.x) * mtp_bf16_lo(qv.x)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(mtp_bf16_hi(kv.x) * mtp_bf16_hi(qv.x)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(mtp_bf16_lo(kv.y) * mtp_bf16_lo(qv.y)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(mtp_bf16_hi(kv.y) * mtp_bf16_hi(qv.y)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(mtp_bf16_lo(kv.z) * mtp_bf16_lo(qv.z)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(mtp_bf16_hi(kv.z) * mtp_bf16_hi(qv.z)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(mtp_bf16_lo(kv.w) * mtp_bf16_lo(qv.w)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(mtp_bf16_hi(kv.w) * mtp_bf16_hi(qv.w)));

    __shared__ float smem[8];
    int lane = tid & 31, warp = tid >> 5;
    dot = warp_sum_f32(dot);
    if (lane == 0) smem[warp] = dot;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = warp_sum_f32(tot);
        if (lane == 0) {
            uint16_t db = qw_f32_to_bf16(tot);
            uint16_t gb = qw_f32_to_bf16(qw_bf16_to_f32(db) * rsqrtf(2048.0f));
            float gf = qw_bf16_to_f32(gb);
            float sign = (gf > 0.0f) ? 1.0f : ((gf < 0.0f) ? -1.0f : 0.0f);
            uint16_t mb = qw_f32_to_bf16(sqrtf(fmaxf(fabsf(gf), 1e-6f)));
            uint16_t sb = qw_f32_to_bf16(qw_bf16_to_f32(mb) * sign);
            smem[0] = qw_bf16_to_f32(bf16_sigmoid(sb));
        }
    }
    __syncthreads();
    float sig = smem[0];
    uint4 vv = ((const uint4 *)(val + (size_t)b * 2048u))[tid];
    uint4 gv;
    gv.x = mtp_pack_bf16x2(qw_f32_to_bf16(sig * mtp_bf16_lo(vv.x)), qw_f32_to_bf16(sig * mtp_bf16_hi(vv.x)));
    gv.y = mtp_pack_bf16x2(qw_f32_to_bf16(sig * mtp_bf16_lo(vv.y)), qw_f32_to_bf16(sig * mtp_bf16_hi(vv.y)));
    gv.z = mtp_pack_bf16x2(qw_f32_to_bf16(sig * mtp_bf16_lo(vv.z)), qw_f32_to_bf16(sig * mtp_bf16_hi(vv.z)));
    gv.w = mtp_pack_bf16x2(qw_f32_to_bf16(sig * mtp_bf16_lo(vv.w)), qw_f32_to_bf16(sig * mtp_bf16_hi(vv.w)));
    ((uint4 *)(gated_out + (size_t)b * 8192u + (size_t)s * 2048u))[tid] = gv;
}

template <int B>
__global__ void ple_dilated_conv_verify_batch_kernel(
    const uint16_t * __restrict__ gated,
    const uint16_t * __restrict__ gated_normed,
    const uint16_t * __restrict__ conv_w,
    uint16_t * __restrict__ conv_state,
    uint16_t * __restrict__ spec_norm_conv,
    uint16_t * __restrict__ res_hc
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;

    uint16_t *st = conv_state + (size_t)c * 9u;
    uint2 wv = ((const uint2 *)conv_w)[c];
    float w0 = mtp_bf16_lo(wv.x), w1 = mtp_bf16_hi(wv.x);
    float w2 = mtp_bf16_lo(wv.y), w3 = mtp_bf16_hi(wv.y);

    uint16_t s[9];
    #pragma unroll
    for (int j = 0; j < 9; j++) s[j] = st[j];

    #pragma unroll
    for (int b = 0; b < B; b++) {
        size_t off = (size_t)b * 8192u + (size_t)c;
        uint16_t cur = gated_normed[off];
        float acc = w0 * qw_bf16_to_f32(s[0]);
        acc = fmaf(w1, qw_bf16_to_f32(s[3]), acc);
        acc = fmaf(w2, qw_bf16_to_f32(s[6]), acc);
        acc = fmaf(w3, qw_bf16_to_f32(cur), acc);
        #pragma unroll
        for (int j = 0; j < 8; j++) s[j] = s[j + 1];
        s[8] = cur;
        if (b == 0) {
            #pragma unroll
            for (int j = 0; j < 9; j++) st[j] = s[j];
        } else if (spec_norm_conv) {
            spec_norm_conv[(size_t)(b - 1) * 8192u + (size_t)c] = cur;
        }
        uint16_t conv_act = bf16_silu(qw_f32_to_bf16(acc));
        uint16_t out_v = qw_f32_to_bf16(qw_bf16_to_f32(gated[off]) + qw_bf16_to_f32(conv_act));
        res_hc[off] = qw_f32_to_bf16(qw_bf16_to_f32(res_hc[off]) + qw_bf16_to_f32(out_v));
    }
}

__global__ void ple_commit_conv_kernel(
    const uint16_t * __restrict__ spec_norm_conv,
    uint16_t * __restrict__ conv_state,
    int n_extra
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;
    uint16_t *st = conv_state + (size_t)c * 9u;
    uint16_t s[9];
    #pragma unroll
    for (int j = 0; j < 9; j++) s[j] = st[j];
    for (int t = 0; t < n_extra; t++) {
        #pragma unroll
        for (int j = 0; j < 8; j++) s[j] = s[j + 1];
        s[8] = spec_norm_conv[(size_t)t * 8192u + (size_t)c];
    }
    #pragma unroll
    for (int j = 0; j < 9; j++) st[j] = s[j];
}

/* ======================= 5. BIT-EXACT BATCHED GDN VERIFY & COMMIT ======================= */

template <int B>
__global__ void gdn_conv1d_verify_batch_kernel(
    const uint16_t * __restrict__ qkv_in,
    const uint16_t * __restrict__ conv_w,
    uint16_t * __restrict__ conv_state,
    uint16_t * __restrict__ qkv_out,
    uint16_t * __restrict__ spec_qkv_in
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;

    uint16_t *st = conv_state + (size_t)c * 3u;
    uint2 wv = ((const uint2 *)conv_w)[c];
    float w0 = mtp_bf16_lo(wv.x), w1 = mtp_bf16_hi(wv.x);
    float w2 = mtp_bf16_lo(wv.y), w3 = mtp_bf16_hi(wv.y);
    uint16_t s0 = st[0], s1 = st[1], s2 = st[2];

    #pragma unroll
    for (int b = 0; b < B; b++) {
        size_t off = (size_t)b * 8192u + (size_t)c;
        uint16_t x = qkv_in[off];
        float acc = w0 * qw_bf16_to_f32(s0);
        acc = fmaf(w1, qw_bf16_to_f32(s1), acc);
        acc = fmaf(w2, qw_bf16_to_f32(s2), acc);
        acc = fmaf(w3, qw_bf16_to_f32(x), acc);
        s0 = s1; s1 = s2; s2 = x;
        if (b == 0) {
            st[0] = s0; st[1] = s1; st[2] = s2;
        } else if (spec_qkv_in) {
            spec_qkv_in[(size_t)(b - 1) * 8192u + (size_t)c] = x;
        }
        qkv_out[off] = bf16_silu(qw_f32_to_bf16(acc));
    }
}

/*
 * Wave-balanced register-tiled batched GDN verify:
 *   grid = (16, 32) = 512 CTAs x 64 threads (8 vd cols/CTA = exact 32B sector, 89.3% SM balance).
 *   Hoists Q/K L2-norm + beta/decay + spec save across all B tokens before the serial recurrence loop,
 *   cutting barrier count from 6*B-1 to 2*B+3 while reading/writing S[32,128,128] ONCE.
 */
template <int B>
__global__ void gdn_recurrent_verify_batch_kernel(
    const uint16_t * __restrict__ qkv_conv,
    const uint16_t * __restrict__ b_in,
    const uint16_t * __restrict__ a_in,
    const uint16_t * __restrict__ a_log,
    const uint16_t * __restrict__ dt_bias,
    float * __restrict__ state,
    uint16_t * __restrict__ core_out,
    uint16_t * __restrict__ spec_qkv_conv,
    uint16_t * __restrict__ spec_a,
    uint16_t * __restrict__ spec_b
) {
    int tile = blockIdx.x; /* 0..15 -> 8 vd cols */
    int vh = blockIdx.y;   /* 0..31 */
    int tid = threadIdx.x; /* 0..63 */
    int hw = tid >> 4;     /* 0..3 */
    int hl = tid & 15;     /* 0..15 */
    uint32_t hmask = (tid & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    int kh = vh >> 1;

    __shared__ float s_q[B][128];
    __shared__ float s_k[B][128];
    __shared__ float s_red_q[B][4];
    __shared__ float s_red_k[B][4];
    __shared__ float s_red_kv[8][8];
    __shared__ float s_red_out[B][8][8];
    __shared__ float s_delta[8];
    __shared__ float s_decay[B];
    __shared__ float s_beta[B];

    int vd_off = tid & 7;
    int kd_grp = tid >> 3;
    int vd = tile * 8 + vd_off;
    float *S = state + (size_t)vh * (128u * 128u) + (size_t)vd;

    float r_s[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        int kd = kd_grp + i * 8;
        r_s[i] = S[(size_t)kd * 128u];
    }

    int i0 = (hw << 5) + hl;
    int i1 = i0 + 16;
    float q0_arr[B], q1_arr[B], k0_arr[B], k1_arr[B];
    #pragma unroll
    for (int t = 0; t < B; t++) {
        const uint16_t *qkv_t = qkv_conv + (size_t)t * 8192u;
        const uint16_t *q_src = qkv_t + (size_t)kh * 128u;
        const uint16_t *k_src = qkv_t + 2048u + (size_t)kh * 128u;
        const uint16_t *v_src = qkv_t + 4096u + (size_t)vh * 128u;

        if (t > 0 && tile == 0 && spec_qkv_conv) {
            uint16_t *dst_qkv = spec_qkv_conv + (size_t)(t - 1) * 8192u;
            dst_qkv[4096u + (size_t)vh * 128u + (size_t)tid] = v_src[tid];
            dst_qkv[4096u + (size_t)vh * 128u + (size_t)(tid + 64)] = v_src[tid + 64];
            if ((vh & 1) == 0) {
                dst_qkv[(size_t)kh * 128u + (size_t)tid] = q_src[tid];
                dst_qkv[(size_t)kh * 128u + (size_t)(tid + 64)] = q_src[tid + 64];
                dst_qkv[2048u + (size_t)kh * 128u + (size_t)tid] = k_src[tid];
                dst_qkv[2048u + (size_t)kh * 128u + (size_t)(tid + 64)] = k_src[tid + 64];
            }
            if (tid == 0) {
                spec_a[(size_t)(t - 1) * 32u + (size_t)vh] = a_in[(size_t)t * 32u + (size_t)vh];
                spec_b[(size_t)(t - 1) * 32u + (size_t)vh] = b_in[(size_t)t * 32u + (size_t)vh];
            }
        }

        float q0 = qw_bf16_to_f32(q_src[i0]);
        float q1 = qw_bf16_to_f32(q_src[i1]);
        float k0 = qw_bf16_to_f32(k_src[i0]);
        float k1 = qw_bf16_to_f32(k_src[i1]);
        q0_arr[t] = q0; q1_arr[t] = q1;
        k0_arr[t] = k0; k1_arr[t] = k1;

        float qsq = q0 * q0 + q1 * q1;
        float ksq = k0 * k0 + k1 * k1;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            qsq += __shfl_down_sync(hmask, qsq, off, 16);
            ksq += __shfl_down_sync(hmask, ksq, off, 16);
        }
        if (hl == 0) {
            s_red_q[t][hw] = qsq;
            s_red_k[t][hw] = ksq;
        }
    }
    __syncthreads();

    if (tid < B) {
        int t = tid;
        float q_tot = s_red_q[t][0] + s_red_q[t][1] + s_red_q[t][2] + s_red_q[t][3];
        float k_tot = s_red_k[t][0] + s_red_k[t][1] + s_red_k[t][2] + s_red_k[t][3];
        s_red_q[t][0] = rsqrtf(q_tot + 1e-6f) * rsqrtf(128.0f);
        s_red_k[t][0] = rsqrtf(k_tot + 1e-6f);

        s_beta[t] = qw_bf16_to_f32(bf16_sigmoid(b_in[(size_t)t * 32u + (size_t)vh]));
        float a_plus_dt = qw_bf16_to_f32(a_in[(size_t)t * 32u + (size_t)vh]) + qw_bf16_to_f32(dt_bias[vh]);
        float sp = (a_plus_dt > 20.0f) ? a_plus_dt : log1pf(expf(a_plus_dt));
        float g = -expf(qw_bf16_to_f32(a_log[vh])) * sp;
        s_decay[t] = expf(g);
    }
    __syncthreads();

    #pragma unroll
    for (int t = 0; t < B; t++) {
        float rqs = s_red_q[t][0];
        float rks = s_red_k[t][0];
        s_q[t][i0] = q0_arr[t] * rqs;
        s_q[t][i1] = q1_arr[t] * rqs;
        s_k[t][i0] = k0_arr[t] * rks;
        s_k[t][i1] = k1_arr[t] * rks;
    }
    __syncthreads();

    #pragma unroll
    for (int t = 0; t < B; t++) {
        const uint16_t *v_src = qkv_conv + (size_t)t * 8192u + 4096u + (size_t)vh * 128u;
        float decay = s_decay[t];
        float beta = s_beta[t];
        float kv_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            int kd = kd_grp + i * 8;
            float sv = r_s[i] * decay;
            r_s[i] = sv;
            kv_part = fmaf(sv, s_k[t][kd], kv_part);
        }
        s_red_kv[kd_grp][vd_off] = kv_part;
        __syncthreads();

        if (kd_grp == 0) {
            float kv_mem = s_red_kv[0][vd_off] + s_red_kv[1][vd_off] + s_red_kv[2][vd_off] + s_red_kv[3][vd_off]
                         + s_red_kv[4][vd_off] + s_red_kv[5][vd_off] + s_red_kv[6][vd_off] + s_red_kv[7][vd_off];
            s_delta[vd_off] = (qw_bf16_to_f32(v_src[vd]) - kv_mem) * beta;
        }
        __syncthreads();

        float delta = s_delta[vd_off];
        float out_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            int kd = kd_grp + i * 8;
            float sv = fmaf(s_k[t][kd], delta, r_s[i]);
            r_s[i] = sv;
            if (t == 0) {
                S[(size_t)kd * 128u] = sv;
            }
            out_part = fmaf(sv, s_q[t][kd], out_part);
        }
        s_red_out[t][kd_grp][vd_off] = out_part;
    }
    __syncthreads();

    if (kd_grp == 0) {
        #pragma unroll
        for (int t = 0; t < B; t++) {
            float out_v = s_red_out[t][0][vd_off] + s_red_out[t][1][vd_off] + s_red_out[t][2][vd_off] + s_red_out[t][3][vd_off]
                        + s_red_out[t][4][vd_off] + s_red_out[t][5][vd_off] + s_red_out[t][6][vd_off] + s_red_out[t][7][vd_off];
            core_out[(size_t)t * 4096u + (size_t)vh * 128u + (size_t)vd] = qw_f32_to_bf16(out_v);
        }
    }
}

template <int B>
__global__ void gdn_recurrent_verify_batch_large_kernel(
    const uint16_t * __restrict__ qkv_conv,
    const uint16_t * __restrict__ b_in,
    const uint16_t * __restrict__ a_in,
    const uint16_t * __restrict__ a_log,
    const uint16_t * __restrict__ dt_bias,
    float * __restrict__ state,
    uint16_t * __restrict__ core_out,
    uint16_t * __restrict__ spec_qkv_conv,
    uint16_t * __restrict__ spec_a,
    uint16_t * __restrict__ spec_b
) {
    int tile = blockIdx.x; /* 0..15 -> 8 vd cols */
    int vh = blockIdx.y;   /* 0..31 */
    int tid = threadIdx.x; /* 0..63 */
    int hw = tid >> 4;     /* 0..3 */
    int hl = tid & 15;     /* 0..15 */
    uint32_t hmask = (tid & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    int kh = vh >> 1;

    __shared__ float s_q[B][128];
    __shared__ float s_k[B][128];
    __shared__ float s_red_q[B][4];
    __shared__ float s_red_k[B][4];
    __shared__ float s_red_kv[8][8];
    __shared__ float s_red_out[B][8][8];
    __shared__ float s_delta[8];
    __shared__ float s_decay[B];
    __shared__ float s_beta[B];

    int vd_off = tid & 7;
    int kd_grp = tid >> 3;
    int vd = tile * 8 + vd_off;
    float *S = state + (size_t)vh * (128u * 128u) + (size_t)vd;

    float r_s[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        int kd = kd_grp + i * 8;
        r_s[i] = S[(size_t)kd * 128u];
    }

    int i0 = (hw << 5) + hl;
    int i1 = i0 + 16;
    #pragma unroll
    for (int t = 0; t < B; t++) {
        const uint16_t *qkv_t = qkv_conv + (size_t)t * 8192u;
        const uint16_t *q_src = qkv_t + (size_t)kh * 128u;
        const uint16_t *k_src = qkv_t + 2048u + (size_t)kh * 128u;
        const uint16_t *v_src = qkv_t + 4096u + (size_t)vh * 128u;

        if (t > 0 && tile == 0 && spec_qkv_conv) {
            uint16_t *dst_qkv = spec_qkv_conv + (size_t)(t - 1) * 8192u;
            dst_qkv[4096u + (size_t)vh * 128u + (size_t)tid] = v_src[tid];
            dst_qkv[4096u + (size_t)vh * 128u + (size_t)(tid + 64)] = v_src[tid + 64];
            if ((vh & 1) == 0) {
                dst_qkv[(size_t)kh * 128u + (size_t)tid] = q_src[tid];
                dst_qkv[(size_t)kh * 128u + (size_t)(tid + 64)] = q_src[tid + 64];
                dst_qkv[2048u + (size_t)kh * 128u + (size_t)tid] = k_src[tid];
                dst_qkv[2048u + (size_t)kh * 128u + (size_t)(tid + 64)] = k_src[tid + 64];
            }
            if (tid == 0) {
                spec_a[(size_t)(t - 1) * 32u + (size_t)vh] = a_in[(size_t)t * 32u + (size_t)vh];
                spec_b[(size_t)(t - 1) * 32u + (size_t)vh] = b_in[(size_t)t * 32u + (size_t)vh];
            }
        }

        float q0 = qw_bf16_to_f32(q_src[i0]);
        float q1 = qw_bf16_to_f32(q_src[i1]);
        float k0 = qw_bf16_to_f32(k_src[i0]);
        float k1 = qw_bf16_to_f32(k_src[i1]);
        s_q[t][i0] = q0; s_q[t][i1] = q1;
        s_k[t][i0] = k0; s_k[t][i1] = k1;

        float qsq = q0 * q0 + q1 * q1;
        float ksq = k0 * k0 + k1 * k1;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            qsq += __shfl_down_sync(hmask, qsq, off, 16);
            ksq += __shfl_down_sync(hmask, ksq, off, 16);
        }
        if (hl == 0) {
            s_red_q[t][hw] = qsq;
            s_red_k[t][hw] = ksq;
        }
    }
    __syncthreads();

    if (tid < B) {
        int t = tid;
        float q_tot = s_red_q[t][0] + s_red_q[t][1] + s_red_q[t][2] + s_red_q[t][3];
        float k_tot = s_red_k[t][0] + s_red_k[t][1] + s_red_k[t][2] + s_red_k[t][3];
        s_red_q[t][0] = rsqrtf(q_tot + 1e-6f) * rsqrtf(128.0f);
        s_red_k[t][0] = rsqrtf(k_tot + 1e-6f);

        s_beta[t] = qw_bf16_to_f32(bf16_sigmoid(b_in[(size_t)t * 32u + (size_t)vh]));
        float a_plus_dt = qw_bf16_to_f32(a_in[(size_t)t * 32u + (size_t)vh]) + qw_bf16_to_f32(dt_bias[vh]);
        float sp = (a_plus_dt > 20.0f) ? a_plus_dt : log1pf(expf(a_plus_dt));
        float g = -expf(qw_bf16_to_f32(a_log[vh])) * sp;
        s_decay[t] = expf(g);
    }
    __syncthreads();

    #pragma unroll
    for (int t = 0; t < B; t++) {
        float rqs = s_red_q[t][0];
        float rks = s_red_k[t][0];
        s_q[t][i0] *= rqs;
        s_q[t][i1] *= rqs;
        s_k[t][i0] *= rks;
        s_k[t][i1] *= rks;
    }
    __syncthreads();

    #pragma unroll
    for (int t = 0; t < B; t++) {
        const uint16_t *v_src = qkv_conv + (size_t)t * 8192u + 4096u + (size_t)vh * 128u;
        float decay = s_decay[t];
        float beta = s_beta[t];
        float kv_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            int kd = kd_grp + i * 8;
            float sv = r_s[i] * decay;
            r_s[i] = sv;
            kv_part = fmaf(sv, s_k[t][kd], kv_part);
        }
        s_red_kv[kd_grp][vd_off] = kv_part;
        __syncthreads();

        if (kd_grp == 0) {
            float kv_mem = s_red_kv[0][vd_off] + s_red_kv[1][vd_off] + s_red_kv[2][vd_off] + s_red_kv[3][vd_off]
                         + s_red_kv[4][vd_off] + s_red_kv[5][vd_off] + s_red_kv[6][vd_off] + s_red_kv[7][vd_off];
            s_delta[vd_off] = (qw_bf16_to_f32(v_src[vd]) - kv_mem) * beta;
        }
        __syncthreads();

        float delta = s_delta[vd_off];
        float out_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            int kd = kd_grp + i * 8;
            float sv = fmaf(s_k[t][kd], delta, r_s[i]);
            r_s[i] = sv;
            if (t == 0) {
                S[(size_t)kd * 128u] = sv;
            }
            out_part = fmaf(sv, s_q[t][kd], out_part);
        }
        s_red_out[t][kd_grp][vd_off] = out_part;
    }
    __syncthreads();

    if (kd_grp == 0) {
        #pragma unroll
        for (int t = 0; t < B; t++) {
            float out_v = s_red_out[t][0][vd_off] + s_red_out[t][1][vd_off] + s_red_out[t][2][vd_off] + s_red_out[t][3][vd_off]
                        + s_red_out[t][4][vd_off] + s_red_out[t][5][vd_off] + s_red_out[t][6][vd_off] + s_red_out[t][7][vd_off];
            core_out[(size_t)t * 4096u + (size_t)vh * 128u + (size_t)vd] = qw_f32_to_bf16(out_v);
        }
    }
}

__global__ void gdn_rmsnorm_gated_d128_batch_kernel(
    const uint16_t * __restrict__ x,
    const uint16_t * __restrict__ z,
    const uint16_t * __restrict__ w,
    uint16_t * __restrict__ out,
    float eps
) {
    int h = blockIdx.x;    /* 0..31 -> 1 warp/head across SMs */
    int b = blockIdx.y;    /* 0..B-1 */
    int lane = threadIdx.x; /* 0..31 */
    if (h >= 32) return;

    size_t off = (size_t)b * 4096u + (size_t)h * 128u;
    uint2 xv = ((const uint2 *)(x + off))[lane];
    uint2 zv = ((const uint2 *)(z + off))[lane];
    uint2 wv = ((const uint2 *)w)[lane];

    float xf[4] = { mtp_bf16_lo(xv.x), mtp_bf16_hi(xv.x), mtp_bf16_lo(xv.y), mtp_bf16_hi(xv.y) };
    float zf[4] = { mtp_bf16_lo(zv.x), mtp_bf16_hi(zv.x), mtp_bf16_lo(zv.y), mtp_bf16_hi(zv.y) };
    float wf[4] = { mtp_bf16_lo(wv.x), mtp_bf16_hi(wv.x), mtp_bf16_lo(wv.y), mtp_bf16_hi(wv.y) };

    float sum_sq = xf[0] * xf[0] + xf[1] * xf[1] + xf[2] * xf[2] + xf[3] * xf[3];
    sum_sq = warp_sum_f32(sum_sq);
    float inv_rms = __shfl_sync(0xFFFFFFFFu, rsqrtf(sum_sq * (1.0f / 128.0f) + eps), 0);

    uint16_t o16[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        uint16_t xn = qw_f32_to_bf16(xf[j] * inv_rms);
        uint16_t xw = qw_f32_to_bf16(wf[j] * qw_bf16_to_f32(xn));
        float g = f32_sigmoid(zf[j]);
        o16[j] = qw_f32_to_bf16(qw_bf16_to_f32(xw) * g);
    }
    ((uint2 *)(out + off))[lane] = make_uint2(mtp_pack_bf16x2(o16[0], o16[1]), mtp_pack_bf16x2(o16[2], o16[3]));
}

/* Single-launch commit of all 30 GDN layers' recurrent state for n_extra (1..3) accepted draft tokens. */
__global__ void gdn_commit_all_states_kernel(
    float *const * __restrict__ d_gdn_state_ptrs,
    const uint16_t * __restrict__ spec_qkv_conv_all,
    const uint16_t * __restrict__ spec_a_all,
    const uint16_t * __restrict__ spec_b_all,
    const uint16_t *const * __restrict__ d_a_log_ptrs,
    const uint16_t *const * __restrict__ d_dt_bias_ptrs,
    int n_extra
) {
    int tile = blockIdx.x; /* 0..15 */
    int vh = blockIdx.y;   /* 0..31 */
    int gi = blockIdx.z;   /* 0..29 */
    int tid = threadIdx.x; /* 0..63 */
    int hw = tid >> 4;     /* 0..3 */
    int hl = tid & 15;     /* 0..15 */
    uint32_t hmask = (tid & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    int kh = vh >> 1;

    __shared__ float s_k[128];
    __shared__ float s_red_k[4];
    __shared__ float s_red[8][8];
    __shared__ float s_delta[8];
    __shared__ float s_decay;
    __shared__ float s_beta;

    const int max_ext = QW_MTP_MAX_VERIFY - 1;
    const uint16_t *qkv_base = spec_qkv_conv_all + (size_t)gi * (size_t)max_ext * 8192u;
    const uint16_t *a_base = spec_a_all + (size_t)gi * (size_t)max_ext * 32u;
    const uint16_t *b_base = spec_b_all + (size_t)gi * (size_t)max_ext * 32u;
    const uint16_t *a_log = d_a_log_ptrs[gi];
    const uint16_t *dt_bias = d_dt_bias_ptrs[gi];

    int vd_off = tid & 7;
    int kd_grp = tid >> 3;
    int vd = tile * 8 + vd_off;
    float *S = d_gdn_state_ptrs[gi] + (size_t)vh * (128u * 128u) + (size_t)vd;

    float r_s[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        int kd = kd_grp + i * 8;
        r_s[i] = S[(size_t)kd * 128u];
    }

    int i0 = (hw << 5) + hl;
    int i1 = i0 + 16;
    for (int t = 0; t < n_extra; t++) {
        const uint16_t *qkv_t = qkv_base + (size_t)t * 8192u;
        const uint16_t *k_src = qkv_t + 2048u + (size_t)kh * 128u;
        const uint16_t *v_src = qkv_t + 4096u + (size_t)vh * 128u;

        float k0 = qw_bf16_to_f32(k_src[i0]);
        float k1 = qw_bf16_to_f32(k_src[i1]);
        float ksq = k0 * k0 + k1 * k1;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            ksq += __shfl_down_sync(hmask, ksq, off, 16);
        }
        if (hl == 0) s_red_k[hw] = ksq;
        __syncthreads();

        if (tid == 0) {
            float k_tot = s_red_k[0] + s_red_k[1] + s_red_k[2] + s_red_k[3];
            s_red_k[0] = rsqrtf(k_tot + 1e-6f);
            s_beta = qw_bf16_to_f32(bf16_sigmoid(b_base[(size_t)t * 32u + (size_t)vh]));
            float a_plus_dt = qw_bf16_to_f32(a_base[(size_t)t * 32u + (size_t)vh]) + qw_bf16_to_f32(dt_bias[vh]);
            float sp = (a_plus_dt > 20.0f) ? a_plus_dt : log1pf(expf(a_plus_dt));
            float g = -expf(qw_bf16_to_f32(a_log[vh])) * sp;
            s_decay = expf(g);
        }
        __syncthreads();

        float rks = s_red_k[0];
        s_k[i0] = k0 * rks;
        s_k[i1] = k1 * rks;
        __syncthreads();

        float decay = s_decay;
        float beta = s_beta;
        float kv_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            int kd = kd_grp + i * 8;
            float sv = r_s[i] * decay;
            r_s[i] = sv;
            kv_part = fmaf(sv, s_k[kd], kv_part);
        }
        s_red[kd_grp][vd_off] = kv_part;
        __syncthreads();

        if (kd_grp == 0) {
            float kv_mem = s_red[0][vd_off] + s_red[1][vd_off] + s_red[2][vd_off] + s_red[3][vd_off]
                         + s_red[4][vd_off] + s_red[5][vd_off] + s_red[6][vd_off] + s_red[7][vd_off];
            s_delta[vd_off] = (qw_bf16_to_f32(v_src[vd]) - kv_mem) * beta;
        }
        __syncthreads();

        float delta = s_delta[vd_off];
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            int kd = kd_grp + i * 8;
            r_s[i] = fmaf(s_k[kd], delta, r_s[i]);
        }
        if (t + 1 < n_extra) __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 16; i++) {
        int kd = kd_grp + i * 8;
        S[(size_t)kd * 128u] = r_s[i];
    }
}

__global__ void gdn_commit_all_convs_kernel(
    uint16_t *const * __restrict__ d_gdn_conv_ptrs,
    const uint16_t * __restrict__ spec_qkv_in_all,
    int n_extra
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int gi = blockIdx.y; /* 0..29 */
    if (c >= 8192 || gi >= 30) return;

    const int max_ext = QW_MTP_MAX_VERIFY - 1;
    uint16_t *st = d_gdn_conv_ptrs[gi] + (size_t)c * 3u;
    const uint16_t *src = spec_qkv_in_all + (size_t)gi * (size_t)max_ext * 8192u;
    uint16_t s0 = st[0], s1 = st[1], s2 = st[2];
    for (int t = 0; t < n_extra; t++) {
        s0 = s1; s1 = s2; s2 = src[(size_t)t * 8192u + (size_t)c];
    }
    st[0] = s0; st[1] = s1; st[2] = s2;
}

/* ======================= 6. BIT-EXACT BATCHED MoE (NVFP4 + INT8 SHARED) ======================= */

/*
 * Single-unpack batched router_gate [256] + shared_gate/up [512] + shared_gate_inp [1] for ALL B=1..8.
 * Unpacks weights ONCE and shares BF16->FP32 conversion across paired rows (0-ULP bit-exact).
 */
template <int B>
__global__ void moe_router_shared_gate_up_i8_batch_kernel(
    const uint16_t * __restrict__ cur,
    const int8_t * __restrict__ router_gate_q, const float * __restrict__ router_gate_s,
    const int8_t * __restrict__ shared_gate_q, const float * __restrict__ shared_gate_s,
    const int8_t * __restrict__ shared_up_q, const float * __restrict__ shared_up_s,
    const int8_t * __restrict__ shared_gate_inp_q, const float * __restrict__ shared_gate_inp_s,
    uint16_t * __restrict__ router_logits_out,
    uint16_t * __restrict__ sh_act_out,
    uint16_t * __restrict__ sh_scalar_out
) {
    int tid = threadIdx.x; /* 0..127 -> 128 * 16 = 2048 */
    int warp = tid >> 5;
    int lane = tid & 31;
    int bid = blockIdx.x;

    __shared__ float s_g[B][4];
    __shared__ float s_u[B][4];

    if (bid < 128) {
        int r0 = bid * 2;
        uint4 w0 = __ldcs(((const uint4 *)(router_gate_q + (size_t)r0 * 2048u)) + tid);
        uint4 w1 = __ldcs(((const uint4 *)(router_gate_q + (size_t)(r0 + 1) * 2048u)) + tid);
        float a0[B], a1[B];
        #pragma unroll
        for (int b = 0; b < B; b++) { a0[b] = 0.0f; a1[b] = 0.0f; }
        mtp_dot16_i8_bf16ldg_pair<B>(w0, w1, cur, 2048, tid, a0, a1);
        #pragma unroll
        for (int b = 0; b < B; b++) {
            float t0 = warp_sum_f32(a0[b]);
            float t1 = warp_sum_f32(a1[b]);
            if (lane == 0) { s_g[b][warp] = t0; s_u[b][warp] = t1; }
        }
        __syncthreads();
        if (warp == 0 && lane < B) {
            int b = lane;
            float sc0 = router_gate_s[r0], sc1 = router_gate_s[r0 + 1];
            router_logits_out[(size_t)b * 256u + (size_t)r0] =
                qw_f32_to_bf16((s_g[b][0] + s_g[b][1] + s_g[b][2] + s_g[b][3]) * sc0);
            router_logits_out[(size_t)b * 256u + (size_t)(r0 + 1)] =
                qw_f32_to_bf16((s_u[b][0] + s_u[b][1] + s_u[b][2] + s_u[b][3]) * sc1);
        }
    } else if (bid < 640) {
        int row = bid - 128;
        uint4 wg = __ldcs(((const uint4 *)(shared_gate_q + (size_t)row * 2048u)) + tid);
        uint4 wu = __ldcs(((const uint4 *)(shared_up_q + (size_t)row * 2048u)) + tid);
        float ga[B], ua[B];
        #pragma unroll
        for (int b = 0; b < B; b++) { ga[b] = 0.0f; ua[b] = 0.0f; }
        mtp_dot16_i8_bf16ldg_pair<B>(wg, wu, cur, 2048, tid, ga, ua);
        #pragma unroll
        for (int b = 0; b < B; b++) {
            float tg = warp_sum_f32(ga[b]);
            float tu = warp_sum_f32(ua[b]);
            if (lane == 0) { s_g[b][warp] = tg; s_u[b][warp] = tu; }
        }
        __syncthreads();
        if (warp == 0 && lane < B) {
            int b = lane;
            float sg = shared_gate_s[row], su = shared_up_s[row];
            float gf = qw_bf16_to_f32(qw_f32_to_bf16((s_g[b][0] + s_g[b][1] + s_g[b][2] + s_g[b][3]) * sg));
            float uf = qw_bf16_to_f32(qw_f32_to_bf16((s_u[b][0] + s_u[b][1] + s_u[b][2] + s_u[b][3]) * su));
            sh_act_out[(size_t)b * 512u + (size_t)row] = qw_f32_to_bf16(f32_silu(gf) * uf);
        }
    } else if (bid == 640) {
        uint4 wr = __ldcs(((const uint4 *)shared_gate_inp_q) + tid);
        float acc[B];
        #pragma unroll
        for (int b = 0; b < B; b++) acc[b] = 0.0f;
        mtp_dot16_i8_bf16ldg_single<B>(wr, cur, 2048, tid, acc);
        #pragma unroll
        for (int b = 0; b < B; b++) {
            float tot = warp_sum_f32(acc[b]);
            if (lane == 0) s_g[b][warp] = tot;
        }
        __syncthreads();
        if (warp == 0 && lane < B) {
            int b = lane;
            float sc = shared_gate_inp_s[0];
            sh_scalar_out[b] = qw_f32_to_bf16((s_g[b][0] + s_g[b][1] + s_g[b][2] + s_g[b][3]) * sc);
        }
    }
}

__device__ __forceinline__ int32_t mtp_warp_router_topk_all8(
    const uint16_t * __restrict__ router_logits,
    int lane,
    int write_out,
    int32_t * __restrict__ top_idx_out,
    uint16_t * __restrict__ top_w_out
) {
    uint4 lv = ((const uint4 *)router_logits)[lane];
    float raw[8] = {
        mtp_bf16_lo(lv.x), mtp_bf16_hi(lv.x),
        mtp_bf16_lo(lv.y), mtp_bf16_hi(lv.y),
        mtp_bf16_lo(lv.z), mtp_bf16_hi(lv.z),
        mtp_bf16_lo(lv.w), mtp_bf16_hi(lv.w)
    };
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        v[j] = isfinite(raw[j]) ? raw[j] : -INFINITY;
    }

    int base = lane << 3;
    uint32_t used = 0u;
    float my_top_v = -INFINITY;
    int32_t my_top_i = 0;
    float top0_v = -INFINITY;

    #pragma unroll
    for (int k = 0; k < 8; k++) {
        float bv = -INFINITY;
        int32_t bi = 256;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            if ((used & (1u << j)) == 0u) {
                float val = v[j];
                int32_t idx = base + j;
                if (val > bv || (val == bv && idx < bi)) {
                    bv = val;
                    bi = idx;
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        float win_v = __shfl_sync(0xFFFFFFFFu, bv, 0);
        int32_t win_i = __shfl_sync(0xFFFFFFFFu, bi, 0);
        if (k == 0) top0_v = win_v;
        if (k == lane) {
            my_top_v = win_v;
            my_top_i = win_i;
        }
        int local_j = win_i - base;
        if (local_j >= 0 && local_j < 8) {
            used |= (1u << local_j);
        }
    }

    if (write_out && lane < 8) {
        float m = top0_v;
        float e = (isfinite(m) && isfinite(my_top_v)) ? expf(my_top_v - m) : 0.0f;
        float tot = e;
        tot += __shfl_xor_sync(0x000000FFu, tot, 1);
        tot += __shfl_xor_sync(0x000000FFu, tot, 2);
        tot += __shfl_xor_sync(0x000000FFu, tot, 4);
        float w = (tot > 0.0f && isfinite(tot)) ? (e / tot) : 0.125f;
        top_idx_out[lane] = my_top_i;
        top_w_out[lane] = qw_f32_to_bf16(w);
    }
    return my_top_i;
}

__device__ __forceinline__ int32_t mtp_warp_router_topk(
    const uint16_t * __restrict__ router_logits,
    int lane,
    int n_iters,
    int write_out,
    int32_t * __restrict__ top_idx_out,
    uint16_t * __restrict__ top_w_out
) {
    uint4 lv = ((const uint4 *)router_logits)[lane];
    float raw[8] = {
        mtp_bf16_lo(lv.x), mtp_bf16_hi(lv.x),
        mtp_bf16_lo(lv.y), mtp_bf16_hi(lv.y),
        mtp_bf16_lo(lv.z), mtp_bf16_hi(lv.z),
        mtp_bf16_lo(lv.w), mtp_bf16_hi(lv.w)
    };
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        v[j] = isfinite(raw[j]) ? raw[j] : -INFINITY;
    }

    int base = lane << 3;
    uint32_t used = 0u;
    float my_top_v = -INFINITY;
    int32_t my_top_i = 0;
    float top0_v = -INFINITY;
    int32_t top0_i = 0;
    int32_t last_i = 0;

    for (int k = 0; k < n_iters; k++) {
        float bv = -INFINITY;
        int32_t bi = 256;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            if ((used & (1u << j)) == 0u) {
                float val = v[j];
                int32_t idx = base + j;
                if (val > bv || (val == bv && idx < bi)) {
                    bv = val;
                    bi = idx;
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        float win_v = __shfl_sync(0xFFFFFFFFu, bv, 0);
        int32_t win_i = __shfl_sync(0xFFFFFFFFu, bi, 0);
        if (k == 0) {
            top0_v = win_v;
            top0_i = win_i;
        }
        if (k == lane) {
            my_top_v = win_v;
            my_top_i = win_i;
        }
        last_i = win_i;
        int local_j = win_i - base;
        if (local_j >= 0 && local_j < 8) {
            used |= (1u << local_j);
        }
    }

    if (write_out && lane < 8) {
        float m = top0_v;
        float e = (isfinite(m) && isfinite(my_top_v)) ? expf(my_top_v - m) : 0.0f;
        float tot = e;
        tot += __shfl_xor_sync(0x000000FFu, tot, 1);
        tot += __shfl_xor_sync(0x000000FFu, tot, 2);
        tot += __shfl_xor_sync(0x000000FFu, tot, 4);
        float w = (tot > 0.0f && isfinite(tot)) ? (e / tot) : 0.125f;
        top_idx_out[lane] = my_top_i;
        top_w_out[lane] = qw_f32_to_bf16(w);
    }
    return write_out ? top0_i : last_i;
}

/*
 * Expert-deduplicated batched NVFP4 gate_up + SwiGLU for B in 2..8:
 *   grid = (32, 8*B) x 256 threads (8 warps/CTA, 2 rows/warp = 16 rows/CTA -> 512 rows).
 *   Deduplicates active (expert_id -> token bitmask + 3-bit slots) inline across all B tokens
 *   in ~100 cycles with ZERO extra VRAM and ZERO extra kernel launches:
 *   - Inactive y-slices (u >= U) exit immediately before loading X or weights.
 *   - Each unique active expert's NVFP4 gate_up weights & FP8 scales are loaded from HBM and
 *     decoded EXACTLY ONCE and multiplied against all matching tokens in registers (0-ULP exact to B=1!).
 */
template <int B>
__global__ void moe_topk_gate_up_nvfp4_dedup_kernel(
    const uint16_t * __restrict__ X,
    const uint16_t * __restrict__ router_logits_all,
    const uint8_t * __restrict__ gu_qdata,
    const uint8_t * __restrict__ gu_scales,
    const float * __restrict__ gu_tscale,
    int32_t * __restrict__ top_idx_all,
    uint16_t * __restrict__ top_w_all,
    uint16_t * __restrict__ exp_act_all
) {
    /* Zero-pad transposed uint4 s_x[B][4][64] = B * 4 KB (20% less smem -> 3 CTAs/SM at B=8, 0 LDS.128 bank conflicts!) */
    __shared__ union {
        uint32_t exp_info[256];
        __align__(16) uint4 x[B][4][64];
    } s_mem;
    __shared__ float s_red[8];
    __shared__ float s_ts[B];
    __shared__ float s_x_inv[B];
    __shared__ float s_gsilu[8][B];
    __shared__ int32_t s_exp_id;
    __shared__ int s_tok_list[B];
    __shared__ int s_slot_list[B];
    __shared__ int s_k;

    int tid = threadIdx.x; /* 0..255 */
    int warp_id = tid >> 5; /* 0..7 */
    int lane = tid & 31;

    /* Phase 1: Parallel top-8 router across all B tokens + race-free inline dedup into s_mem.exp_info[256]. */
    s_mem.exp_info[tid] = 0u;
    __syncthreads();

    if (warp_id < B) {
        int write_out = (blockIdx.x == 0 && blockIdx.y == 0);
        int32_t my_e = mtp_warp_router_topk_all8(
            router_logits_all + (size_t)warp_id * 256u,
            lane, write_out,
            top_idx_all + (size_t)warp_id * 8u,
            top_w_all + (size_t)warp_id * 8u);
        if (lane < 8) {
            atomicOr(&s_mem.exp_info[my_e], (1u << warp_id) | ((uint32_t)lane << (8 + 3 * warp_id)));
        }
    }
    __syncthreads();

    if (warp_id == 0) {
        int target_u = (int)blockIdx.y;
        int count = 0;
        int found_e = -1;
        uint32_t found_info = 0u;
        #pragma unroll
        for (int g = 0; g < 8; g++) {
            int e = g * 32 + lane;
            uint32_t info = s_mem.exp_info[e];
            uint32_t m = __ballot_sync(0xFFFFFFFFu, info != 0u);
            int c = __popc(m);
            if (found_e < 0 && target_u < count + c) {
                int rank = target_u - count;
                int my_pos = __popc(m & ((1u << lane) - 1u));
                uint32_t hm = __ballot_sync(0xFFFFFFFFu, (info != 0u) && (my_pos == rank));
                int win_lane = __ffs(hm) - 1;
                found_e = g * 32 + win_lane;
                found_info = __shfl_sync(0xFFFFFFFFu, info, win_lane);
            }
            count += c;
        }
        if (lane == 0) {
            s_exp_id = found_e;
            if (found_e >= 0) {
                uint32_t mask = found_info & 0xFFu;
                int k = 0;
                #pragma unroll
                for (int b = 0; b < B; b++) {
                    if (mask & (1u << b)) {
                        s_tok_list[k] = b;
                        s_slot_list[k] = (int)((found_info >> (8 + 3 * b)) & 7u);
                        k++;
                    }
                }
                s_k = k;
            }
        }
    }
    __syncthreads();

    int e = s_exp_id;
    if (e < 0) return;

    /* Phase 2: Load & normalize ONLY the k active tokens for expert e into s_mem.x[0..k-1]. */
    int k = s_k;
    float gu_ts_e = gu_tscale[e];
    int chunk = tid >> 2; /* 0..63 */
    int seg = tid & 3;    /* 0..3 */

    for (int t = 0; t < k; t++) {
        int b = s_tok_list[t];
        uint4 xv = ((const uint4 *)(X + (size_t)b * 2048u))[tid];
        float xf[8] = {
            mtp_bf16_lo(xv.x), mtp_bf16_hi(xv.x),
            mtp_bf16_lo(xv.y), mtp_bf16_hi(xv.y),
            mtp_bf16_lo(xv.z), mtp_bf16_hi(xv.z),
            mtp_bf16_lo(xv.w), mtp_bf16_hi(xv.w)
        };
        float m0 = fmaxf(fmaxf(fmaxf(fabsf(xf[0]), fabsf(xf[1])), fmaxf(fabsf(xf[2]), fabsf(xf[3]))),
                         fmaxf(fmaxf(fabsf(xf[4]), fabsf(xf[5])), fmaxf(fabsf(xf[6]), fabsf(xf[7]))));
        float lmax = warp_max_f32(m0);
        if (lane == 0) s_red[warp_id] = lmax;
        __syncthreads();

        if (warp_id == 0) {
            float m = (lane < 8) ? s_red[lane] : 0.0f;
            m = warp_max_f32(m);
            if (lane == 0) {
                if (m >= 1e-35f && isfinite(m)) {
                    s_ts[t] = gu_ts_e * m;
                    s_x_inv[t] = 1.0f / m;
                } else {
                    s_ts[t] = gu_ts_e;
                    s_x_inv[t] = 0.0f;
                }
            }
        }
        __syncthreads();

        float inv = s_x_inv[t];
        __half2 h0 = __floats2half2_rn(xf[0] * inv, xf[1] * inv);
        __half2 h1 = __floats2half2_rn(xf[2] * inv, xf[3] * inv);
        __half2 h2 = __floats2half2_rn(xf[4] * inv, xf[5] * inv);
        __half2 h3 = __floats2half2_rn(xf[6] * inv, xf[7] * inv);
        uint4 u_h2;
        memcpy(&u_h2.x, &h0, 4); memcpy(&u_h2.y, &h1, 4); memcpy(&u_h2.z, &h2, 4); memcpy(&u_h2.w, &h3, 4);
        s_mem.x[t][seg][chunk] = u_h2;
    }
    __syncthreads();

    /* Phase 3: Load gu_qdata[e] & gu_scales[e] ONCE, decode ONCE, compute all k active tokens. */
    const size_t exp_q_stride = 1024u * 1024u;
    const size_t exp_s_stride = 1024u * 128u;
    int p0 = lane;
    int p1 = lane + 32;

    if (k == 1) {
        /* Fast interleaved gate+up path for unique (non-overlapping) experts (reads directly from smem -> low regs). */
        float ts = s_ts[0];
        int b = s_tok_list[0];
        int slot = s_slot_list[0];

        #pragma unroll
        for (int r = 0; r < 2; r++) {
            int row = blockIdx.x * 16 + warp_id * 2 + r;
            if (row >= 512) break;

            const uint4 *gq = (const uint4 *)(gu_qdata + (size_t)e * exp_q_stride + (size_t)row * 1024u);
            const uint16_t *gs = (const uint16_t *)(gu_scales + (size_t)e * exp_s_stride + (size_t)row * 128u);
            const uint4 *uq = (const uint4 *)(gu_qdata + (size_t)e * exp_q_stride + (size_t)(row + 512) * 1024u);
            const uint16_t *us = (const uint16_t *)(gu_scales + (size_t)e * exp_s_stride + (size_t)(row + 512) * 128u);

            uint4 gq0 = __ldcs(gq + p0);
            uint16_t gs0_p = __ldcs(gs + p0);
            uint4 uq0 = __ldcs(uq + p0);
            uint16_t us0_p = __ldcs(us + p0);
            uint4 gq1 = __ldcs(gq + p1);
            uint16_t gs1_p = __ldcs(gs + p1);
            uint4 uq1 = __ldcs(uq + p1);
            uint16_t us1_p = __ldcs(us + p1);

            __half2 w0, w1, w2, w3, w4, w5, w6, w7;
            mtp_decode_fp4x16_h2(gq0.x, gq0.y, w0, w1, w2, w3, w4, w5, w6, w7);
            float g_acc = mtp_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[0][0][p0], s_mem.x[0][1][p0])
                        * (mtp_fp8_e4m3_fast((uint8_t)(gs0_p & 0xFFu)) * ts);
            mtp_decode_fp4x16_h2(gq0.z, gq0.w, w0, w1, w2, w3, w4, w5, w6, w7);
            g_acc = fmaf(mtp_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[0][2][p0], s_mem.x[0][3][p0]),
                         mtp_fp8_e4m3_fast((uint8_t)(gs0_p >> 8)) * ts, g_acc);

            mtp_decode_fp4x16_h2(uq0.x, uq0.y, w0, w1, w2, w3, w4, w5, w6, w7);
            float u_acc = mtp_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[0][0][p0], s_mem.x[0][1][p0])
                        * (mtp_fp8_e4m3_fast((uint8_t)(us0_p & 0xFFu)) * ts);
            mtp_decode_fp4x16_h2(uq0.z, uq0.w, w0, w1, w2, w3, w4, w5, w6, w7);
            u_acc = fmaf(mtp_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[0][2][p0], s_mem.x[0][3][p0]),
                         mtp_fp8_e4m3_fast((uint8_t)(us0_p >> 8)) * ts, u_acc);

            mtp_decode_fp4x16_h2(gq1.x, gq1.y, w0, w1, w2, w3, w4, w5, w6, w7);
            g_acc = fmaf(mtp_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[0][0][p1], s_mem.x[0][1][p1]),
                         mtp_fp8_e4m3_fast((uint8_t)(gs1_p & 0xFFu)) * ts, g_acc);
            mtp_decode_fp4x16_h2(gq1.z, gq1.w, w0, w1, w2, w3, w4, w5, w6, w7);
            g_acc = fmaf(mtp_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[0][2][p1], s_mem.x[0][3][p1]),
                         mtp_fp8_e4m3_fast((uint8_t)(gs1_p >> 8)) * ts, g_acc);

            mtp_decode_fp4x16_h2(uq1.x, uq1.y, w0, w1, w2, w3, w4, w5, w6, w7);
            u_acc = fmaf(mtp_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[0][0][p1], s_mem.x[0][1][p1]),
                         mtp_fp8_e4m3_fast((uint8_t)(us1_p & 0xFFu)) * ts, u_acc);
            mtp_decode_fp4x16_h2(uq1.z, uq1.w, w0, w1, w2, w3, w4, w5, w6, w7);
            u_acc = fmaf(mtp_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[0][2][p1], s_mem.x[0][3][p1]),
                         mtp_fp8_e4m3_fast((uint8_t)(us1_p >> 8)) * ts, u_acc);

            g_acc = warp_sum_f32(g_acc);
            u_acc = warp_sum_f32(u_acc);
            if (lane == 0) {
                exp_act_all[(size_t)b * 4096u + (size_t)slot * 512u + (size_t)row] =
                    qw_f32_to_bf16(f32_silu(g_acc) * u_acc);
            }
        }
        return;
    }

    #pragma unroll
    for (int r = 0; r < 2; r++) {
        int row = blockIdx.x * 16 + warp_id * 2 + r;
        if (row >= 512) break;

        const uint4 *gq = (const uint4 *)(gu_qdata + (size_t)e * exp_q_stride + (size_t)row * 1024u);
        const uint16_t *gs = (const uint16_t *)(gu_scales + (size_t)e * exp_s_stride + (size_t)row * 128u);
        const uint4 *uq = (const uint4 *)(gu_qdata + (size_t)e * exp_q_stride + (size_t)(row + 512) * 1024u);
        const uint16_t *us = (const uint16_t *)(gu_scales + (size_t)e * exp_s_stride + (size_t)(row + 512) * 128u);

        uint4 gq0 = __ldcs(gq + p0);
        uint16_t gs0_p = __ldcs(gs + p0);
        uint4 uq0 = __ldcs(uq + p0);
        uint16_t us0_p = __ldcs(us + p0);
        uint4 gq1 = __ldcs(gq + p1);
        uint16_t gs1_p = __ldcs(gs + p1);
        uint4 uq1 = __ldcs(uq + p1);
        uint16_t us1_p = __ldcs(us + p1);

        float acc[B];
        __half2 w0, w1, w2, w3, w4, w5, w6, w7;

        /* Gate projection across all k active tokens */
        mtp_decode_fp4x16_h2(gq0.x, gq0.y, w0, w1, w2, w3, w4, w5, w6, w7);
        float sf = mtp_fp8_e4m3_fast((uint8_t)(gs0_p & 0xFFu));
        #pragma unroll
        for (int t = 0; t < B; t++) {
            if (t < k) acc[t] = mtp_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[t][0][p0], s_mem.x[t][1][p0]) * (sf * s_ts[t]);
        }
        mtp_decode_fp4x16_h2(gq0.z, gq0.w, w0, w1, w2, w3, w4, w5, w6, w7);
        sf = mtp_fp8_e4m3_fast((uint8_t)(gs0_p >> 8));
        #pragma unroll
        for (int t = 0; t < B; t++) {
            if (t < k) acc[t] = fmaf(mtp_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[t][2][p0], s_mem.x[t][3][p0]), sf * s_ts[t], acc[t]);
        }
        mtp_decode_fp4x16_h2(gq1.x, gq1.y, w0, w1, w2, w3, w4, w5, w6, w7);
        sf = mtp_fp8_e4m3_fast((uint8_t)(gs1_p & 0xFFu));
        #pragma unroll
        for (int t = 0; t < B; t++) {
            if (t < k) acc[t] = fmaf(mtp_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[t][0][p1], s_mem.x[t][1][p1]), sf * s_ts[t], acc[t]);
        }
        mtp_decode_fp4x16_h2(gq1.z, gq1.w, w0, w1, w2, w3, w4, w5, w6, w7);
        sf = mtp_fp8_e4m3_fast((uint8_t)(gs1_p >> 8));
        #pragma unroll
        for (int t = 0; t < B; t++) {
            if (t < k) {
                acc[t] = fmaf(mtp_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[t][2][p1], s_mem.x[t][3][p1]), sf * s_ts[t], acc[t]);
                float gt = warp_sum_f32(acc[t]);
                if (lane == 0) s_gsilu[warp_id][t] = f32_silu(gt);
            }
        }

        /* Up projection across all k active tokens + SwiGLU emit */
        mtp_decode_fp4x16_h2(uq0.x, uq0.y, w0, w1, w2, w3, w4, w5, w6, w7);
        sf = mtp_fp8_e4m3_fast((uint8_t)(us0_p & 0xFFu));
        #pragma unroll
        for (int t = 0; t < B; t++) {
            if (t < k) acc[t] = mtp_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[t][0][p0], s_mem.x[t][1][p0]) * (sf * s_ts[t]);
        }
        mtp_decode_fp4x16_h2(uq0.z, uq0.w, w0, w1, w2, w3, w4, w5, w6, w7);
        sf = mtp_fp8_e4m3_fast((uint8_t)(us0_p >> 8));
        #pragma unroll
        for (int t = 0; t < B; t++) {
            if (t < k) acc[t] = fmaf(mtp_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[t][2][p0], s_mem.x[t][3][p0]), sf * s_ts[t], acc[t]);
        }
        mtp_decode_fp4x16_h2(uq1.x, uq1.y, w0, w1, w2, w3, w4, w5, w6, w7);
        sf = mtp_fp8_e4m3_fast((uint8_t)(us1_p & 0xFFu));
        #pragma unroll
        for (int t = 0; t < B; t++) {
            if (t < k) acc[t] = fmaf(mtp_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[t][0][p1], s_mem.x[t][1][p1]), sf * s_ts[t], acc[t]);
        }
        mtp_decode_fp4x16_h2(uq1.z, uq1.w, w0, w1, w2, w3, w4, w5, w6, w7);
        sf = mtp_fp8_e4m3_fast((uint8_t)(us1_p >> 8));
        #pragma unroll
        for (int t = 0; t < B; t++) {
            if (t < k) {
                acc[t] = fmaf(mtp_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[t][2][p1], s_mem.x[t][3][p1]), sf * s_ts[t], acc[t]);
                float ut = warp_sum_f32(acc[t]);
                if (lane == 0) {
                    int b = s_tok_list[t];
                    int slot = s_slot_list[t];
                    exp_act_all[(size_t)b * 4096u + (size_t)slot * 512u + (size_t)row] =
                        qw_f32_to_bf16(s_gsilu[warp_id][t] * ut);
                }
            }
        }
    }
}

/*
 * B=1 fast NVFP4 gate_up + SwiGLU (exact 0-ULP mirror of moe_fast.cu).
 */
__global__ void moe_topk_gate_up_nvfp4_batch_kernel(
    const uint16_t * __restrict__ X,
    const uint16_t * __restrict__ router_logits_all,
    const uint8_t * __restrict__ gu_qdata,
    const uint8_t * __restrict__ gu_scales,
    const float * __restrict__ gu_tscale,
    int32_t * __restrict__ top_idx_all,
    uint16_t * __restrict__ top_w_all,
    uint16_t * __restrict__ exp_act_all
) {
    __shared__ __align__(16) __half2 s_x[64][20]; /* 5 KB, 16B-aligned bank-conflict-free LDS.128 */
    __shared__ float s_red[4];
    __shared__ float s_x_scale;
    __shared__ float s_x_inv;
    __shared__ int32_t s_exp_id;

    int tid = threadIdx.x; /* 0..127 */
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int slot = blockIdx.y; /* 0..7 */
    int b = blockIdx.z;    /* 0..B-1 */

    const uint16_t *x = X + (size_t)b * 2048u;
    const uint16_t *router_logits = router_logits_all + (size_t)b * 256u;
    int32_t *top_idx_out = top_idx_all + (size_t)b * 8u;
    uint16_t *top_w_out = top_w_all + (size_t)b * 8u;
    uint16_t *exp_act = exp_act_all + (size_t)b * 4096u;

    uint4 xv0 = ((const uint4 *)x)[tid * 2 + 0];
    uint4 xv1 = ((const uint4 *)x)[tid * 2 + 1];
    float xf0[8] = {
        mtp_bf16_lo(xv0.x), mtp_bf16_hi(xv0.x),
        mtp_bf16_lo(xv0.y), mtp_bf16_hi(xv0.y),
        mtp_bf16_lo(xv0.z), mtp_bf16_hi(xv0.z),
        mtp_bf16_lo(xv0.w), mtp_bf16_hi(xv0.w)
    };
    float xf1[8] = {
        mtp_bf16_lo(xv1.x), mtp_bf16_hi(xv1.x),
        mtp_bf16_lo(xv1.y), mtp_bf16_hi(xv1.y),
        mtp_bf16_lo(xv1.z), mtp_bf16_hi(xv1.z),
        mtp_bf16_lo(xv1.w), mtp_bf16_hi(xv1.w)
    };

    float m0 = fmaxf(fmaxf(fmaxf(fabsf(xf0[0]), fabsf(xf0[1])), fmaxf(fabsf(xf0[2]), fabsf(xf0[3]))),
                     fmaxf(fmaxf(fabsf(xf0[4]), fabsf(xf0[5])), fmaxf(fabsf(xf0[6]), fabsf(xf0[7]))));
    float m1 = fmaxf(fmaxf(fmaxf(fabsf(xf1[0]), fabsf(xf1[1])), fmaxf(fabsf(xf1[2]), fabsf(xf1[3]))),
                     fmaxf(fmaxf(fabsf(xf1[4]), fabsf(xf1[5])), fmaxf(fabsf(xf1[6]), fabsf(xf1[7]))));
    float lmax = warp_max_f32(fmaxf(m0, m1));
    if (lane == 0) s_red[warp_id] = lmax;
    __syncthreads();

    if (warp_id == 0) {
        float m = (lane < 4) ? s_red[lane] : 0.0f;
        m = warp_max_f32(m);
        if (lane == 0) {
            if (m >= 1e-35f && isfinite(m)) {
                s_x_scale = m;
                s_x_inv = 1.0f / m;
            } else {
                s_x_scale = 1.0f;
                s_x_inv = 0.0f;
            }
        }
        int write_out = (blockIdx.x == 0 && slot == 0);
        int n_iters = write_out ? 8 : (slot + 1);
        int32_t chosen = mtp_warp_router_topk(
            router_logits, lane, n_iters, write_out, top_idx_out, top_w_out);
        if (lane == 0) s_exp_id = chosen;
    }
    __syncthreads();

    float inv = s_x_inv;
    int chunk = tid >> 1;          /* 0..63 */
    int half_off = (tid & 1) << 3; /* 0 or 8 */
    s_x[chunk][half_off + 0] = __floats2half2_rn(xf0[0] * inv, xf0[1] * inv);
    s_x[chunk][half_off + 1] = __floats2half2_rn(xf0[2] * inv, xf0[3] * inv);
    s_x[chunk][half_off + 2] = __floats2half2_rn(xf0[4] * inv, xf0[5] * inv);
    s_x[chunk][half_off + 3] = __floats2half2_rn(xf0[6] * inv, xf0[7] * inv);
    s_x[chunk][half_off + 4] = __floats2half2_rn(xf1[0] * inv, xf1[1] * inv);
    s_x[chunk][half_off + 5] = __floats2half2_rn(xf1[2] * inv, xf1[3] * inv);
    s_x[chunk][half_off + 6] = __floats2half2_rn(xf1[4] * inv, xf1[5] * inv);
    s_x[chunk][half_off + 7] = __floats2half2_rn(xf1[6] * inv, xf1[7] * inv);
    __syncthreads();

    int e = s_exp_id;
    float ts = gu_tscale[e] * s_x_scale;
    const size_t exp_q_stride = 1024u * 1024u;
    const size_t exp_s_stride = 1024u * 128u;
    int p0 = lane;
    int p1 = lane + 32;
    const __half2 *xh0 = s_x[p0];
    const __half2 *xh1 = s_x[p1];

    #pragma unroll
    for (int r = 0; r < 2; r++) {
        int row = blockIdx.x * 8 + warp_id * 2 + r;
        if (row >= 512) break;

        const uint4 *gq = (const uint4 *)(gu_qdata + (size_t)e * exp_q_stride + (size_t)row * 1024u);
        const uint16_t *gs = (const uint16_t *)(gu_scales + (size_t)e * exp_s_stride + (size_t)row * 128u);
        const uint4 *uq = (const uint4 *)(gu_qdata + (size_t)e * exp_q_stride + (size_t)(row + 512) * 1024u);
        const uint16_t *us = (const uint16_t *)(gu_scales + (size_t)e * exp_s_stride + (size_t)(row + 512) * 128u);

        uint4 gq0 = __ldcs(gq + p0);
        uint16_t gs0_p = __ldcs(gs + p0);
        uint4 uq0 = __ldcs(uq + p0);
        uint16_t us0_p = __ldcs(us + p0);
        uint4 gq1 = __ldcs(gq + p1);
        uint16_t gs1_p = __ldcs(gs + p1);
        uint4 uq1 = __ldcs(uq + p1);
        uint16_t us1_p = __ldcs(us + p1);

        float g_acc = mtp_dot16_nvfp4_prmt_h2_a16(gq0.x, gq0.y, xh0) * (mtp_fp8_e4m3_fast((uint8_t)(gs0_p & 0xFFu)) * ts);
        g_acc = fmaf(mtp_dot16_nvfp4_prmt_h2_a16(gq0.z, gq0.w, xh0 + 8), mtp_fp8_e4m3_fast((uint8_t)(gs0_p >> 8)) * ts, g_acc);
        float u_acc = mtp_dot16_nvfp4_prmt_h2_a16(uq0.x, uq0.y, xh0) * (mtp_fp8_e4m3_fast((uint8_t)(us0_p & 0xFFu)) * ts);
        u_acc = fmaf(mtp_dot16_nvfp4_prmt_h2_a16(uq0.z, uq0.w, xh0 + 8), mtp_fp8_e4m3_fast((uint8_t)(us0_p >> 8)) * ts, u_acc);

        g_acc = fmaf(mtp_dot16_nvfp4_prmt_h2_a16(gq1.x, gq1.y, xh1),     mtp_fp8_e4m3_fast((uint8_t)(gs1_p & 0xFFu)) * ts, g_acc);
        g_acc = fmaf(mtp_dot16_nvfp4_prmt_h2_a16(gq1.z, gq1.w, xh1 + 8), mtp_fp8_e4m3_fast((uint8_t)(gs1_p >> 8)) * ts, g_acc);
        u_acc = fmaf(mtp_dot16_nvfp4_prmt_h2_a16(uq1.x, uq1.y, xh1),     mtp_fp8_e4m3_fast((uint8_t)(us1_p & 0xFFu)) * ts, u_acc);
        u_acc = fmaf(mtp_dot16_nvfp4_prmt_h2_a16(uq1.z, uq1.w, xh1 + 8), mtp_fp8_e4m3_fast((uint8_t)(us1_p >> 8)) * ts, u_acc);

        g_acc = warp_sum_f32(g_acc);
        u_acc = warp_sum_f32(u_acc);
        if (lane == 0) {
            exp_act[(size_t)slot * 512u + (size_t)row] = qw_f32_to_bf16(f32_silu(g_acc) * u_acc);
        }
    }
}

/*
 * Bank-padded per-token L2-cached MoE NVFP4 down_proj + INT8 shared_down + combine:
 *   grid = (512, B) x 64 threads (4 rows/CTA -> 7 CTAs/SM = 574 CTAs/wave) with 2x expert ILP (slot += 2).
 *   Exact 0-ULP mirror of B=1 dense_i8.cu; overlapping experts + shared_down_q hit automatically in 6 MB L2!
 */
template <int FUSE_SCATTER>
__global__ void moe_down_shared_i8_combine_batch_kernel(
    const uint16_t * __restrict__ exp_act_all,
    const int32_t * __restrict__ top_idx_all,
    const uint16_t * __restrict__ top_w_all,
    const uint8_t * __restrict__ dn_qdata,
    const uint8_t * __restrict__ dn_scales,
    const float * __restrict__ dn_tscale,
    const uint16_t * __restrict__ sh_act_all,
    const int8_t * __restrict__ shared_down_q,
    const float * __restrict__ shared_down_s,
    const uint16_t * __restrict__ sh_scalar_all,
    uint16_t * __restrict__ branch_out_all,
    uint16_t * __restrict__ res_hc_all,
    const uint16_t * __restrict__ inject_all
) {
    __shared__ __align__(16) __half2 s_ea[8][16][20]; /* 10 KB, bank-conflict-free LDS.128 */
    __shared__ __align__(16) float s_sh[32][20];      /* 2.5 KB, bank-conflict-free LDS.128 */
    __shared__ int32_t s_e[8];
    __shared__ float s_w[8];
    __shared__ float s_ts[8];
    __shared__ float s_sh_sig;
    __shared__ float s_inj[4];

    int tid = threadIdx.x; /* 0..63 */
    int warp_id = tid >> 5; /* 0..1 */
    int lane = tid & 31;
    int b = blockIdx.y;
    int g_a = lane >> 2;
    int g_b = g_a + 8;
    int off_ab = (lane & 3) << 2;

    const uint16_t *exp_act = exp_act_all + (size_t)b * 4096u;
    const int32_t *top_idx = top_idx_all + (size_t)b * 8u;
    const uint16_t *top_w = top_w_all + (size_t)b * 8u;
    const uint16_t *sh_act = sh_act_all + (size_t)b * 512u;
    const uint16_t *sh_scalar = sh_scalar_all + (size_t)b;
    uint16_t *branch_out = branch_out_all + (size_t)b * 2048u;

    #pragma unroll
    for (int sub = 0; sub < 4; sub++) {
        int slot = warp_id * 4 + sub;
        const uint4 *ea_slot = ((const uint4 *)exp_act) + (size_t)slot * 64u;
        uint4 va = ea_slot[lane];
        uint4 vb = ea_slot[lane + 32];
        float fa[8] = {
            mtp_bf16_lo(va.x), mtp_bf16_hi(va.x), mtp_bf16_lo(va.y), mtp_bf16_hi(va.y),
            mtp_bf16_lo(va.z), mtp_bf16_hi(va.z), mtp_bf16_lo(va.w), mtp_bf16_hi(va.w)
        };
        float fb[8] = {
            mtp_bf16_lo(vb.x), mtp_bf16_hi(vb.x), mtp_bf16_lo(vb.y), mtp_bf16_hi(vb.y),
            mtp_bf16_lo(vb.z), mtp_bf16_hi(vb.z), mtp_bf16_lo(vb.w), mtp_bf16_hi(vb.w)
        };
        float ma = fmaxf(fmaxf(fmaxf(fabsf(fa[0]), fabsf(fa[1])), fmaxf(fabsf(fa[2]), fabsf(fa[3]))),
                         fmaxf(fmaxf(fabsf(fa[4]), fabsf(fa[5])), fmaxf(fabsf(fa[6]), fabsf(fa[7]))));
        float mb = fmaxf(fmaxf(fmaxf(fabsf(fb[0]), fabsf(fb[1])), fmaxf(fabsf(fb[2]), fabsf(fb[3]))),
                         fmaxf(fmaxf(fabsf(fb[4]), fabsf(fb[5])), fmaxf(fabsf(fb[6]), fabsf(fb[7]))));
        float slot_max = warp_max_f32(fmaxf(ma, mb));
        slot_max = __shfl_sync(0xFFFFFFFFu, slot_max, 0);

        int sm_ok = (slot_max >= 1e-35f && isfinite(slot_max));
        float scale_m = sm_ok ? slot_max : 1.0f;
        float inv_m = sm_ok ? (1.0f / slot_max) : 0.0f;

        s_ea[slot][g_a][off_ab + 0] = __floats2half2_rn(fa[0] * inv_m, fa[1] * inv_m);
        s_ea[slot][g_a][off_ab + 1] = __floats2half2_rn(fa[2] * inv_m, fa[3] * inv_m);
        s_ea[slot][g_a][off_ab + 2] = __floats2half2_rn(fa[4] * inv_m, fa[5] * inv_m);
        s_ea[slot][g_a][off_ab + 3] = __floats2half2_rn(fa[6] * inv_m, fa[7] * inv_m);
        s_ea[slot][g_b][off_ab + 0] = __floats2half2_rn(fb[0] * inv_m, fb[1] * inv_m);
        s_ea[slot][g_b][off_ab + 1] = __floats2half2_rn(fb[2] * inv_m, fb[3] * inv_m);
        s_ea[slot][g_b][off_ab + 2] = __floats2half2_rn(fb[4] * inv_m, fb[5] * inv_m);
        s_ea[slot][g_b][off_ab + 3] = __floats2half2_rn(fb[6] * inv_m, fb[7] * inv_m);

        if (lane == 0) {
            int32_t e = top_idx[slot];
            s_e[slot] = e;
            s_w[slot] = qw_bf16_to_f32(top_w[slot]);
            s_ts[slot] = dn_tscale[e] * scale_m;
        }
    }
    {
        uint4 v = ((const uint4 *)sh_act)[tid];
        int g_s = tid >> 1;
        int off_s = (tid & 1) << 3;
        s_sh[g_s][off_s + 0] = mtp_bf16_lo(v.x); s_sh[g_s][off_s + 1] = mtp_bf16_hi(v.x);
        s_sh[g_s][off_s + 2] = mtp_bf16_lo(v.y); s_sh[g_s][off_s + 3] = mtp_bf16_hi(v.y);
        s_sh[g_s][off_s + 4] = mtp_bf16_lo(v.z); s_sh[g_s][off_s + 5] = mtp_bf16_hi(v.z);
        s_sh[g_s][off_s + 6] = mtp_bf16_lo(v.w); s_sh[g_s][off_s + 7] = mtp_bf16_hi(v.w);
    }
    if (tid == 0) {
        s_sh_sig = f32_sigmoid(qw_bf16_to_f32(sh_scalar[0]));
    }
    if (FUSE_SCATTER && tid < 4) {
        s_inj[tid] = qw_bf16_to_f32(inject_all[(size_t)b * 4u + (size_t)tid]);
    }
    __syncthreads();

    int hw = tid >> 4;
    int hl = tid & 15;
    uint32_t hmask = (tid & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    int row = blockIdx.x * 4 + hw;
    if (row >= 2048) return;

    float routed_sum = 0.0f;
    #pragma unroll
    for (int slot = 0; slot < 8; slot += 2) {
        int e0 = s_e[slot], e1 = s_e[slot + 1];
        const uint4 *dq0 = (const uint4 *)(dn_qdata + (size_t)e0 * (2048u * 256u) + (size_t)row * 256u);
        const uint16_t *ds0 = (const uint16_t *)(dn_scales + (size_t)e0 * (2048u * 32u) + (size_t)row * 32u);
        const uint4 *dq1 = (const uint4 *)(dn_qdata + (size_t)e1 * (2048u * 256u) + (size_t)row * 256u);
        const uint16_t *ds1 = (const uint16_t *)(dn_scales + (size_t)e1 * (2048u * 32u) + (size_t)row * 32u);

        uint4 q4_0 = __ldcs(dq0 + hl);
        uint16_t sc2_0 = __ldcs(ds0 + hl);
        uint4 q4_1 = __ldcs(dq1 + hl);
        uint16_t sc2_1 = __ldcs(ds1 + hl);

        float s0a = mtp_fp8_e4m3_fast((uint8_t)(sc2_0 & 0xFFu)) * s_ts[slot];
        float s0b = mtp_fp8_e4m3_fast((uint8_t)(sc2_0 >> 8)) * s_ts[slot];
        const __half2 *xh0 = s_ea[slot][hl];
        float part0 = mtp_dot16_nvfp4_prmt_h2_a16(q4_0.x, q4_0.y, xh0) * s0a
                    + mtp_dot16_nvfp4_prmt_h2_a16(q4_0.z, q4_0.w, xh0 + 8) * s0b;

        float s1a = mtp_fp8_e4m3_fast((uint8_t)(sc2_1 & 0xFFu)) * s_ts[slot + 1];
        float s1b = mtp_fp8_e4m3_fast((uint8_t)(sc2_1 >> 8)) * s_ts[slot + 1];
        const __half2 *xh1 = s_ea[slot + 1][hl];
        float part1 = mtp_dot16_nvfp4_prmt_h2_a16(q4_1.x, q4_1.y, xh1) * s1a
                    + mtp_dot16_nvfp4_prmt_h2_a16(q4_1.z, q4_1.w, xh1 + 8) * s1b;

        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            part0 += __shfl_down_sync(hmask, part0, off, 16);
            part1 += __shfl_down_sync(hmask, part1, off, 16);
        }
        if (hl == 0) {
            float eb0 = qw_bf16_to_f32(qw_f32_to_bf16(part0));
            routed_sum = fmaf(eb0, s_w[slot], routed_sum);
            float eb1 = qw_bf16_to_f32(qw_f32_to_bf16(part1));
            routed_sum = fmaf(eb1, s_w[slot + 1], routed_sum);
        }
    }

    const uint4 *sd = (const uint4 *)(shared_down_q + (size_t)row * 512u);
    uint4 sq0 = __ldcs(sd + hl);
    uint4 sq1 = __ldcs(sd + hl + 16);
    float sh_part = mtp_dot16_i8_smem(sq0, s_sh[hl])
                  + mtp_dot16_i8_smem(sq1, s_sh[hl + 16]);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        sh_part += __shfl_down_sync(hmask, sh_part, off, 16);
    }

    if (hl == 0) {
        float routed_b = qw_bf16_to_f32(qw_f32_to_bf16(routed_sum));
        float sh_b = qw_bf16_to_f32(qw_f32_to_bf16(sh_part * shared_down_s[row]));
        uint16_t bv = qw_f32_to_bf16(routed_b + s_sh_sig * sh_b);
        if (FUSE_SCATTER) {
            float bvf = qw_bf16_to_f32(bv);
            #pragma unroll
            for (int s = 0; s < 4; s++) {
                size_t roff = (size_t)b * 8192u + (size_t)s * 2048u + (size_t)row;
                uint16_t prod = qw_f32_to_bf16(bvf * s_inj[s]);
                res_hc_all[roff] = qw_f32_to_bf16(qw_bf16_to_f32(res_hc_all[roff]) + qw_bf16_to_f32(prod));
            }
        } else {
            branch_out[row] = bv;
        }
    }
}

__device__ __forceinline__ void mtp_moe_down_apply_expert_w32(
    uint2 q2, uint8_t sc_code, uint32_t info,
    const uint4 * __restrict__ s_ea,
    const float * __restrict__ s_ts,
    uint16_t * __restrict__ s_eb_row,
    int lane
) {
    __half2 w0, w1, w2, w3, w4, w5, w6, w7;
    mtp_decode_fp4x16_h2(q2.x, q2.y, w0, w1, w2, w3, w4, w5, w6, w7);
    float s_f = mtp_fp8_e4m3_fast(sc_code);
    float s_f1 = __shfl_down_sync(0xFFFFFFFFu, s_f, 1);
    uint32_t m = info & 0xFFu;
    while (m) {
        int b = __ffs(m) - 1;
        m &= m - 1u;
        int slot = (int)((info >> (8 + 3 * b)) & 7u);
        int bs = b * 8 + slot;
        float d0 = mtp_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7,
                                       s_ea[bs * 64 + lane], s_ea[bs * 64 + 32 + lane]);
        float d1 = __shfl_down_sync(0xFFFFFFFFu, d0, 1);
        float ts = s_ts[bs];
        /* 0-ULP exact FMUL+FFMA matching B=1 dense_i8.cu (dot0 * s0a + dot1 * s0b) + off=8,4,2,1! */
        float part = fmaf(d1, s_f1 * ts, d0 * (s_f * ts));
        part += __shfl_down_sync(0xFFFFFFFFu, part, 16);
        part += __shfl_down_sync(0xFFFFFFFFu, part, 8);
        part += __shfl_down_sync(0xFFFFFFFFu, part, 4);
        part += __shfl_down_sync(0xFFFFFFFFu, part, 2);
        if (lane == 0) s_eb_row[bs] = qw_f32_to_bf16(part);
    }
}

/*
 * Wave 2: 32-lane-per-row + 4x-expert-ILP dedup NVFP4 down_proj + single-read INT8 shared_down (B in 2..8):
 *   - 25 active warps/SM (800 active threads/SM) across ALL B=2..8 (2x occupancy vs 16-lane!).
 *   - 4x expert ILP (4 uint2 + 4 uint8_t loads in flight per warp = 100 expert rows/SM!).
 *   - Single uint4 shared_down_q load per lane, 0 bank conflicts on s_ea[B*8][2][32] & s_sh[B][2][32].
 *   - Optional fused 0-ULP HC scatter-add epilogue (FUSE_SCATTER=1) eliminates 40 MLP hc_norm_scatter launches/step!
 */
template <int B, int BLOCK_THREADS, int FUSE_SCATTER>
__global__ void moe_down_shared_i8_combine_dedup_kernel(
    const uint16_t * __restrict__ exp_act_all,
    const int32_t * __restrict__ top_idx_all,
    const uint16_t * __restrict__ top_w_all,
    const uint8_t * __restrict__ dn_qdata,
    const uint8_t * __restrict__ dn_scales,
    const float * __restrict__ dn_tscale,
    const uint16_t * __restrict__ sh_act_all,
    const int8_t * __restrict__ shared_down_q,
    const float * __restrict__ shared_down_s,
    const uint16_t * __restrict__ sh_scalar_all,
    uint16_t * __restrict__ branch_out_all,
    uint16_t * __restrict__ res_hc_all,
    const uint16_t * __restrict__ inject_all
) {
    enum { NUM_WARPS = BLOCK_THREADS >> 5 };
    extern __shared__ uint4 s_dyn[];
    uint4 *s_ea = s_dyn;                       /* [B*8][2][32] uint4 = B * 8 KB */
    uint4 *s_sh = s_dyn + (B * 8 * 64);        /* [B][2][32] uint4 = B * 1 KB */

    __shared__ union {
        uint32_t exp_info[256];
        uint16_t eb[NUM_WARPS][B * 8];
    } s_u;
    __shared__ int32_t s_u_exp[B * 8];
    __shared__ uint32_t s_u_info[B * 8];
    __shared__ int s_num_u;
    __shared__ float s_w[B * 8];
    __shared__ float s_ts[B * 8];
    __shared__ float s_sh_sig[B];
    __shared__ float s_inj[B][4];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    /* Phase 1: Deduplicate top_idx_all[B*8] into ascending unique expert list s_u_exp[0..U-1]. */
    for (int i = tid; i < 256; i += BLOCK_THREADS) {
        s_u.exp_info[i] = 0u;
    }
    __syncthreads();

    if (tid < B * 8) {
        int b = tid >> 3;
        int slot = tid & 7;
        int32_t e = top_idx_all[tid];
        atomicOr(&s_u.exp_info[e], (1u << b) | ((uint32_t)slot << (8 + 3 * b)));
        s_w[tid] = qw_bf16_to_f32(top_w_all[tid]);
    }
    if (tid < B) {
        s_sh_sig[tid] = f32_sigmoid(qw_bf16_to_f32(sh_scalar_all[tid]));
    }
    if (FUSE_SCATTER && tid < B * 4) {
        s_inj[tid >> 2][tid & 3] = qw_bf16_to_f32(inject_all[tid]);
    }
    __syncthreads();

    if (warp_id == 0) {
        int u_cnt = 0;
        #pragma unroll
        for (int g = 0; g < 8; g++) {
            int e = g * 32 + lane;
            uint32_t info = s_u.exp_info[e];
            uint32_t m = __ballot_sync(0xFFFFFFFFu, info != 0u);
            if (info != 0u) {
                int pos = u_cnt + __popc(m & ((1u << lane) - 1u));
                s_u_exp[pos] = e;
                s_u_info[pos] = info;
            }
            u_cnt += __popc(m);
        }
        if (lane == 0) s_num_u = u_cnt;
    }

    /* Phase 2: Cooperatively load & normalize exp_act[B*8, 512] into bank-conflict-free s_ea[B*8][2][32]. */
    int g_a = lane >> 1;      /* 0..15 */
    int g_b = g_a + 16;       /* 16..31 */
    int half_off = (lane & 1) * 32;
    for (int bs = warp_id; bs < B * 8; bs += NUM_WARPS) {
        const uint4 *ea_slot = ((const uint4 *)exp_act_all) + (size_t)bs * 64u;
        uint4 va = ea_slot[lane];
        uint4 vb = ea_slot[lane + 32];
        float fa[8] = {
            mtp_bf16_lo(va.x), mtp_bf16_hi(va.x), mtp_bf16_lo(va.y), mtp_bf16_hi(va.y),
            mtp_bf16_lo(va.z), mtp_bf16_hi(va.z), mtp_bf16_lo(va.w), mtp_bf16_hi(va.w)
        };
        float fb[8] = {
            mtp_bf16_lo(vb.x), mtp_bf16_hi(vb.x), mtp_bf16_lo(vb.y), mtp_bf16_hi(vb.y),
            mtp_bf16_lo(vb.z), mtp_bf16_hi(vb.z), mtp_bf16_lo(vb.w), mtp_bf16_hi(vb.w)
        };
        float ma = fmaxf(fmaxf(fmaxf(fabsf(fa[0]), fabsf(fa[1])), fmaxf(fabsf(fa[2]), fabsf(fa[3]))),
                         fmaxf(fmaxf(fabsf(fa[4]), fabsf(fa[5])), fmaxf(fabsf(fa[6]), fabsf(fa[7]))));
        float mb = fmaxf(fmaxf(fmaxf(fabsf(fb[0]), fabsf(fb[1])), fmaxf(fabsf(fb[2]), fabsf(fb[3]))),
                         fmaxf(fmaxf(fabsf(fb[4]), fabsf(fb[5])), fmaxf(fabsf(fb[6]), fabsf(fb[7]))));
        float slot_max = warp_max_f32(fmaxf(ma, mb));
        slot_max = __shfl_sync(0xFFFFFFFFu, slot_max, 0);

        int sm_ok = (slot_max >= 1e-35f && isfinite(slot_max));
        float scale_m = sm_ok ? slot_max : 1.0f;
        float inv_m = sm_ok ? (1.0f / slot_max) : 0.0f;

        __half2 ha0 = __floats2half2_rn(fa[0] * inv_m, fa[1] * inv_m);
        __half2 ha1 = __floats2half2_rn(fa[2] * inv_m, fa[3] * inv_m);
        __half2 ha2 = __floats2half2_rn(fa[4] * inv_m, fa[5] * inv_m);
        __half2 ha3 = __floats2half2_rn(fa[6] * inv_m, fa[7] * inv_m);
        __half2 hb0 = __floats2half2_rn(fb[0] * inv_m, fb[1] * inv_m);
        __half2 hb1 = __floats2half2_rn(fb[2] * inv_m, fb[3] * inv_m);
        __half2 hb2 = __floats2half2_rn(fb[4] * inv_m, fb[5] * inv_m);
        __half2 hb3 = __floats2half2_rn(fb[6] * inv_m, fb[7] * inv_m);

        uint4 ua, ub;
        memcpy(&ua.x, &ha0, 4); memcpy(&ua.y, &ha1, 4); memcpy(&ua.z, &ha2, 4); memcpy(&ua.w, &ha3, 4);
        memcpy(&ub.x, &hb0, 4); memcpy(&ub.y, &hb1, 4); memcpy(&ub.z, &hb2, 4); memcpy(&ub.w, &hb3, 4);
        s_ea[bs * 64 + half_off + g_a] = ua;
        s_ea[bs * 64 + half_off + g_b] = ub;

        if (lane == 0) {
            int32_t e = top_idx_all[bs];
            s_ts[bs] = dn_tscale[e] * scale_m;
        }
    }

    /* Load sh_act[B, 512] BF16 into bank-conflict-free s_sh[B][2][32]. */
    for (int idx = tid; idx < B * 64; idx += BLOCK_THREADS) {
        int b = idx >> 6;
        int j = idx & 63;
        int g = j >> 1;
        int h = j & 1;
        s_sh[b * 64 + h * 32 + g] = ((const uint4 *)(sh_act_all + (size_t)b * 512u))[j];
    }
    __syncthreads();

    /* Phase 3: Compute assigned row slice (1 warp = 1 row) across all unique active experts (4x ILP) + shared_down. */
    int r_start = (blockIdx.x * 2048) / gridDim.x;
    int r_end = ((blockIdx.x + 1) * 2048) / gridDim.x;
    int row = r_start + warp_id;
    if (row >= r_end) return;

    int num_u = s_num_u;
    uint16_t *eb_row = s_u.eb[warp_id];
    int u = 0;
    for (; u + 3 < num_u; u += 4) {
        int e0 = s_u_exp[u], e1 = s_u_exp[u + 1], e2 = s_u_exp[u + 2], e3 = s_u_exp[u + 3];
        uint2 q0 = __ldcs(((const uint2 *)(dn_qdata + (size_t)e0 * (2048u * 256u) + (size_t)row * 256u)) + lane);
        uint8_t s0 = __ldcs((dn_scales + (size_t)e0 * (2048u * 32u) + (size_t)row * 32u) + lane);
        uint2 q1 = __ldcs(((const uint2 *)(dn_qdata + (size_t)e1 * (2048u * 256u) + (size_t)row * 256u)) + lane);
        uint8_t s1 = __ldcs((dn_scales + (size_t)e1 * (2048u * 32u) + (size_t)row * 32u) + lane);
        uint2 q2 = __ldcs(((const uint2 *)(dn_qdata + (size_t)e2 * (2048u * 256u) + (size_t)row * 256u)) + lane);
        uint8_t s2 = __ldcs((dn_scales + (size_t)e2 * (2048u * 32u) + (size_t)row * 32u) + lane);
        uint2 q3 = __ldcs(((const uint2 *)(dn_qdata + (size_t)e3 * (2048u * 256u) + (size_t)row * 256u)) + lane);
        uint8_t s3 = __ldcs((dn_scales + (size_t)e3 * (2048u * 32u) + (size_t)row * 32u) + lane);

        mtp_moe_down_apply_expert_w32(q0, s0, s_u_info[u],     s_ea, s_ts, eb_row, lane);
        mtp_moe_down_apply_expert_w32(q1, s1, s_u_info[u + 1], s_ea, s_ts, eb_row, lane);
        mtp_moe_down_apply_expert_w32(q2, s2, s_u_info[u + 2], s_ea, s_ts, eb_row, lane);
        mtp_moe_down_apply_expert_w32(q3, s3, s_u_info[u + 3], s_ea, s_ts, eb_row, lane);
    }
    for (; u < num_u; u++) {
        int e0 = s_u_exp[u];
        uint2 q0 = __ldcs(((const uint2 *)(dn_qdata + (size_t)e0 * (2048u * 256u) + (size_t)row * 256u)) + lane);
        uint8_t s0 = __ldcs((dn_scales + (size_t)e0 * (2048u * 32u) + (size_t)row * 32u) + lane);
        mtp_moe_down_apply_expert_w32(q0, s0, s_u_info[u], s_ea, s_ts, eb_row, lane);
    }

    /* Single-read INT8 shared_down across ALL B tokens! */
    uint4 sq = __ldcs(((const uint4 *)(shared_down_q + (size_t)row * 512u)) + lane);
    float sh_part[B];
    mtp_dot16_i8_s_sh_w32<B>(sq, s_sh, lane, sh_part);

    float sh_s = (lane == 0) ? shared_down_s[row] : 0.0f;
    #pragma unroll
    for (int b = 0; b < B; b++) {
        float sp = sh_part[b];
        sp += __shfl_down_sync(0xFFFFFFFFu, sp, 16);
        sp += __shfl_down_sync(0xFFFFFFFFu, sp, 8);
        sp += __shfl_down_sync(0xFFFFFFFFu, sp, 4);
        sp += __shfl_down_sync(0xFFFFFFFFu, sp, 2);
        sp += __shfl_down_sync(0xFFFFFFFFu, sp, 1);
        if (lane == 0) {
            float routed_sum = 0.0f;
            #pragma unroll
            for (int slot = 0; slot < 8; slot++) {
                float eb = qw_bf16_to_f32(eb_row[b * 8 + slot]);
                routed_sum = fmaf(eb, s_w[b * 8 + slot], routed_sum);
            }
            float routed_b = qw_bf16_to_f32(qw_f32_to_bf16(routed_sum));
            float sh_b = qw_bf16_to_f32(qw_f32_to_bf16(sp * sh_s));
            uint16_t bv = qw_f32_to_bf16(routed_b + s_sh_sig[b] * sh_b);
            if (FUSE_SCATTER) {
                float bvf = qw_bf16_to_f32(bv);
                #pragma unroll
                for (int s = 0; s < 4; s++) {
                    size_t roff = (size_t)b * 8192u + (size_t)s * 2048u + (size_t)row;
                    uint16_t prod = qw_f32_to_bf16(bvf * s_inj[b][s]);
                    res_hc_all[roff] = qw_f32_to_bf16(qw_bf16_to_f32(res_hc_all[roff]) + qw_bf16_to_f32(prod));
                }
            } else {
                branch_out_all[(size_t)b * 2048u + (size_t)row] = bv;
            }
        }
    }
}

/* ======================= 7. BATCHED 1M QSA INDEXER & TAIL SAVE/RESTORE ======================= */

#define MTP_QIDX_EQ_CAP 65536

__device__ __forceinline__ uint32_t mtp_nonneg_f32_to_key(float x) {
    return (x > 0.0f) ? qw_f32_to_bits(x) : 0u;
}

__device__ __forceinline__ int8_t mtp_quant_i8_scalar(float v, float inv_scale) {
    if (!isfinite(v) || inv_scale == 0.0f) return (int8_t)0;
    float qf = rintf(v * inv_scale);
    if (qf > 127.0f) qf = 127.0f;
    if (qf < -127.0f) qf = -127.0f;
    return (int8_t)((int)qf);
}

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

template <int BIN_SHIFT>
__device__ __forceinline__ void mtp_idx_emit16_u16_hist(
    uint32_t pair01, uint32_t pair23,
    uint16_t * __restrict__ scores_u16,
    int wbase,
    uint32_t * __restrict__ s_hist,
    int lane,
    int src_qw_lane
) {
    uint32_t p_lo = __shfl_sync(0xFFFFFFFFu, pair01, src_qw_lane);
    uint32_t p_hi = __shfl_sync(0xFFFFFFFFu, pair23, src_qw_lane);
    uint32_t my_pair = (lane & 1) ? p_hi : p_lo;
    if (lane < 8) {
        ((uint32_t *)(scores_u16 + wbase))[lane] = my_pair;
    }
    uint32_t p_u16 = __shfl_sync(0xFFFFFFFFu, my_pair, lane >> 1);
    uint32_t my_u16 = (lane & 1) ? (p_u16 >> 16) : (p_u16 & 0xFFFFu);
    uint32_t bin = (lane < 16) ? (my_u16 >> BIN_SHIFT) : 0u;
    uint32_t nz_mask = __ballot_sync(0xFFFFFFFFu, bin != 0u);
    if (bin != 0u) {
        uint32_t peer = __match_any_sync(nz_mask, bin);
        if (lane == (__ffs(peer) - 1)) {
            uint32_t cnt = (uint32_t)__popc(peer);
            atomicAdd(&s_hist[bin >> 1], (bin & 1u) ? (cnt << 16) : cnt);
        }
    }
}

/*
 * Wave 2 batched 1M __dp4a INT8xINT8 QSA indexer scorer (328 CTAs = 4 CTAs/SM x 82 SMs across ALL B=1..8!):
 *   - K_TILE=4 (16 blocks/warp/iter): coalesced 64B pooled_k_s load, coalesced 32B uint16_t scores_u16 store.
 *   - Warp __match_any_sync histogram coalescing (+ 2 privatized sub-hists for B=1).
 *   - B=1..4: 11-bit (2048-bin) hist; B=5..8: 10-bit (1024-bin) hist -> cuts B=8 smem 36.9 KB -> 20.6 KB (4 CTAs/SM!).
 *   - B=1..2: s_iq_q resident in registers; B=3..8: loads s_iq_q[b] ONCE across all 4 blocks in K_TILE (4x fewer smem loads!).
 */
template <int B>
__global__ void __launch_bounds__(256, 4) indexer_score_hist11_i8_batch_kernel(
    const uint16_t * __restrict__ iq_batch,
    const int8_t * __restrict__ pooled_k_q,
    const float * __restrict__ pooled_k_s,
    const int * __restrict__ d_pos_vec,
    int max_blocks,
    float * __restrict__ scores_batch,
    uint32_t * __restrict__ idx_hist_batch,
    uint32_t * __restrict__ idx_meta
) {
    enum {
        HIST_BINS   = (B <= 4) ? 2048 : 1024,
        PACKED_BINS = HIST_BINS >> 1,
        BIN_SHIFT   = (B <= 4) ? 4 : 5,
        SUB_HISTS   = (B == 1) ? 2 : B
    };

    int tid = threadIdx.x; /* 0..255 */
    if (blockIdx.x == 0 && tid < 2 * B) {
        idx_meta[tid] = 0u;
    }

    __shared__ int s_num_comp[B];
    __shared__ int s_max_comp;
    __shared__ int s_min_active;
    if (tid == 0) {
        int mx = 0;
        int mn = 0x7FFFFFFF;
        #pragma unroll
        for (int b = 0; b < B; b++) {
            int nc = (d_pos_vec[b] + 1) >> 2;
            s_num_comp[b] = nc;
            if (nc > mx) mx = nc;
            if (nc > QW_QSA_BUDGET_BLOCKS && nc < mn) mn = nc;
        }
        s_max_comp = mx;
        s_min_active = (mn == 0x7FFFFFFF) ? 0 : mn;
    }
    __syncthreads();

    int max_comp = s_max_comp;
    if (max_comp <= QW_QSA_BUDGET_BLOCKS) return;
    int min_active = s_min_active;

    __shared__ __align__(16) uint32_t s_iq_q[B][4][32];             /* B * 512 B */
    __shared__ float s_iq_s[B][4];
    __shared__ __align__(16) uint32_t s_hist_u32[SUB_HISTS][PACKED_BINS]; /* 8..16 KB */

    int warp = tid >> 5;
    int lane = tid & 31;
    const float rsqrt128 = rsqrtf(128.0f);

    for (int row = warp; row < B * 4; row += 8) {
        int b = row >> 2;
        int h = row & 3;
        uint2 qv = ((const uint2 *)(iq_batch + (size_t)row * 128u))[lane];
        float f0 = mtp_bf16_lo(qv.x), f1 = mtp_bf16_hi(qv.x);
        float f2 = mtp_bf16_lo(qv.y), f3 = mtp_bf16_hi(qv.y);
        float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
        amax = warp_max_f32(amax);
        amax = __shfl_sync(0xFFFFFFFFu, amax, 0);
        int ok = (amax >= 1e-35f && isfinite(amax));
        float inv = ok ? (127.0f / amax) : 0.0f;
        uint32_t c0 = (uint32_t)(uint8_t)mtp_quant_i8_scalar(f0, inv);
        uint32_t c1 = (uint32_t)(uint8_t)mtp_quant_i8_scalar(f1, inv);
        uint32_t c2 = (uint32_t)(uint8_t)mtp_quant_i8_scalar(f2, inv);
        uint32_t c3 = (uint32_t)(uint8_t)mtp_quant_i8_scalar(f3, inv);
        s_iq_q[b][h][lane] = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
        if (lane == 0) {
            s_iq_s[b][h] = ok ? (amax * (1.0f / 127.0f) * rsqrt128) : 0.0f;
        }
    }
    {
        uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        uint4 *sh4 = (uint4 *)s_hist_u32;
        const int tot_u4 = (SUB_HISTS * PACKED_BINS) >> 2;
        for (int i = tid; i < tot_u4; i += 256) {
            sh4[i] = z4;
        }
    }
    __syncthreads();

    int qw_in_warp = lane >> 3; /* 0..3 */
    int qlane = lane & 7;       /* 0..7 */
    uint32_t qmask = 0xFFu << (qw_in_warp * 8);
    int w_off = qlane << 2;
    int src_qw_lane = ((lane >> 1) & 3) * 8;

    int wstride = gridDim.x * 128;
    int wbase = (blockIdx.x * 8 + warp) * 16;

    if (B == 1) {
        int4 rq0 = *(const int4 *)(&s_iq_q[0][0][w_off]);
        int4 rq1 = *(const int4 *)(&s_iq_q[0][1][w_off]);
        int4 rq2 = *(const int4 *)(&s_iq_q[0][2][w_off]);
        int4 rq3 = *(const int4 *)(&s_iq_q[0][3][w_off]);
        float qs0 = s_iq_s[0][0], qs1 = s_iq_s[0][1], qs2 = s_iq_s[0][2], qs3 = s_iq_s[0][3];

        for (; wbase + 16 <= min_active; wbase += wstride) {
            float ks_lane = (lane < 16) ? __ldcs(pooled_k_s + wbase + lane) : 0.0f;
            float ks0 = __shfl_sync(0xFFFFFFFFu, ks_lane, qw_in_warp * 4 + 0);
            float ks1 = __shfl_sync(0xFFFFFFFFu, ks_lane, qw_in_warp * 4 + 1);
            float ks2 = __shfl_sync(0xFFFFFFFFu, ks_lane, qw_in_warp * 4 + 2);
            float ks3 = __shfl_sync(0xFFFFFFFFu, ks_lane, qw_in_warp * 4 + 3);
            int b0 = wbase + qw_in_warp * 4;

            int4 kv0 = __ldcs(((const int4 *)(pooled_k_q + (size_t)(b0 + 0) * 128u)) + qlane);
            int4 kv1 = __ldcs(((const int4 *)(pooled_k_q + (size_t)(b0 + 1) * 128u)) + qlane);
            float sc0 = mtp_eval_idx_dp4a(kv0, ks0, rq0, rq1, rq2, rq3, qs0, qs1, qs2, qs3, qmask);
            float sc1 = mtp_eval_idx_dp4a(kv1, ks1, rq0, rq1, rq2, rq3, qs0, qs1, qs2, qs3, qmask);
            uint32_t pair01 = (mtp_nonneg_f32_to_key(sc0) >> 16) | ((mtp_nonneg_f32_to_key(sc1) >> 16) << 16);

            int4 kv2 = __ldcs(((const int4 *)(pooled_k_q + (size_t)(b0 + 2) * 128u)) + qlane);
            int4 kv3 = __ldcs(((const int4 *)(pooled_k_q + (size_t)(b0 + 3) * 128u)) + qlane);
            float sc2 = mtp_eval_idx_dp4a(kv2, ks2, rq0, rq1, rq2, rq3, qs0, qs1, qs2, qs3, qmask);
            float sc3 = mtp_eval_idx_dp4a(kv3, ks3, rq0, rq1, rq2, rq3, qs0, qs1, qs2, qs3, qmask);
            uint32_t pair23 = (mtp_nonneg_f32_to_key(sc2) >> 16) | ((mtp_nonneg_f32_to_key(sc3) >> 16) << 16);

            mtp_idx_emit16_u16_hist<BIN_SHIFT>(pair01, pair23, (uint16_t *)scores_batch, wbase,
                                               s_hist_u32[warp & 1], lane, src_qw_lane);
        }
    } else {
        /* B=2..8: Load 4 pooled_k_q blocks ONCE, reuse s_iq_q[b] across all 4 blocks (<=64 regs -> 4 CTAs/SM!). */
        for (; wbase + 16 <= min_active; wbase += wstride) {
            float ks_lane = (lane < 16) ? __ldcs(pooled_k_s + wbase + lane) : 0.0f;
            float ks0 = __shfl_sync(0xFFFFFFFFu, ks_lane, qw_in_warp * 4 + 0);
            float ks1 = __shfl_sync(0xFFFFFFFFu, ks_lane, qw_in_warp * 4 + 1);
            float ks2 = __shfl_sync(0xFFFFFFFFu, ks_lane, qw_in_warp * 4 + 2);
            float ks3 = __shfl_sync(0xFFFFFFFFu, ks_lane, qw_in_warp * 4 + 3);
            int b0 = wbase + qw_in_warp * 4;

            int4 kv0 = __ldcs(((const int4 *)(pooled_k_q + (size_t)(b0 + 0) * 128u)) + qlane);
            int4 kv1 = __ldcs(((const int4 *)(pooled_k_q + (size_t)(b0 + 1) * 128u)) + qlane);
            int4 kv2 = __ldcs(((const int4 *)(pooled_k_q + (size_t)(b0 + 2) * 128u)) + qlane);
            int4 kv3 = __ldcs(((const int4 *)(pooled_k_q + (size_t)(b0 + 3) * 128u)) + qlane);

            #pragma unroll 1
            for (int b = 0; b < B; b++) {
                if (s_num_comp[b] <= QW_QSA_BUDGET_BLOCKS) continue;
                int4 q0 = *(const int4 *)(&s_iq_q[b][0][w_off]);
                int4 q1 = *(const int4 *)(&s_iq_q[b][1][w_off]);
                int4 q2 = *(const int4 *)(&s_iq_q[b][2][w_off]);
                int4 q3 = *(const int4 *)(&s_iq_q[b][3][w_off]);
                float qs0 = s_iq_s[b][0], qs1 = s_iq_s[b][1], qs2 = s_iq_s[b][2], qs3 = s_iq_s[b][3];

                float sc0 = mtp_eval_idx_dp4a(kv0, ks0, q0, q1, q2, q3, qs0, qs1, qs2, qs3, qmask);
                float sc1 = mtp_eval_idx_dp4a(kv1, ks1, q0, q1, q2, q3, qs0, qs1, qs2, qs3, qmask);
                uint32_t pair01 = (mtp_nonneg_f32_to_key(sc0) >> 16) | ((mtp_nonneg_f32_to_key(sc1) >> 16) << 16);

                float sc2 = mtp_eval_idx_dp4a(kv2, ks2, q0, q1, q2, q3, qs0, qs1, qs2, qs3, qmask);
                float sc3 = mtp_eval_idx_dp4a(kv3, ks3, q0, q1, q2, q3, qs0, qs1, qs2, qs3, qmask);
                uint32_t pair23 = (mtp_nonneg_f32_to_key(sc2) >> 16) | ((mtp_nonneg_f32_to_key(sc3) >> 16) << 16);

                uint16_t *scores_u16 = (uint16_t *)(scores_batch + (size_t)b * (size_t)max_blocks);
                mtp_idx_emit16_u16_hist<BIN_SHIFT>(pair01, pair23, scores_u16, wbase,
                                                   s_hist_u32[b], lane, src_qw_lane);
            }
        }
    }

    /* Boundary tail tiles (at most 1-2 iterations across the entire grid; minimal register footprint). */
    for (; wbase < max_comp; wbase += wstride) {
        int b0 = wbase + qw_in_warp * 4;
        #pragma unroll 1
        for (int t = 0; t < 4; t++) {
            int blk_t = b0 + t;
            if (blk_t >= max_comp) continue;
            int4 kv = __ldcs(((const int4 *)(pooled_k_q + (size_t)blk_t * 128u)) + qlane);
            float ks = (qlane == 0) ? __ldcs(pooled_k_s + blk_t) : 0.0f;
            #pragma unroll 1
            for (int b = 0; b < B; b++) {
                int nc_b = s_num_comp[b];
                if (nc_b <= QW_QSA_BUDGET_BLOCKS || blk_t >= nc_b) continue;
                int4 q0 = *(const int4 *)(&s_iq_q[b][0][w_off]);
                int4 q1 = *(const int4 *)(&s_iq_q[b][1][w_off]);
                int4 q2 = *(const int4 *)(&s_iq_q[b][2][w_off]);
                int4 q3 = *(const int4 *)(&s_iq_q[b][3][w_off]);
                float sc = mtp_eval_idx_dp4a(kv, ks, q0, q1, q2, q3,
                                             s_iq_s[b][0], s_iq_s[b][1], s_iq_s[b][2], s_iq_s[b][3], qmask);
                if (qlane == 0) {
                    uint32_t u16 = mtp_nonneg_f32_to_key(sc) >> 16;
                    ((uint16_t *)(scores_batch + (size_t)b * (size_t)max_blocks))[blk_t] = (uint16_t)u16;
                    uint32_t bin = u16 >> BIN_SHIFT;
                    if (bin != 0u) {
                        uint32_t *sh = s_hist_u32[(B == 1) ? (warp & 1) : b];
                        atomicAdd(&sh[bin >> 1], (bin & 1u) ? 0x00010000u : 1u);
                    }
                }
            }
        }
    }
    __syncthreads();

    if (B == 1) {
        uint32_t *gh = idx_hist_batch;
        #pragma unroll
        for (int i = tid; i < PACKED_BINS; i += 256) {
            uint32_t p0 = s_hist_u32[0][i];
            uint32_t p1 = s_hist_u32[1][i];
            uint32_t c_lo = (p0 & 0xFFFFu) + (p1 & 0xFFFFu);
            uint32_t c_hi = (p0 >> 16) + (p1 >> 16);
            if (c_lo > 0u) atomicAdd(&gh[i * 2], c_lo);
            if (c_hi > 0u) atomicAdd(&gh[i * 2 + 1], c_hi);
        }
    } else {
        #pragma unroll
        for (int b = 0; b < B; b++) {
            if (s_num_comp[b] <= QW_QSA_BUDGET_BLOCKS) continue;
            uint32_t *gh = idx_hist_batch + (size_t)b * 2048u;
            for (int i = tid; i < PACKED_BINS; i += 256) {
                uint32_t pair = s_hist_u32[b][i];
                uint32_t c_lo = pair & 0xFFFFu;
                uint32_t c_hi = pair >> 16;
                if (c_lo > 0u) atomicAdd(&gh[i * 2], c_lo);
                if (c_hi > 0u) atomicAdd(&gh[i * 2 + 1], c_hi);
            }
        }
    }
}

/*
 * Wave 2 batched compaction: vectorized uint4 L2 scan over uint16_t scores with warp-skip!
 * idx_meta[0..B-1] holds strict_wr[b], idx_meta[B..2*B-1] holds eq_cnt[b]; strict winners stage in topk_out[b, 0..511].
 */
template <int B>
__global__ void mtp_idx_compact_batch_kernel(
    const float * __restrict__ scores_batch,
    const int * __restrict__ d_pos_vec,
    int max_blocks,
    const uint32_t * __restrict__ idx_hist_batch,
    uint32_t * __restrict__ idx_meta,
    int32_t * __restrict__ idx_eq_blk,
    uint32_t * __restrict__ idx_eq_key,
    int32_t * __restrict__ topk_out_batch
) {
    enum {
        HIST_BINS = (B <= 4) ? 2048 : 1024,
        BIN_SHIFT = (B <= 4) ? 4 : 5
    };

    int b_tok = blockIdx.y;
    int num_complete = (d_pos_vec[b_tok] + 1) >> 2;
    if (num_complete <= QW_QSA_BUDGET_BLOCKS) return;

    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_win;
    int tid = threadIdx.x;
    int lane = tid & 31;
    uint32_t win_bin = mtp_find_win_bin<HIST_BINS>(idx_hist_batch + (size_t)b_tok * 2048u, tid, s_wsum, &s_win);
    uint32_t win_u16_lo = win_bin << BIN_SHIFT;

    const uint32_t eq_cap_b = (uint32_t)(MTP_QIDX_EQ_CAP / B);
    const uint16_t *scores_u16 = (const uint16_t *)(scores_batch + (size_t)b_tok * (size_t)max_blocks);
    int32_t *strict_dst = topk_out_batch + (size_t)b_tok * (size_t)QW_QSA_TOPK_LEN;
    int32_t *eq_blk = idx_eq_blk + (size_t)b_tok * (size_t)eq_cap_b;
    uint32_t *eq_key = idx_eq_key + (size_t)b_tok * (size_t)eq_cap_b;

    int gtid = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;
    int aligned16 = (((uintptr_t)scores_u16 & 15u) == 0u);

    if (aligned16) {
        int n_u4 = num_complete >> 3;
        int n_u4_aligned = ((n_u4 + 31) >> 5) << 5;
        for (int blk8 = gtid; blk8 < n_u4_aligned; blk8 += stride) {
            int valid8 = (blk8 < n_u4);
            uint4 v = valid8 ? ((const uint4 *)scores_u16)[blk8] : make_uint4(0u, 0u, 0u, 0u);
            uint32_t us[8] = {
                v.x & 0xFFFFu, v.x >> 16, v.y & 0xFFFFu, v.y >> 16,
                v.z & 0xFFFFu, v.z >> 16, v.w & 0xFFFFu, v.w >> 16
            };
            uint32_t mx = max(max(max(us[0], us[1]), max(us[2], us[3])),
                              max(max(us[4], us[5]), max(us[6], us[7])));
            if (!__any_sync(0xFFFFFFFFu, valid8 && (mx >= win_u16_lo))) continue;

            int base_blk = blk8 << 3;
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                uint32_t uj = us[j];
                uint32_t bin = uj >> BIN_SHIFT;
                int is_strict = valid8 && (bin > win_bin);
                int is_eq = valid8 && (bin == win_bin);

                uint32_t smask = __ballot_sync(0xFFFFFFFFu, is_strict);
                if (smask != 0u) {
                    int leader = __ffs(smask) - 1;
                    uint32_t base_slot = 0u;
                    if (lane == leader) base_slot = atomicAdd(&idx_meta[b_tok], (uint32_t)__popc(smask));
                    base_slot = __shfl_sync(0xFFFFFFFFu, base_slot, leader);
                    if (is_strict) {
                        uint32_t slot = base_slot + (uint32_t)__popc(smask & ((1u << lane) - 1u));
                        if (slot < (uint32_t)QW_QSA_BUDGET_BLOCKS) strict_dst[slot] = base_blk + j;
                    }
                }

                uint32_t emask = __ballot_sync(0xFFFFFFFFu, is_eq);
                if (emask != 0u) {
                    int leader = __ffs(emask) - 1;
                    uint32_t base_slot = 0u;
                    if (lane == leader) base_slot = atomicAdd(&idx_meta[B + b_tok], (uint32_t)__popc(emask));
                    base_slot = __shfl_sync(0xFFFFFFFFu, base_slot, leader);
                    if (is_eq) {
                        uint32_t slot = base_slot + (uint32_t)__popc(emask & ((1u << lane) - 1u));
                        if (slot < eq_cap_b) {
                            eq_blk[slot] = base_blk + j;
                            eq_key[slot] = uj;
                        }
                    }
                }
            }
        }
        int tail_base = n_u4 << 3;
        if (blockIdx.x == 0 && tid < 32 && tail_base < num_complete) {
            int blk = tail_base + lane;
            int valid = (blk < num_complete);
            uint32_t u = valid ? (uint32_t)scores_u16[blk] : 0u;
            uint32_t bin = u >> BIN_SHIFT;
            int is_strict = valid && (bin > win_bin);
            int is_eq = valid && (bin == win_bin);

            uint32_t smask = __ballot_sync(0xFFFFFFFFu, is_strict);
            if (smask != 0u) {
                int leader = __ffs(smask) - 1;
                uint32_t base_slot = 0u;
                if (lane == leader) base_slot = atomicAdd(&idx_meta[b_tok], (uint32_t)__popc(smask));
                base_slot = __shfl_sync(0xFFFFFFFFu, base_slot, leader);
                if (is_strict) {
                    uint32_t slot = base_slot + (uint32_t)__popc(smask & ((1u << lane) - 1u));
                    if (slot < (uint32_t)QW_QSA_BUDGET_BLOCKS) strict_dst[slot] = blk;
                }
            }
            uint32_t emask = __ballot_sync(0xFFFFFFFFu, is_eq);
            if (emask != 0u) {
                int leader = __ffs(emask) - 1;
                uint32_t base_slot = 0u;
                if (lane == leader) base_slot = atomicAdd(&idx_meta[B + b_tok], (uint32_t)__popc(emask));
                base_slot = __shfl_sync(0xFFFFFFFFu, base_slot, leader);
                if (is_eq) {
                    uint32_t slot = base_slot + (uint32_t)__popc(emask & ((1u << lane) - 1u));
                    if (slot < eq_cap_b) {
                        eq_blk[slot] = blk;
                        eq_key[slot] = u;
                    }
                }
            }
        }
    } else {
        int n_aligned = ((num_complete + 31) >> 5) << 5;
        for (int blk = gtid; blk < n_aligned; blk += stride) {
            int valid = (blk < num_complete);
            uint32_t u = valid ? (uint32_t)scores_u16[blk] : 0u;
            uint32_t bin = u >> BIN_SHIFT;
            int is_strict = valid && (bin > win_bin);
            int is_eq = valid && (bin == win_bin);

            uint32_t smask = __ballot_sync(0xFFFFFFFFu, is_strict);
            if (smask != 0u) {
                int leader = __ffs(smask) - 1;
                uint32_t base_slot = 0u;
                if (lane == leader) base_slot = atomicAdd(&idx_meta[b_tok], (uint32_t)__popc(smask));
                base_slot = __shfl_sync(0xFFFFFFFFu, base_slot, leader);
                if (is_strict) {
                    uint32_t slot = base_slot + (uint32_t)__popc(smask & ((1u << lane) - 1u));
                    if (slot < (uint32_t)QW_QSA_BUDGET_BLOCKS) strict_dst[slot] = blk;
                }
            }
            uint32_t emask = __ballot_sync(0xFFFFFFFFu, is_eq);
            if (emask != 0u) {
                int leader = __ffs(emask) - 1;
                uint32_t base_slot = 0u;
                if (lane == leader) base_slot = atomicAdd(&idx_meta[B + b_tok], (uint32_t)__popc(emask));
                base_slot = __shfl_sync(0xFFFFFFFFu, base_slot, leader);
                if (is_eq) {
                    uint32_t slot = base_slot + (uint32_t)__popc(emask & ((1u << lane) - 1u));
                    if (slot < eq_cap_b) {
                        eq_blk[slot] = blk;
                        eq_key[slot] = u;
                    }
                }
            }
        }
    }
}

/*
 * Wave 2 parallel B-CTA finalize: 1-pass sub-bin u16 refine + exact FP32 __dp4a tie-recompute (0 topk mismatch!)
 * + adaptive bitonic sort + 512 ascending block sort.
 */
template <int B>
__global__ void mtp_idx_finalize_topk_batch_kernel(
    const uint16_t * __restrict__ iq_batch,
    const int8_t * __restrict__ pooled_k_q,
    const float * __restrict__ pooled_k_s,
    const float * __restrict__ scores_batch,
    const int * __restrict__ d_pos_vec,
    int max_blocks,
    uint32_t * __restrict__ idx_hist_batch,
    const uint32_t * __restrict__ idx_meta,
    const int32_t * __restrict__ idx_eq_blk,
    const uint32_t * __restrict__ idx_eq_key,
    int32_t * __restrict__ topk_out_batch
) {
    enum {
        HIST_BINS = (B <= 4) ? 2048 : 1024,
        BIN_SHIFT = (B <= 4) ? 4 : 5,
        SUB_BINS  = 1 << BIN_SHIFT,
        SUB_MASK  = SUB_BINS - 1
    };

    int b_tok = blockIdx.x;
    int pos = d_pos_vec[b_tok];
    int num_complete = (pos + 1) >> 2;
    int tid = threadIdx.x; /* 0..255 */
    int32_t *topk_out = topk_out_batch + (size_t)b_tok * (size_t)QW_QSA_TOPK_LEN;

    if (num_complete <= QW_QSA_BUDGET_BLOCKS) {
        for (int s = tid; s < 2048; s += 256) topk_out[s] = ((s >> 2) < num_complete) ? s : -1;
        if (tid < 3) {
            int tp = num_complete * 4 + tid;
            topk_out[2048 + tid] = (tp <= pos) ? tp : -1;
        }
        return;
    }

    __shared__ uint32_t s_hist[SUB_BINS];
    __shared__ int32_t s_blocks[QW_QSA_BUDGET_BLOCKS];
    __shared__ int32_t s_cand[1024];
    __shared__ uint64_t s_tie_key[1024];
    __shared__ __align__(16) uint32_t s_iq_q[4][32];
    __shared__ float s_iq_s[4];
    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_win;
    __shared__ uint32_t s_thresh_u16;
    __shared__ uint32_t s_eq_match_cnt;
    __shared__ int s_wr;
    __shared__ int s_warp_cnt[8];
    __shared__ int s_warp_off[8];

    uint32_t *hist_b = idx_hist_batch + (size_t)b_tok * 2048u;
    uint32_t win_bin = mtp_find_win_bin<HIST_BINS>(hist_b, tid, s_wsum, &s_win);
    for (int i = tid; i < HIST_BINS; i += 256) hist_b[i] = 0u;

    const uint32_t eq_cap_b = (uint32_t)(MTP_QIDX_EQ_CAP / B);
    const uint16_t *scores_u16 = (const uint16_t *)(scores_batch + (size_t)b_tok * (size_t)max_blocks);
    const int32_t *eq_blk = idx_eq_blk + (size_t)b_tok * (size_t)eq_cap_b;
    const uint32_t *eq_key = idx_eq_key + (size_t)b_tok * (size_t)eq_cap_b;

    uint32_t strict_cnt = idx_meta[b_tok];
    if (strict_cnt > (uint32_t)QW_QSA_BUDGET_BLOCKS) strict_cnt = (uint32_t)QW_QSA_BUDGET_BLOCKS;
    uint32_t rem_cnt = (uint32_t)QW_QSA_BUDGET_BLOCKS - strict_cnt;
    uint32_t eq_cnt = idx_meta[B + b_tok];

    for (uint32_t i = (uint32_t)tid; i < strict_cnt; i += 256u) {
        s_blocks[i] = topk_out[i];
    }

    int use_eq_buf = (eq_cnt <= eq_cap_b);
    if (tid < SUB_BINS) s_hist[tid] = 0u;
    if (tid == 0) s_wr = (int)strict_cnt;
    __syncthreads();

    if (rem_cnt > 0u) {
        if (use_eq_buf) {
            for (uint32_t i = (uint32_t)tid; i < eq_cnt; i += 256u) {
                atomicAdd(&s_hist[eq_key[i] & (uint32_t)SUB_MASK], 1u);
            }
        } else {
            for (int b = tid; b < num_complete; b += 256) {
                uint32_t u = (uint32_t)scores_u16[b];
                if ((u >> BIN_SHIFT) == win_bin) atomicAdd(&s_hist[u & (uint32_t)SUB_MASK], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int acc = 0, rem = (int)rem_cnt;
            uint32_t chosen = 0u;
            for (int bin = SUB_BINS - 1; bin >= 0; bin--) {
                int c = (int)s_hist[bin];
                if (acc + c >= rem) { chosen = (uint32_t)bin; break; }
                acc += c;
            }
            s_thresh_u16 = (win_bin << BIN_SHIFT) | chosen;
        }
        __syncthreads();

        uint32_t thresh_u16 = s_thresh_u16;
        if (use_eq_buf) {
            for (uint32_t i = (uint32_t)tid; i < eq_cnt; i += 256u) {
                if (eq_key[i] > thresh_u16) {
                    int slot = atomicAdd(&s_wr, 1);
                    if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = eq_blk[i];
                }
            }
        } else {
            for (int b = tid; b < num_complete; b += 256) {
                uint32_t u = (uint32_t)scores_u16[b];
                if ((u >> BIN_SHIFT) == win_bin && u > thresh_u16) {
                    int slot = atomicAdd(&s_wr, 1);
                    if (slot < QW_QSA_BUDGET_BLOCKS) s_blocks[slot] = b;
                }
            }
        }
        __syncthreads();

        if (s_wr < QW_QSA_BUDGET_BLOCKS) {
            int need = QW_QSA_BUDGET_BLOCKS - s_wr;
            int base_slot = s_wr;
            if (tid == 0) s_eq_match_cnt = 0u;
            __syncthreads();

            if (use_eq_buf) {
                for (uint32_t i = (uint32_t)tid; i < eq_cnt; i += 256u) {
                    if (eq_key[i] == thresh_u16) {
                        uint32_t mslot = atomicAdd(&s_eq_match_cnt, 1u);
                        if (mslot < 1024u) s_cand[mslot] = eq_blk[i];
                    }
                }
            } else {
                for (int b = tid; b < num_complete; b += 256) {
                    if ((uint32_t)scores_u16[b] == thresh_u16) {
                        uint32_t mslot = atomicAdd(&s_eq_match_cnt, 1u);
                        if (mslot < 1024u) s_cand[mslot] = b;
                    }
                }
            }
            __syncthreads();

            uint32_t mcnt = s_eq_match_cnt;
            if (mcnt <= 1024u) {
                int sort_n = 2;
                while (sort_n < (int)mcnt) sort_n <<= 1;

                if (thresh_u16 != 0u && mcnt > (uint32_t)need) {
                    int warp = tid >> 5;
                    int lane = tid & 31;
                    const uint16_t *iq = iq_batch + (size_t)b_tok * 512u;
                    if (warp < 4) {
                        int h = warp;
                        uint2 qv = ((const uint2 *)(iq + (size_t)h * 128u))[lane];
                        float f0 = mtp_bf16_lo(qv.x), f1 = mtp_bf16_hi(qv.x);
                        float f2 = mtp_bf16_lo(qv.y), f3 = mtp_bf16_hi(qv.y);
                        float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
                        amax = warp_max_f32(amax);
                        amax = __shfl_sync(0xFFFFFFFFu, amax, 0);
                        int ok = (amax >= 1e-35f && isfinite(amax));
                        float inv = ok ? (127.0f / amax) : 0.0f;
                        uint32_t c0 = (uint32_t)(uint8_t)mtp_quant_i8_scalar(f0, inv);
                        uint32_t c1 = (uint32_t)(uint8_t)mtp_quant_i8_scalar(f1, inv);
                        uint32_t c2 = (uint32_t)(uint8_t)mtp_quant_i8_scalar(f2, inv);
                        uint32_t c3 = (uint32_t)(uint8_t)mtp_quant_i8_scalar(f3, inv);
                        s_iq_q[h][lane] = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
                        if (lane == 0) {
                            s_iq_s[h] = ok ? (amax * (1.0f / 127.0f) * rsqrtf(128.0f)) : 0.0f;
                        }
                    }
                    __syncthreads();

                    int qw_in_cta = tid >> 3;
                    int qlane = tid & 7;
                    int qw_in_warp = (tid >> 3) & 3;
                    uint32_t qmask = 0xFFu << (qw_in_warp * 8);
                    int w_off = qlane << 2;
                    int4 rq0 = *(const int4 *)(&s_iq_q[0][w_off]);
                    int4 rq1 = *(const int4 *)(&s_iq_q[1][w_off]);
                    int4 rq2 = *(const int4 *)(&s_iq_q[2][w_off]);
                    int4 rq3 = *(const int4 *)(&s_iq_q[3][w_off]);
                    float qs0 = s_iq_s[0], qs1 = s_iq_s[1], qs2 = s_iq_s[2], qs3 = s_iq_s[3];

                    for (uint32_t idx = (uint32_t)qw_in_cta; idx < mcnt; idx += 32u) {
                        int blk = s_cand[idx];
                        int4 kv = ((const int4 *)(pooled_k_q + (size_t)blk * 128u))[qlane];
                        float ks = (qlane == 0) ? pooled_k_s[blk] : 0.0f;
                        float sc = mtp_eval_idx_dp4a(kv, ks, rq0, rq1, rq2, rq3, qs0, qs1, qs2, qs3, qmask);
                        if (qlane == 0) {
                            uint32_t fkey = mtp_nonneg_f32_to_key(sc);
                            s_tie_key[idx] = ((uint64_t)fkey << 32) | (uint64_t)(0x7FFFFFFFu - (uint32_t)blk);
                        }
                    }
                    for (int i = tid; i < sort_n; i += 256) {
                        if ((uint32_t)i >= mcnt) s_tie_key[i] = 0ULL;
                    }
                    __syncthreads();

                    int half_n = sort_n >> 1;
                    for (int k = 2; k <= sort_n; k <<= 1) {
                        for (int j = k >> 1; j > 0; j >>= 1) {
                            for (int t = tid; t < half_n; t += 256) {
                                int idx0 = ((t & ~(j - 1)) << 1) | (t & (j - 1));
                                int idx1 = idx0 | j;
                                uint64_t a = s_tie_key[idx0];
                                uint64_t b = s_tie_key[idx1];
                                int desc = ((idx0 & k) == 0);
                                if ((desc && a < b) || (!desc && a > b)) {
                                    s_tie_key[idx0] = b;
                                    s_tie_key[idx1] = a;
                                }
                            }
                            __syncthreads();
                        }
                    }
                    for (int i = tid; i < need; i += 256) {
                        s_blocks[base_slot + i] = (int32_t)(0x7FFFFFFFu - (uint32_t)(s_tie_key[i] & 0xFFFFFFFFULL));
                    }
                    __syncthreads();
                } else {
                    for (int i = tid; i < sort_n; i += 256) {
                        if ((uint32_t)i >= mcnt) s_cand[i] = 0x7FFFFFFF;
                    }
                    __syncthreads();
                    if (mcnt > (uint32_t)need) {
                        int half_n = sort_n >> 1;
                        for (int k = 2; k <= sort_n; k <<= 1) {
                            for (int j = k >> 1; j > 0; j >>= 1) {
                                for (int t = tid; t < half_n; t += 256) {
                                    int idx0 = ((t & ~(j - 1)) << 1) | (t & (j - 1));
                                    int idx1 = idx0 | j;
                                    int32_t a = s_cand[idx0];
                                    int32_t b = s_cand[idx1];
                                    int asc = ((idx0 & k) == 0);
                                    if ((asc && a > b) || (!asc && a < b)) {
                                        s_cand[idx0] = b;
                                        s_cand[idx1] = a;
                                    }
                                }
                                __syncthreads();
                            }
                        }
                    }
                    for (int i = tid; i < need; i += 256) {
                        s_blocks[base_slot + i] = s_cand[i];
                    }
                    __syncthreads();
                }
            } else {
                int lane = tid & 31, warp = tid >> 5;
                int filled = 0;
                for (int base = 0; base < num_complete && filled < need; base += 256) {
                    int b = base + tid;
                    int match = (b < num_complete && (uint32_t)scores_u16[b] == thresh_u16);
                    if (!__syncthreads_or(match)) continue;
                    uint32_t mask = __ballot_sync(0xFFFFFFFFu, match);
                    int wcnt = __popc(mask);
                    int rank = __popc(mask & ((1u << lane) - 1u));
                    if (lane == 0) s_warp_cnt[warp] = wcnt;
                    __syncthreads();
                    if (tid == 0) {
                        int acc = filled;
                        for (int w = 0; w < 8; w++) { s_warp_off[w] = acc; acc += s_warp_cnt[w]; }
                    }
                    __syncthreads();
                    if (match) {
                        int idx = s_warp_off[warp] + rank;
                        if (idx < need) s_blocks[base_slot + idx] = b;
                    }
                    filled = s_warp_off[7] + s_warp_cnt[7];
                    __syncthreads();
                }
            }
        }
    }

    for (int k = 2; k <= QW_QSA_BUDGET_BLOCKS; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int i = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
            int ixj = i | j;
            int32_t a = s_blocks[i], b = s_blocks[ixj];
            int asc = ((i & k) == 0);
            if ((asc && a > b) || (!asc && a < b)) { s_blocks[i] = b; s_blocks[ixj] = a; }
            __syncthreads();
        }
    }

    for (int s = tid; s < 2048; s += 256) topk_out[s] = s_blocks[s >> 2] * 4 + (s & 3);
    if (tid < 3) {
        int tp = num_complete * 4 + tid;
        topk_out[2048 + tid] = (tp <= pos) ? tp : -1;
    }
}

__global__ void qsa_tail_save_batch_kernel(
    const uint16_t * __restrict__ tail_buf,
    const uint16_t * __restrict__ idx_qk_batch,
    const int32_t * __restrict__ tail_pos3d,
    uint16_t * __restrict__ tail_bak,
    uint16_t * __restrict__ idxk_bak,
    int32_t * __restrict__ tail_pos3d_bak,
    int B
) {
    int tid = threadIdx.x; /* 0..127 */
    for (int s = 0; s < 4; s++) tail_bak[(size_t)s * 128u + (size_t)tid] = tail_buf[(size_t)s * 128u + (size_t)tid];
    for (int b = 0; b < B; b++) {
        idxk_bak[(size_t)b * 128u + (size_t)tid] = idx_qk_batch[(size_t)b * 640u + 512u + (size_t)tid];
    }
    if (tid < 3 && tail_pos3d != NULL && tail_pos3d_bak != NULL) {
        tail_pos3d_bak[tid] = tail_pos3d[tid];
    }
}

__global__ void qsa_tail_restore_layers_kernel(
    uint16_t *const * __restrict__ d_tail_ptrs,
    const uint16_t * __restrict__ tail_bak_all,
    const uint16_t * __restrict__ idxk_bak_all,
    int32_t * __restrict__ d_tail_pos3d_all,
    const int32_t * __restrict__ tail_pos3d_bak_all,
    int start_pos,
    int rope_delta,
    int n_accepted,
    int n_layers
) {
    int l = blockIdx.x;
    int tid = threadIdx.x; /* 0..127 */
    if (l >= n_layers) return;
    uint16_t *dst = d_tail_ptrs[l];
    const uint16_t *tb = tail_bak_all + (size_t)l * (4u * 128u);
    const uint16_t *kb = idxk_bak_all + (size_t)l * ((size_t)QW_MTP_MAX_VERIFY * 128u);
    for (int s = 0; s < 4; s++) dst[(size_t)s * 128u + (size_t)tid] = tb[(size_t)s * 128u + (size_t)tid];
    if (tid < 3 && d_tail_pos3d_all != NULL && tail_pos3d_bak_all != NULL) {
        d_tail_pos3d_all[(size_t)l * 3u + (size_t)tid] = tail_pos3d_bak_all[(size_t)l * 3u + (size_t)tid];
    }
    for (int t = 0; t < n_accepted; t++) {
        int slot = (start_pos + t) & 3;
        dst[(size_t)slot * 128u + (size_t)tid] = kb[(size_t)t * 128u + (size_t)tid];
        if (slot == 0 && tid < 3 && d_tail_pos3d_all != NULL) {
            d_tail_pos3d_all[(size_t)l * 3u + (size_t)tid] = start_pos + t + rope_delta;
        }
    }
}

__global__ void embed_repeat_hc_batch_kernel(
    const uint16_t * __restrict__ embed_batch,
    uint16_t * __restrict__ res_hc_out,
    int B
) {
    int b = blockIdx.y;
    int i8 = blockIdx.x * blockDim.x + threadIdx.x; /* 0..255 -> 2048 bf16s */
    if (b >= B || i8 >= 256) return;
    uint4 ev = ((const uint4 *)(embed_batch + (size_t)b * 2048u))[i8];
    uint4 *dst = (uint4 *)(res_hc_out + (size_t)b * 8192u);
    dst[0 * 256 + i8] = ev;
    dst[1 * 256 + i8] = ev;
    dst[2 * 256 + i8] = ev;
    dst[3 * 256 + i8] = ev;
}

/* ======================= C EXPORTS ======================= */

static void mtp_configure_smem_carveout_once(void) {
    static int configured = 0;
    if (configured) return;
    configured = 1;
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    (void)cudaThreadExchangeStreamCaptureMode(&mode);
    /* 100 KB smem carveout on sm_86 for high-occupancy batched GEMV, dedup MoE & 1M indexer kernels. */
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

    cudaFuncSetAttribute(moe_topk_gate_up_nvfp4_dedup_kernel<2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_topk_gate_up_nvfp4_dedup_kernel<3>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_topk_gate_up_nvfp4_dedup_kernel<4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_topk_gate_up_nvfp4_dedup_kernel<5>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_topk_gate_up_nvfp4_dedup_kernel<6>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_topk_gate_up_nvfp4_dedup_kernel<7>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_topk_gate_up_nvfp4_dedup_kernel<8>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);

    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<2, 224, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<3, 288, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<4, 416, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<5, 416, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<6, 800, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<7, 800, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<8, 800, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);

    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<2, 224, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<3, 288, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<4, 416, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<5, 416, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<6, 800, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<7, 800, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<8, 800, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);

    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<5, 416, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, 5 * 9 * 1024);
    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<6, 800, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, 6 * 9 * 1024);
    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<7, 800, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, 7 * 9 * 1024);
    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<8, 800, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, 8 * 9 * 1024);
    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<5, 416, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 5 * 9 * 1024);
    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<6, 800, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 6 * 9 * 1024);
    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<7, 800, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 7 * 9 * 1024);
    cudaFuncSetAttribute(moe_down_shared_i8_combine_dedup_kernel<8, 800, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 8 * 9 * 1024);

    cudaFuncSetAttribute(indexer_score_hist11_i8_batch_kernel<3>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(indexer_score_hist11_i8_batch_kernel<4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(indexer_score_hist11_i8_batch_kernel<5>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(indexer_score_hist11_i8_batch_kernel<6>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(indexer_score_hist11_i8_batch_kernel<7>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(indexer_score_hist11_i8_batch_kernel<8>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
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
        if (B >= 3) mtp_configure_smem_carveout_once();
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
        if (B >= 3) mtp_configure_smem_carveout_once();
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
        if (B >= 3) mtp_configure_smem_carveout_once();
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

extern "C" cudaError_t qw_mtp_prep_input_i8_fast(
    const uint16_t *embed_in, const uint16_t *prev_res_hc,
    const uint16_t *pre_fc_norm_embed, const uint16_t *pre_fc_norm_hidden,
    const int8_t *fc_embed_q, const float *fc_embed_s,
    const int8_t *fc_hidden_q, const float *fc_hidden_s,
    uint16_t *out_res_hc, uint16_t *scratch_en, uint16_t *scratch_hn, uint16_t *scratch_ep,
    int T, float eps, cudaStream_t stream
) {
    if (T <= 0) return cudaErrorInvalidValue;
    cudaError_t err;
    err = qw_rmsnorm_bf16_chunk_fast(embed_in, pre_fc_norm_embed, scratch_en, T, 1, 2048, 0, eps, stream);
    if (err != cudaSuccess) return err;
    err = qw_rmsnorm_bf16_chunk_fast(prev_res_hc, pre_fc_norm_hidden, scratch_hn, T, 4, 2048, 0, eps, stream);
    if (err != cudaSuccess) return err;

    if (T <= QW_MTP_MAX_VERIFY) {
        err = qw_gemv_i8_batch_fast(fc_embed_q, fc_embed_s, scratch_en, scratch_ep, T, 2048, 2048, stream);
        if (err != cudaSuccess) return err;
        int blocks = 2048 / 4;
        switch (T) {
            case 1: mtp_fc_hidden_add_batch_kernel<1><<<blocks, 128, 0, stream>>>(fc_hidden_q, fc_hidden_s, scratch_hn, scratch_ep, out_res_hc); break;
            case 2: mtp_fc_hidden_add_batch_kernel<2><<<blocks, 128, 0, stream>>>(fc_hidden_q, fc_hidden_s, scratch_hn, scratch_ep, out_res_hc); break;
            case 3: mtp_fc_hidden_add_batch_kernel<3><<<blocks, 128, 0, stream>>>(fc_hidden_q, fc_hidden_s, scratch_hn, scratch_ep, out_res_hc); break;
            case 4: mtp_fc_hidden_add_batch_kernel<4><<<blocks, 128, 0, stream>>>(fc_hidden_q, fc_hidden_s, scratch_hn, scratch_ep, out_res_hc); break;
            case 5: mtp_fc_hidden_add_batch_large_kernel<5><<<blocks, 128, 0, stream>>>(fc_hidden_q, fc_hidden_s, scratch_hn, scratch_ep, out_res_hc); break;
            case 6: mtp_fc_hidden_add_batch_large_kernel<6><<<blocks, 128, 0, stream>>>(fc_hidden_q, fc_hidden_s, scratch_hn, scratch_ep, out_res_hc); break;
            case 7: mtp_fc_hidden_add_batch_large_kernel<7><<<blocks, 128, 0, stream>>>(fc_hidden_q, fc_hidden_s, scratch_hn, scratch_ep, out_res_hc); break;
            case 8: mtp_fc_hidden_add_batch_large_kernel<8><<<blocks, 128, 0, stream>>>(fc_hidden_q, fc_hidden_s, scratch_hn, scratch_ep, out_res_hc); break;
            default: return cudaErrorInvalidValue;
        }
        return cudaGetLastError();
    }

    err = qw_gemm_i8_tc(fc_embed_q, fc_embed_s, scratch_en, scratch_ep, T, 2048, 2048, stream);
    if (err != cudaSuccess) return err;
    err = qw_gemm_i8_tc(fc_hidden_q, fc_hidden_s, scratch_hn, out_res_hc, T * 4, 2048, 2048, stream);
    if (err != cudaSuccess) return err;
    dim3 agrid(4, T);
    mtp_add_ep_chunk_kernel<<<agrid, 256, 0, stream>>>(out_res_hc, scratch_ep, T);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_hc_norm_scatter_batch_fast(
    uint16_t *res_hc, const uint16_t *branch, const uint16_t *inject,
    const uint16_t *hc_norm, uint16_t *xn_out,
    int B, int do_scatter, float eps, cudaStream_t stream
) {
    if (B <= 0 || B > QW_MTP_MAX_VERIFY) return cudaErrorInvalidValue;
    dim3 grid(4, B);
    if (do_scatter) {
        hc_norm_scatter_batch_kernel<1><<<grid, 256, 0, stream>>>(res_hc, branch, inject, hc_norm, xn_out, eps);
    } else {
        hc_norm_scatter_batch_kernel<0><<<grid, 256, 0, stream>>>(res_hc, NULL, NULL, hc_norm, xn_out, eps);
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_hc_mix_from_xn_i8_batch_fast(
    const uint16_t *xn,
    const int8_t *mix_down_q, const float *mix_down_s,
    const int8_t *mix_up_q, const float *mix_up_s,
    const int8_t *block_inject_q, const float *block_inject_s,
    uint16_t *mixed_out, uint16_t *inject_out, uint16_t *lo_buf,
    int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_MTP_MAX_VERIFY) return cudaErrorInvalidValue;
    int blocks_dn = (block_inject_q != NULL && block_inject_s != NULL && inject_out != NULL) ? 260 : 256;
    cudaError_t err;
    switch (B) {
        case 1:
            hc_down_inject_i8_batch_kernel<1><<<blocks_dn, 256, 0, stream>>>(xn, mix_down_q, mix_down_s, block_inject_q, block_inject_s, lo_buf, inject_out);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            hc_up_gate_mean_i8_batch_kernel<1><<<1024, 64, 0, stream>>>(lo_buf, mix_up_q, mix_up_s, xn, mixed_out);
            break;
        case 2:
            hc_down_inject_i8_batch_kernel<2><<<blocks_dn, 256, 0, stream>>>(xn, mix_down_q, mix_down_s, block_inject_q, block_inject_s, lo_buf, inject_out);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            hc_up_gate_mean_i8_batch_kernel<2><<<1024, 64, 0, stream>>>(lo_buf, mix_up_q, mix_up_s, xn, mixed_out);
            break;
        case 3:
            hc_down_inject_i8_batch_kernel<3><<<blocks_dn, 256, 0, stream>>>(xn, mix_down_q, mix_down_s, block_inject_q, block_inject_s, lo_buf, inject_out);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            hc_up_gate_mean_i8_batch_kernel<3><<<1024, 64, 0, stream>>>(lo_buf, mix_up_q, mix_up_s, xn, mixed_out);
            break;
        case 4:
            hc_down_inject_i8_batch_kernel<4><<<blocks_dn, 256, 0, stream>>>(xn, mix_down_q, mix_down_s, block_inject_q, block_inject_s, lo_buf, inject_out);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            hc_up_gate_mean_i8_batch_kernel<4><<<1024, 64, 0, stream>>>(lo_buf, mix_up_q, mix_up_s, xn, mixed_out);
            break;
        case 5:
            hc_down_inject_i8_batch_large_kernel<5><<<blocks_dn, 256, 0, stream>>>(xn, mix_down_q, mix_down_s, block_inject_q, block_inject_s, lo_buf, inject_out);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            hc_up_gate_mean_i8_batch_large_kernel<5><<<1024, 64, 0, stream>>>(lo_buf, mix_up_q, mix_up_s, xn, mixed_out);
            break;
        case 6:
            hc_down_inject_i8_batch_large_kernel<6><<<blocks_dn, 256, 0, stream>>>(xn, mix_down_q, mix_down_s, block_inject_q, block_inject_s, lo_buf, inject_out);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            hc_up_gate_mean_i8_batch_large_kernel<6><<<1024, 64, 0, stream>>>(lo_buf, mix_up_q, mix_up_s, xn, mixed_out);
            break;
        case 7:
            hc_down_inject_i8_batch_large_kernel<7><<<blocks_dn, 256, 0, stream>>>(xn, mix_down_q, mix_down_s, block_inject_q, block_inject_s, lo_buf, inject_out);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            hc_up_gate_mean_i8_batch_large_kernel<7><<<1024, 64, 0, stream>>>(lo_buf, mix_up_q, mix_up_s, xn, mixed_out);
            break;
        case 8:
            hc_down_inject_i8_batch_large_kernel<8><<<blocks_dn, 256, 0, stream>>>(xn, mix_down_q, mix_down_s, block_inject_q, block_inject_s, lo_buf, inject_out);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            hc_up_gate_mean_i8_batch_large_kernel<8><<<1024, 64, 0, stream>>>(lo_buf, mix_up_q, mix_up_s, xn, mixed_out);
            break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_hc_mix_i8_batch_fast(
    const uint16_t *res_hc, const uint16_t *hc_norm,
    const int8_t *mix_down_q, const float *mix_down_s,
    const int8_t *mix_up_q, const float *mix_up_s,
    const int8_t *block_inject_q, const float *block_inject_s,
    uint16_t *mixed_out, uint16_t *inject_out, uint16_t *xn_buf, uint16_t *lo_buf,
    int B, float eps, cudaStream_t stream
) {
    cudaError_t err = qw_hc_norm_scatter_batch_fast((uint16_t *)res_hc, NULL, NULL, hc_norm, xn_buf, B, 0, eps, stream);
    if (err != cudaSuccess) return err;
    return qw_hc_mix_from_xn_i8_batch_fast(
        xn_buf, mix_down_q, mix_down_s, mix_up_q, mix_up_s, block_inject_q, block_inject_s,
        mixed_out, inject_out, lo_buf, B, stream);
}

extern "C" cudaError_t qw_ple_verify_i8_batch_fast(
    const uint8_t *ple_fp8, uint16_t *res_hc,
    const int8_t *key_proj_q, const float *key_proj_s,
    const int8_t *value_proj_q, const float *value_proj_s,
    const uint16_t *norm_key, const uint16_t *norm_query,
    const uint16_t *norm_conv, const uint16_t *conv1d_w,
    uint16_t *conv_state, uint16_t *spec_norm_conv,
    uint16_t *buf_emb, uint16_t *buf_key, uint16_t *buf_query,
    uint16_t *buf_val, uint16_t *buf_gated, uint16_t *buf_norm_conv,
    int B, float eps, cudaStream_t stream
) {
    if (B <= 0 || B > QW_MTP_MAX_VERIFY) return cudaErrorInvalidValue;
    cudaError_t err;
    err = qw_dequant_fp8_to_bf16_naive(ple_fp8, buf_emb, (size_t)B * 2048u, stream);
    if (err != cudaSuccess) return err;
    err = qw_gemv4_i8_batch_fast(
        key_proj_q, key_proj_s, buf_key, 8192,
        value_proj_q, value_proj_s, buf_val, 2048,
        NULL, NULL, NULL, 0,
        NULL, NULL, NULL, 0,
        buf_emb, B, 2048, stream);
    if (err != cudaSuccess) return err;
    err = qw_hc_norm_scatter_batch_fast(buf_key, NULL, NULL, norm_key, buf_key, B, 0, eps, stream);
    if (err != cudaSuccess) return err;
    err = qw_hc_norm_scatter_batch_fast(res_hc, NULL, NULL, norm_query, buf_query, B, 0, eps, stream);
    if (err != cudaSuccess) return err;
    dim3 ggrid(4, B);
    ple_gate_batch_kernel<<<ggrid, 256, 0, stream>>>(buf_key, buf_query, buf_val, buf_gated);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    err = qw_hc_norm_scatter_batch_fast(buf_gated, NULL, NULL, norm_conv, buf_norm_conv, B, 0, eps, stream);
    if (err != cudaSuccess) return err;
    switch (B) {
        case 1: ple_dilated_conv_verify_batch_kernel<1><<<8192 / 256, 256, 0, stream>>>(buf_gated, buf_norm_conv, conv1d_w, conv_state, spec_norm_conv, res_hc); break;
        case 2: ple_dilated_conv_verify_batch_kernel<2><<<8192 / 256, 256, 0, stream>>>(buf_gated, buf_norm_conv, conv1d_w, conv_state, spec_norm_conv, res_hc); break;
        case 3: ple_dilated_conv_verify_batch_kernel<3><<<8192 / 256, 256, 0, stream>>>(buf_gated, buf_norm_conv, conv1d_w, conv_state, spec_norm_conv, res_hc); break;
        case 4: ple_dilated_conv_verify_batch_kernel<4><<<8192 / 256, 256, 0, stream>>>(buf_gated, buf_norm_conv, conv1d_w, conv_state, spec_norm_conv, res_hc); break;
        case 5: ple_dilated_conv_verify_batch_kernel<5><<<8192 / 256, 256, 0, stream>>>(buf_gated, buf_norm_conv, conv1d_w, conv_state, spec_norm_conv, res_hc); break;
        case 6: ple_dilated_conv_verify_batch_kernel<6><<<8192 / 256, 256, 0, stream>>>(buf_gated, buf_norm_conv, conv1d_w, conv_state, spec_norm_conv, res_hc); break;
        case 7: ple_dilated_conv_verify_batch_kernel<7><<<8192 / 256, 256, 0, stream>>>(buf_gated, buf_norm_conv, conv1d_w, conv_state, spec_norm_conv, res_hc); break;
        case 8: ple_dilated_conv_verify_batch_kernel<8><<<8192 / 256, 256, 0, stream>>>(buf_gated, buf_norm_conv, conv1d_w, conv_state, spec_norm_conv, res_hc); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_ple_commit_conv_fast(
    const uint16_t *spec_norm_conv, uint16_t *conv_state, int n_extra, cudaStream_t stream
) {
    if (n_extra <= 0) return cudaSuccess;
    if (n_extra >= QW_MTP_MAX_VERIFY) return cudaErrorInvalidValue;
    ple_commit_conv_kernel<<<8192 / 256, 256, 0, stream>>>(spec_norm_conv, conv_state, n_extra);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gdn_conv1d_verify_batch_fast(
    const uint16_t *qkv_in, const uint16_t *conv_w, uint16_t *conv_state,
    uint16_t *qkv_out, uint16_t *spec_qkv_in, int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_MTP_MAX_VERIFY) return cudaErrorInvalidValue;
    switch (B) {
        case 1: gdn_conv1d_verify_batch_kernel<1><<<8192 / 256, 256, 0, stream>>>(qkv_in, conv_w, conv_state, qkv_out, spec_qkv_in); break;
        case 2: gdn_conv1d_verify_batch_kernel<2><<<8192 / 256, 256, 0, stream>>>(qkv_in, conv_w, conv_state, qkv_out, spec_qkv_in); break;
        case 3: gdn_conv1d_verify_batch_kernel<3><<<8192 / 256, 256, 0, stream>>>(qkv_in, conv_w, conv_state, qkv_out, spec_qkv_in); break;
        case 4: gdn_conv1d_verify_batch_kernel<4><<<8192 / 256, 256, 0, stream>>>(qkv_in, conv_w, conv_state, qkv_out, spec_qkv_in); break;
        case 5: gdn_conv1d_verify_batch_kernel<5><<<8192 / 256, 256, 0, stream>>>(qkv_in, conv_w, conv_state, qkv_out, spec_qkv_in); break;
        case 6: gdn_conv1d_verify_batch_kernel<6><<<8192 / 256, 256, 0, stream>>>(qkv_in, conv_w, conv_state, qkv_out, spec_qkv_in); break;
        case 7: gdn_conv1d_verify_batch_kernel<7><<<8192 / 256, 256, 0, stream>>>(qkv_in, conv_w, conv_state, qkv_out, spec_qkv_in); break;
        case 8: gdn_conv1d_verify_batch_kernel<8><<<8192 / 256, 256, 0, stream>>>(qkv_in, conv_w, conv_state, qkv_out, spec_qkv_in); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gdn_recurrent_verify_batch_fast(
    const uint16_t *qkv_conv, const uint16_t *b, const uint16_t *a,
    const uint16_t *a_log, const uint16_t *dt_bias,
    float *state, uint16_t *core_out,
    uint16_t *spec_qkv_conv, uint16_t *spec_a, uint16_t *spec_b,
    int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_MTP_MAX_VERIFY) return cudaErrorInvalidValue;
    dim3 grid(16, 32);
    switch (B) {
        case 1: gdn_recurrent_verify_batch_kernel<1><<<grid, 64, 0, stream>>>(qkv_conv, b, a, a_log, dt_bias, state, core_out, spec_qkv_conv, spec_a, spec_b); break;
        case 2: gdn_recurrent_verify_batch_kernel<2><<<grid, 64, 0, stream>>>(qkv_conv, b, a, a_log, dt_bias, state, core_out, spec_qkv_conv, spec_a, spec_b); break;
        case 3: gdn_recurrent_verify_batch_kernel<3><<<grid, 64, 0, stream>>>(qkv_conv, b, a, a_log, dt_bias, state, core_out, spec_qkv_conv, spec_a, spec_b); break;
        case 4: gdn_recurrent_verify_batch_kernel<4><<<grid, 64, 0, stream>>>(qkv_conv, b, a, a_log, dt_bias, state, core_out, spec_qkv_conv, spec_a, spec_b); break;
        case 5: gdn_recurrent_verify_batch_large_kernel<5><<<grid, 64, 0, stream>>>(qkv_conv, b, a, a_log, dt_bias, state, core_out, spec_qkv_conv, spec_a, spec_b); break;
        case 6: gdn_recurrent_verify_batch_large_kernel<6><<<grid, 64, 0, stream>>>(qkv_conv, b, a, a_log, dt_bias, state, core_out, spec_qkv_conv, spec_a, spec_b); break;
        case 7: gdn_recurrent_verify_batch_large_kernel<7><<<grid, 64, 0, stream>>>(qkv_conv, b, a, a_log, dt_bias, state, core_out, spec_qkv_conv, spec_a, spec_b); break;
        case 8: gdn_recurrent_verify_batch_large_kernel<8><<<grid, 64, 0, stream>>>(qkv_conv, b, a, a_log, dt_bias, state, core_out, spec_qkv_conv, spec_a, spec_b); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gdn_rmsnorm_gated_d128_batch_fast(
    const uint16_t *x, const uint16_t *z, const uint16_t *w, uint16_t *out,
    int B, float eps, cudaStream_t stream
) {
    if (B <= 0 || B > QW_MTP_MAX_VERIFY) return cudaErrorInvalidValue;
    dim3 grid(32, B);
    gdn_rmsnorm_gated_d128_batch_kernel<<<grid, 32, 0, stream>>>(x, z, w, out, eps);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gdn_commit_all_layers_fast(
    float *const *d_gdn_state_ptrs, uint16_t *const *d_gdn_conv_ptrs,
    const uint16_t *spec_qkv_in_all, const uint16_t *spec_qkv_conv_all,
    const uint16_t *spec_a_all, const uint16_t *spec_b_all,
    const uint16_t *const *d_a_log_ptrs, const uint16_t *const *d_dt_bias_ptrs,
    int n_extra, cudaStream_t stream
) {
    if (n_extra <= 0) return cudaSuccess;
    if (n_extra >= QW_MTP_MAX_VERIFY) return cudaErrorInvalidValue;
    dim3 sgrid(16, 32, 30);
    gdn_commit_all_states_kernel<<<sgrid, 64, 0, stream>>>(
        d_gdn_state_ptrs, spec_qkv_conv_all, spec_a_all, spec_b_all, d_a_log_ptrs, d_dt_bias_ptrs, n_extra);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    dim3 cgrid(8192 / 256, 30);
    gdn_commit_all_convs_kernel<<<cgrid, 256, 0, stream>>>(d_gdn_conv_ptrs, spec_qkv_in_all, n_extra);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_moe_router_and_shared_gate_up_i8_batch_fast(
    const uint16_t *cur,
    const int8_t *router_gate_q, const float *router_gate_s,
    const int8_t *shared_gate_q, const float *shared_gate_s,
    const int8_t *shared_up_q, const float *shared_up_s,
    const int8_t *shared_gate_inp_q, const float *shared_gate_inp_s,
    uint16_t *router_logits_out, uint16_t *sh_act_out, uint16_t *sh_scalar_out,
    int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_MTP_MAX_VERIFY) return cudaErrorInvalidValue;
    switch (B) {
        case 1: moe_router_shared_gate_up_i8_batch_kernel<1><<<641, 128, 0, stream>>>(cur, router_gate_q, router_gate_s, shared_gate_q, shared_gate_s, shared_up_q, shared_up_s, shared_gate_inp_q, shared_gate_inp_s, router_logits_out, sh_act_out, sh_scalar_out); break;
        case 2: moe_router_shared_gate_up_i8_batch_kernel<2><<<641, 128, 0, stream>>>(cur, router_gate_q, router_gate_s, shared_gate_q, shared_gate_s, shared_up_q, shared_up_s, shared_gate_inp_q, shared_gate_inp_s, router_logits_out, sh_act_out, sh_scalar_out); break;
        case 3: moe_router_shared_gate_up_i8_batch_kernel<3><<<641, 128, 0, stream>>>(cur, router_gate_q, router_gate_s, shared_gate_q, shared_gate_s, shared_up_q, shared_up_s, shared_gate_inp_q, shared_gate_inp_s, router_logits_out, sh_act_out, sh_scalar_out); break;
        case 4: moe_router_shared_gate_up_i8_batch_kernel<4><<<641, 128, 0, stream>>>(cur, router_gate_q, router_gate_s, shared_gate_q, shared_gate_s, shared_up_q, shared_up_s, shared_gate_inp_q, shared_gate_inp_s, router_logits_out, sh_act_out, sh_scalar_out); break;
        case 5: moe_router_shared_gate_up_i8_batch_kernel<5><<<641, 128, 0, stream>>>(cur, router_gate_q, router_gate_s, shared_gate_q, shared_gate_s, shared_up_q, shared_up_s, shared_gate_inp_q, shared_gate_inp_s, router_logits_out, sh_act_out, sh_scalar_out); break;
        case 6: moe_router_shared_gate_up_i8_batch_kernel<6><<<641, 128, 0, stream>>>(cur, router_gate_q, router_gate_s, shared_gate_q, shared_gate_s, shared_up_q, shared_up_s, shared_gate_inp_q, shared_gate_inp_s, router_logits_out, sh_act_out, sh_scalar_out); break;
        case 7: moe_router_shared_gate_up_i8_batch_kernel<7><<<641, 128, 0, stream>>>(cur, router_gate_q, router_gate_s, shared_gate_q, shared_gate_s, shared_up_q, shared_up_s, shared_gate_inp_q, shared_gate_inp_s, router_logits_out, sh_act_out, sh_scalar_out); break;
        case 8: moe_router_shared_gate_up_i8_batch_kernel<8><<<641, 128, 0, stream>>>(cur, router_gate_q, router_gate_s, shared_gate_q, shared_gate_s, shared_up_q, shared_up_s, shared_gate_inp_q, shared_gate_inp_s, router_logits_out, sh_act_out, sh_scalar_out); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_moe_topk_and_gate_up_nvfp4_batch_fast(
    const uint16_t *x, const uint16_t *router_logits,
    const uint8_t *gu_qdata, const uint8_t *gu_scales, const float *gu_tscale,
    int32_t *top_idx_out, uint16_t *top_w_out, uint16_t *exp_act_out,
    int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_MTP_MAX_VERIFY) return cudaErrorInvalidValue;
    if (B == 1) {
        dim3 grid(64, 8, 1);
        moe_topk_gate_up_nvfp4_batch_kernel<<<grid, 128, 0, stream>>>(
            x, router_logits, gu_qdata, gu_scales, gu_tscale, top_idx_out, top_w_out, exp_act_out);
        return cudaGetLastError();
    }
    mtp_configure_smem_carveout_once();
    dim3 grid(32, 8 * B);
    switch (B) {
        case 2: moe_topk_gate_up_nvfp4_dedup_kernel<2><<<grid, 256, 0, stream>>>(x, router_logits, gu_qdata, gu_scales, gu_tscale, top_idx_out, top_w_out, exp_act_out); break;
        case 3: moe_topk_gate_up_nvfp4_dedup_kernel<3><<<grid, 256, 0, stream>>>(x, router_logits, gu_qdata, gu_scales, gu_tscale, top_idx_out, top_w_out, exp_act_out); break;
        case 4: moe_topk_gate_up_nvfp4_dedup_kernel<4><<<grid, 256, 0, stream>>>(x, router_logits, gu_qdata, gu_scales, gu_tscale, top_idx_out, top_w_out, exp_act_out); break;
        case 5: moe_topk_gate_up_nvfp4_dedup_kernel<5><<<grid, 256, 0, stream>>>(x, router_logits, gu_qdata, gu_scales, gu_tscale, top_idx_out, top_w_out, exp_act_out); break;
        case 6: moe_topk_gate_up_nvfp4_dedup_kernel<6><<<grid, 256, 0, stream>>>(x, router_logits, gu_qdata, gu_scales, gu_tscale, top_idx_out, top_w_out, exp_act_out); break;
        case 7: moe_topk_gate_up_nvfp4_dedup_kernel<7><<<grid, 256, 0, stream>>>(x, router_logits, gu_qdata, gu_scales, gu_tscale, top_idx_out, top_w_out, exp_act_out); break;
        case 8: moe_topk_gate_up_nvfp4_dedup_kernel<8><<<grid, 256, 0, stream>>>(x, router_logits, gu_qdata, gu_scales, gu_tscale, top_idx_out, top_w_out, exp_act_out); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_moe_down_shared_i8_combine_batch_fast(
    const uint16_t *exp_act, const int32_t *top_idx, const uint16_t *top_w,
    const uint8_t *dn_qdata, const uint8_t *dn_scales, const float *dn_tscale,
    const uint16_t *sh_act, const int8_t *shared_down_q, const float *shared_down_s,
    const uint16_t *sh_scalar, uint16_t *branch_out, int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_MTP_MAX_VERIFY) return cudaErrorInvalidValue;
    if (B == 1) {
        return qw_moe_down_shared_i8_combine_fast(
            exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale,
            sh_act, shared_down_q, shared_down_s, sh_scalar, branch_out, stream);
    }
    mtp_configure_smem_carveout_once();
    size_t dyn_smem = (size_t)B * 9u * 1024u;
    switch (B) {
        case 2: moe_down_shared_i8_combine_dedup_kernel<2, 224, 0><<<328, 224, dyn_smem, stream>>>(exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale, sh_act, shared_down_q, shared_down_s, sh_scalar, branch_out, NULL, NULL); break;
        case 3: moe_down_shared_i8_combine_dedup_kernel<3, 288, 0><<<246, 288, dyn_smem, stream>>>(exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale, sh_act, shared_down_q, shared_down_s, sh_scalar, branch_out, NULL, NULL); break;
        case 4: moe_down_shared_i8_combine_dedup_kernel<4, 416, 0><<<164, 416, dyn_smem, stream>>>(exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale, sh_act, shared_down_q, shared_down_s, sh_scalar, branch_out, NULL, NULL); break;
        case 5: moe_down_shared_i8_combine_dedup_kernel<5, 416, 0><<<164, 416, dyn_smem, stream>>>(exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale, sh_act, shared_down_q, shared_down_s, sh_scalar, branch_out, NULL, NULL); break;
        case 6: moe_down_shared_i8_combine_dedup_kernel<6, 800, 0><<<82, 800, dyn_smem, stream>>>(exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale, sh_act, shared_down_q, shared_down_s, sh_scalar, branch_out, NULL, NULL); break;
        case 7: moe_down_shared_i8_combine_dedup_kernel<7, 800, 0><<<82, 800, dyn_smem, stream>>>(exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale, sh_act, shared_down_q, shared_down_s, sh_scalar, branch_out, NULL, NULL); break;
        case 8: moe_down_shared_i8_combine_dedup_kernel<8, 800, 0><<<82, 800, dyn_smem, stream>>>(exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale, sh_act, shared_down_q, shared_down_s, sh_scalar, branch_out, NULL, NULL); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_moe_down_shared_i8_combine_hc_scatter_batch_fast(
    const uint16_t *exp_act, const int32_t *top_idx, const uint16_t *top_w,
    const uint8_t *dn_qdata, const uint8_t *dn_scales, const float *dn_tscale,
    const uint16_t *sh_act, const int8_t *shared_down_q, const float *shared_down_s,
    const uint16_t *sh_scalar, uint16_t *res_hc, const uint16_t *inject,
    int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_MTP_MAX_VERIFY || !res_hc || !inject) return cudaErrorInvalidValue;
    if (B == 1) {
        return qw_moe_down_shared_i8_combine_hc_scatter_fast(
            exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale,
            sh_act, shared_down_q, shared_down_s, sh_scalar, inject, res_hc, stream);
    }
    mtp_configure_smem_carveout_once();
    size_t dyn_smem = (size_t)B * 9u * 1024u;
    switch (B) {
        case 2: moe_down_shared_i8_combine_dedup_kernel<2, 224, 1><<<328, 224, dyn_smem, stream>>>(exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale, sh_act, shared_down_q, shared_down_s, sh_scalar, NULL, res_hc, inject); break;
        case 3: moe_down_shared_i8_combine_dedup_kernel<3, 288, 1><<<246, 288, dyn_smem, stream>>>(exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale, sh_act, shared_down_q, shared_down_s, sh_scalar, NULL, res_hc, inject); break;
        case 4: moe_down_shared_i8_combine_dedup_kernel<4, 416, 1><<<164, 416, dyn_smem, stream>>>(exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale, sh_act, shared_down_q, shared_down_s, sh_scalar, NULL, res_hc, inject); break;
        case 5: moe_down_shared_i8_combine_dedup_kernel<5, 416, 1><<<164, 416, dyn_smem, stream>>>(exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale, sh_act, shared_down_q, shared_down_s, sh_scalar, NULL, res_hc, inject); break;
        case 6: moe_down_shared_i8_combine_dedup_kernel<6, 800, 1><<<82, 800, dyn_smem, stream>>>(exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale, sh_act, shared_down_q, shared_down_s, sh_scalar, NULL, res_hc, inject); break;
        case 7: moe_down_shared_i8_combine_dedup_kernel<7, 800, 1><<<82, 800, dyn_smem, stream>>>(exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale, sh_act, shared_down_q, shared_down_s, sh_scalar, NULL, res_hc, inject); break;
        case 8: moe_down_shared_i8_combine_dedup_kernel<8, 800, 1><<<82, 800, dyn_smem, stream>>>(exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale, sh_act, shared_down_q, shared_down_s, sh_scalar, NULL, res_hc, inject); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_qsa_indexer_score_and_topk_i8_batch_fast(
    const uint16_t *iq_batch, const int8_t *pooled_k_q, const float *pooled_k_s,
    const int *d_pos_vec, int max_blocks,
    float *scores_buf, uint32_t *idx_hist_batch, uint32_t *idx_meta,
    int32_t *idx_strict_blk, int32_t *idx_eq_blk, uint32_t *idx_eq_key,
    int32_t *topk_indices_out, int B, cudaStream_t stream
) {
    (void)idx_strict_blk;
    if (B <= 0 || B > QW_MTP_MAX_VERIFY || max_blocks <= 0) return cudaErrorInvalidValue;
    if (B >= 3) mtp_configure_smem_carveout_once();
    cudaError_t err;
    dim3 cgrid(164, B);
    switch (B) {
        case 1:
            indexer_score_hist11_i8_batch_kernel<1><<<328, 256, 0, stream>>>(iq_batch, pooled_k_q, pooled_k_s, d_pos_vec, max_blocks, scores_buf, idx_hist_batch, idx_meta);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            mtp_idx_compact_batch_kernel<1><<<cgrid, 256, 0, stream>>>(scores_buf, d_pos_vec, max_blocks, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            mtp_idx_finalize_topk_batch_kernel<1><<<1, 256, 0, stream>>>(iq_batch, pooled_k_q, pooled_k_s, scores_buf, d_pos_vec, max_blocks, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out);
            break;
        case 2:
            indexer_score_hist11_i8_batch_kernel<2><<<328, 256, 0, stream>>>(iq_batch, pooled_k_q, pooled_k_s, d_pos_vec, max_blocks, scores_buf, idx_hist_batch, idx_meta);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            mtp_idx_compact_batch_kernel<2><<<cgrid, 256, 0, stream>>>(scores_buf, d_pos_vec, max_blocks, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            mtp_idx_finalize_topk_batch_kernel<2><<<2, 256, 0, stream>>>(iq_batch, pooled_k_q, pooled_k_s, scores_buf, d_pos_vec, max_blocks, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out);
            break;
        case 3:
            indexer_score_hist11_i8_batch_kernel<3><<<328, 256, 0, stream>>>(iq_batch, pooled_k_q, pooled_k_s, d_pos_vec, max_blocks, scores_buf, idx_hist_batch, idx_meta);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            mtp_idx_compact_batch_kernel<3><<<cgrid, 256, 0, stream>>>(scores_buf, d_pos_vec, max_blocks, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            mtp_idx_finalize_topk_batch_kernel<3><<<3, 256, 0, stream>>>(iq_batch, pooled_k_q, pooled_k_s, scores_buf, d_pos_vec, max_blocks, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out);
            break;
        case 4:
            indexer_score_hist11_i8_batch_kernel<4><<<328, 256, 0, stream>>>(iq_batch, pooled_k_q, pooled_k_s, d_pos_vec, max_blocks, scores_buf, idx_hist_batch, idx_meta);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            mtp_idx_compact_batch_kernel<4><<<cgrid, 256, 0, stream>>>(scores_buf, d_pos_vec, max_blocks, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            mtp_idx_finalize_topk_batch_kernel<4><<<4, 256, 0, stream>>>(iq_batch, pooled_k_q, pooled_k_s, scores_buf, d_pos_vec, max_blocks, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out);
            break;
        case 5:
            indexer_score_hist11_i8_batch_kernel<5><<<328, 256, 0, stream>>>(iq_batch, pooled_k_q, pooled_k_s, d_pos_vec, max_blocks, scores_buf, idx_hist_batch, idx_meta);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            mtp_idx_compact_batch_kernel<5><<<cgrid, 256, 0, stream>>>(scores_buf, d_pos_vec, max_blocks, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            mtp_idx_finalize_topk_batch_kernel<5><<<5, 256, 0, stream>>>(iq_batch, pooled_k_q, pooled_k_s, scores_buf, d_pos_vec, max_blocks, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out);
            break;
        case 6:
            indexer_score_hist11_i8_batch_kernel<6><<<328, 256, 0, stream>>>(iq_batch, pooled_k_q, pooled_k_s, d_pos_vec, max_blocks, scores_buf, idx_hist_batch, idx_meta);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            mtp_idx_compact_batch_kernel<6><<<cgrid, 256, 0, stream>>>(scores_buf, d_pos_vec, max_blocks, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            mtp_idx_finalize_topk_batch_kernel<6><<<6, 256, 0, stream>>>(iq_batch, pooled_k_q, pooled_k_s, scores_buf, d_pos_vec, max_blocks, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out);
            break;
        case 7:
            indexer_score_hist11_i8_batch_kernel<7><<<328, 256, 0, stream>>>(iq_batch, pooled_k_q, pooled_k_s, d_pos_vec, max_blocks, scores_buf, idx_hist_batch, idx_meta);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            mtp_idx_compact_batch_kernel<7><<<cgrid, 256, 0, stream>>>(scores_buf, d_pos_vec, max_blocks, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            mtp_idx_finalize_topk_batch_kernel<7><<<7, 256, 0, stream>>>(iq_batch, pooled_k_q, pooled_k_s, scores_buf, d_pos_vec, max_blocks, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out);
            break;
        case 8:
            indexer_score_hist11_i8_batch_kernel<8><<<328, 256, 0, stream>>>(iq_batch, pooled_k_q, pooled_k_s, d_pos_vec, max_blocks, scores_buf, idx_hist_batch, idx_meta);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            mtp_idx_compact_batch_kernel<8><<<cgrid, 256, 0, stream>>>(scores_buf, d_pos_vec, max_blocks, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            mtp_idx_finalize_topk_batch_kernel<8><<<8, 256, 0, stream>>>(iq_batch, pooled_k_q, pooled_k_s, scores_buf, d_pos_vec, max_blocks, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out);
            break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_qsa_tail_save_batch_ex(
    const uint16_t *tail_buf, const uint16_t *idx_qk_batch, const int32_t *tail_pos3d,
    uint16_t *tail_bak, uint16_t *idxk_bak, int32_t *tail_pos3d_bak, int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_MTP_MAX_VERIFY) return cudaErrorInvalidValue;
    qsa_tail_save_batch_kernel<<<1, 128, 0, stream>>>(
        tail_buf, idx_qk_batch, tail_pos3d, tail_bak, idxk_bak, tail_pos3d_bak, B);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_qsa_tail_save_batch_fast(
    const uint16_t *tail_buf, const uint16_t *idx_qk_batch,
    uint16_t *tail_bak, uint16_t *idxk_bak, int B, cudaStream_t stream
) {
    return qw_qsa_tail_save_batch_ex(tail_buf, idx_qk_batch, NULL, tail_bak, idxk_bak, NULL, B, stream);
}

extern "C" cudaError_t qw_qsa_tail_restore_layers_ex(
    uint16_t *const *d_tail_ptrs, const uint16_t *tail_bak_all, const uint16_t *idxk_bak_all,
    int32_t *d_tail_pos3d_all, const int32_t *tail_pos3d_bak_all,
    int start_pos, int rope_delta, int n_accepted, int n_layers, cudaStream_t stream
) {
    if (n_layers <= 0 || n_accepted <= 0 || n_accepted > QW_MTP_MAX_VERIFY) return cudaErrorInvalidValue;
    qsa_tail_restore_layers_kernel<<<n_layers, 128, 0, stream>>>(
        d_tail_ptrs, tail_bak_all, idxk_bak_all, d_tail_pos3d_all, tail_pos3d_bak_all,
        start_pos, rope_delta, n_accepted, n_layers);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_qsa_tail_restore_layers_fast(
    uint16_t *const *d_tail_ptrs, const uint16_t *tail_bak_all, const uint16_t *idxk_bak_all,
    int start_pos, int n_accepted, int n_layers, cudaStream_t stream
) {
    return qw_qsa_tail_restore_layers_ex(
        d_tail_ptrs, tail_bak_all, idxk_bak_all, NULL, NULL, start_pos, 0, n_accepted, n_layers, stream);
}

extern "C" cudaError_t qw_embed_repeat_hc_batch_fast(
    const uint16_t *embed_batch, uint16_t *res_hc_out, int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_MTP_MAX_VERIFY) return cudaErrorInvalidValue;
    dim3 grid(1, B);
    embed_repeat_hc_batch_kernel<<<grid, 256, 0, stream>>>(embed_batch, res_hc_out, B);
    return cudaGetLastError();
}

/* ======================= STAGE 9C: NVFP4 DRAFT LM_HEAD GEMV ======================= */

__global__ void gemv_nvfp4_to_f32_naive_kernel(
    const uint8_t * __restrict__ qdata,
    const uint8_t * __restrict__ scales,
    const float * __restrict__ tensor_scale,
    const uint16_t * __restrict__ x,
    float * __restrict__ y_out,
    int M,
    int K
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;
    static const float fp4_lut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    float ts = tensor_scale[0];
    const uint8_t *rq = qdata + (size_t)row * (size_t)(K >> 1);
    const uint8_t *rs = scales + (size_t)row * (size_t)(K >> 4);
    float acc = 0.0f;
    for (int g = 0; g < (K >> 4); g++) {
        float sc = mtp_fp8_e4m3_fast(rs[g]) * ts;
        float gacc = 0.0f;
        int k0 = g << 4;
        for (int j = 0; j < 8; j++) {
            uint8_t b = rq[(g << 3) + j];
            gacc = fmaf(fp4_lut[b & 0xFu], qw_bf16_to_f32(x[k0 + j * 2]), gacc);
            gacc = fmaf(fp4_lut[b >> 4], qw_bf16_to_f32(x[k0 + j * 2 + 1]), gacc);
        }
        acc = fmaf(gacc, sc, acc);
    }
    y_out[row] = acc;
}

__global__ void gemv_nvfp4_to_f32_k2048_kernel(
    const uint8_t * __restrict__ qdata,
    const uint8_t * __restrict__ scales,
    const float * __restrict__ tensor_scale,
    const uint16_t * __restrict__ x,
    float * __restrict__ y_out,
    int M
) {
    __shared__ __half2 s_xh[32][33]; /* +1 pad eliminates 32-way smem bank conflicts */
    __shared__ float s_wmax[8];
    __shared__ float s_inv_xmax;
    __shared__ float s_scale;

    int tid = threadIdx.x; /* 0..255 */
    int warp = tid >> 5;
    int lane = tid & 31;

    /* Load x[0..2047] BF16 (1 uint4 = 8 elements per thread) and normalize to |xh| <= 1.0. */
    uint4 xv = ((const uint4 *)x)[tid];
    float f0 = mtp_bf16_lo(xv.x), f1 = mtp_bf16_hi(xv.x);
    float f2 = mtp_bf16_lo(xv.y), f3 = mtp_bf16_hi(xv.y);
    float f4 = mtp_bf16_lo(xv.z), f5 = mtp_bf16_hi(xv.z);
    float f6 = mtp_bf16_lo(xv.w), f7 = mtp_bf16_hi(xv.w);
    float amax = fmaxf(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
                       fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
    amax = warp_max_f32(amax);
    if (lane == 0) s_wmax[warp] = amax;
    __syncthreads();
    if (tid == 0) {
        float gm = fmaxf(fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3])),
                         fmaxf(fmaxf(s_wmax[4], s_wmax[5]), fmaxf(s_wmax[6], s_wmax[7])));
        int ok = (gm >= 1e-35f && isfinite(gm));
        s_inv_xmax = ok ? (1.0f / gm) : 0.0f;
        s_scale = ok ? (gm * tensor_scale[0]) : 0.0f;
    }
    __syncthreads();

    float inv = s_inv_xmax;
    int blk32 = tid >> 3;
    int off4 = (tid & 7) << 2;
    s_xh[blk32][off4 + 0] = __floats2half2_rn(f0 * inv, f1 * inv);
    s_xh[blk32][off4 + 1] = __floats2half2_rn(f2 * inv, f3 * inv);
    s_xh[blk32][off4 + 2] = __floats2half2_rn(f4 * inv, f5 * inv);
    s_xh[blk32][off4 + 3] = __floats2half2_rn(f6 * inv, f7 * inv);
    __syncthreads();

    int row = blockIdx.x * 8 + warp;
    if (row >= M) return;

    const uint4 *rq = (const uint4 *)(qdata + (size_t)row * 1024u);
    const uint32_t *rs4 = (const uint32_t *)(scales + (size_t)row * 128u);
    uint4 q0 = __ldcs(rq + lane * 2);
    uint4 q1 = __ldcs(rq + lane * 2 + 1);
    uint32_t sc4 = __ldcs(rs4 + lane);

    const __half2 *xh = s_xh[lane];
    float acc = mtp_dot16_nvfp4_prmt_h2(q0.x, q0.y, xh + 0) * mtp_fp8_e4m3_fast((uint8_t)(sc4 & 0xFFu));
    acc = fmaf(mtp_dot16_nvfp4_prmt_h2(q0.z, q0.w, xh + 8), mtp_fp8_e4m3_fast((uint8_t)((sc4 >> 8) & 0xFFu)), acc);
    acc = fmaf(mtp_dot16_nvfp4_prmt_h2(q1.x, q1.y, xh + 16), mtp_fp8_e4m3_fast((uint8_t)((sc4 >> 16) & 0xFFu)), acc);
    acc = fmaf(mtp_dot16_nvfp4_prmt_h2(q1.z, q1.w, xh + 24), mtp_fp8_e4m3_fast((uint8_t)(sc4 >> 24)), acc);
    acc = warp_sum_f32(acc);
    if (lane == 0) {
        y_out[row] = acc * s_scale;
    }
}

extern "C" cudaError_t qw_gemv_nvfp4_to_f32_naive(
    const uint8_t *qdata, const uint8_t *scales, const float *tensor_scale,
    const uint16_t *x, float *y_out, int M, int K, cudaStream_t stream
) {
    if (M <= 0 || K <= 0 || (K & 15) != 0) return cudaErrorInvalidValue;
    int blocks = (M + 255) / 256;
    gemv_nvfp4_to_f32_naive_kernel<<<blocks, 256, 0, stream>>>(qdata, scales, tensor_scale, x, y_out, M, K);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gemv_nvfp4_to_f32_fast(
    const uint8_t *qdata, const uint8_t *scales, const float *tensor_scale,
    const uint16_t *x, float *y_out, int M, int K, cudaStream_t stream
) {
    if (M <= 0 || K <= 0 || (K & 15) != 0) return cudaErrorInvalidValue;
    if (K != 2048) {
        return qw_gemv_nvfp4_to_f32_naive(qdata, scales, tensor_scale, x, y_out, M, K, stream);
    }
    int blocks = (M + 7) / 8;
    gemv_nvfp4_to_f32_k2048_kernel<<<blocks, 256, 0, stream>>>(qdata, scales, tensor_scale, x, y_out, M);
    return cudaGetLastError();
}

__global__ void gemv_nvfp4_shortlist_to_f32_k2048_kernel(
    const uint8_t * __restrict__ qdata,
    const uint8_t * __restrict__ scales,
    const float * __restrict__ tensor_scale,
    const uint16_t * __restrict__ x,
    float * __restrict__ y_out,
    int v_short,
    int tail_gap,
    int v_eff
) {
    __shared__ __half2 s_xh[32][33]; /* +1 pad eliminates 32-way smem bank conflicts */
    __shared__ float s_wmax[8];
    __shared__ float s_inv_xmax;
    __shared__ float s_scale;

    int tid = threadIdx.x; /* 0..255 */
    int warp = tid >> 5;
    int lane = tid & 31;

    uint4 xv = ((const uint4 *)x)[tid];
    float f0 = mtp_bf16_lo(xv.x), f1 = mtp_bf16_hi(xv.x);
    float f2 = mtp_bf16_lo(xv.y), f3 = mtp_bf16_hi(xv.y);
    float f4 = mtp_bf16_lo(xv.z), f5 = mtp_bf16_hi(xv.z);
    float f6 = mtp_bf16_lo(xv.w), f7 = mtp_bf16_hi(xv.w);
    float amax = fmaxf(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
                       fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
    amax = warp_max_f32(amax);
    if (lane == 0) s_wmax[warp] = amax;
    __syncthreads();
    if (tid == 0) {
        float gm = fmaxf(fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3])),
                         fmaxf(fmaxf(s_wmax[4], s_wmax[5]), fmaxf(s_wmax[6], s_wmax[7])));
        int ok = (gm >= 1e-35f && isfinite(gm));
        s_inv_xmax = ok ? (1.0f / gm) : 0.0f;
        s_scale = ok ? (gm * tensor_scale[0]) : 0.0f;
    }
    __syncthreads();

    float inv = s_inv_xmax;
    int blk32 = tid >> 3;
    int off4 = (tid & 7) << 2;
    s_xh[blk32][off4 + 0] = __floats2half2_rn(f0 * inv, f1 * inv);
    s_xh[blk32][off4 + 1] = __floats2half2_rn(f2 * inv, f3 * inv);
    s_xh[blk32][off4 + 2] = __floats2half2_rn(f4 * inv, f5 * inv);
    s_xh[blk32][off4 + 3] = __floats2half2_rn(f6 * inv, f7 * inv);
    __syncthreads();

    const __half2 *xh = s_xh[lane];
    #pragma unroll
    for (int u = 0; u < 2; u++) {
        int c = blockIdx.x * 16 + u * 8 + warp;
        if (c >= v_eff) break;
        int row = (c < v_short) ? c : (c + tail_gap);
        const uint4 *rq = (const uint4 *)(qdata + (size_t)row * 1024u);
        const uint32_t *rs4 = (const uint32_t *)(scales + (size_t)row * 128u);
        uint4 q0 = __ldcs(rq + lane * 2);
        uint4 q1 = __ldcs(rq + lane * 2 + 1);
        uint32_t sc4 = __ldcs(rs4 + lane);

        float acc = mtp_dot16_nvfp4_prmt_h2(q0.x, q0.y, xh + 0) * mtp_fp8_e4m3_fast((uint8_t)(sc4 & 0xFFu));
        acc = fmaf(mtp_dot16_nvfp4_prmt_h2(q0.z, q0.w, xh + 8), mtp_fp8_e4m3_fast((uint8_t)((sc4 >> 8) & 0xFFu)), acc);
        acc = fmaf(mtp_dot16_nvfp4_prmt_h2(q1.x, q1.y, xh + 16), mtp_fp8_e4m3_fast((uint8_t)((sc4 >> 16) & 0xFFu)), acc);
        acc = fmaf(mtp_dot16_nvfp4_prmt_h2(q1.z, q1.w, xh + 24), mtp_fp8_e4m3_fast((uint8_t)(sc4 >> 24)), acc);
        acc = warp_sum_f32(acc);
        if (lane == 0) {
            y_out[c] = acc * s_scale;
        }
    }
}

__global__ void gemv_i8_shortlist_to_f32_kernel(
    const int8_t * __restrict__ W_q,
    const float * __restrict__ W_s,
    const uint16_t * __restrict__ X,
    float * __restrict__ Y_f32,
    int v_short,
    int tail_gap,
    int v_eff,
    int K
) {
    extern __shared__ uint4 s_x8[];
    int tid = threadIdx.x; /* 0..255 */
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int k8 = K >> 3;
    int k16 = K >> 4;

    const uint4 *xg = (const uint4 *)X;
    for (int i = tid; i < k8; i += 256) {
        s_x8[i] = xg[i];
    }
    __syncthreads();

    #pragma unroll
    for (int u = 0; u < 2; u++) {
        int c = blockIdx.x * 16 + u * 8 + warp_id;
        if (c >= v_eff) break;
        int row = (c < v_short) ? c : (c + tail_gap);
        const uint4 *wr = (const uint4 *)(W_q + (size_t)row * (size_t)K);
        float acc = 0.0f;
        for (int i = lane; i < k16; i += 32) {
            uint4 q4 = __ldcs(wr + i);
            acc += mtp_dot16_i8_bf16u4(q4, s_x8[i * 2], s_x8[i * 2 + 1]);
        }
        float tot = warp_sum_f32(acc);
        if (lane == 0) {
            Y_f32[c] = tot * W_s[row];
        }
    }
}

extern "C" cudaError_t qw_gemv_nvfp4_shortlist_to_f32_fast(
    const uint8_t *qdata, const uint8_t *scales, const float *tensor_scale,
    const uint16_t *x, float *y_out,
    int v_short, int tail_start, int vocab_size, int K, cudaStream_t stream
) {
    if (vocab_size <= 0 || K <= 0 || (K & 15) != 0) return cudaErrorInvalidValue;
    if (tail_start < 0) tail_start = 0;
    if (tail_start > vocab_size) tail_start = vocab_size;
    if (v_short <= 0 || v_short >= tail_start) {
        return qw_gemv_nvfp4_to_f32_fast(qdata, scales, tensor_scale, x, y_out, vocab_size, K, stream);
    }
    if (K != 2048) return cudaErrorInvalidValue;
    int v_eff = v_short + (vocab_size - tail_start);
    int tail_gap = tail_start - v_short;
    int blocks = (v_eff + 15) / 16;
    gemv_nvfp4_shortlist_to_f32_k2048_kernel<<<blocks, 256, 0, stream>>>(
        qdata, scales, tensor_scale, x, y_out, v_short, tail_gap, v_eff);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_gemv_i8_shortlist_to_f32_fast(
    const int8_t *W_q, const float *W_s, const uint16_t *x, float *y_out,
    int v_short, int tail_start, int vocab_size, int K, cudaStream_t stream
) {
    if (vocab_size <= 0 || K <= 0 || K > 2048 || (K & 15) != 0) return cudaErrorInvalidValue;
    if (tail_start < 0) tail_start = 0;
    if (tail_start > vocab_size) tail_start = vocab_size;
    if (v_short <= 0 || v_short >= tail_start) {
        return qw_gemv_i8_to_f32_batch_fast(W_q, W_s, x, y_out, 1, vocab_size, K, stream);
    }
    int v_eff = v_short + (vocab_size - tail_start);
    int tail_gap = tail_start - v_short;
    int blocks = (v_eff + 15) / 16;
    size_t smem = (size_t)K * sizeof(uint16_t);
    gemv_i8_shortlist_to_f32_kernel<<<blocks, 256, smem, stream>>>(
        W_q, W_s, x, y_out, v_short, tail_gap, v_eff, K);
    return cudaGetLastError();
}
