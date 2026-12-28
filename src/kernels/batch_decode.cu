#include "batch_decode.h"
#include "common.cuh"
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

__device__ __forceinline__ float bd_bf16_lo(uint32_t u) {
    return __uint_as_float(u << 16);
}

__device__ __forceinline__ float bd_bf16_hi(uint32_t u) {
    return __uint_as_float(u & 0xFFFF0000u);
}

__device__ __forceinline__ uint32_t bd_pack_bf16x2(uint16_t lo, uint16_t hi) {
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

__device__ __forceinline__ void bd_unpack4_i8(uint32_t q32, float &w0, float &w1, float &w2, float &w3) {
    uint32_t u = q32 ^ 0x80808080u;
    w0 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7650u)) - 8388736.0f;
    w1 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7651u)) - 8388736.0f;
    w2 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7652u)) - 8388736.0f;
    w3 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7653u)) - 8388736.0f;
}

__device__ __forceinline__ float bd_dot4_pre(
    float w0, float w1, float w2, float w3,
    float x0, float x1, float x2, float x3
) {
    float acc = w0 * x0;
    acc = fmaf(w1, x1, acc);
    acc = fmaf(w2, x2, acc);
    acc = fmaf(w3, x3, acc);
    return acc;
}

__device__ __forceinline__ float bd_dot4_i8_f32(uint32_t q32, float x0, float x1, float x2, float x3) {
    float w0, w1, w2, w3;
    bd_unpack4_i8(q32, w0, w1, w2, w3);
    return bd_dot4_pre(w0, w1, w2, w3, x0, x1, x2, x3);
}

template <int B>
__device__ __forceinline__ void bd_dot16_i8_bf16u4_multi(
    uint4 q4, const uint4 *xa, const uint4 *xb, float *acc
) {
    float p[B];
    float w0, w1, w2, w3;
    bd_unpack4_i8(q4.x, w0, w1, w2, w3);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        p[b] = bd_dot4_pre(w0, w1, w2, w3, bd_bf16_lo(xa[b].x), bd_bf16_hi(xa[b].x),
                           bd_bf16_lo(xa[b].y), bd_bf16_hi(xa[b].y));
    }
    bd_unpack4_i8(q4.y, w0, w1, w2, w3);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        p[b] += bd_dot4_pre(w0, w1, w2, w3, bd_bf16_lo(xa[b].z), bd_bf16_hi(xa[b].z),
                            bd_bf16_lo(xa[b].w), bd_bf16_hi(xa[b].w));
    }
    bd_unpack4_i8(q4.z, w0, w1, w2, w3);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        p[b] += bd_dot4_pre(w0, w1, w2, w3, bd_bf16_lo(xb[b].x), bd_bf16_hi(xb[b].x),
                            bd_bf16_lo(xb[b].y), bd_bf16_hi(xb[b].y));
    }
    bd_unpack4_i8(q4.w, w0, w1, w2, w3);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        p[b] += bd_dot4_pre(w0, w1, w2, w3, bd_bf16_lo(xb[b].z), bd_bf16_hi(xb[b].z),
                            bd_bf16_lo(xb[b].w), bd_bf16_hi(xb[b].w));
        acc[b] += p[b];
    }
}

template <int B>
__device__ __forceinline__ void bd_dot16_i8_bf16smem_pair(
    uint4 q0, uint4 q1,
    const uint4 * __restrict__ s_x8, int k8, int i,
    float *acc0, float *acc1
) {
    float p0[B], p1[B];
    float a0, a1, a2, a3, a4, a5, a6, a7;
    float b0, b1, b2, b3, b4, b5, b6, b7;

    bd_unpack4_i8(q0.x, a0, a1, a2, a3);
    bd_unpack4_i8(q0.y, a4, a5, a6, a7);
    bd_unpack4_i8(q1.x, b0, b1, b2, b3);
    bd_unpack4_i8(q1.y, b4, b5, b6, b7);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        uint4 xa = s_x8[b * k8 + i * 2];
        float x0 = bd_bf16_lo(xa.x), x1 = bd_bf16_hi(xa.x);
        float x2 = bd_bf16_lo(xa.y), x3 = bd_bf16_hi(xa.y);
        float x4 = bd_bf16_lo(xa.z), x5 = bd_bf16_hi(xa.z);
        float x6 = bd_bf16_lo(xa.w), x7 = bd_bf16_hi(xa.w);
        p0[b] = bd_dot4_pre(a0, a1, a2, a3, x0, x1, x2, x3)
              + bd_dot4_pre(a4, a5, a6, a7, x4, x5, x6, x7);
        p1[b] = bd_dot4_pre(b0, b1, b2, b3, x0, x1, x2, x3)
              + bd_dot4_pre(b4, b5, b6, b7, x4, x5, x6, x7);
    }

    bd_unpack4_i8(q0.z, a0, a1, a2, a3);
    bd_unpack4_i8(q0.w, a4, a5, a6, a7);
    bd_unpack4_i8(q1.z, b0, b1, b2, b3);
    bd_unpack4_i8(q1.w, b4, b5, b6, b7);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        uint4 xb = s_x8[b * k8 + i * 2 + 1];
        float x0 = bd_bf16_lo(xb.x), x1 = bd_bf16_hi(xb.x);
        float x2 = bd_bf16_lo(xb.y), x3 = bd_bf16_hi(xb.y);
        float x4 = bd_bf16_lo(xb.z), x5 = bd_bf16_hi(xb.z);
        float x6 = bd_bf16_lo(xb.w), x7 = bd_bf16_hi(xb.w);
        p0[b] += bd_dot4_pre(a0, a1, a2, a3, x0, x1, x2, x3);
        p0[b] += bd_dot4_pre(a4, a5, a6, a7, x4, x5, x6, x7);
        acc0[b] += p0[b];
        p1[b] += bd_dot4_pre(b0, b1, b2, b3, x0, x1, x2, x3);
        p1[b] += bd_dot4_pre(b4, b5, b6, b7, x4, x5, x6, x7);
        acc1[b] += p1[b];
    }
}

template <int B>
__device__ __forceinline__ void bd_dot16_i8_bf16smem_single(
    uint4 q4, const uint4 * __restrict__ s_x8, int k8, int i, float *acc
) {
    float p[B];
    float w0, w1, w2, w3, w4, w5, w6, w7;
    bd_unpack4_i8(q4.x, w0, w1, w2, w3);
    bd_unpack4_i8(q4.y, w4, w5, w6, w7);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        uint4 xa = s_x8[b * k8 + i * 2];
        p[b] = bd_dot4_pre(w0, w1, w2, w3, bd_bf16_lo(xa.x), bd_bf16_hi(xa.x), bd_bf16_lo(xa.y), bd_bf16_hi(xa.y))
             + bd_dot4_pre(w4, w5, w6, w7, bd_bf16_lo(xa.z), bd_bf16_hi(xa.z), bd_bf16_lo(xa.w), bd_bf16_hi(xa.w));
    }
    bd_unpack4_i8(q4.z, w0, w1, w2, w3);
    bd_unpack4_i8(q4.w, w4, w5, w6, w7);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        uint4 xb = s_x8[b * k8 + i * 2 + 1];
        p[b] += bd_dot4_pre(w0, w1, w2, w3, bd_bf16_lo(xb.x), bd_bf16_hi(xb.x), bd_bf16_lo(xb.y), bd_bf16_hi(xb.y));
        p[b] += bd_dot4_pre(w4, w5, w6, w7, bd_bf16_lo(xb.z), bd_bf16_hi(xb.z), bd_bf16_lo(xb.w), bd_bf16_hi(xb.w));
        acc[b] += p[b];
    }
}

template <int B>
__device__ __forceinline__ void bd_dot16_i8_bf16ldg_single(
    uint4 q4, const uint16_t * __restrict__ X, int K, int i, float *acc
) {
    float p[B];
    float w0, w1, w2, w3, w4, w5, w6, w7;
    bd_unpack4_i8(q4.x, w0, w1, w2, w3);
    bd_unpack4_i8(q4.y, w4, w5, w6, w7);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        const uint4 *x8 = (const uint4 *)(X + (size_t)b * (size_t)K);
        uint4 xa = __ldg(x8 + i * 2);
        p[b] = bd_dot4_pre(w0, w1, w2, w3, bd_bf16_lo(xa.x), bd_bf16_hi(xa.x), bd_bf16_lo(xa.y), bd_bf16_hi(xa.y))
             + bd_dot4_pre(w4, w5, w6, w7, bd_bf16_lo(xa.z), bd_bf16_hi(xa.z), bd_bf16_lo(xa.w), bd_bf16_hi(xa.w));
    }
    bd_unpack4_i8(q4.z, w0, w1, w2, w3);
    bd_unpack4_i8(q4.w, w4, w5, w6, w7);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        const uint4 *x8 = (const uint4 *)(X + (size_t)b * (size_t)K);
        uint4 xb = __ldg(x8 + i * 2 + 1);
        p[b] += bd_dot4_pre(w0, w1, w2, w3, bd_bf16_lo(xb.x), bd_bf16_hi(xb.x), bd_bf16_lo(xb.y), bd_bf16_hi(xb.y));
        p[b] += bd_dot4_pre(w4, w5, w6, w7, bd_bf16_lo(xb.z), bd_bf16_hi(xb.z), bd_bf16_lo(xb.w), bd_bf16_hi(xb.w));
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
    bd_unpack4_i8(q0.x, a0, a1, a2, a3);
    bd_unpack4_i8(q0.y, a4, a5, a6, a7);
    bd_unpack4_i8(q1.x, b0, b1, b2, b3);
    bd_unpack4_i8(q1.y, b4, b5, b6, b7);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        const uint4 *x8 = (const uint4 *)(X + (size_t)b * (size_t)K);
        uint4 xa = __ldg(x8 + i * 2);
        float x0 = bd_bf16_lo(xa.x), x1 = bd_bf16_hi(xa.x);
        float x2 = bd_bf16_lo(xa.y), x3 = bd_bf16_hi(xa.y);
        float x4 = bd_bf16_lo(xa.z), x5 = bd_bf16_hi(xa.z);
        float x6 = bd_bf16_lo(xa.w), x7 = bd_bf16_hi(xa.w);
        p0[b] = bd_dot4_pre(a0, a1, a2, a3, x0, x1, x2, x3)
              + bd_dot4_pre(a4, a5, a6, a7, x4, x5, x6, x7);
        p1[b] = bd_dot4_pre(b0, b1, b2, b3, x0, x1, x2, x3)
              + bd_dot4_pre(b4, b5, b6, b7, x4, x5, x6, x7);
    }
    bd_unpack4_i8(q0.z, a0, a1, a2, a3);
    bd_unpack4_i8(q0.w, a4, a5, a6, a7);
    bd_unpack4_i8(q1.z, b0, b1, b2, b3);
    bd_unpack4_i8(q1.w, b4, b5, b6, b7);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        const uint4 *x8 = (const uint4 *)(X + (size_t)b * (size_t)K);
        uint4 xb = __ldg(x8 + i * 2 + 1);
        float x0 = bd_bf16_lo(xb.x), x1 = bd_bf16_hi(xb.x);
        float x2 = bd_bf16_lo(xb.y), x3 = bd_bf16_hi(xb.y);
        float x4 = bd_bf16_lo(xb.z), x5 = bd_bf16_hi(xb.z);
        float x6 = bd_bf16_lo(xb.w), x7 = bd_bf16_hi(xb.w);
        p0[b] += bd_dot4_pre(a0, a1, a2, a3, x0, x1, x2, x3);
        p0[b] += bd_dot4_pre(a4, a5, a6, a7, x4, x5, x6, x7);
        acc0[b] += p0[b];
        p1[b] += bd_dot4_pre(b0, b1, b2, b3, x0, x1, x2, x3);
        p1[b] += bd_dot4_pre(b4, b5, b6, b7, x4, x5, x6, x7);
        acc1[b] += p1[b];
    }
}

template <int B>
__device__ __forceinline__ void bd_dot16_i8_s_sh_w32(
    uint4 q4, const uint4 * __restrict__ s_sh, int lane, float *acc
) {
    float p[B];
    float w0, w1, w2, w3, w4, w5, w6, w7;
    bd_unpack4_i8(q4.x, w0, w1, w2, w3);
    bd_unpack4_i8(q4.y, w4, w5, w6, w7);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        uint4 xa = s_sh[b * 64 + lane];
        p[b] = bd_dot4_pre(w0, w1, w2, w3, bd_bf16_lo(xa.x), bd_bf16_hi(xa.x), bd_bf16_lo(xa.y), bd_bf16_hi(xa.y))
             + bd_dot4_pre(w4, w5, w6, w7, bd_bf16_lo(xa.z), bd_bf16_hi(xa.z), bd_bf16_lo(xa.w), bd_bf16_hi(xa.w));
    }
    bd_unpack4_i8(q4.z, w0, w1, w2, w3);
    bd_unpack4_i8(q4.w, w4, w5, w6, w7);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        uint4 xb = s_sh[b * 64 + 32 + lane];
        p[b] += bd_dot4_pre(w0, w1, w2, w3, bd_bf16_lo(xb.x), bd_bf16_hi(xb.x), bd_bf16_lo(xb.y), bd_bf16_hi(xb.y));
        p[b] += bd_dot4_pre(w4, w5, w6, w7, bd_bf16_lo(xb.z), bd_bf16_hi(xb.z), bd_bf16_lo(xb.w), bd_bf16_hi(xb.w));
        acc[b] = p[b];
    }
}

template <int B>
__device__ __forceinline__ void bd_dot16_i8_s_sh_multi(
    uint4 q4, const uint4 * __restrict__ s_sh, int seg_base, int hl, float *acc
) {
    float p[B];
    float w0, w1, w2, w3, w4, w5, w6, w7;
    bd_unpack4_i8(q4.x, w0, w1, w2, w3);
    bd_unpack4_i8(q4.y, w4, w5, w6, w7);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        uint4 xa = s_sh[b * 64 + seg_base * 16 + hl];
        p[b] = bd_dot4_pre(w0, w1, w2, w3, bd_bf16_lo(xa.x), bd_bf16_hi(xa.x), bd_bf16_lo(xa.y), bd_bf16_hi(xa.y))
             + bd_dot4_pre(w4, w5, w6, w7, bd_bf16_lo(xa.z), bd_bf16_hi(xa.z), bd_bf16_lo(xa.w), bd_bf16_hi(xa.w));
    }
    bd_unpack4_i8(q4.z, w0, w1, w2, w3);
    bd_unpack4_i8(q4.w, w4, w5, w6, w7);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        uint4 xb = s_sh[b * 64 + (seg_base + 1) * 16 + hl];
        p[b] += bd_dot4_pre(w0, w1, w2, w3, bd_bf16_lo(xb.x), bd_bf16_hi(xb.x), bd_bf16_lo(xb.y), bd_bf16_hi(xb.y));
        p[b] += bd_dot4_pre(w4, w5, w6, w7, bd_bf16_lo(xb.z), bd_bf16_hi(xb.z), bd_bf16_lo(xb.w), bd_bf16_hi(xb.w));
        acc[b] += p[b];
    }
}

__device__ __forceinline__ float bd_dot16_i8_smem(uint4 q4, const float *xp) {
    float4 x0 = *((const float4 *)(xp));
    float4 x1 = *((const float4 *)(xp + 4));
    float4 x2 = *((const float4 *)(xp + 8));
    float4 x3 = *((const float4 *)(xp + 12));
    float acc = bd_dot4_i8_f32(q4.x, x0.x, x0.y, x0.z, x0.w);
    acc += bd_dot4_i8_f32(q4.y, x1.x, x1.y, x1.z, x1.w);
    acc += bd_dot4_i8_f32(q4.z, x2.x, x2.y, x2.z, x2.w);
    acc += bd_dot4_i8_f32(q4.w, x3.x, x3.y, x3.z, x3.w);
    return acc;
}

__device__ __forceinline__ float bd_fp8_e4m3_fast(uint8_t code) {
    uint32_t s = ((uint32_t)code & 0x80u) << 24;
    uint32_t a = (uint32_t)code & 0x7Fu;
    float sub = (__uint_as_float(0x4B000000u | a) - 8388608.0f) * (1.0f / 512.0f);
    float norm = __uint_as_float((a + 960u) << 20);
    float v = (a < 8u) ? sub : norm;
    if (a == 0x7Fu) v = __uint_as_float(0x7FC00000u);
    return __uint_as_float(__float_as_uint(v) | s);
}

__device__ __forceinline__ void bd_fp4x4_to_half2x2(uint32_t q16, __half2 *h01, __half2 *h23) {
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

__device__ __forceinline__ float bd_dot16_nvfp4_prmt_h2_a16(uint32_t q0, uint32_t q1, const __half2 * __restrict__ xh) {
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
    bd_fp4x4_to_half2x2(q0, &w0, &w1);
    bd_fp4x4_to_half2x2(q0 >> 16, &w2, &w3);
    __half2 acc0 = __hmul2(w0, xh0);
    acc0 = __hfma2(w1, xh1, acc0);
    acc0 = __hfma2(w2, xh2, acc0);
    acc0 = __hfma2(w3, xh3, acc0);

    bd_fp4x4_to_half2x2(q1, &w0, &w1);
    bd_fp4x4_to_half2x2(q1 >> 16, &w2, &w3);
    __half2 acc1 = __hmul2(w0, xh4);
    acc1 = __hfma2(w1, xh5, acc1);
    acc1 = __hfma2(w2, xh6, acc1);
    acc1 = __hfma2(w3, xh7, acc1);

    float2 f0 = __half22float2(acc0);
    float2 f1 = __half22float2(acc1);
    return (f0.x + f0.y) + (f1.x + f1.y);
}

__device__ __forceinline__ void bd_decode_fp4x16_h2(
    uint32_t q0, uint32_t q1,
    __half2 &w0, __half2 &w1, __half2 &w2, __half2 &w3,
    __half2 &w4, __half2 &w5, __half2 &w6, __half2 &w7
) {
    bd_fp4x4_to_half2x2(q0, &w0, &w1);
    bd_fp4x4_to_half2x2(q0 >> 16, &w2, &w3);
    bd_fp4x4_to_half2x2(q1, &w4, &w5);
    bd_fp4x4_to_half2x2(q1 >> 16, &w6, &w7);
}

__device__ __forceinline__ float bd_dot16_pre_h2_u4(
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

__device__ __forceinline__ float bd_dot16_pre_h2_a16(
    __half2 w0, __half2 w1, __half2 w2, __half2 w3,
    __half2 w4, __half2 w5, __half2 w6, __half2 w7,
    const __half2 * __restrict__ xh
) {
    uint4 x0 = *((const uint4 *)xh);
    uint4 x1 = *((const uint4 *)(xh + 4));
    return bd_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, x0, x1);
}

__device__ __forceinline__ int8_t bd_quant_i8_scalar(float v, float inv_scale) {
    if (!isfinite(v) || inv_scale == 0.0f) return (int8_t)0;
    float qf = rintf(v * inv_scale);
    if (qf > 127.0f) qf = 127.0f;
    if (qf < -127.0f) qf = -127.0f;
    return (int8_t)((int)qf);
}

__device__ __forceinline__ uint32_t bd_nonneg_f32_to_key(float x) {
    return (x > 0.0f) ? qw_f32_to_bits(x) : 0u;
}

__device__ __forceinline__ int bd_mrope_pick(int j, int pt, int ph, int pw) {
    int r = j % 3;
    return (r == 1) ? ph : ((r == 2) ? pw : pt);
}

__device__ __forceinline__ void bd_apply_rope_pair_bf16(
    uint16_t x0_b, uint16_t x1_b, int j, int pos, float rope_theta,
    uint16_t *out0, uint16_t *out1
) {
    double inv_freq = 1.0 / pow((double)rope_theta, (double)(2 * j) / 64.0);
    double angle = (double)pos * inv_freq;
    float cf = qw_bf16_to_f32(qw_f32_to_bf16((float)cos(angle)));
    float sf = qw_bf16_to_f32(qw_f32_to_bf16((float)sin(angle)));
    float x0 = qw_bf16_to_f32(x0_b);
    float x1 = qw_bf16_to_f32(x1_b);

    float p0 = qw_bf16_to_f32(qw_f32_to_bf16(x0 * cf));
    float p1 = qw_bf16_to_f32(qw_f32_to_bf16((-x1) * sf));
    float q0 = qw_bf16_to_f32(qw_f32_to_bf16(x1 * cf));
    float q1 = qw_bf16_to_f32(qw_f32_to_bf16(x0 * sf));
    *out0 = qw_f32_to_bf16(p0 + p1);
    *out1 = qw_f32_to_bf16(q0 + q1);
}

/* ======================= 1. EMBED, SLOT GATHER/SCATTER & HYPER-CONNECTIONS ======================= */

__global__ void bd_embed_repeat_hc_kernel(
    const uint16_t * __restrict__ embed_batch,
    uint16_t * __restrict__ res_hc_out,
    int B
) {
    int b = blockIdx.y;
    int i8 = threadIdx.x; /* 0..255 -> 2048 bf16s */
    if (b >= B) return;
    uint4 ev = ((const uint4 *)(embed_batch + (size_t)b * 2048u))[i8];
    uint4 *dst = (uint4 *)(res_hc_out + (size_t)b * 8192u);
    dst[0 * 256 + i8] = ev;
    dst[1 * 256 + i8] = ev;
    dst[2 * 256 + i8] = ev;
    dst[3 * 256 + i8] = ev;
}

__global__ void bd_gather_res_hc_kernel(
    bd_ptr4_u16 src_slots,
    const qw_batch_step_desc * __restrict__ d_desc,
    uint16_t * __restrict__ dst_batch,
    int B
) {
    int b = blockIdx.y;
    int i8 = blockIdx.x * 256 + threadIdx.x; /* 0..1023 -> 8192 bf16s */
    if (b >= B || i8 >= 1024) return;
    int slot = d_desc->seq_slot[b];
    const uint16_t *src = (slot >= 0 && slot < QW_BATCH_MAX) ? src_slots.p[slot] : NULL;
    uint4 v = src ? ((const uint4 *)src)[i8] : make_uint4(0u, 0u, 0u, 0u);
    ((uint4 *)(dst_batch + (size_t)b * 8192u))[i8] = v;
}

__global__ void bd_scatter_res_hc_kernel(
    const uint16_t * __restrict__ src_batch,
    bd_ptr4_u16 dst_slots,
    const qw_batch_step_desc * __restrict__ d_desc,
    int B
) {
    int b = blockIdx.y;
    int i8 = blockIdx.x * 256 + threadIdx.x; /* 0..1023 -> 8192 bf16s */
    if (b >= B || i8 >= 1024) return;
    int slot = d_desc->seq_slot[b];
    uint16_t *dst = (slot >= 0 && slot < QW_BATCH_MAX) ? dst_slots.p[slot] : NULL;
    if (!dst) return;
    ((uint4 *)dst)[i8] = ((const uint4 *)(src_batch + (size_t)b * 8192u))[i8];
}

__global__ void bd_scatter_final_hidden_kernel(
    const uint16_t * __restrict__ src_batch,
    bd_ptr4_u16 dst_slots,
    const qw_batch_step_desc * __restrict__ d_desc,
    int B
) {
    int b = blockIdx.y;
    int i8 = threadIdx.x; /* 0..255 -> 2048 bf16s */
    if (b >= B) return;
    int slot = d_desc->seq_slot[b];
    uint16_t *dst = (slot >= 0 && slot < QW_BATCH_MAX) ? dst_slots.p[slot] : NULL;
    if (!dst) return;
    ((uint4 *)dst)[i8] = ((const uint4 *)(src_batch + (size_t)b * 2048u))[i8];
}

template <int DO_SCATTER>
__global__ void bd_hc_norm_scatter_kernel(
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
        bd_bf16_lo(rv.x), bd_bf16_hi(rv.x),
        bd_bf16_lo(rv.y), bd_bf16_hi(rv.y),
        bd_bf16_lo(rv.z), bd_bf16_hi(rv.z),
        bd_bf16_lo(rv.w), bd_bf16_hi(rv.w)
    };

    if (DO_SCATTER) {
        float inj = qw_bf16_to_f32(inject[(size_t)b * 4u + (size_t)s]);
        uint4 bv = ((const uint4 *)(branch + (size_t)b * 2048u))[tid];
        float bv_f[8] = {
            bd_bf16_lo(bv.x), bd_bf16_hi(bv.x),
            bd_bf16_lo(bv.y), bd_bf16_hi(bv.y),
            bd_bf16_lo(bv.z), bd_bf16_hi(bv.z),
            bd_bf16_lo(bv.w), bd_bf16_hi(bv.w)
        };
        uint16_t r16[8];
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            uint16_t prod = qw_f32_to_bf16(bv_f[j] * inj);
            r16[j] = qw_f32_to_bf16(v[j] + qw_bf16_to_f32(prod));
            v[j] = qw_bf16_to_f32(r16[j]);
        }
        res4[tid] = make_uint4(
            bd_pack_bf16x2(r16[0], r16[1]), bd_pack_bf16x2(r16[2], r16[3]),
            bd_pack_bf16x2(r16[4], r16[5]), bd_pack_bf16x2(r16[6], r16[7]));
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
        bd_bf16_lo(wv.x), bd_bf16_hi(wv.x),
        bd_bf16_lo(wv.y), bd_bf16_hi(wv.y),
        bd_bf16_lo(wv.z), bd_bf16_hi(wv.z),
        bd_bf16_lo(wv.w), bd_bf16_hi(wv.w)
    };
    uint16_t o16[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        o16[j] = qw_f32_to_bf16((v[j] * inv_rms) * (1.0f + w[j]));
    }
    ((uint4 *)(xn_out + (size_t)b * 8192u + (size_t)s * 2048u))[tid] = make_uint4(
        bd_pack_bf16x2(o16[0], o16[1]), bd_pack_bf16x2(o16[2], o16[3]),
        bd_pack_bf16x2(o16[4], o16[5]), bd_pack_bf16x2(o16[6], o16[7]));
}

template <int B>
__global__ void bd_hc_down_inject_i8_kernel(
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
    bd_dot16_i8_bf16ldg_single<B>(q0, xn, 8192, tid, acc);
    bd_dot16_i8_bf16ldg_single<B>(q1, xn, 8192, tid + 256, acc);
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
__global__ void bd_hc_up_gate_mean_i8_kernel(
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
    bd_dot16_i8_bf16ldg_single<B>(q0, lo, 256, ql, a0);
    bd_dot16_i8_bf16ldg_single<B>(q1, lo, 256, ql + 8, a1);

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

/* ======================= 2. BATCHED INT8 LINEAR OPS (B = 1..4) ======================= */

template <int B, int OUT_F32>
__global__ void __launch_bounds__(256, 4) bd_gemv_i8_smem_kernel(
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
                bd_dot16_i8_bf16smem_pair<B>(q0, q1, s_x8, k8, i, acc0, acc1);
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
                bd_dot16_i8_bf16smem_single<B>(q4, s_x8, k8, i, acc);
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

/* Wave-balanced L1-cached batched INT8 GEMV: 5 warps/CTA (160t -> 410 CTAs = exact 5 CTAs/SM = 25 warps/SM), 2x prefetch! */
template <int B, int OUT_F32>
__global__ void bd_gemv_i8_l1_kernel(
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
        bd_dot16_i8_bf16ldg_single<B>(q0, X, K, i, acc);
        bd_dot16_i8_bf16ldg_single<B>(q1, X, K, i + 32, acc);
    }
    if (i < k16) {
        uint4 q0 = __ldcs(wr + i);
        bd_dot16_i8_bf16ldg_single<B>(q0, X, K, i, acc);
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

/* Wave-exact persistent smem-cached fused 2-way or 4-way batched INT8 GEMV (<=64 regs -> 4 CTAs/SM = 32 warps/SM at B=4!). */
template <int B, int N_MATS>
__global__ void __launch_bounds__(256, 4) bd_gemv_multi_i8_smem_kernel(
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
    int M012 = M01 + (N_MATS > 2 ? M2 : 0);
    int M_tot = M012 + (N_MATS > 3 ? M3 : 0);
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
        else if (N_MATS > 2 && g0 < M012) { Wq0 = W2_q; row0 = g0 - M01; }
        else { Wq0 = W3_q; row0 = g0 - M012; }

        if (g1 < M_tot) {
            const int8_t *Wq1;
            int row1;
            if (g1 < M0) { Wq1 = W0_q; row1 = g1; }
            else if (g1 < M01) { Wq1 = W1_q; row1 = g1 - M0; }
            else if (N_MATS > 2 && g1 < M012) { Wq1 = W2_q; row1 = g1 - M01; }
            else { Wq1 = W3_q; row1 = g1 - M012; }

            const uint4 *w0 = (const uint4 *)(Wq0 + (size_t)row0 * (size_t)K);
            const uint4 *w1 = (const uint4 *)(Wq1 + (size_t)row1 * (size_t)K);
            float acc0[B], acc1[B];
            #pragma unroll
            for (int b = 0; b < B; b++) { acc0[b] = 0.0f; acc1[b] = 0.0f; }

            for (int i = lane; i < k16; i += 32) {
                uint4 q0 = __ldcs(w0 + i);
                uint4 q1 = __ldcs(w1 + i);
                bd_dot16_i8_bf16smem_pair<B>(q0, q1, s_x8, k8, i, acc0, acc1);
            }

            /* Resolve scales & outputs AFTER K-loop -> drops B=4 from 72 -> <=64 regs (4 CTAs/SM = 32 warps/SM!). */
            const float *Ws0, *Ws1;
            uint16_t *Y0p, *Y1p;
            int M_loc0, M_loc1;
            if (g0 < M0) { Ws0 = W0_s; Y0p = Y0; M_loc0 = M0; row0 = g0; }
            else if (g0 < M01) { Ws0 = W1_s; Y0p = Y1; M_loc0 = M1; row0 = g0 - M0; }
            else if (N_MATS > 2 && g0 < M012) { Ws0 = W2_s; Y0p = Y2; M_loc0 = M2; row0 = g0 - M01; }
            else { Ws0 = W3_s; Y0p = Y3; M_loc0 = M3; row0 = g0 - M012; }

            if (g1 < M0) { Ws1 = W0_s; Y1p = Y0; M_loc1 = M0; row1 = g1; }
            else if (g1 < M01) { Ws1 = W1_s; Y1p = Y1; M_loc1 = M1; row1 = g1 - M0; }
            else if (N_MATS > 2 && g1 < M012) { Ws1 = W2_s; Y1p = Y2; M_loc1 = M2; row1 = g1 - M01; }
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
                bd_dot16_i8_bf16smem_single<B>(q4, s_x8, k8, i, acc);
            }
            const float *Ws0;
            uint16_t *Y0p;
            int M_loc0;
            if (g0 < M0) { Ws0 = W0_s; Y0p = Y0; M_loc0 = M0; row0 = g0; }
            else if (g0 < M01) { Ws0 = W1_s; Y0p = Y1; M_loc0 = M1; row0 = g0 - M0; }
            else if (N_MATS > 2 && g0 < M012) { Ws0 = W2_s; Y0p = Y2; M_loc0 = M2; row0 = g0 - M01; }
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

/* ======================= 3. BATCHED MULTI-SEQ PLE STEP ======================= */

__global__ void bd_ple_gate_kernel(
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
    dot += qw_bf16_to_f32(qw_f32_to_bf16(bd_bf16_lo(kv.x) * bd_bf16_lo(qv.x)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(bd_bf16_hi(kv.x) * bd_bf16_hi(qv.x)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(bd_bf16_lo(kv.y) * bd_bf16_lo(qv.y)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(bd_bf16_hi(kv.y) * bd_bf16_hi(qv.y)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(bd_bf16_lo(kv.z) * bd_bf16_lo(qv.z)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(bd_bf16_hi(kv.z) * bd_bf16_hi(qv.z)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(bd_bf16_lo(kv.w) * bd_bf16_lo(qv.w)));
    dot += qw_bf16_to_f32(qw_f32_to_bf16(bd_bf16_hi(kv.w) * bd_bf16_hi(qv.w)));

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
    gv.x = bd_pack_bf16x2(qw_f32_to_bf16(sig * bd_bf16_lo(vv.x)), qw_f32_to_bf16(sig * bd_bf16_hi(vv.x)));
    gv.y = bd_pack_bf16x2(qw_f32_to_bf16(sig * bd_bf16_lo(vv.y)), qw_f32_to_bf16(sig * bd_bf16_hi(vv.y)));
    gv.z = bd_pack_bf16x2(qw_f32_to_bf16(sig * bd_bf16_lo(vv.z)), qw_f32_to_bf16(sig * bd_bf16_hi(vv.z)));
    gv.w = bd_pack_bf16x2(qw_f32_to_bf16(sig * bd_bf16_lo(vv.w)), qw_f32_to_bf16(sig * bd_bf16_hi(vv.w)));
    ((uint4 *)(gated_out + (size_t)b * 8192u + (size_t)s * 2048u))[tid] = gv;
}

__global__ void bd_ple_dilated_conv_add_kernel(
    const uint16_t * __restrict__ gated,
    const uint16_t * __restrict__ gated_normed,
    const uint16_t * __restrict__ conv_w,
    bd_ptr4_u16 conv_slots,
    const qw_batch_step_desc * __restrict__ d_desc,
    uint16_t * __restrict__ ple_out,
    uint16_t * __restrict__ res_hc,
    int add_to_res_hc
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (c >= 8192) return;

    int slot = d_desc->seq_slot[b];
    uint16_t *st = conv_slots.p[slot] + (size_t)c * 9u;
    uint2 wv = ((const uint2 *)conv_w)[c];
    size_t off = (size_t)b * 8192u + (size_t)c;
    uint16_t cur = gated_normed[off];

    float acc = bd_bf16_lo(wv.x) * qw_bf16_to_f32(st[0]);
    acc = fmaf(bd_bf16_hi(wv.x), qw_bf16_to_f32(st[3]), acc);
    acc = fmaf(bd_bf16_lo(wv.y), qw_bf16_to_f32(st[6]), acc);
    acc = fmaf(bd_bf16_hi(wv.y), qw_bf16_to_f32(cur), acc);

    #pragma unroll
    for (int j = 0; j < 8; j++) st[j] = st[j + 1];
    st[8] = cur;

    uint16_t conv_act = bf16_silu(qw_f32_to_bf16(acc));
    uint16_t out_v = qw_f32_to_bf16(qw_bf16_to_f32(gated[off]) + qw_bf16_to_f32(conv_act));
    if (ple_out) ple_out[off] = out_v;
    if (add_to_res_hc) {
        res_hc[off] = qw_f32_to_bf16(qw_bf16_to_f32(res_hc[off]) + qw_bf16_to_f32(out_v));
    }
}

/* ======================= 4. BATCHED MULTI-SEQ GDN STEP ======================= */

__global__ void bd_gdn_conv1d_step_kernel(
    const uint16_t * __restrict__ qkv_in,
    const uint16_t * __restrict__ conv_w,
    bd_ptr4_u16 conv_slots,
    const qw_batch_step_desc * __restrict__ d_desc,
    uint16_t * __restrict__ qkv_out
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (c >= 8192) return;

    int slot = d_desc->seq_slot[b];
    uint16_t *st = conv_slots.p[slot] + (size_t)c * 3u;
    uint2 wv = ((const uint2 *)conv_w)[c];
    uint16_t s0 = st[0];
    uint16_t s1 = st[1];
    uint16_t s2 = st[2];
    size_t off = (size_t)b * 8192u + (size_t)c;
    uint16_t x = qkv_in[off];

    float acc = bd_bf16_lo(wv.x) * qw_bf16_to_f32(s0);
    acc = fmaf(bd_bf16_hi(wv.x), qw_bf16_to_f32(s1), acc);
    acc = fmaf(bd_bf16_lo(wv.y), qw_bf16_to_f32(s2), acc);
    acc = fmaf(bd_bf16_hi(wv.y), qw_bf16_to_f32(x), acc);

    st[0] = s1;
    st[1] = s2;
    st[2] = x;

    qkv_out[off] = bf16_silu(qw_f32_to_bf16(acc));
}

/*
 * High-occupancy register-tiled multi-seq GDN recurrent step:
 *   grid = (8, 32, B) x 128 threads (16 vd cols/CTA = 64B = 2 sectors, 48 warps/SM = 100% occupancy!).
 *   Halves redundant Q/K L2-norm + expf/log1pf overhead, uses __stcs to prevent 504 MB state L2 thrash,
 *   and preserves exact 0-ULP reduction order vs gdn_fast.cu B=1!
 */
__global__ void bd_gdn_recurrent_step_kernel(
    const uint16_t * __restrict__ qkv_conv_all,
    const uint16_t * __restrict__ b_all,
    const uint16_t * __restrict__ a_all,
    const uint16_t * __restrict__ a_log,
    const uint16_t * __restrict__ dt_bias,
    bd_ptr4_f32 state_slots,
    const qw_batch_step_desc * __restrict__ d_desc,
    uint16_t * __restrict__ core_out_all
) {
    int tile = blockIdx.x; /* 0..7 -> 16 vd cols */
    int vh = blockIdx.y;   /* 0..31 */
    int b_seq = blockIdx.z;/* 0..B-1 */
    int tid = threadIdx.x; /* 0..127 */
    int warp = tid >> 5;   /* 0..3 */
    int lane = tid & 31;   /* 0..31 */

    int slot = d_desc->seq_slot[b_seq];
    float *state = state_slots.p[slot];
    const uint16_t *qkv_conv = qkv_conv_all + (size_t)b_seq * 8192u;
    const uint16_t *b = b_all + (size_t)b_seq * 32u;
    const uint16_t *a = a_all + (size_t)b_seq * 32u;
    uint16_t *core_out = core_out_all + (size_t)b_seq * 4096u;

    int kh = vh >> 1;
    const uint16_t *q_src = qkv_conv + (size_t)kh * 128u;
    const uint16_t *k_src = qkv_conv + 2048u + (size_t)kh * 128u;
    const uint16_t *v_src = qkv_conv + 4096u + (size_t)vh * 128u;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red_q[4];
    __shared__ float s_red_k[4];
    __shared__ float s_red[8][16];
    __shared__ float s_delta[16];
    __shared__ float s_decay;
    __shared__ float s_beta;

    float qv = qw_bf16_to_f32(q_src[tid]);
    float kv = qw_bf16_to_f32(k_src[tid]);
    float q1 = __shfl_down_sync(0xFFFFFFFFu, qv, 16);
    float k1 = __shfl_down_sync(0xFFFFFFFFu, kv, 16);
    /* Exact 0-ULP FMUL+FFMA matching B=1 gdn_fast.cu (q0 * q0 + q1 * q1) + off=8,4,2,1! */
    float qsq = fmaf(q1, q1, qv * qv);
    float ksq = fmaf(k1, k1, kv * kv);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        qsq += __shfl_down_sync(0xFFFFFFFFu, qsq, off, 16);
        ksq += __shfl_down_sync(0xFFFFFFFFu, ksq, off, 16);
    }
    if (lane == 0) {
        s_red_q[warp] = qsq;
        s_red_k[warp] = ksq;
    }
    __syncthreads();

    if (tid == 0) {
        float q_tot = s_red_q[0] + s_red_q[1] + s_red_q[2] + s_red_q[3];
        float k_tot = s_red_k[0] + s_red_k[1] + s_red_k[2] + s_red_k[3];
        s_red_q[0] = rsqrtf(q_tot + 1e-6f) * rsqrtf(128.0f);
        s_red_k[0] = rsqrtf(k_tot + 1e-6f);

        s_beta = qw_bf16_to_f32(bf16_sigmoid(b[vh]));
        float a_plus_dt = qw_bf16_to_f32(a[vh]) + qw_bf16_to_f32(dt_bias[vh]);
        float sp = (a_plus_dt > 20.0f) ? a_plus_dt : log1pf(expf(a_plus_dt));
        float g = -expf(qw_bf16_to_f32(a_log[vh])) * sp;
        s_decay = expf(g);
    }
    __syncthreads();

    s_q[tid] = qv * s_red_q[0];
    s_k[tid] = kv * s_red_k[0];
    __syncthreads();

    float decay = s_decay;
    float beta = s_beta;
    int vd_off = tid & 15;
    int kd_grp = tid >> 4; /* 0..7 */
    int vd = tile * 16 + vd_off;
    float *S = state + (size_t)vh * (128u * 128u) + (size_t)vd;

    float r_s[16];
    float kv_part = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        int kd = kd_grp + i * 8;
        float sv = S[(size_t)kd * 128u] * decay;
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
    float out_part = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        int kd = kd_grp + i * 8;
        float sv = fmaf(s_k[kd], delta, r_s[i]);
        __stcs(&S[(size_t)kd * 128u], sv);
        out_part = fmaf(sv, s_q[kd], out_part);
    }

    s_red[kd_grp][vd_off] = out_part;
    __syncthreads();

    if (kd_grp == 0) {
        float out_v = s_red[0][vd_off] + s_red[1][vd_off] + s_red[2][vd_off] + s_red[3][vd_off]
                    + s_red[4][vd_off] + s_red[5][vd_off] + s_red[6][vd_off] + s_red[7][vd_off];
        core_out[(size_t)vh * 128u + (size_t)vd] = qw_f32_to_bf16(out_v);
    }
}

__global__ void bd_gdn_rmsnorm_gated_kernel(
    const uint16_t * __restrict__ x,
    const uint16_t * __restrict__ z,
    const uint16_t * __restrict__ w,
    uint16_t * __restrict__ out,
    float eps
) {
    int h = blockIdx.x; /* 0..31 -> 1 warp per head = 32*B CTAs across SMs */
    int b = blockIdx.y;
    int lane = threadIdx.x & 31;
    if (h >= 32) return;

    size_t off = (size_t)b * 4096u + (size_t)h * 128u;
    uint2 xv = ((const uint2 *)(x + off))[lane];
    uint2 zv = ((const uint2 *)(z + off))[lane];
    uint2 wv = ((const uint2 *)w)[lane];

    float xf[4] = { bd_bf16_lo(xv.x), bd_bf16_hi(xv.x), bd_bf16_lo(xv.y), bd_bf16_hi(xv.y) };
    float zf[4] = { bd_bf16_lo(zv.x), bd_bf16_hi(zv.x), bd_bf16_lo(zv.y), bd_bf16_hi(zv.y) };
    float wf[4] = { bd_bf16_lo(wv.x), bd_bf16_hi(wv.x), bd_bf16_lo(wv.y), bd_bf16_hi(wv.y) };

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
    ((uint2 *)(out + off))[lane] = make_uint2(bd_pack_bf16x2(o16[0], o16[1]), bd_pack_bf16x2(o16[2], o16[3]));
}

/* ======================= 5. BATCHED MULTI-SEQ PAGED-KV QSA ======================= */

template <int IS_MTP_KV_ONLY>
__global__ void bd_qsa_prep_all_i8_kernel(
    const uint16_t * __restrict__ qg_all,
    const uint16_t * __restrict__ k_raw_all,
    const uint16_t * __restrict__ v_raw_all,
    const uint16_t * __restrict__ idx_qk_all,
    const uint16_t * __restrict__ q_norm,
    const uint16_t * __restrict__ k_norm,
    const uint16_t * __restrict__ idx_q_norm,
    const uint16_t * __restrict__ idx_k_norm,
    const qw_batch_step_desc * __restrict__ d_desc,
    int hot_blocks,
    float eps,
    float rope_theta,
    uint16_t * __restrict__ q_out_all,
    uint16_t * __restrict__ gate_out_all,
    qw_kv_block_i8 * __restrict__ vram_kv,
    qw_kv_block_i8 * __restrict__ host_kv_dev,
    int32_t * __restrict__ vram_slot,
    uint16_t * __restrict__ iq_out_all,
    bd_ptr4_u16 tail_slots,
    bd_ptr4_i32 tp3_slots,
    int8_t * __restrict__ pooled_k_q,
    float * __restrict__ pooled_k_s
) {
    int b_seq = blockIdx.y;
    int pos = IS_MTP_KV_ONLY ? d_desc->mtp_pos[b_seq] : d_desc->pos[b_seq];
    if (pos < 0) return;

    int bid = IS_MTP_KV_ONLY ? (blockIdx.x < 2 ? (16 + blockIdx.x) : 22) : blockIdx.x;
    int tid = threadIdx.x; /* 0..255 */
    int lane = tid & 31;
    int warp = tid >> 5;
    int seq_slot = d_desc->seq_slot[b_seq];
    int rope_offset = IS_MTP_KV_ONLY ? 1 : 0;
    int rpos = pos + d_desc->rope_delta[b_seq] + rope_offset;
    const int32_t *bt = d_desc->blk_table[b_seq];

    __shared__ float s_red[8];
    __shared__ uint16_t s_vec[256];
    __shared__ float s_rot[256];

    if (!IS_MTP_KV_ONLY && bid < 16) {
        if (qg_all == NULL || q_out_all == NULL || gate_out_all == NULL) return;
        int h = bid;
        const uint16_t *qg = qg_all + (size_t)b_seq * 8192u;
        uint16_t *q_out = q_out_all + (size_t)b_seq * 4096u;
        uint16_t *gate_out = gate_out_all + (size_t)b_seq * 4096u;

        uint16_t q_raw = qg[(size_t)h * 512u + (size_t)tid];
        gate_out[(size_t)h * 256u + (size_t)tid] = qg[(size_t)h * 512u + 256u + (size_t)tid];

        float vf = qw_bf16_to_f32(q_raw);
        float wsum = warp_sum_f32(vf * vf);
        if (lane == 0) s_red[warp] = wsum;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_red[lane] : 0.0f;
            tot = warp_sum_f32(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot * (1.0f / 256.0f) + eps);
        }
        __syncthreads();
        s_vec[tid] = qw_f32_to_bf16((vf * s_red[0]) * (1.0f + qw_bf16_to_f32(q_norm[tid])));
        __syncthreads();

        uint16_t *dst = q_out + (size_t)h * 256u;
        if (tid < 32) {
            bd_apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, rpos, rope_theta,
                                    dst + tid, dst + tid + 32);
        } else if (tid >= 64) {
            dst[tid] = s_vec[tid];
        }
    } else if (bid == 16 || bid == 17) {
        int kvh = bid - 16;
        int lb = pos >> 2;
        int off = pos & 3;
        int pb = (bt != NULL) ? bt[lb] : lb;
        int slot_v;
        int write_vram;
        if (bt != NULL) {
            /* Paged mode: host pre-assigned vram_slot[pb] (>= 0 hot, -1 cold); GPU never mutates vram_slot. */
            slot_v = vram_slot[pb];
            write_vram = (slot_v >= 0);
        } else {
            /* Identity mode: exact Stage 5 ring-buffer slot rule. */
            slot_v = pb % hot_blocks;
            if (kvh == 0 && tid == 0 && off == 0) {
                if (pb >= hot_blocks) vram_slot[pb - hot_blocks] = -1;
                vram_slot[pb] = slot_v;
            }
            write_vram = (off == 0) || (vram_slot[pb] == slot_v);
        }

        const uint16_t *k_raw = k_raw_all + (size_t)b_seq * 512u;
        const uint16_t *v_raw = v_raw_all + (size_t)b_seq * 512u;

        /* V: symmetric per-(token, head) INT8 */
        float vf = qw_bf16_to_f32(v_raw[(size_t)kvh * 256u + (size_t)tid]);
        float vm = warp_max_f32(fabsf(vf));
        if (lane == 0) s_red[warp] = vm;
        __syncthreads();
        if (warp == 0) {
            float gm = (lane < 8) ? s_red[lane] : 0.0f;
            gm = warp_max_f32(gm);
            if (lane == 0) {
                int ok = (gm >= 1e-35f && isfinite(gm));
                s_red[0] = ok ? (gm * (1.0f / 127.0f)) : 1.0f;
                s_red[1] = ok ? (127.0f / gm) : 0.0f;
            }
        }
        __syncthreads();
        int8_t vq = bd_quant_i8_scalar(vf, s_red[1]);
        if (write_vram) {
            vram_kv[slot_v].v[off][kvh][tid] = vq;
            if (tid == 0) vram_kv[slot_v].v_scale[off][kvh] = s_red[0];
        }
        if (host_kv_dev != NULL) {
            host_kv_dev[pb].v[off][kvh][tid] = vq;
            if (tid == 0) host_kv_dev[pb].v_scale[off][kvh] = s_red[0];
        }
        __syncthreads();

        /* K: k_norm + RoPE + symmetric per-(token, head) INT8 */
        float kf = qw_bf16_to_f32(k_raw[(size_t)kvh * 256u + (size_t)tid]);
        float wsum = warp_sum_f32(kf * kf);
        if (lane == 0) s_red[warp] = wsum;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_red[lane] : 0.0f;
            tot = warp_sum_f32(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot * (1.0f / 256.0f) + eps);
        }
        __syncthreads();
        s_vec[tid] = qw_f32_to_bf16((kf * s_red[0]) * (1.0f + qw_bf16_to_f32(k_norm[tid])));
        __syncthreads();

        if (tid < 32) {
            uint16_t r0, r1;
            bd_apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, rpos, rope_theta, &r0, &r1);
            s_rot[tid] = qw_bf16_to_f32(r0);
            s_rot[tid + 32] = qw_bf16_to_f32(r1);
        } else if (tid >= 64) {
            s_rot[tid] = qw_bf16_to_f32(s_vec[tid]);
        }
        __syncthreads();

        float kv_f = s_rot[tid];
        float km = warp_max_f32(fabsf(kv_f));
        if (lane == 0) s_red[warp] = km;
        __syncthreads();
        if (warp == 0) {
            float gm = (lane < 8) ? s_red[lane] : 0.0f;
            gm = warp_max_f32(gm);
            if (lane == 0) {
                int ok = (gm >= 1e-35f && isfinite(gm));
                s_red[0] = ok ? (gm * (1.0f / 127.0f)) : 1.0f;
                s_red[1] = ok ? (127.0f / gm) : 0.0f;
            }
        }
        __syncthreads();
        int8_t kq = bd_quant_i8_scalar(kv_f, s_red[1]);
        if (write_vram) {
            vram_kv[slot_v].k[off][kvh][tid] = kq;
            if (tid == 0) vram_kv[slot_v].k_scale[off][kvh] = s_red[0];
        }
        if (host_kv_dev != NULL) {
            host_kv_dev[pb].k[off][kvh][tid] = kq;
            if (tid == 0) host_kv_dev[pb].k_scale[off][kvh] = s_red[0];
        }
    } else if (!IS_MTP_KV_ONLY && bid >= 18 && bid < 22) {
        if (iq_out_all == NULL) return;
        int ih = bid - 18;
        const uint16_t *idx_qk = idx_qk_all + (size_t)b_seq * 640u;
        uint16_t *iq_out = iq_out_all + (size_t)b_seq * 512u;

        float vf = (tid < 128) ? qw_bf16_to_f32(idx_qk[(size_t)ih * 128u + (size_t)tid]) : 0.0f;
        float wsum = warp_sum_f32(vf * vf);
        if (lane == 0) s_red[warp] = wsum;
        __syncthreads();
        if (tid == 0) {
            float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
            s_red[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
        }
        __syncthreads();
        if (tid < 128) {
            s_vec[tid] = qw_f32_to_bf16((vf * s_red[0]) * (1.0f + qw_bf16_to_f32(idx_q_norm[tid])));
        }
        __syncthreads();
        uint16_t *dst = iq_out + (size_t)ih * 128u;
        if (tid < 32) {
            bd_apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, rpos, rope_theta,
                                    dst + tid, dst + tid + 32);
        } else if (tid >= 64 && tid < 128) {
            dst[tid] = s_vec[tid];
        }
    } else if (bid == 22) {
        uint16_t *tail_buf = tail_slots.p[seq_slot];
        int32_t *d_tail_pos3d = tp3_slots.p[seq_slot];
        const uint16_t *idx_qk = idx_qk_all + (size_t)b_seq * 640u;

        int slot_t = pos & 3;
        if (slot_t == 0 && tid == 0 && d_tail_pos3d != NULL) {
            d_tail_pos3d[0] = rpos;
            d_tail_pos3d[1] = rpos;
            d_tail_pos3d[2] = rpos;
        }
        if (tid < 128) {
            tail_buf[(size_t)slot_t * 128u + (size_t)tid] = idx_qk[512u + (size_t)tid];
        }
        if (slot_t != 3) return;
        __syncthreads();

        float mf = 0.0f;
        if (tid < 128) {
            float m = 0.25f * (
                qw_bf16_to_f32(tail_buf[0u * 128u + (size_t)tid]) +
                qw_bf16_to_f32(tail_buf[1u * 128u + (size_t)tid]) +
                qw_bf16_to_f32(tail_buf[2u * 128u + (size_t)tid]) +
                qw_bf16_to_f32(tail_buf[3u * 128u + (size_t)tid])
            );
            mf = qw_bf16_to_f32(qw_f32_to_bf16(m));
        }
        float wsum = warp_sum_f32(mf * mf);
        if (lane == 0) s_red[warp] = wsum;
        __syncthreads();
        if (tid == 0) {
            float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
            s_red[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
        }
        __syncthreads();
        if (tid < 128) {
            s_vec[tid] = qw_f32_to_bf16((mf * s_red[0]) * (1.0f + qw_bf16_to_f32(idx_k_norm[tid])));
        }
        __syncthreads();
        if (tid < 32) {
            uint16_t r0, r1;
            int p_pool = (d_tail_pos3d != NULL)
                ? bd_mrope_pick(tid, d_tail_pos3d[0], d_tail_pos3d[1], d_tail_pos3d[2])
                : (rpos - 3);
            bd_apply_rope_pair_bf16(s_vec[tid], s_vec[tid + 32], tid, p_pool, rope_theta, &r0, &r1);
            s_rot[tid] = qw_bf16_to_f32(r0);
            s_rot[tid + 32] = qw_bf16_to_f32(r1);
        } else if (tid >= 64 && tid < 128) {
            s_rot[tid] = qw_bf16_to_f32(s_vec[tid]);
        }
        __syncthreads();

        float v = (tid < 128) ? s_rot[tid] : 0.0f;
        float km = warp_max_f32(fabsf(v));
        if (lane == 0) s_red[warp] = km;
        __syncthreads();
        int lb = pos >> 2;
        int pb = (bt != NULL) ? bt[lb] : lb;
        if (tid == 0) {
            float gm = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
            int ok = (gm >= 1e-35f && isfinite(gm));
            float sc = ok ? (gm * (1.0f / 127.0f)) : 1.0f;
            s_red[0] = sc;
            s_red[1] = ok ? (127.0f / gm) : 0.0f;
            pooled_k_s[pb] = sc;
        }
        __syncthreads();
        if (tid < 128) {
            pooled_k_q[(size_t)pb * 128u + (size_t)tid] = bd_quant_i8_scalar(v, s_red[1]);
        }
    }
}

__device__ __forceinline__ uint32_t bd_find_win_bin_2048(
    const uint32_t * __restrict__ hist,
    int tid,
    uint32_t *s_wsum,
    uint32_t *s_win_out
) {
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = 255 - tid;
    int base_bin = g << 3;
    uint32_t c0 = hist[base_bin + 7];
    uint32_t c1 = hist[base_bin + 6];
    uint32_t c2 = hist[base_bin + 5];
    uint32_t c3 = hist[base_bin + 4];
    uint32_t c4 = hist[base_bin + 3];
    uint32_t c5 = hist[base_bin + 2];
    uint32_t c6 = hist[base_bin + 1];
    uint32_t c7 = (g == 0) ? 0u : hist[base_bin + 0];
    uint32_t t_sum = c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7;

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
        uint32_t carr[8] = {c0, c1, c2, c3, c4, c5, c6, c7};
        uint32_t win = 0u;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            if (acc + carr[j] >= (uint32_t)QW_QSA_BUDGET_BLOCKS) {
                win = (uint32_t)(base_bin + 7 - j);
                break;
            }
            acc += carr[j];
        }
        *s_win_out = win;
    }
    __syncthreads();
    return *s_win_out;
}

__device__ __forceinline__ float bd_eval_idx_dp4a(
    int4 kv, float ks,
    int4 rq0, int4 rq1, int4 rq2, int4 rq3,
    float qs0, float qs1, float qs2, float qs3,
    uint32_t qmask
) {
    int d0 = __dp4a(rq0.x, kv.x, 0);
    d0 = __dp4a(rq0.y, kv.y, d0);
    d0 = __dp4a(rq0.z, kv.z, d0);
    d0 = __dp4a(rq0.w, kv.w, d0);

    int d1 = __dp4a(rq1.x, kv.x, 0);
    d1 = __dp4a(rq1.y, kv.y, d1);
    d1 = __dp4a(rq1.z, kv.z, d1);
    d1 = __dp4a(rq1.w, kv.w, d1);

    int d2 = __dp4a(rq2.x, kv.x, 0);
    d2 = __dp4a(rq2.y, kv.y, d2);
    d2 = __dp4a(rq2.z, kv.z, d2);
    d2 = __dp4a(rq2.w, kv.w, d2);

    int d3 = __dp4a(rq3.x, kv.x, 0);
    d3 = __dp4a(rq3.y, kv.y, d3);
    d3 = __dp4a(rq3.z, kv.z, d3);
    d3 = __dp4a(rq3.w, kv.w, d3);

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

/*
 * Wave 2 Stage 1: Per-sequence paged 1M INT8xINT8 __dp4a indexer (K_TILE=4, coalesced blk_table & pooled_k_s,
 * coalesced 32B uint16_t scores_u16, warp __match_any_sync + 2 privatized sub-histograms = 8.5 KB smem).
 */
__global__ void bd_idx_score_hist11_kernel(
    const uint16_t * __restrict__ iq_batch,
    const int8_t * __restrict__ pooled_k_q,
    const float * __restrict__ pooled_k_s,
    const qw_batch_step_desc * __restrict__ d_desc,
    int max_blocks,
    float * __restrict__ scores_batch,
    uint32_t * __restrict__ idx_hist_batch,
    uint32_t * __restrict__ idx_meta
) {
    int tid = threadIdx.x; /* 0..255 */
    if (blockIdx.x == 0 && blockIdx.y == 0 && tid < 8) {
        idx_meta[tid] = 0u;
    }

    int b_seq = blockIdx.y;
    int pos = d_desc->pos[b_seq];
    int num_comp = (pos + 1) >> 2;
    if (num_comp <= QW_QSA_BUDGET_BLOCKS) return;

    __shared__ __align__(16) uint32_t s_iq_q[4][32];
    __shared__ float s_iq_s[4];
    __shared__ __align__(16) uint32_t s_hist_u32[2][1024]; /* 8 KB */

    int warp = tid >> 5;
    int lane = tid & 31;
    const uint16_t *iq = iq_batch + (size_t)b_seq * 512u;

    if (warp < 4) {
        int h = warp;
        uint2 qv = ((const uint2 *)(iq + (size_t)h * 128u))[lane];
        float f0 = bd_bf16_lo(qv.x), f1 = bd_bf16_hi(qv.x);
        float f2 = bd_bf16_lo(qv.y), f3 = bd_bf16_hi(qv.y);
        float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
        amax = warp_max_f32(amax);
        amax = __shfl_sync(0xFFFFFFFFu, amax, 0);
        int ok = (amax >= 1e-35f && isfinite(amax));
        float inv = ok ? (127.0f / amax) : 0.0f;
        uint32_t c0 = (uint32_t)(uint8_t)bd_quant_i8_scalar(f0, inv);
        uint32_t c1 = (uint32_t)(uint8_t)bd_quant_i8_scalar(f1, inv);
        uint32_t c2 = (uint32_t)(uint8_t)bd_quant_i8_scalar(f2, inv);
        uint32_t c3 = (uint32_t)(uint8_t)bd_quant_i8_scalar(f3, inv);
        s_iq_q[h][lane] = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
        if (lane == 0) {
            s_iq_s[h] = ok ? (amax * (1.0f / 127.0f) * rsqrtf(128.0f)) : 0.0f;
        }
    }
    uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    ((uint4 *)s_hist_u32)[tid] = z4;
    ((uint4 *)s_hist_u32)[tid + 256] = z4;
    __syncthreads();

    int qw_in_warp = lane >> 3; /* 0..3 */
    int qlane = lane & 7;       /* 0..7 */
    uint32_t qmask = 0xFFu << (qw_in_warp * 8);
    int w_off = qlane << 2;

    int4 rq0 = *(const int4 *)(&s_iq_q[0][w_off]);
    int4 rq1 = *(const int4 *)(&s_iq_q[1][w_off]);
    int4 rq2 = *(const int4 *)(&s_iq_q[2][w_off]);
    int4 rq3 = *(const int4 *)(&s_iq_q[3][w_off]);
    float qs0 = s_iq_s[0], qs1 = s_iq_s[1], qs2 = s_iq_s[2], qs3 = s_iq_s[3];

    const int32_t *bt = d_desc->blk_table[b_seq];
    uint16_t *scores_u16 = (uint16_t *)(scores_batch + (size_t)b_seq * (size_t)max_blocks);
    uint32_t *s_hist = s_hist_u32[warp & 1];
    int wstride = gridDim.x * 128;
    int wbase = (blockIdx.x * 8 + warp) * 16;
    int src_qw_lane = ((lane >> 1) & 3) * 8;

    for (; wbase + 16 <= num_comp; wbase += wstride) {
        int pb_lane = (lane < 16) ? ((bt != NULL) ? __ldg(bt + wbase + lane) : (wbase + lane)) : 0;
        float ks_lane = (lane < 16) ? __ldcs(pooled_k_s + pb_lane) : 0.0f;

        int pb0 = __shfl_sync(0xFFFFFFFFu, pb_lane, qw_in_warp * 4 + 0);
        int pb1 = __shfl_sync(0xFFFFFFFFu, pb_lane, qw_in_warp * 4 + 1);
        int pb2 = __shfl_sync(0xFFFFFFFFu, pb_lane, qw_in_warp * 4 + 2);
        int pb3 = __shfl_sync(0xFFFFFFFFu, pb_lane, qw_in_warp * 4 + 3);
        float ks0 = __shfl_sync(0xFFFFFFFFu, ks_lane, qw_in_warp * 4 + 0);
        float ks1 = __shfl_sync(0xFFFFFFFFu, ks_lane, qw_in_warp * 4 + 1);
        float ks2 = __shfl_sync(0xFFFFFFFFu, ks_lane, qw_in_warp * 4 + 2);
        float ks3 = __shfl_sync(0xFFFFFFFFu, ks_lane, qw_in_warp * 4 + 3);

        int4 kv0 = __ldcs(((const int4 *)(pooled_k_q + (size_t)pb0 * 128u)) + qlane);
        int4 kv1 = __ldcs(((const int4 *)(pooled_k_q + (size_t)pb1 * 128u)) + qlane);
        float sc0 = bd_eval_idx_dp4a(kv0, ks0, rq0, rq1, rq2, rq3, qs0, qs1, qs2, qs3, qmask);
        float sc1 = bd_eval_idx_dp4a(kv1, ks1, rq0, rq1, rq2, rq3, qs0, qs1, qs2, qs3, qmask);
        uint32_t pair01 = (bd_nonneg_f32_to_key(sc0) >> 16) | ((bd_nonneg_f32_to_key(sc1) >> 16) << 16);

        int4 kv2 = __ldcs(((const int4 *)(pooled_k_q + (size_t)pb2 * 128u)) + qlane);
        int4 kv3 = __ldcs(((const int4 *)(pooled_k_q + (size_t)pb3 * 128u)) + qlane);
        float sc2 = bd_eval_idx_dp4a(kv2, ks2, rq0, rq1, rq2, rq3, qs0, qs1, qs2, qs3, qmask);
        float sc3 = bd_eval_idx_dp4a(kv3, ks3, rq0, rq1, rq2, rq3, qs0, qs1, qs2, qs3, qmask);
        uint32_t pair23 = (bd_nonneg_f32_to_key(sc2) >> 16) | ((bd_nonneg_f32_to_key(sc3) >> 16) << 16);

        uint32_t p_lo = __shfl_sync(0xFFFFFFFFu, pair01, src_qw_lane);
        uint32_t p_hi = __shfl_sync(0xFFFFFFFFu, pair23, src_qw_lane);
        uint32_t my_pair = (lane & 1) ? p_hi : p_lo;
        if (lane < 8) {
            ((uint32_t *)(scores_u16 + wbase))[lane] = my_pair;
        }
        uint32_t p_u16 = __shfl_sync(0xFFFFFFFFu, my_pair, lane >> 1);
        uint32_t my_u16 = (lane & 1) ? (p_u16 >> 16) : (p_u16 & 0xFFFFu);
        uint32_t bin = (lane < 16) ? (my_u16 >> 4) : 0u;
        uint32_t nz_mask = __ballot_sync(0xFFFFFFFFu, bin != 0u);
        if (bin != 0u) {
            uint32_t peer = __match_any_sync(nz_mask, bin);
            if (lane == (__ffs(peer) - 1)) {
                uint32_t cnt = (uint32_t)__popc(peer);
                atomicAdd(&s_hist[bin >> 1], (bin & 1u) ? (cnt << 16) : cnt);
            }
        }
    }

    if (wbase < num_comp) {
        int rem = num_comp - wbase;
        int pb_lane = (lane < rem) ? ((bt != NULL) ? __ldg(bt + wbase + lane) : (wbase + lane)) : 0;
        float ks_lane = (lane < rem) ? __ldcs(pooled_k_s + pb_lane) : 0.0f;
        uint32_t u[4] = {0u, 0u, 0u, 0u};
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            int lb_t = wbase + qw_in_warp * 4 + t;
            int pb_t = __shfl_sync(0xFFFFFFFFu, pb_lane, qw_in_warp * 4 + t);
            float ks_t = __shfl_sync(0xFFFFFFFFu, ks_lane, qw_in_warp * 4 + t);
            int4 kv = (lb_t < num_comp)
                ? __ldcs(((const int4 *)(pooled_k_q + (size_t)pb_t * 128u)) + qlane)
                : make_int4(0, 0, 0, 0);
            float sc = bd_eval_idx_dp4a(kv, ks_t, rq0, rq1, rq2, rq3, qs0, qs1, qs2, qs3, qmask);
            u[t] = (lb_t < num_comp) ? (bd_nonneg_f32_to_key(sc) >> 16) : 0u;
        }
        uint32_t pair01 = u[0] | (u[1] << 16);
        uint32_t pair23 = u[2] | (u[3] << 16);
        uint32_t p_lo = __shfl_sync(0xFFFFFFFFu, pair01, src_qw_lane);
        uint32_t p_hi = __shfl_sync(0xFFFFFFFFu, pair23, src_qw_lane);
        uint32_t my_pair = (lane & 1) ? p_hi : p_lo;
        uint32_t p_u16 = __shfl_sync(0xFFFFFFFFu, my_pair, lane >> 1);
        uint32_t my_u16 = (lane & 1) ? (p_u16 >> 16) : (p_u16 & 0xFFFFu);
        if (lane < rem) {
            scores_u16[wbase + lane] = (uint16_t)my_u16;
        }
        uint32_t bin = (lane < rem) ? (my_u16 >> 4) : 0u;
        uint32_t nz_mask = __ballot_sync(0xFFFFFFFFu, bin != 0u);
        if (bin != 0u) {
            uint32_t peer = __match_any_sync(nz_mask, bin);
            if (lane == (__ffs(peer) - 1)) {
                uint32_t cnt = (uint32_t)__popc(peer);
                atomicAdd(&s_hist[bin >> 1], (bin & 1u) ? (cnt << 16) : cnt);
            }
        }
    }
    __syncthreads();

    uint32_t *gh = idx_hist_batch + (size_t)b_seq * 2048u;
    #pragma unroll
    for (int i = tid; i < 1024; i += 256) {
        uint32_t p0 = s_hist_u32[0][i];
        uint32_t p1 = s_hist_u32[1][i];
        uint32_t c_lo = (p0 & 0xFFFFu) + (p1 & 0xFFFFu);
        uint32_t c_hi = (p0 >> 16) + (p1 >> 16);
        if (c_lo > 0u) atomicAdd(&gh[i * 2], c_lo);
        if (c_hi > 0u) atomicAdd(&gh[i * 2 + 1], c_hi);
    }
}

/* Wave 2 Stage 2: Per-sequence vectorized uint4 L2 scan over uint16_t scores with warp-skip compaction. */
template <int B>
__global__ void bd_idx_compact_kernel(
    const float * __restrict__ scores_batch,
    const qw_batch_step_desc * __restrict__ d_desc,
    int max_blocks,
    const uint32_t * __restrict__ idx_hist_batch,
    uint32_t * __restrict__ idx_meta,
    int32_t * __restrict__ idx_eq_blk,
    uint32_t * __restrict__ idx_eq_key,
    int32_t * __restrict__ topk_out_batch
) {
    int b_seq = blockIdx.y;
    int num_complete = (d_desc->pos[b_seq] + 1) >> 2;
    if (num_complete <= QW_QSA_BUDGET_BLOCKS) return;

    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_win;
    int tid = threadIdx.x;
    int lane = tid & 31;
    uint32_t win_bin = bd_find_win_bin_2048(idx_hist_batch + (size_t)b_seq * 2048u, tid, s_wsum, &s_win);
    uint32_t win_u16_lo = win_bin << 4;

    const uint32_t eq_cap_b = (uint32_t)(BD_QIDX_EQ_CAP / B);
    const uint16_t *scores_u16 = (const uint16_t *)(scores_batch + (size_t)b_seq * (size_t)max_blocks);
    int32_t *strict_dst = topk_out_batch + (size_t)b_seq * (size_t)QW_QSA_TOPK_LEN;
    int32_t *eq_blk = idx_eq_blk + (size_t)b_seq * (size_t)eq_cap_b;
    uint32_t *eq_key = idx_eq_key + (size_t)b_seq * (size_t)eq_cap_b;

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

            int base_lb = blk8 << 3;
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                uint32_t uj = us[j];
                uint32_t bin = uj >> 4;
                int is_strict = valid8 && (bin > win_bin);
                int is_eq = valid8 && (bin == win_bin);

                uint32_t smask = __ballot_sync(0xFFFFFFFFu, is_strict);
                if (smask != 0u) {
                    int leader = __ffs(smask) - 1;
                    uint32_t base_slot = 0u;
                    if (lane == leader) base_slot = atomicAdd(&idx_meta[b_seq], (uint32_t)__popc(smask));
                    base_slot = __shfl_sync(0xFFFFFFFFu, base_slot, leader);
                    if (is_strict) {
                        uint32_t slot = base_slot + (uint32_t)__popc(smask & ((1u << lane) - 1u));
                        if (slot < (uint32_t)QW_QSA_BUDGET_BLOCKS) strict_dst[slot] = base_lb + j;
                    }
                }

                uint32_t emask = __ballot_sync(0xFFFFFFFFu, is_eq);
                if (emask != 0u) {
                    int leader = __ffs(emask) - 1;
                    uint32_t base_slot = 0u;
                    if (lane == leader) base_slot = atomicAdd(&idx_meta[4 + b_seq], (uint32_t)__popc(emask));
                    base_slot = __shfl_sync(0xFFFFFFFFu, base_slot, leader);
                    if (is_eq) {
                        uint32_t slot = base_slot + (uint32_t)__popc(emask & ((1u << lane) - 1u));
                        if (slot < eq_cap_b) {
                            eq_blk[slot] = base_lb + j;
                            eq_key[slot] = uj;
                        }
                    }
                }
            }
        }
        int tail_base = n_u4 << 3;
        if (blockIdx.x == 0 && tid < 32 && tail_base < num_complete) {
            int lb = tail_base + lane;
            int valid = (lb < num_complete);
            uint32_t u = valid ? (uint32_t)scores_u16[lb] : 0u;
            uint32_t bin = u >> 4;
            int is_strict = valid && (bin > win_bin);
            int is_eq = valid && (bin == win_bin);

            uint32_t smask = __ballot_sync(0xFFFFFFFFu, is_strict);
            if (smask != 0u) {
                int leader = __ffs(smask) - 1;
                uint32_t base_slot = 0u;
                if (lane == leader) base_slot = atomicAdd(&idx_meta[b_seq], (uint32_t)__popc(smask));
                base_slot = __shfl_sync(0xFFFFFFFFu, base_slot, leader);
                if (is_strict) {
                    uint32_t slot = base_slot + (uint32_t)__popc(smask & ((1u << lane) - 1u));
                    if (slot < (uint32_t)QW_QSA_BUDGET_BLOCKS) strict_dst[slot] = lb;
                }
            }
            uint32_t emask = __ballot_sync(0xFFFFFFFFu, is_eq);
            if (emask != 0u) {
                int leader = __ffs(emask) - 1;
                uint32_t base_slot = 0u;
                if (lane == leader) base_slot = atomicAdd(&idx_meta[4 + b_seq], (uint32_t)__popc(emask));
                base_slot = __shfl_sync(0xFFFFFFFFu, base_slot, leader);
                if (is_eq) {
                    uint32_t slot = base_slot + (uint32_t)__popc(emask & ((1u << lane) - 1u));
                    if (slot < eq_cap_b) {
                        eq_blk[slot] = lb;
                        eq_key[slot] = u;
                    }
                }
            }
        }
    } else {
        int n_aligned = ((num_complete + 31) >> 5) << 5;
        for (int lb = gtid; lb < n_aligned; lb += stride) {
            int valid = (lb < num_complete);
            uint32_t u = valid ? (uint32_t)scores_u16[lb] : 0u;
            uint32_t bin = u >> 4;
            int is_strict = valid && (bin > win_bin);
            int is_eq = valid && (bin == win_bin);

            uint32_t smask = __ballot_sync(0xFFFFFFFFu, is_strict);
            if (smask != 0u) {
                int leader = __ffs(smask) - 1;
                uint32_t base_slot = 0u;
                if (lane == leader) base_slot = atomicAdd(&idx_meta[b_seq], (uint32_t)__popc(smask));
                base_slot = __shfl_sync(0xFFFFFFFFu, base_slot, leader);
                if (is_strict) {
                    uint32_t slot = base_slot + (uint32_t)__popc(smask & ((1u << lane) - 1u));
                    if (slot < (uint32_t)QW_QSA_BUDGET_BLOCKS) strict_dst[slot] = lb;
                }
            }
            uint32_t emask = __ballot_sync(0xFFFFFFFFu, is_eq);
            if (emask != 0u) {
                int leader = __ffs(emask) - 1;
                uint32_t base_slot = 0u;
                if (lane == leader) base_slot = atomicAdd(&idx_meta[4 + b_seq], (uint32_t)__popc(emask));
                base_slot = __shfl_sync(0xFFFFFFFFu, base_slot, leader);
                if (is_eq) {
                    uint32_t slot = base_slot + (uint32_t)__popc(emask & ((1u << lane) - 1u));
                    if (slot < eq_cap_b) {
                        eq_blk[slot] = lb;
                        eq_key[slot] = u;
                    }
                }
            }
        }
    }
}

/*
 * Wave 2 Stage 3: 1-pass 16-bin u16 refine + exact FP32 __dp4a tie-recompute (0 topk mismatch!),
 * deterministic lowest-LOGICAL-lb tie-break, ascending logical bitonic sort, then logical->physical translation.
 */
template <int B>
__global__ void bd_idx_finalize_kernel(
    const uint16_t * __restrict__ iq_batch,
    const int8_t * __restrict__ pooled_k_q,
    const float * __restrict__ pooled_k_s,
    const float * __restrict__ scores_batch,
    const qw_batch_step_desc * __restrict__ d_desc,
    int max_blocks,
    uint32_t * __restrict__ idx_hist_batch,
    const uint32_t * __restrict__ idx_meta,
    const int32_t * __restrict__ idx_eq_blk,
    const uint32_t * __restrict__ idx_eq_key,
    int32_t * __restrict__ topk_out_batch
) {
    int b_seq = blockIdx.x;
    int pos = d_desc->pos[b_seq];
    int num_complete = (pos + 1) >> 2;
    const int32_t *bt = d_desc->blk_table[b_seq];
    int tid = threadIdx.x; /* 0..255 */
    int32_t *topk_out = topk_out_batch + (size_t)b_seq * (size_t)QW_QSA_TOPK_LEN;

    if (num_complete <= QW_QSA_BUDGET_BLOCKS) {
        for (int s = tid; s < 2048; s += 256) {
            int lb = s >> 2;
            if (lb < num_complete) {
                int pb = (bt != NULL) ? bt[lb] : lb;
                topk_out[s] = pb * 4 + (s & 3);
            } else {
                topk_out[s] = -1;
            }
        }
        if (tid < 3) {
            int tp = num_complete * 4 + tid;
            if (tp <= pos) {
                int pb = (bt != NULL) ? bt[num_complete] : num_complete;
                topk_out[2048 + tid] = pb * 4 + tid;
            } else {
                topk_out[2048 + tid] = -1;
            }
        }
        return;
    }

    __shared__ uint32_t s_hist[16];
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

    uint32_t *hist_b = idx_hist_batch + (size_t)b_seq * 2048u;
    uint32_t win_bin = bd_find_win_bin_2048(hist_b, tid, s_wsum, &s_win);
    for (int i = tid; i < 2048; i += 256) hist_b[i] = 0u;

    const uint32_t eq_cap_b = (uint32_t)(BD_QIDX_EQ_CAP / B);
    const uint16_t *scores_u16 = (const uint16_t *)(scores_batch + (size_t)b_seq * (size_t)max_blocks);
    const int32_t *eq_blk = idx_eq_blk + (size_t)b_seq * (size_t)eq_cap_b;
    const uint32_t *eq_key = idx_eq_key + (size_t)b_seq * (size_t)eq_cap_b;

    uint32_t strict_cnt = idx_meta[b_seq];
    if (strict_cnt > (uint32_t)QW_QSA_BUDGET_BLOCKS) strict_cnt = (uint32_t)QW_QSA_BUDGET_BLOCKS;
    uint32_t rem_cnt = (uint32_t)QW_QSA_BUDGET_BLOCKS - strict_cnt;
    uint32_t eq_cnt = idx_meta[4 + b_seq];

    for (uint32_t i = (uint32_t)tid; i < strict_cnt; i += 256u) {
        s_blocks[i] = topk_out[i];
    }

    int use_eq_buf = (eq_cnt <= eq_cap_b);
    if (tid < 16) s_hist[tid] = 0u;
    if (tid == 0) {
        s_wr = (int)strict_cnt;
    }
    __syncthreads();

    if (rem_cnt > 0u) {
        if (use_eq_buf) {
            for (uint32_t i = (uint32_t)tid; i < eq_cnt; i += 256u) {
                atomicAdd(&s_hist[eq_key[i] & 0xFu], 1u);
            }
        } else {
            for (int b = tid; b < num_complete; b += 256) {
                uint32_t u = (uint32_t)scores_u16[b];
                if ((u >> 4) == win_bin) atomicAdd(&s_hist[u & 0xFu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int acc = 0, rem = (int)rem_cnt;
            uint32_t chosen = 0u;
            for (int bin = 15; bin >= 0; bin--) {
                int c = (int)s_hist[bin];
                if (acc + c >= rem) { chosen = (uint32_t)bin; break; }
                acc += c;
            }
            s_thresh_u16 = (win_bin << 4) | chosen;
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
                if ((u >> 4) == win_bin && u > thresh_u16) {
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
                    const uint16_t *iq = iq_batch + (size_t)b_seq * 512u;
                    if (warp < 4) {
                        int h = warp;
                        uint2 qv = ((const uint2 *)(iq + (size_t)h * 128u))[lane];
                        float f0 = bd_bf16_lo(qv.x), f1 = bd_bf16_hi(qv.x);
                        float f2 = bd_bf16_lo(qv.y), f3 = bd_bf16_hi(qv.y);
                        float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
                        amax = warp_max_f32(amax);
                        amax = __shfl_sync(0xFFFFFFFFu, amax, 0);
                        int ok = (amax >= 1e-35f && isfinite(amax));
                        float inv = ok ? (127.0f / amax) : 0.0f;
                        uint32_t c0 = (uint32_t)(uint8_t)bd_quant_i8_scalar(f0, inv);
                        uint32_t c1 = (uint32_t)(uint8_t)bd_quant_i8_scalar(f1, inv);
                        uint32_t c2 = (uint32_t)(uint8_t)bd_quant_i8_scalar(f2, inv);
                        uint32_t c3 = (uint32_t)(uint8_t)bd_quant_i8_scalar(f3, inv);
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
                        int lb = s_cand[idx];
                        int pb = (bt != NULL) ? bt[lb] : lb;
                        int4 kv = ((const int4 *)(pooled_k_q + (size_t)pb * 128u))[qlane];
                        float ks = (qlane == 0) ? pooled_k_s[pb] : 0.0f;
                        float sc = bd_eval_idx_dp4a(kv, ks, rq0, rq1, rq2, rq3, qs0, qs1, qs2, qs3, qmask);
                        if (qlane == 0) {
                            uint32_t fkey = bd_nonneg_f32_to_key(sc);
                            s_tie_key[idx] = ((uint64_t)fkey << 32) | (uint64_t)(0x7FFFFFFFu - (uint32_t)lb);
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

    /* Bitonic sort ascending on LOGICAL block IDs (guarantees 0-ULP identical reduction order vs B=1!). */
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

    /* Translate logical block IDs -> physical block IDs in-place in smem, then emit physical token IDs. */
    if (bt != NULL) {
        for (int i = tid; i < QW_QSA_BUDGET_BLOCKS; i += 256) {
            s_blocks[i] = bt[s_blocks[i]];
        }
        __syncthreads();
    }
    for (int s = tid; s < 2048; s += 256) {
        topk_out[s] = s_blocks[s >> 2] * 4 + (s & 3);
    }
    if (tid < 3) {
        int tp = num_complete * 4 + tid;
        if (tp <= pos) {
            int pb = (bt != NULL) ? bt[num_complete] : num_complete;
            topk_out[2048 + tid] = pb * 4 + tid;
        } else {
            topk_out[2048 + tid] = -1;
        }
    }
}

/* ======================= 6. BATCHED MULTI-SEQ MoE ======================= */

template <int B>
__global__ void bd_moe_router_shared_gate_up_i8_kernel(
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
        bd_dot16_i8_bf16ldg_pair<B>(w0, w1, cur, 2048, tid, a0, a1);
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
        bd_dot16_i8_bf16ldg_pair<B>(wg, wu, cur, 2048, tid, ga, ua);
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
        bd_dot16_i8_bf16ldg_single<B>(wr, cur, 2048, tid, acc);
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

__device__ __forceinline__ int32_t bd_warp_router_topk_all8(
    const uint16_t * __restrict__ router_logits,
    int lane,
    int write_out,
    int32_t * __restrict__ top_idx_out,
    uint16_t * __restrict__ top_w_out
) {
    uint4 lv = ((const uint4 *)router_logits)[lane];
    float raw[8] = {
        bd_bf16_lo(lv.x), bd_bf16_hi(lv.x),
        bd_bf16_lo(lv.y), bd_bf16_hi(lv.y),
        bd_bf16_lo(lv.z), bd_bf16_hi(lv.z),
        bd_bf16_lo(lv.w), bd_bf16_hi(lv.w)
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
        if (k == lane) { my_top_v = win_v; my_top_i = win_i; }
        int local_j = win_i - base;
        if (local_j >= 0 && local_j < 8) used |= (1u << local_j);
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

template <int B>
__global__ void bd_moe_topk_gate_up_nvfp4_dedup_kernel(
    const uint16_t * __restrict__ X,
    const uint16_t * __restrict__ router_logits_all,
    const uint8_t * __restrict__ gu_qdata,
    const uint8_t * __restrict__ gu_scales,
    const float * __restrict__ gu_tscale,
    int32_t * __restrict__ top_idx_all,
    uint16_t * __restrict__ top_w_all,
    uint16_t * __restrict__ exp_act_all
) {
    /* Zero-pad transposed uint4 s_x[B][4][64] = B * 4 KB (20% less smem -> 5 CTAs/SM at B=4, 0 LDS.128 bank conflicts!) */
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
    int warp_id = tid >> 5;
    int lane = tid & 31;

    s_mem.exp_info[tid] = 0u;
    __syncthreads();

    if (warp_id < B) {
        int write_out = (blockIdx.x == 0 && blockIdx.y == 0);
        int32_t my_e = bd_warp_router_topk_all8(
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

    int k = s_k;
    float gu_ts_e = gu_tscale[e];
    int chunk = tid >> 2; /* 0..63 */
    int seg = tid & 3;    /* 0..3 */

    for (int t = 0; t < k; t++) {
        int b = s_tok_list[t];
        uint4 xv = ((const uint4 *)(X + (size_t)b * 2048u))[tid];
        float xf[8] = {
            bd_bf16_lo(xv.x), bd_bf16_hi(xv.x),
            bd_bf16_lo(xv.y), bd_bf16_hi(xv.y),
            bd_bf16_lo(xv.z), bd_bf16_hi(xv.z),
            bd_bf16_lo(xv.w), bd_bf16_hi(xv.w)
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

    const size_t exp_q_stride = 1024u * 1024u;
    const size_t exp_s_stride = 1024u * 128u;
    int p0 = lane;
    int p1 = lane + 32;

    if (k == 1) {
        /* Fast interleaved gate+up path for unique (non-overlapping) experts (~85% of CTAs at B=4!).
         * Reads s_mem.x directly from bank-conflict-free smem to stay <= 50 regs (5 CTAs/SM at B=4!). */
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
            bd_decode_fp4x16_h2(gq0.x, gq0.y, w0, w1, w2, w3, w4, w5, w6, w7);
            float g_acc = bd_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[0][0][p0], s_mem.x[0][1][p0])
                        * (bd_fp8_e4m3_fast((uint8_t)(gs0_p & 0xFFu)) * ts);
            bd_decode_fp4x16_h2(gq0.z, gq0.w, w0, w1, w2, w3, w4, w5, w6, w7);
            g_acc = fmaf(bd_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[0][2][p0], s_mem.x[0][3][p0]),
                         bd_fp8_e4m3_fast((uint8_t)(gs0_p >> 8)) * ts, g_acc);

            bd_decode_fp4x16_h2(uq0.x, uq0.y, w0, w1, w2, w3, w4, w5, w6, w7);
            float u_acc = bd_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[0][0][p0], s_mem.x[0][1][p0])
                        * (bd_fp8_e4m3_fast((uint8_t)(us0_p & 0xFFu)) * ts);
            bd_decode_fp4x16_h2(uq0.z, uq0.w, w0, w1, w2, w3, w4, w5, w6, w7);
            u_acc = fmaf(bd_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[0][2][p0], s_mem.x[0][3][p0]),
                         bd_fp8_e4m3_fast((uint8_t)(us0_p >> 8)) * ts, u_acc);

            bd_decode_fp4x16_h2(gq1.x, gq1.y, w0, w1, w2, w3, w4, w5, w6, w7);
            g_acc = fmaf(bd_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[0][0][p1], s_mem.x[0][1][p1]),
                         bd_fp8_e4m3_fast((uint8_t)(gs1_p & 0xFFu)) * ts, g_acc);
            bd_decode_fp4x16_h2(gq1.z, gq1.w, w0, w1, w2, w3, w4, w5, w6, w7);
            g_acc = fmaf(bd_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[0][2][p1], s_mem.x[0][3][p1]),
                         bd_fp8_e4m3_fast((uint8_t)(gs1_p >> 8)) * ts, g_acc);

            bd_decode_fp4x16_h2(uq1.x, uq1.y, w0, w1, w2, w3, w4, w5, w6, w7);
            u_acc = fmaf(bd_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[0][0][p1], s_mem.x[0][1][p1]),
                         bd_fp8_e4m3_fast((uint8_t)(us1_p & 0xFFu)) * ts, u_acc);
            bd_decode_fp4x16_h2(uq1.z, uq1.w, w0, w1, w2, w3, w4, w5, w6, w7);
            u_acc = fmaf(bd_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[0][2][p1], s_mem.x[0][3][p1]),
                         bd_fp8_e4m3_fast((uint8_t)(us1_p >> 8)) * ts, u_acc);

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

        bd_decode_fp4x16_h2(gq0.x, gq0.y, w0, w1, w2, w3, w4, w5, w6, w7);
        float sf = bd_fp8_e4m3_fast((uint8_t)(gs0_p & 0xFFu));
        #pragma unroll
        for (int t = 0; t < B; t++) {
            if (t < k) acc[t] = bd_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[t][0][p0], s_mem.x[t][1][p0]) * (sf * s_ts[t]);
        }
        bd_decode_fp4x16_h2(gq0.z, gq0.w, w0, w1, w2, w3, w4, w5, w6, w7);
        sf = bd_fp8_e4m3_fast((uint8_t)(gs0_p >> 8));
        #pragma unroll
        for (int t = 0; t < B; t++) {
            if (t < k) acc[t] = fmaf(bd_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[t][2][p0], s_mem.x[t][3][p0]), sf * s_ts[t], acc[t]);
        }
        bd_decode_fp4x16_h2(gq1.x, gq1.y, w0, w1, w2, w3, w4, w5, w6, w7);
        sf = bd_fp8_e4m3_fast((uint8_t)(gs1_p & 0xFFu));
        #pragma unroll
        for (int t = 0; t < B; t++) {
            if (t < k) acc[t] = fmaf(bd_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[t][0][p1], s_mem.x[t][1][p1]), sf * s_ts[t], acc[t]);
        }
        bd_decode_fp4x16_h2(gq1.z, gq1.w, w0, w1, w2, w3, w4, w5, w6, w7);
        sf = bd_fp8_e4m3_fast((uint8_t)(gs1_p >> 8));
        #pragma unroll
        for (int t = 0; t < B; t++) {
            if (t < k) {
                acc[t] = fmaf(bd_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[t][2][p1], s_mem.x[t][3][p1]), sf * s_ts[t], acc[t]);
                float gt = warp_sum_f32(acc[t]);
                if (lane == 0) s_gsilu[warp_id][t] = f32_silu(gt);
            }
        }

        bd_decode_fp4x16_h2(uq0.x, uq0.y, w0, w1, w2, w3, w4, w5, w6, w7);
        sf = bd_fp8_e4m3_fast((uint8_t)(us0_p & 0xFFu));
        #pragma unroll
        for (int t = 0; t < B; t++) {
            if (t < k) acc[t] = bd_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[t][0][p0], s_mem.x[t][1][p0]) * (sf * s_ts[t]);
        }
        bd_decode_fp4x16_h2(uq0.z, uq0.w, w0, w1, w2, w3, w4, w5, w6, w7);
        sf = bd_fp8_e4m3_fast((uint8_t)(us0_p >> 8));
        #pragma unroll
        for (int t = 0; t < B; t++) {
            if (t < k) acc[t] = fmaf(bd_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[t][2][p0], s_mem.x[t][3][p0]), sf * s_ts[t], acc[t]);
        }
        bd_decode_fp4x16_h2(uq1.x, uq1.y, w0, w1, w2, w3, w4, w5, w6, w7);
        sf = bd_fp8_e4m3_fast((uint8_t)(us1_p & 0xFFu));
        #pragma unroll
        for (int t = 0; t < B; t++) {
            if (t < k) acc[t] = fmaf(bd_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[t][0][p1], s_mem.x[t][1][p1]), sf * s_ts[t], acc[t]);
        }
        bd_decode_fp4x16_h2(uq1.z, uq1.w, w0, w1, w2, w3, w4, w5, w6, w7);
        sf = bd_fp8_e4m3_fast((uint8_t)(us1_p >> 8));
        #pragma unroll
        for (int t = 0; t < B; t++) {
            if (t < k) {
                acc[t] = fmaf(bd_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, s_mem.x[t][2][p1], s_mem.x[t][3][p1]), sf * s_ts[t], acc[t]);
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

__device__ __forceinline__ int32_t bd_warp_router_topk(
    const uint16_t * __restrict__ router_logits,
    int lane,
    int n_iters,
    int write_out,
    int32_t * __restrict__ top_idx_out,
    uint16_t * __restrict__ top_w_out
) {
    uint4 lv = ((const uint4 *)router_logits)[lane];
    float raw[8] = {
        bd_bf16_lo(lv.x), bd_bf16_hi(lv.x),
        bd_bf16_lo(lv.y), bd_bf16_hi(lv.y),
        bd_bf16_lo(lv.z), bd_bf16_hi(lv.z),
        bd_bf16_lo(lv.w), bd_bf16_hi(lv.w)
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
        if (k == 0) { top0_v = win_v; top0_i = win_i; }
        if (k == lane) { my_top_v = win_v; my_top_i = win_i; }
        last_i = win_i;
        int local_j = win_i - base;
        if (local_j >= 0 && local_j < 8) used |= (1u << local_j);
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

__global__ void bd_moe_topk_gate_up_nvfp4_kernel(
    const uint16_t * __restrict__ X,
    const uint16_t * __restrict__ router_logits_all,
    const uint8_t * __restrict__ gu_qdata,
    const uint8_t * __restrict__ gu_scales,
    const float * __restrict__ gu_tscale,
    int32_t * __restrict__ top_idx_all,
    uint16_t * __restrict__ top_w_all,
    uint16_t * __restrict__ exp_act_all
) {
    __shared__ __align__(16) __half2 s_x[64][20];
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
        bd_bf16_lo(xv0.x), bd_bf16_hi(xv0.x), bd_bf16_lo(xv0.y), bd_bf16_hi(xv0.y),
        bd_bf16_lo(xv0.z), bd_bf16_hi(xv0.z), bd_bf16_lo(xv0.w), bd_bf16_hi(xv0.w)
    };
    float xf1[8] = {
        bd_bf16_lo(xv1.x), bd_bf16_hi(xv1.x), bd_bf16_lo(xv1.y), bd_bf16_hi(xv1.y),
        bd_bf16_lo(xv1.z), bd_bf16_hi(xv1.z), bd_bf16_lo(xv1.w), bd_bf16_hi(xv1.w)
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
        int32_t chosen = bd_warp_router_topk(
            router_logits, lane, n_iters, write_out, top_idx_out, top_w_out);
        if (lane == 0) s_exp_id = chosen;
    }
    __syncthreads();

    float inv = s_x_inv;
    int chunk = tid >> 1;
    int half_off = (tid & 1) << 3;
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

        float g_acc = bd_dot16_nvfp4_prmt_h2_a16(gq0.x, gq0.y, xh0) * (bd_fp8_e4m3_fast((uint8_t)(gs0_p & 0xFFu)) * ts);
        g_acc = fmaf(bd_dot16_nvfp4_prmt_h2_a16(gq0.z, gq0.w, xh0 + 8), bd_fp8_e4m3_fast((uint8_t)(gs0_p >> 8)) * ts, g_acc);
        float u_acc = bd_dot16_nvfp4_prmt_h2_a16(uq0.x, uq0.y, xh0) * (bd_fp8_e4m3_fast((uint8_t)(us0_p & 0xFFu)) * ts);
        u_acc = fmaf(bd_dot16_nvfp4_prmt_h2_a16(uq0.z, uq0.w, xh0 + 8), bd_fp8_e4m3_fast((uint8_t)(us0_p >> 8)) * ts, u_acc);

        g_acc = fmaf(bd_dot16_nvfp4_prmt_h2_a16(gq1.x, gq1.y, xh1),     bd_fp8_e4m3_fast((uint8_t)(gs1_p & 0xFFu)) * ts, g_acc);
        g_acc = fmaf(bd_dot16_nvfp4_prmt_h2_a16(gq1.z, gq1.w, xh1 + 8), bd_fp8_e4m3_fast((uint8_t)(gs1_p >> 8)) * ts, g_acc);
        u_acc = fmaf(bd_dot16_nvfp4_prmt_h2_a16(uq1.x, uq1.y, xh1),     bd_fp8_e4m3_fast((uint8_t)(us1_p & 0xFFu)) * ts, u_acc);
        u_acc = fmaf(bd_dot16_nvfp4_prmt_h2_a16(uq1.z, uq1.w, xh1 + 8), bd_fp8_e4m3_fast((uint8_t)(us1_p >> 8)) * ts, u_acc);

        g_acc = warp_sum_f32(g_acc);
        u_acc = warp_sum_f32(u_acc);
        if (lane == 0) {
            exp_act[(size_t)slot * 512u + (size_t)row] = qw_f32_to_bf16(f32_silu(g_acc) * u_acc);
        }
    }
}

template <int FUSE_SCATTER>
__global__ void bd_moe_down_shared_i8_combine_kernel(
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
    __shared__ __align__(16) __half2 s_ea[8][16][20];
    __shared__ __align__(16) float s_sh[32][20];
    __shared__ int32_t s_e[8];
    __shared__ float s_w[8];
    __shared__ float s_ts[8];
    __shared__ float s_sh_sig;
    __shared__ float s_inj[4];

    int tid = threadIdx.x; /* 0..63 */
    int warp_id = tid >> 5;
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
            bd_bf16_lo(va.x), bd_bf16_hi(va.x), bd_bf16_lo(va.y), bd_bf16_hi(va.y),
            bd_bf16_lo(va.z), bd_bf16_hi(va.z), bd_bf16_lo(va.w), bd_bf16_hi(va.w)
        };
        float fb[8] = {
            bd_bf16_lo(vb.x), bd_bf16_hi(vb.x), bd_bf16_lo(vb.y), bd_bf16_hi(vb.y),
            bd_bf16_lo(vb.z), bd_bf16_hi(vb.z), bd_bf16_lo(vb.w), bd_bf16_hi(vb.w)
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
        s_sh[g_s][off_s + 0] = bd_bf16_lo(v.x); s_sh[g_s][off_s + 1] = bd_bf16_hi(v.x);
        s_sh[g_s][off_s + 2] = bd_bf16_lo(v.y); s_sh[g_s][off_s + 3] = bd_bf16_hi(v.y);
        s_sh[g_s][off_s + 4] = bd_bf16_lo(v.z); s_sh[g_s][off_s + 5] = bd_bf16_hi(v.z);
        s_sh[g_s][off_s + 6] = bd_bf16_lo(v.w); s_sh[g_s][off_s + 7] = bd_bf16_hi(v.w);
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

        float s0a = bd_fp8_e4m3_fast((uint8_t)(sc2_0 & 0xFFu)) * s_ts[slot];
        float s0b = bd_fp8_e4m3_fast((uint8_t)(sc2_0 >> 8)) * s_ts[slot];
        const __half2 *xh0 = s_ea[slot][hl];
        float part0 = bd_dot16_nvfp4_prmt_h2_a16(q4_0.x, q4_0.y, xh0) * s0a
                    + bd_dot16_nvfp4_prmt_h2_a16(q4_0.z, q4_0.w, xh0 + 8) * s0b;

        float s1a = bd_fp8_e4m3_fast((uint8_t)(sc2_1 & 0xFFu)) * s_ts[slot + 1];
        float s1b = bd_fp8_e4m3_fast((uint8_t)(sc2_1 >> 8)) * s_ts[slot + 1];
        const __half2 *xh1 = s_ea[slot + 1][hl];
        float part1 = bd_dot16_nvfp4_prmt_h2_a16(q4_1.x, q4_1.y, xh1) * s1a
                    + bd_dot16_nvfp4_prmt_h2_a16(q4_1.z, q4_1.w, xh1 + 8) * s1b;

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
    float sh_part = bd_dot16_i8_smem(sq0, s_sh[hl])
                  + bd_dot16_i8_smem(sq1, s_sh[hl + 16]);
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

__device__ __forceinline__ void bd_moe_down_apply_expert_w32(
    uint2 q2, uint8_t sc_code, uint32_t info,
    const uint4 * __restrict__ s_ea,
    const float * __restrict__ s_ts,
    uint16_t * __restrict__ s_eb_row,
    int lane
) {
    __half2 w0, w1, w2, w3, w4, w5, w6, w7;
    bd_decode_fp4x16_h2(q2.x, q2.y, w0, w1, w2, w3, w4, w5, w6, w7);
    float s_f = bd_fp8_e4m3_fast(sc_code);
    float s_f1 = __shfl_down_sync(0xFFFFFFFFu, s_f, 1);
    uint32_t m = info & 0xFFu;
    while (m) {
        int b = __ffs(m) - 1;
        m &= m - 1u;
        int slot = (int)((info >> (8 + 3 * b)) & 7u);
        int bs = b * 8 + slot;
        float d0 = bd_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7,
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
 * Wave 2: 32-lane-per-row + 4x-expert-ILP dedup NVFP4 down_proj + single-read INT8 shared_down (B=2..4):
 *   - 25 active warps/SM (800 threads/SM) across ALL B=2..4 (2x occupancy vs 16-lane!).
 *   - 4x expert ILP (4 uint2 + 4 uint8_t loads in flight per warp = 100 expert rows/SM!).
 *   - Single uint4 shared_down_q load per lane, 0 bank conflicts on s_ea[B*8][2][32] & s_sh[B][2][32], 0-ULP exact!
 */
template <int B, int BLOCK_THREADS, int FUSE_SCATTER>
__global__ void bd_moe_down_shared_i8_combine_dedup_kernel(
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
    uint4 *s_ea = s_dyn;                 /* [B*8][2][32] uint4 = B * 8 KB */
    uint4 *s_sh = s_dyn + (B * 8 * 64);  /* [B][2][32] uint4 = B * 1 KB */

    __shared__ uint32_t s_exp_info[256];
    __shared__ int32_t s_u_exp[B * 8];
    __shared__ uint32_t s_u_info[B * 8];
    __shared__ int s_num_u;
    __shared__ float s_w[B * 8];
    __shared__ float s_ts[B * 8];
    __shared__ float s_sh_sig[B];
    __shared__ float s_inj[B][4];
    __shared__ uint16_t s_eb[NUM_WARPS][B * 8];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    for (int i = tid; i < 256; i += BLOCK_THREADS) {
        s_exp_info[i] = 0u;
    }
    __syncthreads();

    if (tid < B * 8) {
        int b = tid >> 3;
        int slot = tid & 7;
        int32_t e = top_idx_all[tid];
        atomicOr(&s_exp_info[e], (1u << b) | ((uint32_t)slot << (8 + 3 * b)));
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
            uint32_t info = s_exp_info[e];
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

    int g_a = lane >> 1;      /* 0..15 */
    int g_b = g_a + 16;       /* 16..31 */
    int half_off = (lane & 1) * 32;
    for (int bs = warp_id; bs < B * 8; bs += NUM_WARPS) {
        const uint4 *ea_slot = ((const uint4 *)exp_act_all) + (size_t)bs * 64u;
        uint4 va = ea_slot[lane];
        uint4 vb = ea_slot[lane + 32];
        float fa[8] = {
            bd_bf16_lo(va.x), bd_bf16_hi(va.x), bd_bf16_lo(va.y), bd_bf16_hi(va.y),
            bd_bf16_lo(va.z), bd_bf16_hi(va.z), bd_bf16_lo(va.w), bd_bf16_hi(va.w)
        };
        float fb[8] = {
            bd_bf16_lo(vb.x), bd_bf16_hi(vb.x), bd_bf16_lo(vb.y), bd_bf16_hi(vb.y),
            bd_bf16_lo(vb.z), bd_bf16_hi(vb.z), bd_bf16_lo(vb.w), bd_bf16_hi(vb.w)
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

    for (int idx = tid; idx < B * 64; idx += BLOCK_THREADS) {
        int b = idx >> 6;
        int j = idx & 63;
        int g = j >> 1;
        int h = j & 1;
        s_sh[b * 64 + h * 32 + g] = ((const uint4 *)(sh_act_all + (size_t)b * 512u))[j];
    }
    __syncthreads();

    int r_start = (blockIdx.x * 2048) / gridDim.x;
    int r_end = ((blockIdx.x + 1) * 2048) / gridDim.x;
    int row = r_start + warp_id;
    if (row >= r_end) return;

    int num_u = s_num_u;
    uint16_t *eb_row = s_eb[warp_id];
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

        bd_moe_down_apply_expert_w32(q0, s0, s_u_info[u],     s_ea, s_ts, eb_row, lane);
        bd_moe_down_apply_expert_w32(q1, s1, s_u_info[u + 1], s_ea, s_ts, eb_row, lane);
        bd_moe_down_apply_expert_w32(q2, s2, s_u_info[u + 2], s_ea, s_ts, eb_row, lane);
        bd_moe_down_apply_expert_w32(q3, s3, s_u_info[u + 3], s_ea, s_ts, eb_row, lane);
    }
    for (; u < num_u; u++) {
        int e0 = s_u_exp[u];
        uint2 q0 = __ldcs(((const uint2 *)(dn_qdata + (size_t)e0 * (2048u * 256u) + (size_t)row * 256u)) + lane);
        uint8_t s0 = __ldcs((dn_scales + (size_t)e0 * (2048u * 32u) + (size_t)row * 32u) + lane);
        bd_moe_down_apply_expert_w32(q0, s0, s_u_info[u], s_ea, s_ts, eb_row, lane);
    }

    uint4 sq = __ldcs(((const uint4 *)(shared_down_q + (size_t)row * 512u)) + lane);
    float sh_part[B];
    bd_dot16_i8_s_sh_w32<B>(sq, s_sh, lane, sh_part);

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

/* ======================= 7. PAGED-KV HELPER KERNELS ======================= */

__global__ void bd_kv_paged_set_vram_slots_kernel(
    int32_t *const * __restrict__ d_vram_slot_ptrs,
    const int32_t * __restrict__ d_phys_blks,
    const int32_t * __restrict__ d_new_slots,
    const int32_t * __restrict__ d_evict_blks,
    int n_ops,
    int num_layers
) {
    int l = blockIdx.x;
    if (l >= num_layers) return;
    int32_t *vs = d_vram_slot_ptrs[l];
    if (!vs) return;

    /* Phase 1: evict old physical blocks -> -1. */
    if (d_evict_blks != NULL) {
        for (int i = threadIdx.x; i < n_ops; i += blockDim.x) {
            int32_t ev = d_evict_blks[i];
            if (ev >= 0) vs[ev] = -1;
        }
    }
    __syncthreads();

    /* Phase 2: assign new hot slots (or -1 if d_new_slots == NULL). */
    if (d_phys_blks != NULL) {
        for (int i = threadIdx.x; i < n_ops; i += blockDim.x) {
            int32_t pb = d_phys_blks[i];
            if (pb >= 0) {
                vs[pb] = (d_new_slots != NULL) ? d_new_slots[i] : -1;
            }
        }
    }
}

__global__ void bd_kv_paged_gather_pooled_kernel(
    const int8_t * __restrict__ pooled_k_q,
    const float * __restrict__ pooled_k_s,
    const int32_t * __restrict__ d_blk_table,
    int start_lb,
    int n_blocks,
    int8_t * __restrict__ out_q,
    float * __restrict__ out_s
) {
    int bi = blockIdx.x * 32 + (threadIdx.x >> 3); /* 32 blocks per 256-thread CTA (8 threads/blk = 128B) */
    int lane8 = threadIdx.x & 7;
    if (bi >= n_blocks) return;
    int32_t pb = d_blk_table[start_lb + bi];
    if (pb < 0) return;
    ((uint4 *)(out_q + (size_t)bi * 128u))[lane8] = ((const uint4 *)(pooled_k_q + (size_t)pb * 128u))[lane8];
    if (lane8 == 0) out_s[bi] = pooled_k_s[pb];
}

__global__ void bd_kv_paged_scatter_pooled_kernel(
    const int8_t * __restrict__ in_q,
    const float * __restrict__ in_s,
    const int32_t * __restrict__ d_blk_table,
    int start_lb,
    int n_blocks,
    int8_t * __restrict__ pooled_k_q,
    float * __restrict__ pooled_k_s
) {
    int bi = blockIdx.x * 32 + (threadIdx.x >> 3);
    int lane8 = threadIdx.x & 7;
    if (bi >= n_blocks) return;
    int32_t pb = d_blk_table[start_lb + bi];
    if (pb < 0) return;
    ((uint4 *)(pooled_k_q + (size_t)pb * 128u))[lane8] = ((const uint4 *)(in_q + (size_t)bi * 128u))[lane8];
    if (lane8 == 0) pooled_k_s[pb] = in_s[bi];
}

__global__ void bd_kv_paged_gather_vram_kernel(
    const qw_kv_block_i8 * __restrict__ vram_kv,
    const int32_t * __restrict__ vram_slot,
    const int32_t * __restrict__ d_blk_table,
    int start_lb,
    int n_blocks,
    qw_kv_block_i8 * __restrict__ out_kv
) {
    int bi = blockIdx.x;
    if (bi >= n_blocks) return;
    int32_t pb = d_blk_table[start_lb + bi];
    if (pb < 0) return;
    int32_t sl = vram_slot[pb];
    if (sl < 0) return;
    const uint4 *src = (const uint4 *)(vram_kv + (size_t)sl);
    uint4 *dst = (uint4 *)(out_kv + (size_t)bi);
    for (int i = threadIdx.x; i < (int)(sizeof(qw_kv_block_i8) / sizeof(uint4)); i += blockDim.x) {
        dst[i] = src[i];
    }
}

__global__ void bd_kv_paged_scatter_vram_kernel(
    const qw_kv_block_i8 * __restrict__ in_kv,
    const int32_t * __restrict__ vram_slot,
    const int32_t * __restrict__ d_blk_table,
    int start_lb,
    int n_blocks,
    qw_kv_block_i8 * __restrict__ vram_kv
) {
    int bi = blockIdx.x;
    if (bi >= n_blocks) return;
    int32_t pb = d_blk_table[start_lb + bi];
    if (pb < 0) return;
    int32_t sl = vram_slot[pb];
    if (sl < 0) return;
    const uint4 *src = (const uint4 *)(in_kv + (size_t)bi);
    uint4 *dst = (uint4 *)(vram_kv + (size_t)sl);
    for (int i = threadIdx.x; i < (int)(sizeof(qw_kv_block_i8) / sizeof(uint4)); i += blockDim.x) {
        dst[i] = src[i];
    }
}

/* ======================= C EXPORTS ======================= */

extern "C" cudaError_t qw_batch_embed_repeat_hc(
    const uint16_t *embed_batch, uint16_t *res_hc_out, int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_BATCH_MAX) return cudaErrorInvalidValue;
    dim3 grid(1, B);
    bd_embed_repeat_hc_kernel<<<grid, 256, 0, stream>>>(embed_batch, res_hc_out, B);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_gather_res_hc(
    uint16_t *const src_slots[QW_BATCH_MAX], const qw_batch_step_desc *d_desc,
    uint16_t *dst_batch, int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_BATCH_MAX || !src_slots || !d_desc || !dst_batch) return cudaErrorInvalidValue;
    bd_ptr4_u16 ps;
    for (int i = 0; i < QW_BATCH_MAX; i++) ps.p[i] = src_slots[i];
    dim3 grid(4, B);
    bd_gather_res_hc_kernel<<<grid, 256, 0, stream>>>(ps, d_desc, dst_batch, B);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_scatter_res_hc(
    const uint16_t *src_batch, uint16_t *const dst_slots[QW_BATCH_MAX],
    const qw_batch_step_desc *d_desc, int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_BATCH_MAX || !src_batch || !dst_slots || !d_desc) return cudaErrorInvalidValue;
    bd_ptr4_u16 ps;
    for (int i = 0; i < QW_BATCH_MAX; i++) ps.p[i] = dst_slots[i];
    dim3 grid(4, B);
    bd_scatter_res_hc_kernel<<<grid, 256, 0, stream>>>(src_batch, ps, d_desc, B);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_scatter_final_hidden(
    const uint16_t *src_batch, uint16_t *const dst_slots[QW_BATCH_MAX],
    const qw_batch_step_desc *d_desc, int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_BATCH_MAX || !src_batch || !dst_slots || !d_desc) return cudaErrorInvalidValue;
    bd_ptr4_u16 ps;
    for (int i = 0; i < QW_BATCH_MAX; i++) ps.p[i] = dst_slots[i];
    dim3 grid(1, B);
    bd_scatter_final_hidden_kernel<<<grid, 256, 0, stream>>>(src_batch, ps, d_desc, B);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_hc_norm_scatter(
    uint16_t *res_hc, const uint16_t *branch, const uint16_t *inject,
    const uint16_t *hc_norm, uint16_t *xn_out,
    int B, int do_scatter, float eps, cudaStream_t stream
) {
    if (B <= 0 || B > QW_BATCH_MAX) return cudaErrorInvalidValue;
    dim3 grid(4, B);
    if (do_scatter) {
        bd_hc_norm_scatter_kernel<1><<<grid, 256, 0, stream>>>(res_hc, branch, inject, hc_norm, xn_out, eps);
    } else {
        bd_hc_norm_scatter_kernel<0><<<grid, 256, 0, stream>>>(res_hc, NULL, NULL, hc_norm, xn_out, eps);
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_hc_mix_from_xn_i8(
    const uint16_t *xn,
    const int8_t *mix_down_q, const float *mix_down_s,
    const int8_t *mix_up_q, const float *mix_up_s,
    const int8_t *block_inject_q, const float *block_inject_s,
    uint16_t *mixed_out, uint16_t *inject_out, uint16_t *lo_buf,
    int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_BATCH_MAX) return cudaErrorInvalidValue;
    int blocks_dn = (block_inject_q != NULL && block_inject_s != NULL && inject_out != NULL) ? 260 : 256;
    cudaError_t err;
    switch (B) {
        case 1:
            bd_hc_down_inject_i8_kernel<1><<<blocks_dn, 256, 0, stream>>>(xn, mix_down_q, mix_down_s, block_inject_q, block_inject_s, lo_buf, inject_out);
            err = cudaGetLastError(); if (err != cudaSuccess) return err;
            bd_hc_up_gate_mean_i8_kernel<1><<<1024, 64, 0, stream>>>(lo_buf, mix_up_q, mix_up_s, xn, mixed_out);
            break;
        case 2:
            bd_hc_down_inject_i8_kernel<2><<<blocks_dn, 256, 0, stream>>>(xn, mix_down_q, mix_down_s, block_inject_q, block_inject_s, lo_buf, inject_out);
            err = cudaGetLastError(); if (err != cudaSuccess) return err;
            bd_hc_up_gate_mean_i8_kernel<2><<<1024, 64, 0, stream>>>(lo_buf, mix_up_q, mix_up_s, xn, mixed_out);
            break;
        case 3:
            bd_hc_down_inject_i8_kernel<3><<<blocks_dn, 256, 0, stream>>>(xn, mix_down_q, mix_down_s, block_inject_q, block_inject_s, lo_buf, inject_out);
            err = cudaGetLastError(); if (err != cudaSuccess) return err;
            bd_hc_up_gate_mean_i8_kernel<3><<<1024, 64, 0, stream>>>(lo_buf, mix_up_q, mix_up_s, xn, mixed_out);
            break;
        case 4:
            bd_hc_down_inject_i8_kernel<4><<<blocks_dn, 256, 0, stream>>>(xn, mix_down_q, mix_down_s, block_inject_q, block_inject_s, lo_buf, inject_out);
            err = cudaGetLastError(); if (err != cudaSuccess) return err;
            bd_hc_up_gate_mean_i8_kernel<4><<<1024, 64, 0, stream>>>(lo_buf, mix_up_q, mix_up_s, xn, mixed_out);
            break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_hc_mix_i8(
    const uint16_t *res_hc, const uint16_t *hc_norm,
    const int8_t *mix_down_q, const float *mix_down_s,
    const int8_t *mix_up_q, const float *mix_up_s,
    const int8_t *block_inject_q, const float *block_inject_s,
    uint16_t *mixed_out, uint16_t *inject_out, uint16_t *xn_buf, uint16_t *lo_buf,
    int B, float eps, cudaStream_t stream
) {
    cudaError_t err = qw_batch_hc_norm_scatter((uint16_t *)res_hc, NULL, NULL, hc_norm, xn_buf, B, 0, eps, stream);
    if (err != cudaSuccess) return err;
    return qw_batch_hc_mix_from_xn_i8(
        xn_buf, mix_down_q, mix_down_s, mix_up_q, mix_up_s, block_inject_q, block_inject_s,
        mixed_out, inject_out, lo_buf, B, stream);
}

static void bd_configure_smem_carveout_once(void) {
    static int configured = 0;
    if (configured) return;
    configured = 1;
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    (void)cudaThreadExchangeStreamCaptureMode(&mode);
    cudaFuncSetAttribute(bd_gemv_i8_smem_kernel<3, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(bd_gemv_i8_smem_kernel<4, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(bd_gemv_i8_smem_kernel<3, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(bd_gemv_i8_smem_kernel<4, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(bd_gemv_multi_i8_smem_kernel<3, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(bd_gemv_multi_i8_smem_kernel<4, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(bd_gemv_multi_i8_smem_kernel<3, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(bd_gemv_multi_i8_smem_kernel<4, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(bd_moe_topk_gate_up_nvfp4_dedup_kernel<2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(bd_moe_topk_gate_up_nvfp4_dedup_kernel<3>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(bd_moe_topk_gate_up_nvfp4_dedup_kernel<4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(bd_moe_down_shared_i8_combine_dedup_kernel<2, 224, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(bd_moe_down_shared_i8_combine_dedup_kernel<3, 288, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(bd_moe_down_shared_i8_combine_dedup_kernel<4, 416, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(bd_moe_down_shared_i8_combine_dedup_kernel<2, 224, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(bd_moe_down_shared_i8_combine_dedup_kernel<3, 288, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(bd_moe_down_shared_i8_combine_dedup_kernel<4, 416, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaThreadExchangeStreamCaptureMode(&mode);
}

extern "C" cudaError_t qw_batch_gemv_i8(
    const int8_t *W_q, const float *W_s, const uint16_t *X, uint16_t *Y_bf16,
    int B, int M, int K, cudaStream_t stream
) {
    if (B <= 0 || B > QW_BATCH_MAX || M <= 0 || K <= 0 || (K & 15) != 0) return cudaErrorInvalidValue;
    if (M >= 4096 && K <= 2048 && (((uintptr_t)W_q & 15u) == 0u) && (((uintptr_t)X & 15u) == 0u)) {
        int blocks = (M + 15) / 16;
        if (M < 32768 && blocks > 328) blocks = 328;
        size_t smem = (size_t)B * (size_t)K * sizeof(uint16_t);
        if (B >= 3) bd_configure_smem_carveout_once();
        switch (B) {
            case 1: bd_gemv_i8_smem_kernel<1, 0><<<blocks, 256, smem, stream>>>(W_q, W_s, X, Y_bf16, NULL, M, K); break;
            case 2: bd_gemv_i8_smem_kernel<2, 0><<<blocks, 256, smem, stream>>>(W_q, W_s, X, Y_bf16, NULL, M, K); break;
            case 3: bd_gemv_i8_smem_kernel<3, 0><<<blocks, 256, smem, stream>>>(W_q, W_s, X, Y_bf16, NULL, M, K); break;
            case 4: bd_gemv_i8_smem_kernel<4, 0><<<blocks, 256, smem, stream>>>(W_q, W_s, X, Y_bf16, NULL, M, K); break;
            default: return cudaErrorInvalidValue;
        }
        return cudaGetLastError();
    }
    int blocks = (M + 4) / 5;
    switch (B) {
        case 1: bd_gemv_i8_l1_kernel<1, 0><<<blocks, 160, 0, stream>>>(W_q, W_s, X, Y_bf16, NULL, M, K); break;
        case 2: bd_gemv_i8_l1_kernel<2, 0><<<blocks, 160, 0, stream>>>(W_q, W_s, X, Y_bf16, NULL, M, K); break;
        case 3: bd_gemv_i8_l1_kernel<3, 0><<<blocks, 160, 0, stream>>>(W_q, W_s, X, Y_bf16, NULL, M, K); break;
        case 4: bd_gemv_i8_l1_kernel<4, 0><<<blocks, 160, 0, stream>>>(W_q, W_s, X, Y_bf16, NULL, M, K); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_gemv_i8_to_f32(
    const int8_t *W_q, const float *W_s, const uint16_t *X, float *Y_f32,
    int B, int M, int K, cudaStream_t stream
) {
    if (B <= 0 || B > QW_BATCH_MAX || M <= 0 || K <= 0 || (K & 15) != 0) return cudaErrorInvalidValue;
    if (M >= 4096 && K <= 2048 && (((uintptr_t)W_q & 15u) == 0u) && (((uintptr_t)X & 15u) == 0u)) {
        int blocks = (M + 15) / 16;
        if (M < 32768 && blocks > 328) blocks = 328;
        size_t smem = (size_t)B * (size_t)K * sizeof(uint16_t);
        if (B >= 3) bd_configure_smem_carveout_once();
        switch (B) {
            case 1: bd_gemv_i8_smem_kernel<1, 1><<<blocks, 256, smem, stream>>>(W_q, W_s, X, NULL, Y_f32, M, K); break;
            case 2: bd_gemv_i8_smem_kernel<2, 1><<<blocks, 256, smem, stream>>>(W_q, W_s, X, NULL, Y_f32, M, K); break;
            case 3: bd_gemv_i8_smem_kernel<3, 1><<<blocks, 256, smem, stream>>>(W_q, W_s, X, NULL, Y_f32, M, K); break;
            case 4: bd_gemv_i8_smem_kernel<4, 1><<<blocks, 256, smem, stream>>>(W_q, W_s, X, NULL, Y_f32, M, K); break;
            default: return cudaErrorInvalidValue;
        }
        return cudaGetLastError();
    }
    int blocks = (M + 4) / 5;
    switch (B) {
        case 1: bd_gemv_i8_l1_kernel<1, 1><<<blocks, 160, 0, stream>>>(W_q, W_s, X, NULL, Y_f32, M, K); break;
        case 2: bd_gemv_i8_l1_kernel<2, 1><<<blocks, 160, 0, stream>>>(W_q, W_s, X, NULL, Y_f32, M, K); break;
        case 3: bd_gemv_i8_l1_kernel<3, 1><<<blocks, 160, 0, stream>>>(W_q, W_s, X, NULL, Y_f32, M, K); break;
        case 4: bd_gemv_i8_l1_kernel<4, 1><<<blocks, 160, 0, stream>>>(W_q, W_s, X, NULL, Y_f32, M, K); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_gemv2_i8(
    const int8_t *W0_q, const float *W0_s, uint16_t *Y0, int M0,
    const int8_t *W1_q, const float *W1_s, uint16_t *Y1, int M1,
    const uint16_t *X, int B, int K, cudaStream_t stream
) {
    if (B <= 0 || B > QW_BATCH_MAX || K <= 0 || K > 2048 || (K & 15) != 0) return cudaErrorInvalidValue;
    int M_tot = M0 + M1;
    if (M_tot <= 0) return cudaErrorInvalidValue;
    int blocks = (M_tot + 15) / 16;
    if (M_tot < 32768 && blocks > 328) blocks = 328;
    size_t smem = (size_t)B * (size_t)K * sizeof(uint16_t);
    if (B >= 3) bd_configure_smem_carveout_once();
    switch (B) {
        case 1: bd_gemv_multi_i8_smem_kernel<1, 2><<<blocks, 256, smem, stream>>>(W0_q, W0_s, Y0, M0, W1_q, W1_s, Y1, M1, NULL, NULL, NULL, 0, NULL, NULL, NULL, 0, X, K); break;
        case 2: bd_gemv_multi_i8_smem_kernel<2, 2><<<blocks, 256, smem, stream>>>(W0_q, W0_s, Y0, M0, W1_q, W1_s, Y1, M1, NULL, NULL, NULL, 0, NULL, NULL, NULL, 0, X, K); break;
        case 3: bd_gemv_multi_i8_smem_kernel<3, 2><<<blocks, 256, smem, stream>>>(W0_q, W0_s, Y0, M0, W1_q, W1_s, Y1, M1, NULL, NULL, NULL, 0, NULL, NULL, NULL, 0, X, K); break;
        case 4: bd_gemv_multi_i8_smem_kernel<4, 2><<<blocks, 256, smem, stream>>>(W0_q, W0_s, Y0, M0, W1_q, W1_s, Y1, M1, NULL, NULL, NULL, 0, NULL, NULL, NULL, 0, X, K); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_gemv4_i8(
    const int8_t *W0_q, const float *W0_s, uint16_t *Y0, int M0,
    const int8_t *W1_q, const float *W1_s, uint16_t *Y1, int M1,
    const int8_t *W2_q, const float *W2_s, uint16_t *Y2, int M2,
    const int8_t *W3_q, const float *W3_s, uint16_t *Y3, int M3,
    const uint16_t *X, int B, int K, cudaStream_t stream
) {
    if (B <= 0 || B > QW_BATCH_MAX || K <= 0 || K > 2048 || (K & 15) != 0) return cudaErrorInvalidValue;
    int M_tot = M0 + M1 + M2 + M3;
    if (M_tot <= 0) return cudaErrorInvalidValue;
    int blocks = (M_tot + 15) / 16;
    if (M_tot < 32768 && blocks > 328) blocks = 328;
    size_t smem = (size_t)B * (size_t)K * sizeof(uint16_t);
    if (B >= 3) bd_configure_smem_carveout_once();
    switch (B) {
        case 1: bd_gemv_multi_i8_smem_kernel<1, 4><<<blocks, 256, smem, stream>>>(W0_q, W0_s, Y0, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K); break;
        case 2: bd_gemv_multi_i8_smem_kernel<2, 4><<<blocks, 256, smem, stream>>>(W0_q, W0_s, Y0, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K); break;
        case 3: bd_gemv_multi_i8_smem_kernel<3, 4><<<blocks, 256, smem, stream>>>(W0_q, W0_s, Y0, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K); break;
        case 4: bd_gemv_multi_i8_smem_kernel<4, 4><<<blocks, 256, smem, stream>>>(W0_q, W0_s, Y0, M0, W1_q, W1_s, Y1, M1, W2_q, W2_s, Y2, M2, W3_q, W3_s, Y3, M3, X, K); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_ple_step_i8(
    const uint8_t *ple_fp8, uint16_t *res_hc,
    const int8_t *key_proj_q, const float *key_proj_s,
    const int8_t *value_proj_q, const float *value_proj_s,
    const uint16_t *norm_key, const uint16_t *norm_query,
    const uint16_t *norm_conv, const uint16_t *conv1d_w,
    uint16_t *const conv_state_slots[QW_BATCH_MAX],
    const qw_batch_step_desc *d_desc,
    uint16_t *ple_out,
    uint16_t *buf_emb, uint16_t *buf_key, uint16_t *buf_query,
    uint16_t *buf_val, uint16_t *buf_gated, uint16_t *buf_norm_conv,
    int add_to_res_hc, int B, float eps, cudaStream_t stream
) {
    if (B <= 0 || B > QW_BATCH_MAX || !conv_state_slots || !d_desc) return cudaErrorInvalidValue;
    cudaError_t err;
    err = qw_dequant_fp8_to_bf16_naive(ple_fp8, buf_emb, (size_t)B * 2048u, stream);
    if (err != cudaSuccess) return err;
    err = qw_batch_gemv2_i8(key_proj_q, key_proj_s, buf_key, 8192, value_proj_q, value_proj_s, buf_val, 2048, buf_emb, B, 2048, stream);
    if (err != cudaSuccess) return err;
    err = qw_batch_hc_norm_scatter(buf_key, NULL, NULL, norm_key, buf_key, B, 0, eps, stream);
    if (err != cudaSuccess) return err;
    err = qw_batch_hc_norm_scatter(res_hc, NULL, NULL, norm_query, buf_query, B, 0, eps, stream);
    if (err != cudaSuccess) return err;
    dim3 ggrid(4, B);
    bd_ple_gate_kernel<<<ggrid, 256, 0, stream>>>(buf_key, buf_query, buf_val, buf_gated);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    err = qw_batch_hc_norm_scatter(buf_gated, NULL, NULL, norm_conv, buf_norm_conv, B, 0, eps, stream);
    if (err != cudaSuccess) return err;

    bd_ptr4_u16 cs;
    for (int i = 0; i < QW_BATCH_MAX; i++) cs.p[i] = conv_state_slots[i];
    dim3 cgrid(8192 / 256, B);
    bd_ple_dilated_conv_add_kernel<<<cgrid, 256, 0, stream>>>(
        buf_gated, buf_norm_conv, conv1d_w, cs, d_desc, ple_out, res_hc, add_to_res_hc);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_gdn_conv1d_step(
    const uint16_t *qkv_in, const uint16_t *conv_w,
    uint16_t *const conv_state_slots[QW_BATCH_MAX],
    const qw_batch_step_desc *d_desc,
    uint16_t *qkv_out, int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_BATCH_MAX || !conv_state_slots || !d_desc) return cudaErrorInvalidValue;
    bd_ptr4_u16 cs;
    for (int i = 0; i < QW_BATCH_MAX; i++) cs.p[i] = conv_state_slots[i];
    dim3 grid(8192 / 256, B);
    bd_gdn_conv1d_step_kernel<<<grid, 256, 0, stream>>>(qkv_in, conv_w, cs, d_desc, qkv_out);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_gdn_recurrent_step(
    const uint16_t *qkv_conv, const uint16_t *b_in, const uint16_t *a_in,
    const uint16_t *a_log, const uint16_t *dt_bias,
    float *const state_slots[QW_BATCH_MAX],
    const qw_batch_step_desc *d_desc,
    uint16_t *core_out, int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_BATCH_MAX || !state_slots || !d_desc) return cudaErrorInvalidValue;
    bd_ptr4_f32 ss;
    for (int i = 0; i < QW_BATCH_MAX; i++) ss.p[i] = state_slots[i];
    dim3 grid(8, 32, B);
    bd_gdn_recurrent_step_kernel<<<grid, 128, 0, stream>>>(
        qkv_conv, b_in, a_in, a_log, dt_bias, ss, d_desc, core_out);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_gdn_rmsnorm_gated(
    const uint16_t *x, const uint16_t *z, const uint16_t *w,
    uint16_t *out, int B, float eps, cudaStream_t stream
) {
    if (B <= 0 || B > QW_BATCH_MAX) return cudaErrorInvalidValue;
    dim3 grid(32, B);
    bd_gdn_rmsnorm_gated_kernel<<<grid, 32, 0, stream>>>(x, z, w, out, eps);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_qsa_prep_all_i8(
    const uint16_t *qg_interleaved, const uint16_t *k_raw, const uint16_t *v_raw,
    const uint16_t *idx_qk, const uint16_t *q_norm, const uint16_t *k_norm,
    const uint16_t *idx_q_norm, const uint16_t *idx_k_norm,
    const qw_batch_step_desc *d_desc, int is_mtp_kv_only, int hot_blocks,
    float eps, float rope_theta,
    uint16_t *q_out, uint16_t *gate_out,
    qw_kv_block_i8 *vram_kv, qw_kv_block_i8 *host_kv_dev, int32_t *vram_slot,
    uint16_t *iq_out,
    uint16_t *const tail_buf_slots[QW_BATCH_MAX],
    int32_t *const tail_pos3d_slots[QW_BATCH_MAX],
    int8_t *pooled_k_q, float *pooled_k_s,
    int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_BATCH_MAX || !d_desc || !tail_buf_slots || hot_blocks <= 0) {
        return cudaErrorInvalidValue;
    }
    bd_ptr4_u16 ts;
    bd_ptr4_i32 tp3;
    for (int i = 0; i < QW_BATCH_MAX; i++) {
        ts.p[i] = tail_buf_slots[i];
        tp3.p[i] = tail_pos3d_slots ? tail_pos3d_slots[i] : NULL;
    }
    if (is_mtp_kv_only) {
        dim3 grid(3, B);
        bd_qsa_prep_all_i8_kernel<1><<<grid, 256, 0, stream>>>(
            NULL, k_raw, v_raw, idx_qk, NULL, k_norm, NULL, idx_k_norm,
            d_desc, hot_blocks, eps, rope_theta, NULL, NULL,
            vram_kv, host_kv_dev, vram_slot, NULL, ts, tp3, pooled_k_q, pooled_k_s);
    } else {
        dim3 grid(23, B);
        bd_qsa_prep_all_i8_kernel<0><<<grid, 256, 0, stream>>>(
            qg_interleaved, k_raw, v_raw, idx_qk, q_norm, k_norm, idx_q_norm, idx_k_norm,
            d_desc, hot_blocks, eps, rope_theta, q_out, gate_out,
            vram_kv, host_kv_dev, vram_slot, iq_out, ts, tp3, pooled_k_q, pooled_k_s);
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_qsa_indexer_score_and_topk_i8(
    const uint16_t *iq_batch, const int8_t *pooled_k_q, const float *pooled_k_s,
    const qw_batch_step_desc *d_desc, int max_blocks,
    float *scores_buf, uint32_t *idx_hist_batch, uint32_t *idx_meta,
    int32_t *idx_eq_blk, uint32_t *idx_eq_key,
    int32_t *topk_indices_out, int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_BATCH_MAX || !d_desc || max_blocks <= 0) return cudaErrorInvalidValue;
    cudaError_t err;
    int score_gx = (328 + B - 1) / B;
    dim3 sgrid(score_gx, B);
    bd_idx_score_hist11_kernel<<<sgrid, 256, 0, stream>>>(
        iq_batch, pooled_k_q, pooled_k_s, d_desc, max_blocks, scores_buf, idx_hist_batch, idx_meta);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    int comp_gx = (164 + B - 1) / B;
    if (comp_gx < 82) comp_gx = 82;
    dim3 cgrid(comp_gx, B);
    switch (B) {
        case 1:
            bd_idx_compact_kernel<1><<<cgrid, 256, 0, stream>>>(scores_buf, d_desc, max_blocks, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out);
            err = cudaGetLastError(); if (err != cudaSuccess) return err;
            bd_idx_finalize_kernel<1><<<1, 256, 0, stream>>>(iq_batch, pooled_k_q, pooled_k_s, scores_buf, d_desc, max_blocks, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out);
            break;
        case 2:
            bd_idx_compact_kernel<2><<<cgrid, 256, 0, stream>>>(scores_buf, d_desc, max_blocks, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out);
            err = cudaGetLastError(); if (err != cudaSuccess) return err;
            bd_idx_finalize_kernel<2><<<2, 256, 0, stream>>>(iq_batch, pooled_k_q, pooled_k_s, scores_buf, d_desc, max_blocks, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out);
            break;
        case 3:
            bd_idx_compact_kernel<3><<<cgrid, 256, 0, stream>>>(scores_buf, d_desc, max_blocks, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out);
            err = cudaGetLastError(); if (err != cudaSuccess) return err;
            bd_idx_finalize_kernel<3><<<3, 256, 0, stream>>>(iq_batch, pooled_k_q, pooled_k_s, scores_buf, d_desc, max_blocks, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out);
            break;
        case 4:
            bd_idx_compact_kernel<4><<<cgrid, 256, 0, stream>>>(scores_buf, d_desc, max_blocks, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out);
            err = cudaGetLastError(); if (err != cudaSuccess) return err;
            bd_idx_finalize_kernel<4><<<4, 256, 0, stream>>>(iq_batch, pooled_k_q, pooled_k_s, scores_buf, d_desc, max_blocks, idx_hist_batch, idx_meta, idx_eq_blk, idx_eq_key, topk_indices_out);
            break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_moe_router_and_shared_gate_up_i8(
    const uint16_t *cur,
    const int8_t *router_gate_q, const float *router_gate_s,
    const int8_t *shared_gate_q, const float *shared_gate_s,
    const int8_t *shared_up_q, const float *shared_up_s,
    const int8_t *shared_gate_inp_q, const float *shared_gate_inp_s,
    uint16_t *router_logits_out, uint16_t *sh_act_out, uint16_t *sh_scalar_out,
    int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_BATCH_MAX) return cudaErrorInvalidValue;
    switch (B) {
        case 1: bd_moe_router_shared_gate_up_i8_kernel<1><<<641, 128, 0, stream>>>(cur, router_gate_q, router_gate_s, shared_gate_q, shared_gate_s, shared_up_q, shared_up_s, shared_gate_inp_q, shared_gate_inp_s, router_logits_out, sh_act_out, sh_scalar_out); break;
        case 2: bd_moe_router_shared_gate_up_i8_kernel<2><<<641, 128, 0, stream>>>(cur, router_gate_q, router_gate_s, shared_gate_q, shared_gate_s, shared_up_q, shared_up_s, shared_gate_inp_q, shared_gate_inp_s, router_logits_out, sh_act_out, sh_scalar_out); break;
        case 3: bd_moe_router_shared_gate_up_i8_kernel<3><<<641, 128, 0, stream>>>(cur, router_gate_q, router_gate_s, shared_gate_q, shared_gate_s, shared_up_q, shared_up_s, shared_gate_inp_q, shared_gate_inp_s, router_logits_out, sh_act_out, sh_scalar_out); break;
        case 4: bd_moe_router_shared_gate_up_i8_kernel<4><<<641, 128, 0, stream>>>(cur, router_gate_q, router_gate_s, shared_gate_q, shared_gate_s, shared_up_q, shared_up_s, shared_gate_inp_q, shared_gate_inp_s, router_logits_out, sh_act_out, sh_scalar_out); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_moe_topk_and_gate_up_nvfp4(
    const uint16_t *x, const uint16_t *router_logits,
    const uint8_t *gu_qdata, const uint8_t *gu_scales, const float *gu_tscale,
    int32_t *top_idx_out, uint16_t *top_w_out, uint16_t *exp_act_out,
    int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_BATCH_MAX) return cudaErrorInvalidValue;
    if (B == 1) {
        dim3 grid(64, 8, 1);
        bd_moe_topk_gate_up_nvfp4_kernel<<<grid, 128, 0, stream>>>(
            x, router_logits, gu_qdata, gu_scales, gu_tscale, top_idx_out, top_w_out, exp_act_out);
        return cudaGetLastError();
    }
    bd_configure_smem_carveout_once();
    dim3 grid(32, 8 * B);
    switch (B) {
        case 2: bd_moe_topk_gate_up_nvfp4_dedup_kernel<2><<<grid, 256, 0, stream>>>(x, router_logits, gu_qdata, gu_scales, gu_tscale, top_idx_out, top_w_out, exp_act_out); break;
        case 3: bd_moe_topk_gate_up_nvfp4_dedup_kernel<3><<<grid, 256, 0, stream>>>(x, router_logits, gu_qdata, gu_scales, gu_tscale, top_idx_out, top_w_out, exp_act_out); break;
        case 4: bd_moe_topk_gate_up_nvfp4_dedup_kernel<4><<<grid, 256, 0, stream>>>(x, router_logits, gu_qdata, gu_scales, gu_tscale, top_idx_out, top_w_out, exp_act_out); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_moe_down_shared_i8_combine(
    const uint16_t *exp_act, const int32_t *top_idx, const uint16_t *top_w,
    const uint8_t *dn_qdata, const uint8_t *dn_scales, const float *dn_tscale,
    const uint16_t *sh_act, const int8_t *shared_down_q, const float *shared_down_s,
    const uint16_t *sh_scalar, uint16_t *branch_out, int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_BATCH_MAX) return cudaErrorInvalidValue;
    if (B == 1) {
        return qw_moe_down_shared_i8_combine_fast(
            exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale,
            sh_act, shared_down_q, shared_down_s, sh_scalar, branch_out, stream);
    }
    bd_configure_smem_carveout_once();
    size_t dyn_smem = (size_t)B * 9u * 1024u;
    switch (B) {
        case 2: bd_moe_down_shared_i8_combine_dedup_kernel<2, 224, 0><<<328, 224, dyn_smem, stream>>>(exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale, sh_act, shared_down_q, shared_down_s, sh_scalar, branch_out, NULL, NULL); break;
        case 3: bd_moe_down_shared_i8_combine_dedup_kernel<3, 288, 0><<<246, 288, dyn_smem, stream>>>(exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale, sh_act, shared_down_q, shared_down_s, sh_scalar, branch_out, NULL, NULL); break;
        case 4: bd_moe_down_shared_i8_combine_dedup_kernel<4, 416, 0><<<164, 416, dyn_smem, stream>>>(exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale, sh_act, shared_down_q, shared_down_s, sh_scalar, branch_out, NULL, NULL); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_batch_moe_down_shared_i8_combine_hc_scatter(
    const uint16_t *exp_act, const int32_t *top_idx, const uint16_t *top_w,
    const uint8_t *dn_qdata, const uint8_t *dn_scales, const float *dn_tscale,
    const uint16_t *sh_act, const int8_t *shared_down_q, const float *shared_down_s,
    const uint16_t *sh_scalar, uint16_t *res_hc, const uint16_t *inject, int B, cudaStream_t stream
) {
    if (B <= 0 || B > QW_BATCH_MAX || !res_hc || !inject) return cudaErrorInvalidValue;
    if (B == 1) {
        return qw_moe_down_shared_i8_combine_hc_scatter_fast(
            exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale,
            sh_act, shared_down_q, shared_down_s, sh_scalar, inject, res_hc, stream);
    }
    bd_configure_smem_carveout_once();
    size_t dyn_smem = (size_t)B * 9u * 1024u;
    switch (B) {
        case 2: bd_moe_down_shared_i8_combine_dedup_kernel<2, 224, 1><<<328, 224, dyn_smem, stream>>>(exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale, sh_act, shared_down_q, shared_down_s, sh_scalar, NULL, res_hc, inject); break;
        case 3: bd_moe_down_shared_i8_combine_dedup_kernel<3, 288, 1><<<246, 288, dyn_smem, stream>>>(exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale, sh_act, shared_down_q, shared_down_s, sh_scalar, NULL, res_hc, inject); break;
        case 4: bd_moe_down_shared_i8_combine_dedup_kernel<4, 416, 1><<<164, 416, dyn_smem, stream>>>(exp_act, top_idx, top_w, dn_qdata, dn_scales, dn_tscale, sh_act, shared_down_q, shared_down_s, sh_scalar, NULL, res_hc, inject); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t qw_kv_paged_set_vram_slots(
    int32_t *const *d_vram_slot_ptrs,
    const int32_t *d_phys_blks,
    const int32_t *d_new_slots,
    const int32_t *d_evict_blks,
    int n_ops,
    int num_layers,
    cudaStream_t stream
) {
    if (n_ops <= 0 || num_layers <= 0) return cudaSuccess;
    if (!d_vram_slot_ptrs) return cudaErrorInvalidValue;
    bd_kv_paged_set_vram_slots_kernel<<<num_layers, 256, 0, stream>>>(
        d_vram_slot_ptrs, d_phys_blks, d_new_slots, d_evict_blks, n_ops, num_layers);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_kv_paged_gather_pooled(
    const int8_t *pooled_k_q, const float *pooled_k_s,
    const int32_t *d_blk_table, int start_lb, int n_blocks,
    int8_t *out_q, float *out_s, cudaStream_t stream
) {
    if (n_blocks <= 0) return cudaSuccess;
    if (!pooled_k_q || !pooled_k_s || !d_blk_table || !out_q || !out_s || start_lb < 0) {
        return cudaErrorInvalidValue;
    }
    int blocks = (n_blocks + 31) / 32;
    bd_kv_paged_gather_pooled_kernel<<<blocks, 256, 0, stream>>>(
        pooled_k_q, pooled_k_s, d_blk_table, start_lb, n_blocks, out_q, out_s);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_kv_paged_scatter_pooled(
    const int8_t *in_q, const float *in_s,
    const int32_t *d_blk_table, int start_lb, int n_blocks,
    int8_t *pooled_k_q, float *pooled_k_s, cudaStream_t stream
) {
    if (n_blocks <= 0) return cudaSuccess;
    if (!in_q || !in_s || !d_blk_table || !pooled_k_q || !pooled_k_s || start_lb < 0) {
        return cudaErrorInvalidValue;
    }
    int blocks = (n_blocks + 31) / 32;
    bd_kv_paged_scatter_pooled_kernel<<<blocks, 256, 0, stream>>>(
        in_q, in_s, d_blk_table, start_lb, n_blocks, pooled_k_q, pooled_k_s);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_kv_paged_gather_vram(
    const qw_kv_block_i8 *vram_kv, const int32_t *vram_slot,
    const int32_t *d_blk_table, int start_lb, int n_blocks,
    qw_kv_block_i8 *out_kv, cudaStream_t stream
) {
    if (n_blocks <= 0) return cudaSuccess;
    if (!vram_kv || !vram_slot || !d_blk_table || !out_kv || start_lb < 0) {
        return cudaErrorInvalidValue;
    }
    bd_kv_paged_gather_vram_kernel<<<n_blocks, 256, 0, stream>>>(
        vram_kv, vram_slot, d_blk_table, start_lb, n_blocks, out_kv);
    return cudaGetLastError();
}

extern "C" cudaError_t qw_kv_paged_scatter_vram(
    const qw_kv_block_i8 *in_kv, const int32_t *vram_slot,
    const int32_t *d_blk_table, int start_lb, int n_blocks,
    qw_kv_block_i8 *vram_kv, cudaStream_t stream
) {
    if (n_blocks <= 0) return cudaSuccess;
    if (!in_kv || !vram_slot || !d_blk_table || !vram_kv || start_lb < 0) {
        return cudaErrorInvalidValue;
    }
    bd_kv_paged_scatter_vram_kernel<<<n_blocks, 256, 0, stream>>>(
        in_kv, vram_slot, d_blk_table, start_lb, n_blocks, vram_kv);
    return cudaGetLastError();
}
