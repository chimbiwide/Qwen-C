#ifndef QWEN_KERNELS_COMMON_QUANT_NVFP4_CUH
#define QWEN_KERNELS_COMMON_QUANT_NVFP4_CUH

#include <cuda_fp16.h>
#include <stdint.h>
#include <string.h>

__device__ __forceinline__ float qw_fp8_e4m3_fast(uint8_t code) {
    uint32_t s = ((uint32_t)code & 0x80u) << 24;
    uint32_t a = (uint32_t)code & 0x7Fu;
    float sub = (__uint_as_float(0x4B000000u | a) - 8388608.0f) * (1.0f / 512.0f);
    float norm = __uint_as_float((a + 960u) << 20);
    float v = (a < 8u) ? sub : norm;
    if (a == 0x7Fu) v = __uint_as_float(0x7FC00000u);
    return __uint_as_float(__float_as_uint(v) | s);
}

__device__ __forceinline__ void qw_fp4x4_to_half2x2(uint32_t q16, __half2 *h01, __half2 *h23) {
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

__device__ __forceinline__ void qw_decode_fp4x16_h2(
    uint32_t q0, uint32_t q1,
    __half2 &w0, __half2 &w1, __half2 &w2, __half2 &w3,
    __half2 &w4, __half2 &w5, __half2 &w6, __half2 &w7
) {
    qw_fp4x4_to_half2x2(q0, &w0, &w1);
    qw_fp4x4_to_half2x2(q0 >> 16, &w2, &w3);
    qw_fp4x4_to_half2x2(q1, &w4, &w5);
    qw_fp4x4_to_half2x2(q1 >> 16, &w6, &w7);
}

__device__ __forceinline__ float qw_dot16_pre_h2_u4(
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

__device__ __forceinline__ float qw_dot16_pre_h2_a16(
    __half2 w0, __half2 w1, __half2 w2, __half2 w3,
    __half2 w4, __half2 w5, __half2 w6, __half2 w7,
    const __half2 * __restrict__ xh
) {
    uint4 x0 = *((const uint4 *)xh);
    uint4 x1 = *((const uint4 *)(xh + 4));
    return qw_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, x0, x1);
}

__device__ __forceinline__ float qw_dot16_nvfp4_u4(uint32_t q0, uint32_t q1, uint4 x0, uint4 x1) {
    __half2 w0, w1, w2, w3, w4, w5, w6, w7;
    qw_decode_fp4x16_h2(q0, q1, w0, w1, w2, w3, w4, w5, w6, w7);
    return qw_dot16_pre_h2_u4(w0, w1, w2, w3, w4, w5, w6, w7, x0, x1);
}

__device__ __forceinline__ float qw_dot16_nvfp4_prmt_h2_a16(
    uint32_t q0, uint32_t q1, const __half2 * __restrict__ xh
) {
    uint4 x0 = *((const uint4 *)xh);
    uint4 x1 = *((const uint4 *)(xh + 4));
    return qw_dot16_nvfp4_u4(q0, q1, x0, x1);
}

#endif
