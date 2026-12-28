#ifndef QWEN_KERNELS_COMMON_QUANT_I8_CUH
#define QWEN_KERNELS_COMMON_QUANT_I8_CUH

#include "common/bf16.cuh"
#include <math.h>
#include <stdint.h>

/*
 * Bit-exact int8x4 -> fp32 via PRMT + magic float bias (ZERO I2F pipe!).
 * u = q32 ^ 0x80808080 maps signed [-128..127] -> unsigned [0..255].
 * 0x4B000000 | byte_k = 8388608.0f + (w + 128) = 8388736.0f + w (100% exact in fp32).
 */
__device__ __forceinline__ void qw_unpack4_i8(uint32_t q32, float &w0, float &w1, float &w2, float &w3) {
    uint32_t u = q32 ^ 0x80808080u;
    w0 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7650u)) - 8388736.0f;
    w1 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7651u)) - 8388736.0f;
    w2 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7652u)) - 8388736.0f;
    w3 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7653u)) - 8388736.0f;
}

__device__ __forceinline__ float qw_dot4_pre(
    float w0, float w1, float w2, float w3,
    float x0, float x1, float x2, float x3
) {
    float acc = w0 * x0;
    acc = fmaf(w1, x1, acc);
    acc = fmaf(w2, x2, acc);
    acc = fmaf(w3, x3, acc);
    return acc;
}

__device__ __forceinline__ float qw_dot4_i8_f32(uint32_t q32, float x0, float x1, float x2, float x3) {
    float w0, w1, w2, w3;
    qw_unpack4_i8(q32, w0, w1, w2, w3);
    return qw_dot4_pre(w0, w1, w2, w3, x0, x1, x2, x3);
}

__device__ __forceinline__ float qw_dot16_i8_smem(uint4 q4, const float *xp) {
    float4 x0 = *((const float4 *)(xp));
    float4 x1 = *((const float4 *)(xp + 4));
    float4 x2 = *((const float4 *)(xp + 8));
    float4 x3 = *((const float4 *)(xp + 12));
    float acc = qw_dot4_i8_f32(q4.x, x0.x, x0.y, x0.z, x0.w);
    acc += qw_dot4_i8_f32(q4.y, x1.x, x1.y, x1.z, x1.w);
    acc += qw_dot4_i8_f32(q4.z, x2.x, x2.y, x2.z, x2.w);
    acc += qw_dot4_i8_f32(q4.w, x3.x, x3.y, x3.z, x3.w);
    return acc;
}

__device__ __forceinline__ float qw_dot16_i8_bf16u4(uint4 q4, uint4 xa, uint4 xb) {
    float acc = qw_dot4_i8_f32(q4.x, qw_bf16_lo(xa.x), qw_bf16_hi(xa.x), qw_bf16_lo(xa.y), qw_bf16_hi(xa.y));
    acc += qw_dot4_i8_f32(q4.y, qw_bf16_lo(xa.z), qw_bf16_hi(xa.z), qw_bf16_lo(xa.w), qw_bf16_hi(xa.w));
    acc += qw_dot4_i8_f32(q4.z, qw_bf16_lo(xb.x), qw_bf16_hi(xb.x), qw_bf16_lo(xb.y), qw_bf16_hi(xb.y));
    acc += qw_dot4_i8_f32(q4.w, qw_bf16_lo(xb.z), qw_bf16_hi(xb.z), qw_bf16_lo(xb.w), qw_bf16_hi(xb.w));
    return acc;
}

__device__ __forceinline__ int8_t qw_quant_i8_scalar(float v, float inv_scale) {
    if (!isfinite(v) || inv_scale == 0.0f) return (int8_t)0;
    float qf = rintf(v * inv_scale);
    if (qf > 127.0f) qf = 127.0f;
    if (qf < -127.0f) qf = -127.0f;
    return (int8_t)((int)qf);
}

#endif
