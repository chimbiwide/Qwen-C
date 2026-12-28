#ifndef QWEN_FP_FORMATS_H
#define QWEN_FP_FORMATS_H

#include <stdint.h>
#include <string.h>

#ifdef __CUDACC__
#define QW_HD static __host__ __device__ __forceinline__
#else
#define QW_HD static inline
#endif

QW_HD uint32_t qw_f32_to_bits(float x) {
#ifdef __CUDA_ARCH__
    return __float_as_uint(x);
#else
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
#endif
}

QW_HD float qw_bits_to_f32(uint32_t u) {
#ifdef __CUDA_ARCH__
    return __uint_as_float(u);
#else
    float x;
    memcpy(&x, &u, sizeof(x));
    return x;
#endif
}

QW_HD float qw_bf16_to_f32(uint16_t b) {
    return qw_bits_to_f32((uint32_t)b << 16);
}

QW_HD uint16_t qw_f32_to_bf16(float x) {
    uint32_t u = qw_f32_to_bits(x);
    uint32_t exp_mant = u & 0x7FFFFFFFu;
    if (exp_mant > 0x7F800000u) {
        return (uint16_t)((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t bias = 0x7FFFu + lsb;
    return (uint16_t)((u + bias) >> 16);
}

/*
 * OCP FP8-E4M3FN (torch.float8_e4m3fn): 1 sign, 4 exponent (bias 7), 3 mantissa.
 * No Inf; 0x7F and 0xFF are NaN; max finite value is 448.0.
 */
QW_HD float qw_fp8_e4m3_to_f32(uint8_t code) {
    uint32_t sign = ((uint32_t)code & 0x80u) << 24;
    uint32_t exp = ((uint32_t)code >> 3) & 0x0Fu;
    uint32_t mant = (uint32_t)code & 0x07u;

    if (exp == 0u) {
        if (mant == 0u) {
            return qw_bits_to_f32(sign);
        }
        /* Subnormal: (-1)^s * mant * 2^-9. Normalize leading 1 of 3-bit mantissa. */
        uint32_t f_exp = 127u - 9u;
        uint32_t m = mant;
        while ((m & 0x08u) == 0u) {
            m <<= 1;
            f_exp--;
        }
        uint32_t f_mant = (m & 0x07u) << 20;
        return qw_bits_to_f32(sign | ((f_exp + 3u) << 23) | f_mant);
    }
    if (exp == 15u && mant == 7u) {
        return qw_bits_to_f32(sign | 0x7FC00000u);
    }
    uint32_t f_exp = exp + (127u - 7u);
    uint32_t f_mant = mant << 20;
    return qw_bits_to_f32(sign | (f_exp << 23) | f_mant);
}

/*
 * OCP FP4-E2M1: 1 sign, 2 exponent (bias 1), 1 mantissa.
 * Magnitudes for codes 0..7: {0, 0.5, 1, 1.5, 2, 3, 4, 6}.
 */
QW_HD float qw_fp4_e2m1_to_f32(uint8_t nibble) {
    /* Pure register ALU decode (avoids device .global LUT load):
     * m=0 -> 0.0, m=1 -> 0.5 (subnormal), m=2..7 -> exp=(m>>1)-1+127, mant=(m&1)<<22. */
    uint32_t m = (uint32_t)(nibble & 0x07u);
    uint32_t mag = (m == 0u) ? 0u
                 : (m == 1u) ? 0x3F000000u
                 : ((((m >> 1) + 126u) << 23) | ((m & 1u) << 22));
    uint32_t sign = ((uint32_t)(nibble & 0x08u)) << 28;
    return qw_bits_to_f32(sign | mag);
}

#endif
