#ifndef QWEN_KERNELS_COMMON_BF16_CUH
#define QWEN_KERNELS_COMMON_BF16_CUH

#include "fp_formats.h"
#include <stdint.h>

__device__ __forceinline__ float qw_bf16_lo(uint32_t u) {
    return __uint_as_float(u << 16);
}

__device__ __forceinline__ float qw_bf16_hi(uint32_t u) {
    return __uint_as_float(u & 0xFFFF0000u);
}

__device__ __forceinline__ uint32_t qw_pack_bf16x2(uint16_t lo, uint16_t hi) {
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

__device__ __forceinline__ uint32_t qw_nonneg_f32_to_key(float x) {
    return (x > 0.0f) ? qw_f32_to_bits(x) : 0u;
}

#endif
