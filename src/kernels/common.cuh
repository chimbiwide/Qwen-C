#ifndef QWEN_KERNELS_COMMON_CUH
#define QWEN_KERNELS_COMMON_CUH

#include "../fp_formats.h"
#include <math.h>

__device__ __forceinline__ float warp_sum_f32(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_max_f32(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_down_sync(0xFFFFFFFFu, v, offset);
        v = fmaxf(v, other);
    }
    return v;
}

__device__ __forceinline__ float f32_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float f32_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ uint16_t bf16_sigmoid(uint16_t x) {
    return qw_f32_to_bf16(f32_sigmoid(qw_bf16_to_f32(x)));
}

__device__ __forceinline__ uint16_t bf16_silu(uint16_t x) {
    return qw_f32_to_bf16(f32_silu(qw_bf16_to_f32(x)));
}

#endif
