#ifndef QWEN_KERNELS_COMMON_ROPE_CUH
#define QWEN_KERNELS_COMMON_ROPE_CUH

#include "fp_formats.h"
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ int qw_mrope_pick(int j, int pt, int ph, int pw) {
    int r = j % 3;
    return (r == 1) ? ph : ((r == 2) ? pw : pt);
}

__device__ __forceinline__ void qw_apply_rope_pair_bf16(
    uint16_t x0_b,
    uint16_t x1_b,
    int j,
    int pos,
    float rope_theta,
    uint16_t *out0,
    uint16_t *out1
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

#endif
