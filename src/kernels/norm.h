#ifndef QWEN_KERNELS_NORM_H
#define QWEN_KERNELS_NORM_H

#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Exact Qwen4MoeTextRMSNorm (modeling_qwen4_moe.py:76-99):
 *   out = ((x_f32 * rsqrt(mean(x_f32^2) + eps)) * (1.0f + w_f32)) -> bf16
 * If weight_shared == 0: w has length groups * dim (e.g. HC/PLE grouped norms).
 * If weight_shared != 0: w has length dim, shared across all groups (e.g. Q/K head norms).
 */
cudaError_t qw_rmsnorm_bf16_naive(
    const uint16_t *x,
    const uint16_t *w,
    uint16_t *out,
    int groups,
    int dim,
    int weight_shared,
    float eps,
    cudaStream_t stream
);

/*
 * Exact Qwen4MoeTextRMSNormGated (modeling_qwen4_moe.py:104-120, output_gate_type="sigmoid"):
 *   xn = bf16(x_f32 * rsqrt(mean(x_f32^2) + eps))
 *   xw = bf16(w_bf16 * xn)           // PLAIN w, NO +1.0!
 *   out = bf16(xw_f32 * sigmoid(z_f32))
 * w has length dim, shared across all heads.
 */
cudaError_t qw_rmsnorm_gated_bf16_naive(
    const uint16_t *x,
    const uint16_t *z,
    const uint16_t *w,
    uint16_t *out,
    int heads,
    int dim,
    float eps,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif

#endif
