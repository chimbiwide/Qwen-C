#ifndef QWEN_KERNELS_HC_H
#define QWEN_KERNELS_HC_H

#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Exact Qwen4MoeTextGatedResidual (modeling_qwen4_moe.py:1491-1519) for 1 token:
 *   xn = grouped_rmsnorm(res_hc, hc_norm, 4, 2048)
 *   lo = silu((mix_down @ xn) / 4)              [256]
 *   gate = sigmoid(mix_up @ lo)                 [8192]
 *   mixed = mean_{s=0..3}(gate[s] * xn[s])      [2048]
 *   if block_inject != NULL:
 *     inject = 2 * sigmoid((block_inject @ xn) / 4) [4]
 *
 * Scratch buffers: xn_buf [8192], lo_buf [256], up_buf [8192] (all bf16 on device).
 */
cudaError_t qw_hc_mix_naive(
    const uint16_t *res_hc,
    const uint16_t *hc_norm,
    const uint16_t *mix_down,
    const uint16_t *mix_up,
    const uint16_t *block_inject,
    uint16_t *mixed_out,
    uint16_t *inject_out,
    uint16_t *xn_buf,
    uint16_t *lo_buf,
    uint16_t *up_buf,
    float eps,
    cudaStream_t stream
);

/* res_hc[s, d] += bf16(branch[d] * inject[s]) for s in 0..3, d in 0..2047. */
cudaError_t qw_hc_scatter_add_naive(
    uint16_t *res_hc,
    const uint16_t *branch,
    const uint16_t *inject,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif

#endif
