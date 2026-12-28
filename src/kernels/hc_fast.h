#ifndef QWEN_KERNELS_HC_FAST_H
#define QWEN_KERNELS_HC_FAST_H

#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Standalone grouped RMSNorm [4, 2048] -> xn [8192] (vectorized 1 uint4/thread). */
cudaError_t qw_hc_norm_fast(
    const uint16_t *res_hc,
    const uint16_t *hc_norm,
    uint16_t *xn_out,
    float eps,
    cudaStream_t stream
);

/* Fused res_hc += inject * branch_out AND next hc_norm(res_hc) -> xn_out in one pass. */
cudaError_t qw_hc_scatter_add_and_norm_fast(
    uint16_t *res_hc,
    const uint16_t *branch,
    const uint16_t *inject,
    const uint16_t *next_hc_norm,
    uint16_t *xn_out,
    float eps,
    cudaStream_t stream
);

/*
 * Fused HC mix assuming xn_buf [8192] is already computed:
 *   1) mix_down [256, 8192] + silu(x/4)  AND  optional block_inject [4, 8192] + 2*sigmoid(x/4)
 *   2) mix_up [8192, 256] + sigmoid * xn + mean over 4 streams -> mixed_out [2048]
 */
cudaError_t qw_hc_mix_from_xn_fast(
    const uint16_t *xn_buf,
    const uint16_t *mix_down,
    const uint16_t *mix_up,
    const uint16_t *block_inject,
    uint16_t *mixed_out,
    uint16_t *inject_out,
    uint16_t *lo_buf,
    cudaStream_t stream
);

/* Convenience full HC mix (norm + down/inject + up/gate/mean) matching qw_hc_mix_naive. */
cudaError_t qw_hc_mix_fast(
    const uint16_t *res_hc,
    const uint16_t *hc_norm,
    const uint16_t *mix_down,
    const uint16_t *mix_up,
    const uint16_t *block_inject,
    uint16_t *mixed_out,
    uint16_t *inject_out,
    uint16_t *xn_buf,
    uint16_t *lo_buf,
    float eps,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif

#endif
