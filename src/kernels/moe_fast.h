#ifndef QWEN_KERNELS_MOE_FAST_H
#define QWEN_KERNELS_MOE_FAST_H

#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Fused router_gate [256, 2048] + shared_gate/up [512, 2048] SwiGLU + shared_gate_inp [1, 2048]
 * in one launch sharing cur [2048] in shared memory.
 */
cudaError_t qw_moe_router_and_shared_gate_up_fast(
    const uint16_t *cur,
    const uint16_t *router_gate,
    const uint16_t *shared_gate,
    const uint16_t *shared_up,
    const uint16_t *shared_gate_inp,
    uint16_t *router_logits_out,
    uint16_t *sh_act_out,
    uint16_t *sh_scalar_out,
    cudaStream_t stream
);

/* Fast parallel warp-assisted top-8 softmax + renormalization over 256 experts. */
cudaError_t qw_moe_router_topk_fast(
    const uint16_t *router_logits,
    int32_t *top_idx_out,
    uint16_t *top_w_out,
    cudaStream_t stream
);

/* Vectorized uint4 NVFP4 gate_up + SwiGLU for 8 active experts with smem-cached x [2048]. */
cudaError_t qw_moe_gate_up_swiglu_nvfp4_fast(
    const uint16_t *x,
    const int32_t *top_idx,
    const uint8_t *gu_qdata,
    const uint8_t *gu_scales,
    const float *gu_tscale,
    uint16_t *exp_act_out,
    cudaStream_t stream
);

/*
 * Fused router top-8 + NVFP4 gate_up + SwiGLU in one launch: eliminates the separate 1-warp
 * top-8 kernel launch per layer while still writing top_idx_out[8] and top_w_out[8] for down_proj.
 */
cudaError_t qw_moe_topk_and_gate_up_nvfp4_fast(
    const uint16_t *x,
    const uint16_t *router_logits,
    const uint8_t *gu_qdata,
    const uint8_t *gu_scales,
    const float *gu_tscale,
    int32_t *top_idx_out,
    uint16_t *top_w_out,
    uint16_t *exp_act_out,
    cudaStream_t stream
);

/*
 * Fused NVFP4 down_proj (8 experts) + weighted_sum + BF16 shared_down + sigmoid(sh_scalar) combine
 * into branch_out [2048] in one launch with smem-cached exp_act[8,512] and sh_act[512].
 */
cudaError_t qw_moe_down_shared_combine_fast(
    const uint16_t *exp_act,
    const int32_t *top_idx,
    const uint16_t *top_w,
    const uint8_t *dn_qdata,
    const uint8_t *dn_scales,
    const float *dn_tscale,
    const uint16_t *sh_act,
    const uint16_t *shared_down,
    const uint16_t *sh_scalar,
    uint16_t *branch_out,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif

#endif
