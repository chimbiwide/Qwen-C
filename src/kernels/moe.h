#ifndef QWEN_KERNELS_MOE_H
#define QWEN_KERNELS_MOE_H

#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Exact Qwen4MoeTextTopKRouter (modeling_qwen4_moe.py:707-725):
 *   router_logits [256] bf16 -> fp32 softmax -> top-8 -> renormalize -> bf16 top_w[8].
 */
cudaError_t qw_moe_router_topk_naive(
    const uint16_t *router_logits, /* [256] bf16 */
    int32_t *top_idx_out,          /* [8] int32 */
    uint16_t *top_w_out,           /* [8] bf16 */
    cudaStream_t stream
);

/*
 * Active 8 routed experts using packed NVFP4 weights (no host sync).
 * Scratch: exp_act [8, 512] bf16, exp_out [8, 2048] bf16.
 */
cudaError_t qw_moe_experts_nvfp4_naive(
    const uint16_t *x,             /* [2048] bf16 */
    const int32_t *top_idx,        /* [8] int32 */
    const uint16_t *top_w,         /* [8] bf16 */
    const uint8_t *gu_qdata,       /* [256, 1024, 1024] nvfp4_u8 */
    const uint8_t *gu_scales,      /* [256, 1024, 128] fp8_e4m3 */
    const float *gu_tscale,        /* [256] f32 */
    const uint8_t *dn_qdata,       /* [256, 2048, 256] nvfp4_u8 */
    const uint8_t *dn_scales,      /* [256, 2048, 32] fp8_e4m3 */
    const float *dn_tscale,        /* [256] f32 */
    uint16_t *exp_act_buf,         /* [8, 512] bf16 */
    uint16_t *exp_out_buf,         /* [8, 2048] bf16 */
    uint16_t *moe_out,             /* [2048] bf16 */
    cudaStream_t stream
);

/*
 * Exact BF16 routed experts for Stage 2 --exact-bf16 Gate A verification.
 * Scratch: exp_act [8, 512] bf16, exp_out [8, 2048] bf16.
 */
cudaError_t qw_moe_experts_bf16_naive(
    const uint16_t *x,             /* [2048] bf16 */
    const int32_t *top_idx,        /* [8] int32 */
    const uint16_t *top_w,         /* [8] bf16 */
    const uint16_t *gu_bf16,       /* [256, 1024, 2048] bf16 */
    const uint16_t *dn_bf16,       /* [256, 2048, 512] bf16 */
    uint16_t *exp_act_buf,         /* [8, 512] bf16 */
    uint16_t *exp_out_buf,         /* [8, 2048] bf16 */
    uint16_t *moe_out,             /* [2048] bf16 */
    cudaStream_t stream
);

/*
 * Shared expert SwiGLU + sigmoid gate + add into moe_out -> mlp_out [2048] bf16.
 * Scratch: sh_gate[512], sh_up[512], sh_down[2048], sh_scalar[1] (bf16).
 */
cudaError_t qw_moe_shared_and_add_naive(
    const uint16_t *x,
    const uint16_t *moe_out,
    const uint16_t *shared_gate,
    const uint16_t *shared_up,
    const uint16_t *shared_down,
    const uint16_t *shared_gate_inp,
    uint16_t *sh_gate_buf,
    uint16_t *sh_up_buf,
    uint16_t *sh_down_buf,
    uint16_t *sh_scalar_buf,
    uint16_t *mlp_out,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif

#endif
