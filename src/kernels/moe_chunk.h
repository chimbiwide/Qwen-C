#ifndef QWEN_KERNELS_MOE_CHUNK_H
#define QWEN_KERNELS_MOE_CHUNK_H

#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Batched router softmax + top-8 + BF16 renorm for T tokens: router_logits [T, 256]. */
cudaError_t qw_moe_router_topk_chunk_naive(
    const uint16_t *router_logits,
    int32_t *top_idx_out,
    uint16_t *top_w_out,
    int T,
    cudaStream_t stream
);

/*
 * Batched W4A16 NVFP4 routed MoE for T <= 64 tokens.
 * Groups tokens by expert ID on GPU so each active expert reads its NVFP4 weights once per <=4 tokens.
 * Scratch buffers:
 *   exp_counts [256], exp_offsets [256], sorted_tok [T*8], sorted_slot [T*8]
 *   exp_act_buf [T*8*512], exp_out_buf [T*8*2048]
 */
cudaError_t qw_moe_experts_nvfp4_chunk_naive(
    const uint16_t *x,
    const int32_t *top_idx,
    const uint16_t *top_w,
    const uint8_t *gu_qdata,
    const uint8_t *gu_scales,
    const float *gu_tscale,
    const uint8_t *dn_qdata,
    const uint8_t *dn_scales,
    const float *dn_tscale,
    int32_t *exp_counts,
    int32_t *exp_offsets,
    int32_t *sorted_tok,
    int32_t *sorted_slot,
    uint16_t *exp_act_buf,
    uint16_t *exp_out_buf,
    uint16_t *moe_out,
    int T,
    cudaStream_t stream
);

/* Batched shared expert + sigmoid gate + add to moe_out for T tokens. */
cudaError_t qw_moe_shared_and_add_chunk_naive(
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
    int T,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif

#endif
