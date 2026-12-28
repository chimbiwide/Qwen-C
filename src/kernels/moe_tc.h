#ifndef QWEN_KERNELS_MOE_TC_H
#define QWEN_KERNELS_MOE_TC_H

#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QW_MOE_TC_TILE_ENTRIES 64
/* Upper bound on work items for T tokens (top-8 across 256 experts, tile size 64). */
#define QW_MOE_TC_MAX_WORK(T) (256 + ((T) * 8) / QW_MOE_TC_TILE_ENTRIES)

/* Fast warp-per-token top-8 softmax router for chunked prefill. */
cudaError_t qw_moe_router_topk_chunk_fast(
    const uint16_t *router_logits,   /* [T, 256] bf16 */
    int32_t *top_idx_out,            /* [T, 8] i32 */
    uint16_t *top_w_out,             /* [T, 8] bf16 */
    int T,
    cudaStream_t stream
);

/*
 * Stage 6 Tensor Core grouped-expert NVFP4 MoE:
 *   Register-decoded NVFP4 + precomputed per-expert E4M3 magnitude LUT + mma.sync m16n8k16.
 *   work_items buffer must hold at least 2 * QW_MOE_TC_MAX_WORK(T) int32_t elements.
 */
cudaError_t qw_moe_experts_nvfp4_chunk_tc(
    const uint16_t *x,               /* [T, 2048] bf16 */
    const int32_t *top_idx,          /* [T, 8] i32 */
    const uint16_t *top_w,           /* [T, 8] bf16 */
    const uint8_t *gu_qdata,         /* [256, 1024, 1024] u8 */
    const uint8_t *gu_scales,        /* [256, 1024, 128] u8 */
    const float *gu_tscale,          /* [256] f32 */
    const uint8_t *dn_qdata,         /* [256, 2048, 256] u8 */
    const uint8_t *dn_scales,        /* [256, 2048, 32] u8 */
    const float *dn_tscale,          /* [256] f32 */
    int32_t *exp_counts,             /* [256] i32 */
    int32_t *exp_offsets,            /* [257] i32 */
    int32_t *sorted_tok,             /* [T * 8] i32 */
    int32_t *sorted_slot,            /* [T * 8] i32 */
    int32_t *work_items,             /* [2 * QW_MOE_TC_MAX_WORK(T)] i32 */
    uint16_t *exp_act,               /* [T * 8, 512] bf16 */
    uint16_t *exp_out,               /* [T * 8, 2048] bf16 */
    uint16_t *moe_out,               /* [T, 2048] bf16 */
    int T,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif

#endif
