#ifndef QWEN_KERNELS_VISION_H
#define QWEN_KERNELS_VISION_H

#include "../weights.h"

#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int initialized;
    cudaStream_t copy_stream;
    cudaEvent_t dma_done[2];
    cudaEvent_t comp_done[2];
    uint8_t *d_stage;       /* max(2 * block_stride, merger_bytes) ~ 59 MiB */
    size_t stage_bytes;
    uint8_t *d_act_pool;    /* lazily cached activation workspace (capped <= 128 MiB & VRAM headroom) */
    size_t act_pool_bytes;
} qw_vision_runtime;

int qw_vision_runtime_init(qw_vision_runtime *rt, const qw_vision_weights *vw);
void qw_vision_runtime_free(qw_vision_runtime *rt);

/*
 * Exact BF16 Qwen4 Vision Transformer encoder (27 blocks, double-buffered PCIe streaming,
 * sm_86 Tensor Core GEMMs + BF16 Tensor Core FlashAttention d=72):
 *   h_patches_bf16: [grid_h * grid_w, 1536] bf16 on host (spatial-merge-block patch order).
 *   h_out_embeds_bf16: [(grid_h * grid_w) / 4, 2048] bf16 on host.
 *   d_out_last_h_opt: optional [grid_h * grid_w, 1152] bf16 on host for unit-test inspection (NULL in normal use).
 */
int qw_vision_encode_bf16(
    qw_vision_runtime *rt,
    const qw_vision_weights *vw,
    const uint16_t *h_patches_bf16,
    int grid_h,
    int grid_w,
    uint16_t *h_out_embeds_bf16,
    uint16_t *h_out_last_h_opt,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif

#endif
