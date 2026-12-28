#ifndef QWEN_KERNELS_GDN_WY_H
#define QWEN_KERNELS_GDN_WY_H

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QW_GDN_WY_CHUNK 64
#define QW_GDN_WY_MAX_BATCH 1024

/*
 * Workspace bytes required for qw_gdn_wy_chunk_tc (capped at QW_GDN_WY_MAX_BATCH = 1024 tokens;
 * larger T is processed automatically in back-to-back 1024-token batches sharing the same workspace).
 */
size_t qw_gdn_wy_workspace_bytes(int max_T);

/* 2D parallel vectorized causal depthwise conv1d (kernel=4) + SiLU + state update for chunked prefill. */
cudaError_t qw_gdn_conv1d_chunk_fast(
    const uint16_t *qkv_in,          /* [T, 8192] bf16 */
    const uint16_t *conv_w,          /* [8192, 4] bf16 */
    uint16_t *conv_state,            /* [8192, 3] bf16 (updated in-place) */
    uint16_t *qkv_out,               /* [T, 8192] bf16 */
    int T,
    cudaStream_t stream
);

/*
 * Stage 6 chunkwise WY-representation Gated DeltaNet on sm_86 TF32 Tensor Cores.
 * Matches transformers torch_chunk_gated_delta_rule (chunk_size=64) and qw_gdn_recurrent_chunk_naive.
 *   qkv_conv: [T, 8192] bf16 (Q[16,128], K[16,128], V[32,128])
 *   b, a:     [T, 32] bf16
 *   a_log, dt_bias: [32] bf16
 *   state:    [32, 128, 128] fp32 (updated in-place)
 *   core_out: [T, 4096] bf16
 *   workspace: device buffer >= qw_gdn_wy_workspace_bytes(T), 16-byte aligned.
 */
cudaError_t qw_gdn_wy_chunk_tc(
    const uint16_t *qkv_conv,
    const uint16_t *b,
    const uint16_t *a,
    const uint16_t *a_log,
    const uint16_t *dt_bias,
    float *state,
    uint16_t *core_out,
    void *workspace,
    int T,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif

#endif
