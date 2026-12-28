#ifndef QWEN_KERNELS_QSA_H
#define QWEN_KERNELS_QSA_H

#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QW_QSA_BUDGET_BLOCKS 512
#define QW_QSA_TOPK_LEN 2051 /* 512 * 4 + 3 tail slots */

/*
 * Exact Qwen4MoeTextQSAIndexer.forward (modeling_qwen4_moe.py:1292-1360) for 1 token at `pos`:
 *   idx_qk [640] bf16 = iq[4,128] | ik_raw[128]
 *   tail_buf [4, 128] bf16 (state across positions within a 4-token block)
 *   pooled_k_cache [max_blocks, 128] bf16 (written when (pos & 3) == 3)
 *   scores_buf [max_blocks] f32 (scratch)
 *   topk_indices_out [2051] int32 (-1 padded)
 */
cudaError_t qw_qsa_indexer_step_naive(
    const uint16_t *idx_qk,
    const uint16_t *idx_q_norm,
    const uint16_t *idx_k_norm,
    int pos,
    int max_blocks,
    float eps,
    float rope_theta,
    uint16_t *tail_buf,
    uint16_t *pooled_k_cache,
    uint16_t *iq_scratch,
    float *scores_buf,
    int32_t *topk_indices_out,
    cudaStream_t stream
);

/*
 * Prepares Q [16, 256], gate [16, 256], and appends normed+RoPE K [2, 256] and V [2, 256]
 * into the BF16 KV cache at `pos` (layout [max_seq, 2, 256] bf16).
 */
cudaError_t qw_qsa_prep_kv_step_naive(
    const uint16_t *qg_interleaved, /* [16, 512] bf16: per-head [Q(256) | gate(256)] */
    const uint16_t *k_raw,          /* [2, 256] bf16 */
    const uint16_t *v_raw,          /* [2, 256] bf16 */
    const uint16_t *q_norm,         /* [256] bf16 */
    const uint16_t *k_norm,         /* [256] bf16 */
    int pos,
    float eps,
    float rope_theta,
    uint16_t *q_out,                /* [16, 256] bf16 */
    uint16_t *gate_out,             /* [16, 256] bf16 */
    uint16_t *k_cache,              /* [max_seq, 2, 256] bf16 */
    uint16_t *v_cache,              /* [max_seq, 2, 256] bf16 */
    cudaStream_t stream
);

/*
 * Sparse GQA over selected topk_indices [2051] followed by elementwise * sigmoid(gate).
 * Outputs attn_gated [16, 256] bf16 (caller applies o_proj).
 */
cudaError_t qw_qsa_attn_step_naive(
    const uint16_t *q,              /* [16, 256] bf16 */
    const uint16_t *gate,           /* [16, 256] bf16 */
    const uint16_t *k_cache,        /* [max_seq, 2, 256] bf16 */
    const uint16_t *v_cache,        /* [max_seq, 2, 256] bf16 */
    const int32_t *topk_indices,    /* [2051] int32 */
    uint16_t *attn_gated_out,       /* [16, 256] bf16 */
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif

#endif
