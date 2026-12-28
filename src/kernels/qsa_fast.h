#ifndef QWEN_KERNELS_QSA_FAST_H
#define QWEN_KERNELS_QSA_FAST_H

#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QW_QSA_ATTN_SPLITS 32

/*
 * CUDA-Graph-safe fused QSA prep (replaces 9 launches + 1 memcpy):
 *   - splits qg[16, 512] -> q[16, 256] + gate[16, 256], applies q_norm + partial RoPE(*d_pos)
 *   - applies k_norm + partial RoPE(*d_pos) to k_raw[2, 256] -> k_cache[*d_pos]
 *   - copies v_raw[2, 256] -> v_cache[*d_pos]
 *   - applies idx_q_norm + partial RoPE(*d_pos) to idx_qk[0..511] -> iq[4, 128]
 *   - updates tail_buf[*d_pos & 3] from idx_qk[512..639]; if (*d_pos & 3) == 3, pools + norm + RoPE(*d_pos - 3)
 */
cudaError_t qw_qsa_prep_all_fast(
    const uint16_t *qg_interleaved,
    const uint16_t *k_raw,
    const uint16_t *v_raw,
    const uint16_t *idx_qk,
    const uint16_t *q_norm,
    const uint16_t *k_norm,
    const uint16_t *idx_q_norm,
    const uint16_t *idx_k_norm,
    const int *d_pos,
    float eps,
    float rope_theta,
    uint16_t *q_out,
    uint16_t *gate_out,
    uint16_t *k_cache,
    uint16_t *v_cache,
    uint16_t *iq_out,
    uint16_t *tail_buf,
    uint16_t *pooled_k_cache,
    cudaStream_t stream
);

/*
 * CUDA-Graph-safe QSA indexer scoring (persistent fixed grid, early-exit when num_complete <= 512)
 * + exact 4-pass 8-bit radix top-512 block selection + tail expansion into topk_indices_out[2051].
 */
cudaError_t qw_qsa_indexer_score_and_topk_fast(
    const uint16_t *iq,
    const uint16_t *pooled_k_cache,
    const int *d_pos,
    float *scores_buf,
    int32_t *topk_indices_out,
    cudaStream_t stream
);

/*
 * 8:1 GQA FlashDecoding Split-KV sparse attention (head_dim=256, <=2051 selected tokens):
 *   - Reads K and V ONCE per KV head (8x DRAM traffic reduction vs naive) using uint4 loads.
 *   - Splits selected tokens across QW_QSA_ATTN_SPLITS (32) splits -> 64 blocks on 82 SMs.
 *   - Combines partial (m, l, o) and multiplies by sigmoid(gate) -> attn_gated_out[16, 256].
 * Preconditions:
 *   - q, k_cache, v_cache must be 16-byte aligned (guaranteed for cudaMalloc / 64B packed layout).
 *   - topk_indices[0..2047] must be packed contiguously in 4-token blocks (valid prefix followed
 *     by -1 sentinels) and tail slots in [2048..2050], as produced by indexer_select_topk.
 * Scratch requirements:
 *   m_part: [16 * QW_QSA_ATTN_SPLITS] float
 *   l_part: [16 * QW_QSA_ATTN_SPLITS] float
 *   o_part: [16 * QW_QSA_ATTN_SPLITS * 256] float
 */
cudaError_t qw_qsa_attn_step_fast(
    const uint16_t *q,
    const uint16_t *gate,
    const uint16_t *k_cache,
    const uint16_t *v_cache,
    const int32_t *topk_indices,
    float *m_part,
    float *l_part,
    float *o_part,
    uint16_t *attn_gated_out,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif

#endif
