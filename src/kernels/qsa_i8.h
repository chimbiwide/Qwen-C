#ifndef QWEN_KERNELS_QSA_I8_H
#define QWEN_KERNELS_QSA_I8_H

#include "../kv_tiered.h"

#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* --- Stage 5 naive twins & chunked prefill (T <= 64) for INT8 tiered KV + INT8 1M indexer --- */

cudaError_t qw_qsa_indexer_chunk_i8_naive_ex(
    const uint16_t *idx_qk,          /* [T, 640] bf16 */
    const uint16_t *idx_q_norm,      /* [128] bf16 */
    const uint16_t *idx_k_norm,      /* [128] bf16 */
    int start_pos,
    int rope_offset,
    int T,
    int max_blocks,
    float eps,
    float rope_theta,
    uint16_t *tail_buf,              /* [4, 128] bf16 */
    int32_t *d_tail_pos3d,           /* optional [3] device (t,h,w) of open tail_buf[0] */
    int8_t *pooled_k_q,              /* [max_blocks, 128] i8 */
    float *pooled_k_s,               /* [max_blocks] f32 */
    uint16_t *iq_buf,                /* [T, 512] bf16 */
    float *scores_buf,               /* [T, max_blocks] f32 */
    int32_t *topk_indices_out,       /* [T, 2051] i32 */
    cudaStream_t stream
);

cudaError_t qw_qsa_indexer_chunk_i8_naive(
    const uint16_t *idx_qk,          /* [T, 640] bf16 */
    const uint16_t *idx_q_norm,      /* [128] bf16 */
    const uint16_t *idx_k_norm,      /* [128] bf16 */
    int start_pos,
    int T,
    int max_blocks,
    float eps,
    float rope_theta,
    uint16_t *tail_buf,              /* [4, 128] bf16 */
    int8_t *pooled_k_q,              /* [max_blocks, 128] i8 */
    float *pooled_k_s,               /* [max_blocks] f32 */
    uint16_t *iq_buf,                /* [T, 512] bf16 */
    float *scores_buf,               /* [T, max_blocks] f32 */
    int32_t *topk_indices_out,       /* [T, 2051] i32 */
    cudaStream_t stream
);

cudaError_t qw_qsa_prep_kv_chunk_i8_naive_ex(
    const uint16_t *qg_interleaved,  /* [T, 8192] bf16 */
    const uint16_t *k_raw,           /* [T, 512] bf16 */
    const uint16_t *v_raw,           /* [T, 512] bf16 */
    const uint16_t *q_norm,          /* [256] bf16 */
    const uint16_t *k_norm,          /* [256] bf16 */
    int start_pos,
    int rope_offset,
    int T,
    int hot_blocks,
    float eps,
    float rope_theta,
    uint16_t *q_out,                 /* [T, 4096] bf16 */
    uint16_t *gate_out,              /* [T, 4096] bf16 */
    qw_kv_block_i8 *vram_kv,         /* [hot_blocks] */
    qw_kv_block_i8 *host_kv_dev,     /* [max_blocks] or NULL */
    int32_t *vram_slot,              /* [max_blocks] */
    cudaStream_t stream
);

cudaError_t qw_qsa_prep_kv_chunk_i8_naive(
    const uint16_t *qg_interleaved,  /* [T, 8192] bf16 */
    const uint16_t *k_raw,           /* [T, 512] bf16 */
    const uint16_t *v_raw,           /* [T, 512] bf16 */
    const uint16_t *q_norm,          /* [256] bf16 */
    const uint16_t *k_norm,          /* [256] bf16 */
    int start_pos,
    int T,
    int hot_blocks,
    float eps,
    float rope_theta,
    uint16_t *q_out,                 /* [T, 4096] bf16 */
    uint16_t *gate_out,              /* [T, 4096] bf16 */
    qw_kv_block_i8 *vram_kv,         /* [hot_blocks] */
    qw_kv_block_i8 *host_kv_dev,     /* [max_blocks] or NULL */
    int32_t *vram_slot,              /* [max_blocks] */
    cudaStream_t stream
);

cudaError_t qw_qsa_attn_chunk_i8_naive(
    const uint16_t *q,               /* [T, 4096] bf16 */
    const uint16_t *gate,            /* [T, 4096] bf16 */
    const qw_kv_block_i8 *vram_kv,
    const qw_kv_block_i8 *host_kv_dev,
    const int32_t *vram_slot,
    const int32_t *topk_indices,     /* [T, 2051] */
    uint16_t *attn_gated_out,        /* [T, 4096] bf16 */
    int T,
    cudaStream_t stream
);

/* --- Fast CUDA-Graph-safe Stage 5 decode kernels (n = 1, 1M tiered INT8 KV & indexer) --- */

cudaError_t qw_qsa_prep_all_i8_fast_delta(
    const uint16_t *qg_interleaved,  /* [8192] bf16 */
    const uint16_t *k_raw,           /* [512] bf16 */
    const uint16_t *v_raw,           /* [512] bf16 */
    const uint16_t *idx_qk,          /* [640] bf16 */
    const uint16_t *q_norm,          /* [256] bf16 */
    const uint16_t *k_norm,          /* [256] bf16 */
    const uint16_t *idx_q_norm,      /* [128] bf16 */
    const uint16_t *idx_k_norm,      /* [128] bf16 */
    const int *d_pos,                /* device pointer to current KV slot pos */
    const int *d_rope_delta,         /* optional device scalar M-RoPE delta (NULL -> 0) */
    int rope_offset,                 /* 0 for trunk, 1 for MTP layer 0 */
    int hot_blocks,
    float eps,
    float rope_theta,
    uint16_t *q_out,                 /* [4096] bf16 */
    uint16_t *gate_out,              /* [4096] bf16 */
    qw_kv_block_i8 *vram_kv,         /* [hot_blocks] */
    qw_kv_block_i8 *host_kv_dev,     /* [max_blocks] or NULL */
    int32_t *vram_slot,              /* [max_blocks] */
    uint16_t *iq_out,                /* [512] bf16 */
    uint16_t *tail_buf,              /* [4, 128] bf16 */
    int32_t *d_tail_pos3d,           /* optional [3] device (t,h,w) of open tail_buf[0] */
    int8_t *pooled_k_q,              /* [max_blocks, 128] i8 */
    float *pooled_k_s,               /* [max_blocks] f32 */
    cudaStream_t stream
);

cudaError_t qw_qsa_prep_all_i8_fast_ex(
    const uint16_t *qg_interleaved,  /* [8192] bf16 */
    const uint16_t *k_raw,           /* [512] bf16 */
    const uint16_t *v_raw,           /* [512] bf16 */
    const uint16_t *idx_qk,          /* [640] bf16 */
    const uint16_t *q_norm,          /* [256] bf16 */
    const uint16_t *k_norm,          /* [256] bf16 */
    const uint16_t *idx_q_norm,      /* [128] bf16 */
    const uint16_t *idx_k_norm,      /* [128] bf16 */
    const int *d_pos,                /* device pointer to current KV slot pos */
    int rope_offset,                 /* 0 for trunk, 1 for MTP layer 0 */
    int hot_blocks,
    float eps,
    float rope_theta,
    uint16_t *q_out,                 /* [4096] bf16 */
    uint16_t *gate_out,              /* [4096] bf16 */
    qw_kv_block_i8 *vram_kv,         /* [hot_blocks] */
    qw_kv_block_i8 *host_kv_dev,     /* [max_blocks] or NULL */
    int32_t *vram_slot,              /* [max_blocks] */
    uint16_t *iq_out,                /* [512] bf16 */
    uint16_t *tail_buf,              /* [4, 128] bf16 */
    int8_t *pooled_k_q,              /* [max_blocks, 128] i8 */
    float *pooled_k_s,               /* [max_blocks] f32 */
    cudaStream_t stream
);

cudaError_t qw_qsa_prep_all_i8_fast(
    const uint16_t *qg_interleaved,  /* [8192] bf16 */
    const uint16_t *k_raw,           /* [512] bf16 */
    const uint16_t *v_raw,           /* [512] bf16 */
    const uint16_t *idx_qk,          /* [640] bf16 */
    const uint16_t *q_norm,          /* [256] bf16 */
    const uint16_t *k_norm,          /* [256] bf16 */
    const uint16_t *idx_q_norm,      /* [128] bf16 */
    const uint16_t *idx_k_norm,      /* [128] bf16 */
    const int *d_pos,                /* device pointer to current pos */
    int hot_blocks,
    float eps,
    float rope_theta,
    uint16_t *q_out,                 /* [4096] bf16 */
    uint16_t *gate_out,              /* [4096] bf16 */
    qw_kv_block_i8 *vram_kv,         /* [hot_blocks] */
    qw_kv_block_i8 *host_kv_dev,     /* [max_blocks] or NULL */
    int32_t *vram_slot,              /* [max_blocks] */
    uint16_t *iq_out,                /* [512] bf16 */
    uint16_t *tail_buf,              /* [4, 128] bf16 */
    int8_t *pooled_k_q,              /* [max_blocks, 128] i8 */
    float *pooled_k_s,               /* [max_blocks] f32 */
    cudaStream_t stream
);

/*
 * Batched CUDA-Graph-safe Stage 5 decode prep for B consecutive tokens (1 <= B <= 8):
 *   Token b in [0..B-1] uses KV slot pos = (*d_pos_start) + b and rpos = pos + delta + rope_offset.
 *   Supports both full trunk QSA (qg_interleaved != NULL) and KV-only MTP (qg_interleaved == NULL).
 */
cudaError_t qw_qsa_prep_all_i8_batch_fast(
    const uint16_t *qg_interleaved,  /* [B, 8192] bf16 (or NULL for KV-only) */
    const uint16_t *k_raw,           /* [B, 512] bf16 */
    const uint16_t *v_raw,           /* [B, 512] bf16 */
    const uint16_t *idx_qk,          /* [B, 640] bf16 */
    const uint16_t *q_norm,          /* [256] bf16 (or NULL for KV-only) */
    const uint16_t *k_norm,          /* [256] bf16 */
    const uint16_t *idx_q_norm,      /* [128] bf16 (or NULL for KV-only) */
    const uint16_t *idx_k_norm,      /* [128] bf16 */
    const int *d_pos_start,          /* device pointer to token 0's KV slot pos */
    const int *d_rope_delta,         /* optional device scalar M-RoPE delta (NULL -> 0) */
    int rope_offset,                 /* 0 for trunk, 1 for MTP layer 0 */
    int hot_blocks,
    float eps,
    float rope_theta,
    uint16_t *q_out,                 /* [B, 4096] bf16 (or NULL for KV-only) */
    uint16_t *gate_out,              /* [B, 4096] bf16 (or NULL for KV-only) */
    qw_kv_block_i8 *vram_kv,         /* [hot_blocks] */
    qw_kv_block_i8 *host_kv_dev,     /* [max_blocks] or NULL */
    int32_t *vram_slot,              /* [max_blocks] */
    uint16_t *iq_out,                /* [B, 512] bf16 (or NULL for KV-only) */
    uint16_t *tail_buf,              /* [4, 128] bf16 */
    int32_t *d_tail_pos3d,           /* optional [3] device (t,h,w) of open tail_buf[0] */
    int8_t *pooled_k_q,              /* [max_blocks, 128] i8 */
    float *pooled_k_s,               /* [max_blocks] f32 */
    int B,
    cudaStream_t stream
);

cudaError_t qw_qsa_indexer_score_and_topk_i8_fast(
    const uint16_t *iq,              /* [512] bf16 */
    const int8_t *pooled_k_q,        /* [max_blocks, 128] i8 */
    const float *pooled_k_s,         /* [max_blocks] f32 */
    const int *d_pos,
    float *scores_buf,               /* [max_blocks] f32 */
    uint32_t *idx_hist11,            /* [2048] u32 */
    uint32_t *idx_meta,              /* [8] u32 */
    int32_t *idx_strict_blk,         /* [512] i32 */
    int32_t *idx_eq_blk,             /* [65536] i32 */
    uint32_t *idx_eq_key,            /* [65536] u32 */
    int32_t *topk_indices_out,       /* [2051] i32 */
    cudaStream_t stream
);

cudaError_t qw_qsa_attn_step_i8_fast(
    const uint16_t *q,               /* [4096] bf16 */
    const uint16_t *gate,            /* [4096] bf16 */
    const qw_kv_block_i8 *vram_kv,
    const qw_kv_block_i8 *host_kv_dev,
    const int32_t *vram_slot,
    const int32_t *topk_indices,     /* [2051] */
    float *m_part,                   /* [16 * QW_QSA_ATTN_SPLITS] */
    float *l_part,                   /* [16 * QW_QSA_ATTN_SPLITS] */
    float *o_part,                   /* [16 * QW_QSA_ATTN_SPLITS * 256] */
    uint16_t *attn_gated_out,        /* [4096] bf16 */
    cudaStream_t stream
);

cudaError_t qw_qsa_attn_step_i8_batch_fast(
    const uint16_t *q,               /* [B, 4096] bf16 */
    const uint16_t *gate,            /* [B, 4096] bf16 */
    const qw_kv_block_i8 *vram_kv,
    const qw_kv_block_i8 *host_kv_dev,
    const int32_t *vram_slot,
    const int32_t *topk_indices,     /* [B, 2051] */
    float *m_part,                   /* [B, 16 * QW_QSA_ATTN_SPLITS] */
    float *l_part,                   /* [B, 16 * QW_QSA_ATTN_SPLITS] */
    float *o_part,                   /* [B, 16 * QW_QSA_ATTN_SPLITS * 256] */
    uint16_t *attn_gated_out,        /* [B, 4096] bf16 */
    int B,
    cudaStream_t stream
);

/*
 * CUDA-Graph-capturable tiered Split-KV attention with cross-session cold-block VRAM staging (1 <= B <= 8):
 *   1. Deduplicates cold blocks (vram_slot[pb] < 0) across all B tokens via cold_seen/cold_map/cold_list/cold_cnt.
 *   2. Burst-copies unique cold blocks from host_kv_dev -> cold_stage in VRAM via coalesced 128B uint4 loads.
 *   3. Runs 0-ULP identical Split-KV attention reading hot blocks from vram_kv and staged cold blocks from cold_stage.
 *   4. Performs sparse O(*cold_cnt) reset of cold_map, cold_seen, and *cold_cnt for the next QSA layer.
 * Delegates directly to qw_qsa_attn_step_i8_batch_fast when any cold staging pointer or host_kv_dev is NULL.
 */
cudaError_t qw_qsa_attn_step_i8_batch_tiered(
    const uint16_t *q,
    const uint16_t *gate,
    const qw_kv_block_i8 *vram_kv,
    const qw_kv_block_i8 *host_kv_dev,
    const int32_t *vram_slot,
    const int32_t *topk_indices,
    uint32_t *cold_seen,
    int32_t *cold_map,
    int32_t *cold_list,
    uint32_t *cold_cnt,
    qw_kv_block_i8 *cold_stage,
    float *m_part,
    float *l_part,
    float *o_part,
    uint16_t *attn_gated_out,
    int B,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif

#endif
