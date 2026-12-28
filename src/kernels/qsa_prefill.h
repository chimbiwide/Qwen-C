#ifndef QWEN_KERNELS_QSA_PREFILL_H
#define QWEN_KERNELS_QSA_PREFILL_H

#include "../kv_tiered.h"

#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Stage 6 parallel QSA indexer prep + Tensor Core 1M indexer scoring + batched top-512 selection.
 * Processes T tokens (up to QW_PREFILL_CHUNK) in sub-batches of <= QW_KV_IDX_BATCH_MAX (64) reusing
 * scores_buf [64, max_blocks] and kv->idx_hist_batch [64, 2048].
 */
cudaError_t qw_qsa_indexer_chunk_i8_fast_mrope(
    const uint16_t *idx_qk,          /* [T, 640] bf16 */
    const uint16_t *idx_q_norm,      /* [128] bf16 */
    const uint16_t *idx_k_norm,      /* [128] bf16 */
    int start_pos,
    int rope_offset,
    const int32_t *d_pos3d,          /* optional [T, 3] device (t,h,w); NULL -> 1D start_pos+t+rope_offset */
    int32_t *d_tail_pos3d,           /* optional [3] device (t,h,w) of open tail_buf[0] */
    int T,
    int max_blocks,
    float eps,
    float rope_theta,
    uint16_t *tail_buf,              /* [4, 128] bf16 */
    int8_t *pooled_k_q,              /* [max_blocks, 128] i8 */
    float *pooled_k_s,               /* [max_blocks] f32 */
    uint16_t *iq_buf,                /* [T, 512] bf16 */
    float *scores_buf,               /* [min(T,64), max_blocks] f32 */
    uint32_t *idx_hist_batch,        /* [64, 2048] u32 */
    int32_t *topk_indices_out,       /* [T, 2051] i32 */
    cudaStream_t stream
);

cudaError_t qw_qsa_indexer_chunk_i8_fast_ex(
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
    int8_t *pooled_k_q,              /* [max_blocks, 128] i8 */
    float *pooled_k_s,               /* [max_blocks] f32 */
    uint16_t *iq_buf,                /* [T, 512] bf16 */
    float *scores_buf,               /* [min(T,64), max_blocks] f32 */
    uint32_t *idx_hist_batch,        /* [64, 2048] u32 */
    int32_t *topk_indices_out,       /* [T, 2051] i32 */
    cudaStream_t stream
);

cudaError_t qw_qsa_indexer_chunk_i8_fast(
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
    float *scores_buf,               /* [min(T,64), max_blocks] f32 */
    uint32_t *idx_hist_batch,        /* [64, 2048] u32 */
    int32_t *topk_indices_out,       /* [T, 2051] i32 */
    cudaStream_t stream
);

/* Update only MTP/QSA pooled_k_q/s + tail_buf for T tokens (skips scoring & top-512 selection). */
cudaError_t qw_qsa_pool_only_chunk_i8_fast_mrope(
    const uint16_t *idx_qk,          /* [T, 640] bf16 */
    const uint16_t *idx_k_norm,      /* [128] bf16 */
    int start_pos,
    int rope_offset,
    const int32_t *d_pos3d,          /* optional [T, 3] device (t,h,w) */
    int32_t *d_tail_pos3d,           /* optional [3] device (t,h,w) of open tail_buf[0] */
    int T,
    int max_blocks,
    float eps,
    float rope_theta,
    uint16_t *tail_buf,              /* [4, 128] bf16 */
    int8_t *pooled_k_q,              /* [max_blocks, 128] i8 */
    float *pooled_k_s,               /* [max_blocks] f32 */
    cudaStream_t stream
);

cudaError_t qw_qsa_pool_only_chunk_i8_fast(
    const uint16_t *idx_qk,          /* [T, 640] bf16 */
    const uint16_t *idx_k_norm,      /* [128] bf16 */
    int start_pos,
    int rope_offset,
    int T,
    int max_blocks,
    float eps,
    float rope_theta,
    uint16_t *tail_buf,              /* [4, 128] bf16 */
    int8_t *pooled_k_q,              /* [max_blocks, 128] i8 */
    float *pooled_k_s,               /* [max_blocks] f32 */
    cudaStream_t stream
);

/* Parallel Q/K/V prep + tiered INT8 KV write across all T tokens (falls back to naive if T/4 > hot_blocks). */
cudaError_t qw_qsa_prep_kv_chunk_i8_fast_mrope(
    const uint16_t *qg_interleaved,  /* [T, 8192] bf16 */
    const uint16_t *k_raw,           /* [T, 512] bf16 */
    const uint16_t *v_raw,           /* [T, 512] bf16 */
    const uint16_t *q_norm,          /* [256] bf16 */
    const uint16_t *k_norm,          /* [256] bf16 */
    int start_pos,
    int rope_offset,
    const int32_t *d_pos3d,          /* optional [T, 3] device (t,h,w) */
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

cudaError_t qw_qsa_prep_kv_chunk_i8_fast_ex(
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

cudaError_t qw_qsa_prep_kv_chunk_i8_fast(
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

/*
 * Stage 6 deduplicated unique-block cold-KV gather + head_dim=256 8:1 GQA Tensor Core sparse FlashAttention.
 * When host_kv_dev != NULL and start_pos + T > hot_blocks * 4, gathers unique cold blocks once over PCIe
 * into kv->cold_stage (up to QW_KV_COLD_STAGE_CAP blocks) before attending from VRAM HBM.
 */
cudaError_t qw_qsa_attn_chunk_i8_fast(
    const uint16_t *q,               /* [T, 4096] bf16 */
    const uint16_t *gate,            /* [T, 4096] bf16 */
    qw_kv_tiered *kv,
    int qsa_layer_idx,
    const int32_t *topk_indices,     /* [T, 2051] */
    uint16_t *attn_gated_out,        /* [T, 4096] bf16 */
    int start_pos,
    int T,
    cudaStream_t stream
);

/*
 * Paged-KV chunked prefill variants (for continuous-batching qw_batch_prefill_chunk):
 *   - When d_blk_table == NULL, identical to the identity-mapped fast variants above.
 *   - When d_blk_table != NULL, maps logical block lb -> pb = d_blk_table[lb];
 *     indexer sorts ascending by logical block ID (bit-exact to B=1!) and emits PHYSICAL token IDs
 *     pb*4+off into topk_indices_out; prep_kv reads pre-set vram_slot[pb] without mutating vram_slot.
 */
cudaError_t qw_qsa_indexer_chunk_i8_paged_mrope(
    const uint16_t *idx_qk,          /* [T, 640] bf16 */
    const uint16_t *idx_q_norm,      /* [128] bf16 */
    const uint16_t *idx_k_norm,      /* [128] bf16 */
    int start_pos,
    int rope_offset,
    const int32_t *d_pos3d,          /* optional [T, 3] device (t,h,w); NULL -> 1D */
    int32_t *d_tail_pos3d,           /* optional [3] device (t,h,w) of open tail_buf[0] */
    const int32_t *d_blk_table,      /* optional [max_blocks] logical->physical map; NULL -> identity */
    int T,
    int max_blocks,
    float eps,
    float rope_theta,
    uint16_t *tail_buf,              /* [4, 128] bf16 */
    int8_t *pooled_k_q,              /* [max_blocks, 128] i8 */
    float *pooled_k_s,               /* [max_blocks] f32 */
    uint16_t *iq_buf,                /* [T, 512] bf16 */
    float *scores_buf,               /* [min(T,64), max_blocks] f32 */
    uint32_t *idx_hist_batch,        /* [64, 2048] u32 */
    int32_t *topk_indices_out,       /* [T, 2051] i32 (PHYSICAL token IDs when d_blk_table != NULL) */
    cudaStream_t stream
);

cudaError_t qw_qsa_pool_only_chunk_i8_paged_mrope(
    const uint16_t *idx_qk,          /* [T, 640] bf16 */
    const uint16_t *idx_k_norm,      /* [128] bf16 */
    int start_pos,
    int rope_offset,
    const int32_t *d_pos3d,          /* optional [T, 3] */
    int32_t *d_tail_pos3d,           /* optional [3] */
    const int32_t *d_blk_table,      /* optional [max_blocks]; NULL -> identity */
    int T,
    int max_blocks,
    float eps,
    float rope_theta,
    uint16_t *tail_buf,              /* [4, 128] bf16 */
    int8_t *pooled_k_q,              /* [max_blocks, 128] i8 */
    float *pooled_k_s,               /* [max_blocks] f32 */
    cudaStream_t stream
);

cudaError_t qw_qsa_prep_kv_chunk_i8_paged_mrope(
    const uint16_t *qg_interleaved,  /* [T, 8192] bf16 (or NULL for K/V-only) */
    const uint16_t *k_raw,           /* [T, 512] bf16 */
    const uint16_t *v_raw,           /* [T, 512] bf16 */
    const uint16_t *q_norm,          /* [256] bf16 (or NULL if qg == NULL) */
    const uint16_t *k_norm,          /* [256] bf16 */
    int start_pos,
    int rope_offset,
    const int32_t *d_pos3d,          /* optional [T, 3] */
    const int32_t *d_blk_table,      /* optional [max_blocks]; NULL -> identity (reads pre-set vram_slot) */
    int T,
    int hot_blocks,
    float eps,
    float rope_theta,
    uint16_t *q_out,                 /* [T, 4096] bf16 (or NULL if qg == NULL) */
    uint16_t *gate_out,              /* [T, 4096] bf16 (or NULL if qg == NULL) */
    qw_kv_block_i8 *vram_kv,         /* [hot_blocks] */
    qw_kv_block_i8 *host_kv_dev,     /* [max_blocks] or NULL */
    const int32_t *vram_slot,        /* [max_blocks] (pre-set by host; never mutated) */
    cudaStream_t stream
);

cudaError_t qw_qsa_attn_chunk_i8_paged(
    const uint16_t *q,               /* [T, 4096] bf16 */
    const uint16_t *gate,            /* [T, 4096] bf16 */
    qw_kv_tiered *kv,
    int qsa_layer_idx,
    const int32_t *topk_indices,     /* [T, 2051] PHYSICAL token indices */
    uint16_t *attn_gated_out,        /* [T, 4096] bf16 */
    int start_pos,
    int T,
    int force_cold_stage,            /* 1 if paged sequence may hold cold host blocks even at small start_pos */
    cudaStream_t stream
);

/*
 * Fused QSA sparse attention + group-128 INT8 quant of gated attention output directly into
 * (out_q [T, 4096], out_s [T, 32]) for o_proj W8A8. attn_gated_out may be NULL when out_q && out_s
 * are non-NULL to skip the [T, 4096] bf16 store completely!
 */
cudaError_t qw_qsa_attn_chunk_i8_paged_quant(
    const uint16_t *q,               /* [T, 4096] bf16 */
    const uint16_t *gate,            /* [T, 4096] bf16 */
    qw_kv_tiered *kv,
    int qsa_layer_idx,
    const int32_t *topk_indices,     /* [T, 2051] PHYSICAL token indices */
    uint16_t *attn_gated_out,        /* optional [T, 4096] bf16 (NULL = skip BF16 store when quanting) */
    int8_t *out_q,                   /* optional [T, 4096] i8 */
    float *out_s,                    /* optional [T, 32] f32 */
    int start_pos,
    int T,
    int force_cold_stage,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif

#endif
