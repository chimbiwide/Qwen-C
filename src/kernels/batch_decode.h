#ifndef QWEN_KERNELS_BATCH_DECODE_H
#define QWEN_KERNELS_BATCH_DECODE_H

#include "../kv_tiered.h"

#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QW_BATCH_MAX 4
#define QW_BATCH_MAX_SEQS 4
#define QW_BATCH_SPEC_MAX_M 8

/*
 * CUDA-Graph-capture-safe per-step descriptor (updated via 1 async H2D memcpy per step, ~112 bytes).
 * Captured graphs for B=2,3,4 work across ANY active subset of physical state slots seq_slot[0..B-1]
 * in [0..3], with independent pos, rope_delta, mtp_pos, and paged logical->physical block tables.
 */
typedef struct {
    int B;                                     /* active batch size in [1..QW_BATCH_MAX] */
    int seq_slot[QW_BATCH_MAX];                /* physical state slot index in [0..QW_BATCH_MAX-1] */
    int pos[QW_BATCH_MAX];                     /* current logical KV token position for item b */
    int rope_delta[QW_BATCH_MAX];              /* scalar M-RoPE delta for item b */
    int mtp_pos[QW_BATCH_MAX];                 /* MTP KV pos (= pos[b]-1, or -1 to skip item b) */
    const int32_t *blk_table[QW_BATCH_MAX];    /* device logical->physical block table (NULL = identity) */
} qw_batch_step_desc;

/*
 * CUDA-Graph-capture-safe batched speculative verify descriptor (n_seqs in 1..4, M in 1..8).
 * Each active sequence b in [0..n_seqs-1] owns seq_n_toks[b] in {1, 2} contiguous rows starting at seq_m0[b].
 */
typedef struct {
    int n_seqs;                                          /* active sequences in [1..QW_BATCH_MAX] */
    int M;                                               /* total token rows in [1..QW_BATCH_SPEC_MAX_M] */
    int seq_slot[QW_BATCH_MAX];                          /* physical seq slot index in [0..3] */
    int seq_m0[QW_BATCH_MAX];                            /* base token row index in [0..M-1] */
    int seq_n_toks[QW_BATCH_MAX];                        /* 1 or 2 (if 2, draft row is seq_m0[b] + 1) */
    int seq_pos[QW_BATCH_MAX];                           /* base logical KV pos for sequence b */
    int seq_rope_delta[QW_BATCH_MAX];                    /* scalar M-RoPE delta for sequence b (+1 for MTP) */
    const int32_t *seq_blk_table[QW_BATCH_MAX];          /* device logical->physical block table */
    int tok_seq_slot[QW_BATCH_SPEC_MAX_M];               /* physical seq slot index for row m */
    int tok_pos[QW_BATCH_SPEC_MAX_M];                    /* logical KV pos for row m */
    int tok_rope_delta[QW_BATCH_SPEC_MAX_M];             /* scalar M-RoPE delta for row m */
    const int32_t *tok_blk_table[QW_BATCH_SPEC_MAX_M];   /* device logical->physical block table for row m */
} qw_batch_spec_desc;

/* --- 1. Batched Embed, Slot Gather/Scatter & Hyper-Connections (B in 1..4, 0-ULP bit-exact to B=1) --- */

cudaError_t qw_batch_embed_repeat_hc(
    const uint16_t *embed_batch,       /* [B, 2048] bf16 */
    uint16_t *res_hc_out,              /* [B, 8192] bf16 */
    int B,
    cudaStream_t stream
);

cudaError_t qw_batch_gather_res_hc(
    uint16_t *const src_slots[QW_BATCH_MAX], /* 4 physical slots, each [8192] bf16 */
    const qw_batch_step_desc *d_desc,
    uint16_t *dst_batch,                     /* [B, 8192] bf16 */
    int B,
    cudaStream_t stream
);

cudaError_t qw_batch_scatter_res_hc(
    const uint16_t *src_batch,               /* [B, 8192] bf16 */
    uint16_t *const dst_slots[QW_BATCH_MAX], /* 4 physical slots, each [8192] bf16 */
    const qw_batch_step_desc *d_desc,
    int B,
    cudaStream_t stream
);

cudaError_t qw_batch_scatter_final_hidden(
    const uint16_t *src_batch,               /* [B, 2048] bf16 */
    uint16_t *const dst_slots[QW_BATCH_MAX], /* 4 physical slots, each [2048] bf16 */
    const qw_batch_step_desc *d_desc,
    int B,
    cudaStream_t stream
);

cudaError_t qw_batch_hc_norm_scatter(
    uint16_t *res_hc,                  /* [B, 8192] bf16 */
    const uint16_t *branch,            /* [B, 2048] bf16 or NULL if do_scatter == 0 */
    const uint16_t *inject,            /* [B, 4] bf16 or NULL if do_scatter == 0 */
    const uint16_t *hc_norm,           /* [8192] bf16 */
    uint16_t *xn_out,                  /* [B, 8192] bf16 */
    int B,
    int do_scatter,
    float eps,
    cudaStream_t stream
);

cudaError_t qw_batch_hc_mix_from_xn_i8(
    const uint16_t *xn,                /* [B, 8192] bf16 */
    const int8_t *mix_down_q, const float *mix_down_s,
    const int8_t *mix_up_q, const float *mix_up_s,
    const int8_t *block_inject_q, const float *block_inject_s,
    uint16_t *mixed_out,               /* [B, 2048] bf16 */
    uint16_t *inject_out,              /* [B, 4] bf16 or NULL */
    uint16_t *lo_buf,                  /* [B, 256] bf16 */
    int B,
    cudaStream_t stream
);

cudaError_t qw_batch_hc_mix_i8(
    const uint16_t *res_hc,
    const uint16_t *hc_norm,
    const int8_t *mix_down_q, const float *mix_down_s,
    const int8_t *mix_up_q, const float *mix_up_s,
    const int8_t *block_inject_q, const float *block_inject_s,
    uint16_t *mixed_out,
    uint16_t *inject_out,
    uint16_t *xn_buf,
    uint16_t *lo_buf,
    int B,
    float eps,
    cudaStream_t stream
);

/* --- 2. Batched Dense INT8 Linear Ops (reads INT8 weights ONCE across all B=1..4 seqs) --- */

cudaError_t qw_batch_gemv_i8(
    const int8_t *W_q, const float *W_s,
    const uint16_t *X, uint16_t *Y_bf16,
    int B, int M, int K,
    cudaStream_t stream
);

cudaError_t qw_batch_gemv_i8_to_f32(
    const int8_t *W_q, const float *W_s,
    const uint16_t *X, float *Y_f32,
    int B, int M, int K,
    cudaStream_t stream
);

cudaError_t qw_batch_gemv2_i8(
    const int8_t *W0_q, const float *W0_s, uint16_t *Y0, int M0,
    const int8_t *W1_q, const float *W1_s, uint16_t *Y1, int M1,
    const uint16_t *X, int B, int K,
    cudaStream_t stream
);

cudaError_t qw_batch_gemv4_i8(
    const int8_t *W0_q, const float *W0_s, uint16_t *Y0, int M0,
    const int8_t *W1_q, const float *W1_s, uint16_t *Y1, int M1,
    const int8_t *W2_q, const float *W2_s, uint16_t *Y2, int M2,
    const int8_t *W3_q, const float *W3_s, uint16_t *Y3, int M3,
    const uint16_t *X, int B, int K,
    cudaStream_t stream
);

/* --- 3. Batched Multi-Seq PLE Step (per-seq dilated conv state, zero bleed) --- */

cudaError_t qw_batch_ple_step_i8(
    const uint8_t *ple_fp8,                            /* [B, 2048] fp8 */
    uint16_t *res_hc,                                  /* [B, 8192] bf16 */
    const int8_t *key_proj_q, const float *key_proj_s,
    const int8_t *value_proj_q, const float *value_proj_s,
    const uint16_t *norm_key, const uint16_t *norm_query,
    const uint16_t *norm_conv, const uint16_t *conv1d_w,
    uint16_t *const conv_state_slots[QW_BATCH_MAX],    /* 4 physical slots, each [8192, 9] bf16 */
    const qw_batch_step_desc *d_desc,
    uint16_t *ple_out,                                 /* optional [B, 8192] bf16 or NULL */
    uint16_t *buf_emb,                                 /* [B, 2048] bf16 */
    uint16_t *buf_key,                                 /* [B, 8192] bf16 */
    uint16_t *buf_query,                               /* [B, 8192] bf16 */
    uint16_t *buf_val,                                 /* [B, 2048] bf16 */
    uint16_t *buf_gated,                               /* [B, 8192] bf16 */
    uint16_t *buf_norm_conv,                           /* [B, 8192] bf16 */
    int add_to_res_hc,
    int B,
    float eps,
    cudaStream_t stream
);

/* --- 4. Batched Multi-Seq GDN Step (per-seq independent S[slot] & conv[slot], zero bleed) --- */

cudaError_t qw_batch_gdn_conv1d_step(
    const uint16_t *qkv_in,                            /* [B, 8192] bf16 */
    const uint16_t *conv_w,                            /* [8192, 4] bf16 */
    uint16_t *const conv_state_slots[QW_BATCH_MAX],    /* 4 physical slots, each [8192, 3] bf16 */
    const qw_batch_step_desc *d_desc,
    uint16_t *qkv_out,                                 /* [B, 8192] bf16 */
    int B,
    cudaStream_t stream
);

cudaError_t qw_batch_gdn_recurrent_step(
    const uint16_t *qkv_conv,                          /* [B, 8192] bf16 */
    const uint16_t *b_in,                              /* [B, 32] bf16 */
    const uint16_t *a_in,                              /* [B, 32] bf16 */
    const uint16_t *a_log,                             /* [32] bf16 */
    const uint16_t *dt_bias,                           /* [32] bf16 */
    float *const state_slots[QW_BATCH_MAX],            /* 4 physical slots, each [32, 128, 128] f32 */
    const qw_batch_step_desc *d_desc,
    uint16_t *core_out,                                /* [B, 4096] bf16 */
    int B,
    cudaStream_t stream
);

cudaError_t qw_batch_gdn_rmsnorm_gated(
    const uint16_t *x,                                 /* [B, 4096] bf16 */
    const uint16_t *z,                                 /* [B, 4096] bf16 */
    const uint16_t *w,                                 /* [128] bf16 */
    uint16_t *out,                                     /* [B, 4096] bf16 */
    int B,
    float eps,
    cudaStream_t stream
);

/* --- 5. Batched Multi-Seq Paged-KV QSA (per-seq pos, rope_delta, tail_buf, blk_table) --- */

/*
 * Paged-KV rule:
 *   - When d_desc->blk_table[b] != NULL: host has already populated vram_slot[pb] (>=0 hot, -1 cold);
 *     GPU reads sl = vram_slot[pb] and NEVER mutates vram_slot.
 *   - When d_desc->blk_table[b] == NULL: identity mode (pb = pos >> 2) with ring-buffer vram_slot update.
 *   - When is_mtp_kv_only != 0: uses d_desc->mtp_pos[b] with rope_offset=1, skips items with mtp_pos[b] < 0,
 *     and skips Q/gate/iq (only updates K/V + tail_buf + pooled_k for MTP layer 10).
 */
cudaError_t qw_batch_qsa_prep_all_i8(
    const uint16_t *qg_interleaved,                    /* [B, 8192] bf16 (NULL when is_mtp_kv_only != 0) */
    const uint16_t *k_raw,                             /* [B, 512] bf16 */
    const uint16_t *v_raw,                             /* [B, 512] bf16 */
    const uint16_t *idx_qk,                            /* [B, 640] bf16 */
    const uint16_t *q_norm,                            /* [256] bf16 (NULL when is_mtp_kv_only != 0) */
    const uint16_t *k_norm,                            /* [256] bf16 */
    const uint16_t *idx_q_norm,                        /* [128] bf16 (NULL when is_mtp_kv_only != 0) */
    const uint16_t *idx_k_norm,                        /* [128] bf16 */
    const qw_batch_step_desc *d_desc,
    int is_mtp_kv_only,                                /* 0 = trunk QSA (rope_offset=0); 1 = MTP KV-only (rope_offset=1) */
    int hot_blocks,
    float eps,
    float rope_theta,
    uint16_t *q_out,                                   /* [B, 4096] bf16 (NULL when is_mtp_kv_only != 0) */
    uint16_t *gate_out,                                /* [B, 4096] bf16 (NULL when is_mtp_kv_only != 0) */
    qw_kv_block_i8 *vram_kv,                           /* [hot_blocks] */
    qw_kv_block_i8 *host_kv_dev,                       /* [max_blocks] or NULL */
    int32_t *vram_slot,                                /* [max_blocks] */
    uint16_t *iq_out,                                  /* [B, 512] bf16 (NULL when is_mtp_kv_only != 0) */
    uint16_t *const tail_buf_slots[QW_BATCH_MAX],      /* 4 physical slots, each [4, 128] bf16 */
    int32_t *const tail_pos3d_slots[QW_BATCH_MAX],     /* optional 4 slots, each [3] i32 (array or entries may be NULL) */
    int8_t *pooled_k_q,                                /* [max_blocks, 128] i8 */
    float *pooled_k_s,                                 /* [max_blocks] f32 */
    int B,
    cudaStream_t stream
);

/*
 * Scores each seq b strictly over its own logical blocks [0 .. (pos[b]+1)>>2) via pb = blk_table[b][lb],
 * tie-breaks and sorts ascending by LOGICAL block ID lb (100% bit-exact to B=1!), and outputs PHYSICAL
 * token indices pb*4+off into topk_indices_out[B, 2051] so qw_qsa_attn_step_i8_batch_fast works directly.
 */
cudaError_t qw_batch_qsa_indexer_score_and_topk_i8(
    const uint16_t *iq_batch,                          /* [B, 512] bf16 */
    const int8_t *pooled_k_q,                          /* [max_blocks, 128] i8 */
    const float *pooled_k_s,                           /* [max_blocks] f32 */
    const qw_batch_step_desc *d_desc,
    int max_blocks,
    float *scores_buf,                                 /* [B, max_blocks] f32 */
    uint32_t *idx_hist_batch,                          /* [B, 2048] u32 */
    uint32_t *idx_meta,                                /* [>= 8] u32 */
    int32_t *idx_eq_blk,                               /* [65536] i32 */
    uint32_t *idx_eq_key,                              /* [65536] u32 */
    int32_t *topk_indices_out,                         /* [B, 2051] i32 (PHYSICAL token indices) */
    int B,
    cudaStream_t stream
);

/* --- 6. Batched Multi-Seq MoE (self-contained, 0-ULP bit-exact to B=1) --- */

cudaError_t qw_batch_moe_router_and_shared_gate_up_i8(
    const uint16_t *cur,                               /* [B, 2048] */
    const int8_t *router_gate_q, const float *router_gate_s,
    const int8_t *shared_gate_q, const float *shared_gate_s,
    const int8_t *shared_up_q, const float *shared_up_s,
    const int8_t *shared_gate_inp_q, const float *shared_gate_inp_s,
    uint16_t *router_logits_out,                       /* [B, 256] */
    uint16_t *sh_act_out,                              /* [B, 512] */
    uint16_t *sh_scalar_out,                           /* [B] */
    int B,
    cudaStream_t stream
);

cudaError_t qw_batch_moe_topk_and_gate_up_nvfp4(
    const uint16_t *x,                                 /* [B, 2048] */
    const uint16_t *router_logits,                     /* [B, 256] */
    const uint8_t *gu_qdata, const uint8_t *gu_scales, const float *gu_tscale,
    int32_t *top_idx_out,                              /* [B, 8] */
    uint16_t *top_w_out,                               /* [B, 8] */
    uint16_t *exp_act_out,                             /* [B, 8, 512] */
    int B,
    cudaStream_t stream
);

cudaError_t qw_batch_moe_down_shared_i8_combine(
    const uint16_t *exp_act,                           /* [B, 8, 512] */
    const int32_t *top_idx,                            /* [B, 8] */
    const uint16_t *top_w,                             /* [B, 8] */
    const uint8_t *dn_qdata, const uint8_t *dn_scales, const float *dn_tscale,
    const uint16_t *sh_act,                            /* [B, 512] */
    const int8_t *shared_down_q, const float *shared_down_s,
    const uint16_t *sh_scalar,                         /* [B] */
    uint16_t *branch_out,                              /* [B, 2048] */
    int B,
    cudaStream_t stream
);

/* Fused MLP-side MoE down+shared_down+combine + 0-ULP HC scatter-add into res_hc[B, 4, 2048]. */
cudaError_t qw_batch_moe_down_shared_i8_combine_hc_scatter(
    const uint16_t *exp_act,                           /* [B, 8, 512] */
    const int32_t *top_idx,                            /* [B, 8] */
    const uint16_t *top_w,                             /* [B, 8] */
    const uint8_t *dn_qdata, const uint8_t *dn_scales, const float *dn_tscale,
    const uint16_t *sh_act,                            /* [B, 512] */
    const int8_t *shared_down_q, const float *shared_down_s,
    const uint16_t *sh_scalar,                         /* [B] */
    uint16_t *res_hc,                                  /* [B, 4, 2048] in-place */
    const uint16_t *inject,                            /* [B, 4] */
    int B,
    cudaStream_t stream
);

/* --- 7. Paged-KV Host Block Manager & Slot Snapshot GPU Helpers --- */

/*
 * Two-phase race-free update of vram_slot[0..num_layers-1]:
 *   Phase 1: for all i in 0..n_ops-1 with d_evict_blks && d_evict_blks[i] >= 0: vram_slot[l][evict] = -1
 *   Phase 2: for all i in 0..n_ops-1 with d_phys_blks && d_phys_blks[i] >= 0: vram_slot[l][pb] = d_new_slots ? d_new_slots[i] : -1
 */
cudaError_t qw_kv_paged_set_vram_slots(
    int32_t *const *d_vram_slot_ptrs,                  /* device array [num_layers] of vram_slot[max_blocks] ptrs */
    const int32_t *d_phys_blks,                        /* device [n_ops] physical blocks to assign (or NULL) */
    const int32_t *d_new_slots,                        /* device [n_ops] hot slot ids or -1 (or NULL -> -1) */
    const int32_t *d_evict_blks,                       /* device [n_ops] old physical blocks to clear to -1 (or NULL) */
    int n_ops,
    int num_layers,
    cudaStream_t stream
);

/* Gather/scatter n_blocks of pooled indexer keys along d_blk_table[start_lb .. start_lb+n_blocks-1]. */
cudaError_t qw_kv_paged_gather_pooled(
    const int8_t *pooled_k_q,
    const float *pooled_k_s,
    const int32_t *d_blk_table,
    int start_lb,
    int n_blocks,
    int8_t *out_q,                                     /* [n_blocks, 128] i8 on device */
    float *out_s,                                      /* [n_blocks] f32 on device */
    cudaStream_t stream
);

cudaError_t qw_kv_paged_scatter_pooled(
    const int8_t *in_q,                                /* [n_blocks, 128] i8 on device */
    const float *in_s,                                 /* [n_blocks] f32 on device */
    const int32_t *d_blk_table,
    int start_lb,
    int n_blocks,
    int8_t *pooled_k_q,
    float *pooled_k_s,
    cudaStream_t stream
);

/* Gather/scatter n_blocks of hot VRAM INT8 KV blocks (skips any block where vram_slot[pb] < 0). */
cudaError_t qw_kv_paged_gather_vram(
    const qw_kv_block_i8 *vram_kv,
    const int32_t *vram_slot,
    const int32_t *d_blk_table,
    int start_lb,
    int n_blocks,
    qw_kv_block_i8 *out_kv,                            /* [n_blocks] on device */
    cudaStream_t stream
);

cudaError_t qw_kv_paged_scatter_vram(
    const qw_kv_block_i8 *in_kv,                       /* [n_blocks] on device */
    const int32_t *vram_slot,
    const int32_t *d_blk_table,
    int start_lb,
    int n_blocks,
    qw_kv_block_i8 *vram_kv,
    cudaStream_t stream
);

/* --- 8. Lossless Batched Speculative Decode Kernels (B=1..4 seqs, D=1 -> M <= 8, 0 spills, 0-ULP) --- */

/* Batched NVFP4 / INT8 shortlist draft lm_head GEMV for B in 1..4 (writes row b at y_out + b * y_stride). */
cudaError_t qw_batch_gemv_nvfp4_shortlist_to_f32(
    const uint8_t *qdata,
    const uint8_t *scales,
    const float *tensor_scale,
    const uint16_t *X,                                 /* [B, 2048] bf16 */
    float *y_out,                                      /* [B, y_stride] f32 */
    size_t y_stride,
    int B,
    int v_short,
    int tail_start,
    int vocab_size,
    int K,
    cudaStream_t stream
);

cudaError_t qw_batch_gemv_i8_shortlist_to_f32(
    const int8_t *W_q,
    const float *W_s,
    const uint16_t *X,                                 /* [B, K] bf16 */
    float *y_out,                                      /* [B, y_stride] f32 */
    size_t y_stride,
    int B,
    int v_short,
    int tail_start,
    int vocab_size,
    int K,
    cudaStream_t stream
);

/* Multi-seq M<=8 PLE step: updates conv_state_slots in-place to post-m0, saves m1 norm_conv to spec_norm_conv[b]. */
cudaError_t qw_batch_spec_ple_step_i8(
    const uint8_t *ple_fp8,                            /* [M, 2048] fp8 */
    uint16_t *res_hc,                                  /* [M, 8192] bf16 */
    const int8_t *key_proj_q, const float *key_proj_s,
    const int8_t *value_proj_q, const float *value_proj_s,
    const uint16_t *norm_key, const uint16_t *norm_query,
    const uint16_t *norm_conv, const uint16_t *conv1d_w,
    uint16_t *const conv_state_slots[QW_BATCH_MAX],
    const qw_batch_spec_desc *d_desc,
    uint16_t *spec_norm_conv,                          /* [QW_BATCH_MAX, 8192] bf16 */
    uint16_t *buf_emb, uint16_t *buf_key, uint16_t *buf_query,
    uint16_t *buf_val, uint16_t *buf_gated, uint16_t *buf_norm_conv,
    int M,
    float eps,
    cudaStream_t stream
);

/* Multi-seq M<=8 GDN conv1d: updates conv_state_slots to post-m0, saves m1 qkv_in to spec_qkv_in[b]. */
cudaError_t qw_batch_spec_gdn_conv1d_step(
    const uint16_t *qkv_in,                            /* [M, 8192] bf16 */
    const uint16_t *conv_w,                            /* [8192, 4] bf16 */
    uint16_t *const conv_state_slots[QW_BATCH_MAX],
    const qw_batch_spec_desc *d_desc,
    uint16_t *qkv_out,                                 /* [M, 8192] bf16 */
    uint16_t *spec_qkv_in,                             /* [QW_BATCH_MAX, 8192] bf16 */
    cudaStream_t stream
);

/* Multi-seq M<=8 GDN recurrent: updates state_slots to post-m0, computes m1 in-register & saves spec_*[b]. */
cudaError_t qw_batch_spec_gdn_recurrent_step(
    const uint16_t *qkv_conv,                          /* [M, 8192] bf16 */
    const uint16_t *b_in,                              /* [M, 32] bf16 */
    const uint16_t *a_in,                              /* [M, 32] bf16 */
    const uint16_t *a_log,                             /* [32] bf16 */
    const uint16_t *dt_bias,                           /* [32] bf16 */
    float *const state_slots[QW_BATCH_MAX],
    const qw_batch_spec_desc *d_desc,
    uint16_t *core_out,                                /* [M, 4096] bf16 */
    uint16_t *spec_qkv_conv,                           /* [QW_BATCH_MAX, 8192] bf16 */
    uint16_t *spec_a,                                  /* [QW_BATCH_MAX, 32] bf16 */
    uint16_t *spec_b,                                  /* [QW_BATCH_MAX, 32] bf16 */
    cudaStream_t stream
);

/* Multi-seq M<=8 paired QSA prep (trunk full or MTP KV-only) + exact post-m0 tail_buf/tp3 backup. */
cudaError_t qw_batch_spec_qsa_prep_all_i8(
    const uint16_t *qg_interleaved,                    /* [M, 8192] bf16 or NULL when is_mtp_kv_only */
    const uint16_t *k_raw,                             /* [M, 512] bf16 */
    const uint16_t *v_raw,                             /* [M, 512] bf16 */
    const uint16_t *idx_qk,                            /* [M, 640] bf16 */
    const uint16_t *q_norm,                            /* [256] bf16 or NULL when is_mtp_kv_only */
    const uint16_t *k_norm,                            /* [256] bf16 */
    const uint16_t *idx_q_norm,                        /* [128] bf16 or NULL when is_mtp_kv_only */
    const uint16_t *idx_k_norm,                        /* [128] bf16 */
    const qw_batch_spec_desc *d_desc,
    int is_mtp_kv_only,
    int hot_blocks,
    float eps,
    float rope_theta,
    uint16_t *q_out,                                   /* [M, 4096] bf16 or NULL when is_mtp_kv_only */
    uint16_t *gate_out,                                /* [M, 4096] bf16 or NULL when is_mtp_kv_only */
    qw_kv_block_i8 *vram_kv,
    qw_kv_block_i8 *host_kv_dev,
    int32_t *vram_slot,
    uint16_t *iq_out,                                  /* [M, 512] bf16 or NULL when is_mtp_kv_only */
    uint16_t *const tail_buf_slots[QW_BATCH_MAX],
    int32_t *const tail_pos3d_slots[QW_BATCH_MAX],
    uint16_t *tail_bak_layer,                          /* [QW_BATCH_MAX, 4, 128] bf16 or NULL */
    int32_t *tp3_bak_layer,                            /* [QW_BATCH_MAX, 3] i32 or NULL */
    int8_t *pooled_k_q,
    float *pooled_k_s,
    cudaStream_t stream
);

/* Multi-seq M<=8 paged 1M QSA indexer score + top-512 (0-ULP identical to B=1). */
cudaError_t qw_batch_spec_qsa_indexer_score_and_topk_i8(
    const uint16_t *iq_batch,                          /* [M, 512] bf16 */
    const int8_t *pooled_k_q,
    const float *pooled_k_s,
    const qw_batch_spec_desc *d_desc,
    int max_blocks,
    float *scores_buf,                                 /* [M, max_blocks] f32 */
    uint32_t *idx_hist_batch,                          /* [M, 2048] u32 */
    uint32_t *idx_meta,                                /* [16] u32 */
    int32_t *idx_eq_blk,                               /* [65536] i32 */
    uint32_t *idx_eq_key,                              /* [65536] u32 */
    int32_t *topk_indices_out,                         /* [M, 2051] i32 */
    int M,
    cudaStream_t stream
);

/* Single-pass commit of GDN states (30 layers), GDN convs (30 layers), and PLE convs for accepted seqs. */
cudaError_t qw_batch_spec_commit_gdn_ple(
    float *const gdn_state_base[QW_BATCH_MAX],         /* per-slot contiguous [30, 32, 128, 128] f32 */
    uint16_t *const gdn_conv_base[QW_BATCH_MAX],       /* per-slot contiguous [30, 8192, 3] bf16 */
    uint16_t *const ple_conv_slots[QW_BATCH_MAX],      /* per-slot [8192, 9] bf16 */
    const uint16_t *spec_gdn_qkv_in_all,               /* [30, 4, 8192] bf16 */
    const uint16_t *spec_gdn_qkv_conv_all,             /* [30, 4, 8192] bf16 */
    const uint16_t *spec_gdn_a_all,                    /* [30, 4, 32] bf16 */
    const uint16_t *spec_gdn_b_all,                    /* [30, 4, 32] bf16 */
    const uint16_t *spec_ple_norm_conv,                /* [4, 8192] bf16 */
    const uint16_t *const *d_a_log_ptrs,               /* [30] device ptrs */
    const uint16_t *const *d_dt_bias_ptrs,             /* [30] device ptrs */
    const int seq_slots[QW_BATCH_MAX],                 /* physical slot per item b (0..3) */
    uint32_t commit_mask,                              /* bit b set => commit item b */
    cudaStream_t stream
);

/* Single-launch restore of all 10 trunk QSA tail_bufs & tail_pos3ds to post-m0 state for rejected seqs. */
cudaError_t qw_batch_spec_restore_qsa_tails(
    uint16_t *const *d_seq0_tail_ptrs,                 /* device [>=10] tail_buf ptrs for slot 0 */
    uint16_t *const seq_tail_base[QW_BATCH_MAX],       /* slot 1..3 contiguous [n_qsa, 4, 128] bf16 */
    int32_t *const seq_tp3_base[QW_BATCH_MAX],         /* slot 0..3 contiguous [11, 3] i32 */
    const uint16_t *tail_bak_all,                      /* [10, 4, 4, 128] bf16 */
    const int32_t *tp3_bak_all,                        /* [10, 4, 3] i32 */
    const int seq_slots[QW_BATCH_MAX],
    uint32_t restore_mask,                             /* bit b set => restore item b */
    cudaStream_t stream
);

/* Scatter chosen rows src_batch[row_idx[b]] -> dst_slots[seq_slots[b]] (dim_bf16 = 2048 or 8192). */
cudaError_t qw_batch_spec_scatter_rows(
    const uint16_t *src_batch,
    uint16_t *const dst_slots[QW_BATCH_MAX],
    const int seq_slots[QW_BATCH_MAX],
    const int row_idx[QW_BATCH_MAX],
    int n_items,
    int dim_bf16,
    cudaStream_t stream
);

/* Gather M_mtp (1..8) prev_res_hc vectors from arbitrary device ptrs into contiguous dst_hc_batch[M_mtp, 8192]. */
cudaError_t qw_batch_spec_gather_mtp_prev_hc(
    const uint16_t *const src_ptrs[QW_BATCH_SPEC_MAX_M],
    uint16_t *dst_hc_batch,
    int M_mtp,
    cudaStream_t stream
);

/* Single-launch multi-seq presence bit set: d_presence_ptrs[k][tokens[k]] = 1 for k in 0..n_tokens-1 (<=8). */
cudaError_t qw_batch_set_presence_multi(
    uint8_t *const d_presence_ptrs[QW_BATCH_SPEC_MAX_M],
    const int32_t tokens[QW_BATCH_SPEC_MAX_M],
    int n_tokens,
    int vocab_size,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif

#endif
