#ifndef QWEN_WEIGHTS_H
#define QWEN_WEIGHTS_H

#include "ple_host.h"
#include <stddef.h>
#include <stdint.h>

#define QW_MAX_LAYERS 40
#define QW_PLE_NGRAM_SIZE 3
#define QW_PLE_NUM_HEADS 16

typedef struct {
    int vocab_size;
    int hidden_size;
    int num_hidden_layers;
    int hc_count;
    int hc_lowrank;
    int num_attention_heads;
    int num_key_value_heads;
    int head_dim;
    int indexer_n_heads;
    int indexer_kv_heads;
    int indexer_head_dim;
    int indexer_compress_ratio;
    int indexer_budget;
    int linear_num_key_heads;
    int linear_num_value_heads;
    int linear_key_head_dim;
    int linear_value_head_dim;
    int linear_conv_kernel_dim;
    int num_experts;
    int num_experts_per_tok;
    int moe_intermediate_size;
    int shared_expert_intermediate_size;
    int ple_layer_idx; /* 0-indexed (1 for Qwen4-35B-A3B) */
    int ple_embed_dim;
    int ple_conv_kernel_size;
    int ngram_size;
    int heads_per_ngram;
    int eos_token_id;
    float rms_norm_eps;
    float rope_theta;
    float partial_rotary_factor;
    int max_position_embeddings;
    int nvfp4_group_size;
} qw_config;

typedef struct {
    const int8_t *q;                 /* [M, K] i8 (NULL when dense_is_int8 == 0) */
    const float *scale;              /* [M] f32 per-row scale */
} qw_i8_mat;

typedef struct {
    const uint16_t *hc_norm;         /* [8192] bf16 */
    const uint16_t *mix_down;        /* [256, 8192] bf16 */
    const uint16_t *mix_up;          /* [8192, 256] bf16 */
    const uint16_t *block_inject;    /* [4, 8192] bf16 (NULL for final mixer) */
    qw_i8_mat mix_down_i8;           /* [256, 8192] i8 */
    qw_i8_mat mix_up_i8;             /* [8192, 256] i8 */
    qw_i8_mat block_inject_i8;       /* [4, 8192] i8 */
} qw_hc_weights;

typedef struct {
    const uint16_t *in_proj_qkv;     /* [8192, 2048] bf16 */
    const uint16_t *in_proj_z;       /* [4096, 2048] bf16 */
    const uint16_t *out_proj;        /* [2048, 4096] bf16 */
    const uint16_t *in_proj_a;       /* [32, 2048] bf16 */
    const uint16_t *in_proj_b;       /* [32, 2048] bf16 */
    qw_i8_mat in_proj_qkv_i8;
    qw_i8_mat in_proj_z_i8;
    qw_i8_mat out_proj_i8;
    qw_i8_mat in_proj_a_i8;
    qw_i8_mat in_proj_b_i8;
    const uint16_t *conv1d;          /* [8192, 1, 4] bf16 */
    const uint16_t *norm;            /* [128] bf16 (plain w, NO +1) */
    const uint16_t *a_log;           /* [32] bf16 */
    const uint16_t *dt_bias;         /* [32] bf16 */
} qw_gdn_weights;

typedef struct {
    const uint16_t *q_proj;          /* [8192, 2048] bf16 (interleaved [q|gate] per head) */
    const uint16_t *k_proj;          /* [512, 2048] bf16 */
    const uint16_t *v_proj;          /* [512, 2048] bf16 */
    const uint16_t *o_proj;          /* [2048, 4096] bf16 */
    const uint16_t *idx_qk_proj;     /* [640, 2048] bf16 */
    qw_i8_mat q_proj_i8;
    qw_i8_mat k_proj_i8;
    qw_i8_mat v_proj_i8;
    qw_i8_mat o_proj_i8;
    qw_i8_mat idx_qk_proj_i8;
    const uint16_t *q_norm;          /* [256] bf16 */
    const uint16_t *k_norm;          /* [256] bf16 */
    const uint16_t *idx_q_norm;      /* [128] bf16 */
    const uint16_t *idx_k_norm;      /* [128] bf16 */
} qw_qsa_weights;

typedef struct {
    const uint8_t *qdata;            /* [256, N, K/2] nvfp4_u8 */
    const uint8_t *scales;           /* [256, N, K/16] fp8_e4m3 */
    const float *tensor_scale;       /* [256] f32 */
} qw_nvfp4_experts;

typedef struct {
    const uint16_t *router_gate;     /* [256, 2048] bf16 */
    qw_nvfp4_experts gate_up;        /* [256, 1024, 2048] */
    qw_nvfp4_experts down;           /* [256, 2048, 512] */
    const uint16_t *shared_gate;     /* [512, 2048] bf16 */
    const uint16_t *shared_up;       /* [512, 2048] bf16 */
    const uint16_t *shared_down;     /* [2048, 512] bf16 */
    const uint16_t *shared_gate_inp; /* [1, 2048] bf16 */
    qw_i8_mat router_gate_i8;
    qw_i8_mat shared_gate_i8;
    qw_i8_mat shared_up_i8;
    qw_i8_mat shared_down_i8;
    qw_i8_mat shared_gate_inp_i8;
} qw_moe_weights;

typedef struct {
    const uint16_t *key_proj;        /* [8192, 2048] bf16 */
    const uint16_t *value_proj;      /* [2048, 2048] bf16 */
    qw_i8_mat key_proj_i8;
    qw_i8_mat value_proj_i8;
    const uint16_t *norm_key;        /* [8192] bf16 */
    const uint16_t *norm_query;      /* [8192] bf16 */
    const uint16_t *norm_conv;       /* [8192] bf16 */
    const uint16_t *conv1d;          /* [8192, 1, 4] bf16 */
} qw_ple_weights;

typedef struct {
    int is_qsa;
    qw_hc_weights attn_hc;
    qw_hc_weights mlp_hc;
    qw_gdn_weights gdn;
    qw_qsa_weights qsa;
    qw_moe_weights moe;
} qw_layer_weights;

typedef struct {
    char *name;
    char *file;
    uint64_t offset;
    uint64_t nbytes;
    char dtype[16];
    int ndim;
    int64_t shape[8];
} qw_tensor_desc;

typedef struct {
    const uint8_t *qdata;            /* [M, K/2] nvfp4_u8 */
    const uint8_t *scales;           /* [M, K/16] fp8_e4m3 */
    const float *tensor_scale;       /* [1] f32 */
} qw_nvfp4_mat;

typedef struct {
    int loaded;
    int has_draft_lmhead;
    float rope_theta;
    const uint16_t *pre_fc_norm_embed;   /* [2048] bf16 */
    const uint16_t *pre_fc_norm_hidden;  /* [8192] bf16 */
    qw_i8_mat fc_embedding_i8;           /* [2048, 2048] i8 */
    qw_i8_mat fc_hidden_i8;              /* [2048, 2048] i8 */
    qw_layer_weights layer;              /* is_qsa = 1: attn_hc, mlp_hc, qsa, moe (INT8 dense + NVFP4 experts) */
    qw_hc_weights final_hc;              /* mtp.hyper_connection_mixer (block_inject NULL) */
    qw_nvfp4_mat lm_head_draft;          /* optional [248320, 2048] NVFP4 draft lm_head (lossless!) */
} qw_mtp_weights;

typedef struct {
    int depth;
    int hidden_size;
    int intermediate_size;
    int num_heads;
    int out_hidden_size;
    int patch_size;
    int temporal_patch_size;
    int spatial_merge_size;
    int num_position_embeddings;
    float rope_theta;
    int image_token_id;
    int vision_start_token_id;
    int vision_end_token_id;
} qw_vision_config;

typedef struct {
    size_t norm1_w;
    size_t norm1_b;
    size_t qkv_w;
    size_t qkv_b;
    size_t proj_w;
    size_t proj_b;
    size_t norm2_w;
    size_t norm2_b;
    size_t fc1_w;
    size_t fc1_b;
    size_t fc2_w;
    size_t fc2_b;
} qw_vision_block_offsets;

typedef struct {
    int loaded;
    qw_vision_config cfg;
    uint8_t *host_blob;           /* pinned host copy of vision_bf16.bin (~0.832 GiB, 0 B permanent VRAM) */
    size_t host_blob_size;
    int host_blob_mmap;           /* 1 if host_blob was mmap+cudaHostRegister'd, 0 if cudaHostAlloc'd */
    size_t host_blob_mmap_size;
    size_t patch_embed_w_off;
    size_t patch_embed_b_off;
    size_t pos_embed_off;
    size_t pre_bytes;             /* contiguous prefix [0 .. blocks_base_offset) holding patch_embed + pos_embed */
    size_t blocks_base_offset;
    size_t block_stride;
    size_t merger_base_offset;
    size_t merger_bytes;
    size_t merger_norm_w_rel;
    size_t merger_norm_b_rel;
    size_t merger_fc1_w_rel;
    size_t merger_fc1_b_rel;
    size_t merger_fc2_w_rel;
    size_t merger_fc2_b_rel;
    qw_vision_block_offsets blk_off;
} qw_vision_weights;

typedef struct qw_prefault_ctx qw_prefault_ctx;

typedef struct {
    qw_config cfg;
    int on_gpu;
    int dense_is_int8;

    /* Host-mmap'd tables (always on host). */
    void *embed_map;
    size_t embed_map_size;
    const uint16_t *host_embed_tokens; /* [248320, 2048] bf16 */

    void *ple_map;
    size_t ple_map_size;
    const uint8_t *host_ple_table;     /* [160003584, 128] fp8_e4m3 */
    int64_t ple_table_rows;

    /* Host copy of PLE 64-bit hash parameters + precomputed Granlund-Montgomery reciprocals. */
    int64_t ple_multipliers[QW_PLE_NGRAM_SIZE];
    int64_t ple_head_offsets[QW_PLE_NUM_HEADS];
    int64_t ple_head_vocab_sizes[QW_PLE_NUM_HEADS];
    qw_ple_div_magic ple_head_div[QW_PLE_NUM_HEADS];

    /* Dense + experts backing storage (GPU pointers if on_gpu != 0, else host mmap pointers). */
    void *dense_map;
    size_t dense_map_size;
    void *dense_gpu;
    size_t dense_gpu_size;

    void *experts_map;
    size_t experts_map_size;
    void *experts_gpu;
    size_t experts_gpu_size;

    /* Bound pointers into dense / experts buffers. */
    qw_layer_weights layers[QW_MAX_LAYERS];
    qw_ple_weights ple;
    qw_hc_weights final_hc;
    const uint16_t *lm_head;           /* [248320, 2048] bf16 */
    qw_i8_mat lm_head_i8;              /* [248320, 2048] i8 */

    /* Raw manifest descriptors for lookup/testing. */
    size_t n_descs;
    qw_tensor_desc *descs;

    /* Optional Stage 7 MTP weights (mtp_dense_int8.bin + mtp_experts_nvfp4.bin) + Stage 9C NVFP4 draft lm_head. */
    void *mtp_dense_map;
    size_t mtp_dense_map_size;
    void *mtp_dense_gpu;
    size_t mtp_dense_gpu_size;
    void *mtp_experts_map;
    size_t mtp_experts_map_size;
    void *mtp_experts_gpu;
    size_t mtp_experts_gpu_size;
    void *draft_lmhead_map;
    size_t draft_lmhead_map_size;
    void *draft_lmhead_gpu;
    size_t draft_lmhead_gpu_size;
    size_t n_mtp_descs;
    qw_tensor_desc *mtp_descs;
    qw_mtp_weights mtp;

    /* Optional Stage 8 Vision weights (vision_bf16.bin in pinned host RAM, streamed per-block). */
    qw_vision_weights vision;

    /* Non-blocking cancellable host prefault handle (owned by weights.c; NULL when inactive). */
    qw_prefault_ctx *pf_ctx;
} qw_weights;

qw_weights *qw_weights_open(const char *weights_dir, int upload_to_gpu);
qw_weights *qw_weights_open_dense(const char *weights_dir, int upload_to_gpu, int use_int8_dense);
void qw_weights_start_bg_prefault(qw_weights *w);
void qw_weights_stop_bg_prefault(qw_weights *w);
int qw_weights_load_mtp(qw_weights *w, const char *weights_dir);
void qw_weights_prefetch_vision_start(const char *weights_dir);
void qw_weights_prefetch_vision_discard(void);
int qw_weights_load_vision(qw_weights *w, const char *weights_dir);
void qw_weights_free_vision(qw_weights *w);
void qw_weights_release_upload_ring(void);
void qw_weights_close(qw_weights *w);
const qw_tensor_desc *qw_weights_find(const qw_weights *w, const char *name);
const void *qw_weights_ptr(const qw_weights *w, const qw_tensor_desc *d);

#endif
