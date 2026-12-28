#ifndef QWEN_ENGINE_INTERNAL_H
#define QWEN_ENGINE_INTERNAL_H

#include "dump.h"
#include "gdn_state.h"
#include "kernels/sample.h"
#include "ple_host.h"
#include "qwen.h"
#include "weights.h"

#include <cuda_runtime.h>
#include <stdint.h>

#define QW_NUM_GDN_LAYERS 30
#define QW_NUM_QSA_LAYERS 10
#define QW_PREFILL_CHUNK 1024
#define QW_SNAPSHOT_INTERVAL 4096

typedef struct {
    int max_chunk;
    uint8_t *branch_pool;    /* Single aliased pool for mutually exclusive PLE / GDN / QSA / MoE buffers */
    size_t branch_pool_bytes;
    uint8_t *fixed_pool;     /* Coalesced single cudaMalloc slab for non-aliased scratch buffers */
    uint16_t *res_hc;        /* [C, 8192] */
    uint16_t *cur;           /* [C, 2048] */
    uint16_t *inject;        /* [C, 4] */
    uint16_t *hc_xn;         /* [C, 8192] */
    uint16_t *hc_lo;         /* [C, 256] */
    uint16_t *hc_up;         /* [C, 8192] */

    /* PLE (views into branch_pool; ple_fp8 is owned separately) */
    uint8_t *ple_fp8;        /* [C, 2048] */
    uint16_t *ple_emb;       /* [C, 2048] */
    uint16_t *ple_out;       /* [C, 8192] */
    uint16_t *ple_key;       /* [C, 8192] */
    uint16_t *ple_query;     /* [C, 8192] */
    uint16_t *ple_val;       /* [C, 2048] */
    uint16_t *ple_gated;     /* [C, 8192] */
    uint16_t *ple_norm_conv; /* [C, 8192] */

    /* GDN (views into branch_pool) */
    uint16_t *qkv;           /* [C, 8192] */
    uint16_t *qkv_conv;      /* [C, 8192] */
    uint16_t *z;             /* [C, 4096] */
    uint16_t *a;             /* [C, 32] */
    uint16_t *b;             /* [C, 32] */
    uint16_t *gdn_core;      /* [C, 4096] */
    uint16_t *gdn_normed;    /* [C, 4096] */
    void *gdn_wy_ws;         /* qw_gdn_wy_workspace_bytes(C) */

    /* QSA (views into branch_pool; idx_scores is owned separately, sized [min(C,64), max_blocks]) */
    uint16_t *idx_qk;        /* [C, 640] */
    uint16_t *iq;            /* [C, 512] */
    float *idx_scores;       /* [min(C, 64), max_blocks] */
    int32_t *topk_idx;       /* [C, 2051] */
    uint16_t *qg;            /* [C, 8192] */
    uint16_t *q;             /* [C, 4096] */
    uint16_t *gate;          /* [C, 4096] */
    uint16_t *k_raw;         /* [C, 512] */
    uint16_t *v_raw;         /* [C, 512] */
    uint16_t *attn_gated;    /* [C, 4096] */
    float *qsa_m_part;       /* [16 * QW_QSA_ATTN_SPLITS] */
    float *qsa_l_part;       /* [16 * QW_QSA_ATTN_SPLITS] */
    float *qsa_o_part;       /* [16 * QW_QSA_ATTN_SPLITS * 256] */
    uint16_t *embed_one;     /* [2048] single-token embed for decode graph */

    /* Branch & MoE (branch_out owned separately; MoE buffers are views into branch_pool) */
    uint16_t *branch_out;    /* [C, 2048] */
    uint16_t *router_logits; /* [C, 256] */
    int32_t *top_idx;        /* [C, 8] */
    uint16_t *top_w;         /* [C, 8] */
    int32_t *exp_counts;     /* [256] */
    int32_t *exp_offsets;    /* [257] */
    int32_t *sorted_tok;     /* [C * 8] */
    int32_t *sorted_slot;    /* [C * 8] */
    int32_t *work_items;     /* [2 * QW_MOE_TC_MAX_WORK(C)] */
    uint16_t *exp_act;       /* [C * 8 * 512] */
    uint16_t *exp_out;       /* [C * 8 * 2048] */
    uint16_t *moe_out;       /* [C, 2048] */
    uint16_t *sh_gate;       /* [C, 512] */
    uint16_t *sh_up;         /* [C, 512] */
    uint16_t *sh_down;       /* [C, 2048] */
    uint16_t *sh_scalar;     /* [C] */

    /* Final (last token only) */
    uint16_t *final_hidden;  /* [2048] */
    float *logits;           /* [248320] */
} qw_scratch;

int qw_scratch_alloc(qw_scratch *s, int max_chunk, int max_blocks, int vocab_size);
void qw_scratch_free(qw_scratch *s);

/* Helpers exposed for qw_run and Stage 3/4 tests. */
int qw_engine_reset(qw_engine *e);
void qw_engine_set_dumper(qw_engine *e, qw_dumper *d, int dump_from_pos, int dump_layers);
int qw_engine_pos(const qw_engine *e);
int qw_engine_argmax_logit(qw_engine *e, int32_t *out_token);
int qw_engine_prefill_token_by_token(qw_engine *e, const int32_t *tokens, int n);
void qw_engine_set_fast_decode(qw_engine *e, int enable);
void qw_engine_set_fast_prefill(qw_engine *e, int enable);

#endif
