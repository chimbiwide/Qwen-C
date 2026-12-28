#define _POSIX_C_SOURCE 200809L
#include "engine_internal.h"
#include "kernels/gdn_wy.h"
#include "kernels/moe_tc.h"
#include "kernels/qsa.h"
#include "kernels/qsa_fast.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int qw_scratch_alloc(qw_scratch *s, int max_chunk, int max_blocks, int vocab_size) {
    if (!s || max_chunk <= 0 || max_blocks <= 0 || vocab_size <= 0) return -1;
    memset(s, 0, sizeof(*s));
    s->max_chunk = max_chunk;
    size_t c = (size_t)max_chunk;
    size_t idx_batch = (c < (size_t)QW_KV_IDX_BATCH_MAX) ? c : (size_t)QW_KV_IDX_BATCH_MAX;

    /* Compute required size of the aliased branch_pool across the 4 mutually-exclusive branch phases. */
    size_t off_ple = 0, off_gdn = 0, off_qsa = 0, off_moe = 0;
    qw_eng_pool_take(NULL, &off_ple, c * 2048u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &off_ple, c * 8192u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &off_ple, c * 8192u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &off_ple, c * 8192u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &off_ple, c * 2048u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &off_ple, c * 8192u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &off_ple, c * 8192u * sizeof(uint16_t));

    qw_eng_pool_take(NULL, &off_gdn, c * 8192u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &off_gdn, c * 8192u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &off_gdn, c * 4096u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &off_gdn, c * 32u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &off_gdn, c * 32u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &off_gdn, c * 4096u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &off_gdn, c * 4096u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &off_gdn, qw_gdn_wy_workspace_bytes(max_chunk));

    qw_eng_pool_take(NULL, &off_qsa, c * 640u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &off_qsa, c * 512u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &off_qsa, c * (size_t)QW_QSA_TOPK_LEN * sizeof(int32_t));
    qw_eng_pool_take(NULL, &off_qsa, c * 8192u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &off_qsa, c * 4096u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &off_qsa, c * 4096u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &off_qsa, c * 512u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &off_qsa, c * 512u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &off_qsa, c * 4096u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &off_qsa, (size_t)QW_MTP_MAX_VERIFY * 16u * QW_QSA_ATTN_SPLITS * sizeof(float));
    qw_eng_pool_take(NULL, &off_qsa, (size_t)QW_MTP_MAX_VERIFY * 16u * QW_QSA_ATTN_SPLITS * sizeof(float));
    qw_eng_pool_take(NULL, &off_qsa, (size_t)QW_MTP_MAX_VERIFY * 16u * QW_QSA_ATTN_SPLITS * 256u * sizeof(float));

    size_t max_work = (size_t)QW_MOE_TC_MAX_WORK(max_chunk);
    qw_eng_pool_take(NULL, &off_moe, c * 256u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &off_moe, c * 8u * sizeof(int32_t));
    qw_eng_pool_take(NULL, &off_moe, c * 8u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &off_moe, 256u * sizeof(int32_t));
    qw_eng_pool_take(NULL, &off_moe, 257u * sizeof(int32_t));
    qw_eng_pool_take(NULL, &off_moe, c * 8u * sizeof(int32_t));
    qw_eng_pool_take(NULL, &off_moe, c * 8u * sizeof(int32_t));
    qw_eng_pool_take(NULL, &off_moe, 2u * max_work * sizeof(int32_t));
    qw_eng_pool_take(NULL, &off_moe, c * 8u * 512u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &off_moe, c * 8u * 2048u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &off_moe, c * 2048u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &off_moe, c * 512u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &off_moe, c * 512u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &off_moe, c * 2048u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &off_moe, c * sizeof(uint16_t));

    size_t pool_bytes = off_ple;
    if (off_gdn > pool_bytes) pool_bytes = off_gdn;
    if (off_qsa > pool_bytes) pool_bytes = off_qsa;
    if (off_moe > pool_bytes) pool_bytes = off_moe;
    pool_bytes = qw_eng_align256_sz(pool_bytes);
    s->branch_pool_bytes = pool_bytes;

    size_t fixed_bytes = 0;
    qw_eng_pool_take(NULL, &fixed_bytes, c * 8192u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &fixed_bytes, c * 2048u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &fixed_bytes, c * 4u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &fixed_bytes, c * 8192u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &fixed_bytes, c * 256u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &fixed_bytes, c * 8192u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &fixed_bytes, c * 2048u);
    qw_eng_pool_take(NULL, &fixed_bytes, idx_batch * (size_t)max_blocks * sizeof(float));
    qw_eng_pool_take(NULL, &fixed_bytes, 2048u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &fixed_bytes, c * 2048u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &fixed_bytes, 2048u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &fixed_bytes, (size_t)vocab_size * sizeof(float));
    fixed_bytes = qw_eng_align256_sz(fixed_bytes);

    if (qw_eng_alloc_dev((void **)&s->branch_pool, pool_bytes) != 0 ||
        qw_eng_alloc_dev((void **)&s->fixed_pool, fixed_bytes) != 0) {
        qw_scratch_free(s);
        return -1;
    }

    size_t off_fix = 0;
    s->res_hc       = (uint16_t *)qw_eng_pool_take(s->fixed_pool, &off_fix, c * 8192u * sizeof(uint16_t));
    s->cur          = (uint16_t *)qw_eng_pool_take(s->fixed_pool, &off_fix, c * 2048u * sizeof(uint16_t));
    s->inject       = (uint16_t *)qw_eng_pool_take(s->fixed_pool, &off_fix, c * 4u * sizeof(uint16_t));
    s->hc_xn        = (uint16_t *)qw_eng_pool_take(s->fixed_pool, &off_fix, c * 8192u * sizeof(uint16_t));
    s->hc_lo        = (uint16_t *)qw_eng_pool_take(s->fixed_pool, &off_fix, c * 256u * sizeof(uint16_t));
    s->hc_up        = (uint16_t *)qw_eng_pool_take(s->fixed_pool, &off_fix, c * 8192u * sizeof(uint16_t));
    s->ple_fp8      = (uint8_t *)qw_eng_pool_take(s->fixed_pool, &off_fix, c * 2048u);
    s->idx_scores   = (float *)qw_eng_pool_take(s->fixed_pool, &off_fix, idx_batch * (size_t)max_blocks * sizeof(float));
    s->embed_one    = (uint16_t *)qw_eng_pool_take(s->fixed_pool, &off_fix, 2048u * sizeof(uint16_t));
    s->branch_out   = (uint16_t *)qw_eng_pool_take(s->fixed_pool, &off_fix, c * 2048u * sizeof(uint16_t));
    s->final_hidden = (uint16_t *)qw_eng_pool_take(s->fixed_pool, &off_fix, 2048u * sizeof(uint16_t));
    s->logits       = (float *)qw_eng_pool_take(s->fixed_pool, &off_fix, (size_t)vocab_size * sizeof(float));

    off_ple = 0;
    s->ple_emb       = (uint16_t *)qw_eng_pool_take(s->branch_pool, &off_ple, c * 2048u * sizeof(uint16_t));
    s->ple_out       = (uint16_t *)qw_eng_pool_take(s->branch_pool, &off_ple, c * 8192u * sizeof(uint16_t));
    s->ple_key       = (uint16_t *)qw_eng_pool_take(s->branch_pool, &off_ple, c * 8192u * sizeof(uint16_t));
    s->ple_query     = (uint16_t *)qw_eng_pool_take(s->branch_pool, &off_ple, c * 8192u * sizeof(uint16_t));
    s->ple_val       = (uint16_t *)qw_eng_pool_take(s->branch_pool, &off_ple, c * 2048u * sizeof(uint16_t));
    s->ple_gated     = (uint16_t *)qw_eng_pool_take(s->branch_pool, &off_ple, c * 8192u * sizeof(uint16_t));
    s->ple_norm_conv = (uint16_t *)qw_eng_pool_take(s->branch_pool, &off_ple, c * 8192u * sizeof(uint16_t));

    off_gdn = 0;
    s->qkv        = (uint16_t *)qw_eng_pool_take(s->branch_pool, &off_gdn, c * 8192u * sizeof(uint16_t));
    s->qkv_conv   = (uint16_t *)qw_eng_pool_take(s->branch_pool, &off_gdn, c * 8192u * sizeof(uint16_t));
    s->z          = (uint16_t *)qw_eng_pool_take(s->branch_pool, &off_gdn, c * 4096u * sizeof(uint16_t));
    s->a          = (uint16_t *)qw_eng_pool_take(s->branch_pool, &off_gdn, c * 32u * sizeof(uint16_t));
    s->b          = (uint16_t *)qw_eng_pool_take(s->branch_pool, &off_gdn, c * 32u * sizeof(uint16_t));
    s->gdn_core   = (uint16_t *)qw_eng_pool_take(s->branch_pool, &off_gdn, c * 4096u * sizeof(uint16_t));
    s->gdn_normed = (uint16_t *)qw_eng_pool_take(s->branch_pool, &off_gdn, c * 4096u * sizeof(uint16_t));
    s->gdn_wy_ws  = qw_eng_pool_take(s->branch_pool, &off_gdn, qw_gdn_wy_workspace_bytes(max_chunk));

    off_qsa = 0;
    s->idx_qk     = (uint16_t *)qw_eng_pool_take(s->branch_pool, &off_qsa, c * 640u * sizeof(uint16_t));
    s->iq         = (uint16_t *)qw_eng_pool_take(s->branch_pool, &off_qsa, c * 512u * sizeof(uint16_t));
    s->topk_idx   = (int32_t *)qw_eng_pool_take(s->branch_pool, &off_qsa, c * (size_t)QW_QSA_TOPK_LEN * sizeof(int32_t));
    s->qg         = (uint16_t *)qw_eng_pool_take(s->branch_pool, &off_qsa, c * 8192u * sizeof(uint16_t));
    s->q          = (uint16_t *)qw_eng_pool_take(s->branch_pool, &off_qsa, c * 4096u * sizeof(uint16_t));
    s->gate       = (uint16_t *)qw_eng_pool_take(s->branch_pool, &off_qsa, c * 4096u * sizeof(uint16_t));
    s->k_raw      = (uint16_t *)qw_eng_pool_take(s->branch_pool, &off_qsa, c * 512u * sizeof(uint16_t));
    s->v_raw      = (uint16_t *)qw_eng_pool_take(s->branch_pool, &off_qsa, c * 512u * sizeof(uint16_t));
    s->attn_gated = (uint16_t *)qw_eng_pool_take(s->branch_pool, &off_qsa, c * 4096u * sizeof(uint16_t));
    s->qsa_m_part = (float *)qw_eng_pool_take(s->branch_pool, &off_qsa, (size_t)QW_MTP_MAX_VERIFY * 16u * QW_QSA_ATTN_SPLITS * sizeof(float));
    s->qsa_l_part = (float *)qw_eng_pool_take(s->branch_pool, &off_qsa, (size_t)QW_MTP_MAX_VERIFY * 16u * QW_QSA_ATTN_SPLITS * sizeof(float));
    s->qsa_o_part = (float *)qw_eng_pool_take(s->branch_pool, &off_qsa, (size_t)QW_MTP_MAX_VERIFY * 16u * QW_QSA_ATTN_SPLITS * 256u * sizeof(float));

    off_moe = 0;
    s->router_logits = (uint16_t *)qw_eng_pool_take(s->branch_pool, &off_moe, c * 256u * sizeof(uint16_t));
    s->top_idx       = (int32_t *)qw_eng_pool_take(s->branch_pool, &off_moe, c * 8u * sizeof(int32_t));
    s->top_w         = (uint16_t *)qw_eng_pool_take(s->branch_pool, &off_moe, c * 8u * sizeof(uint16_t));
    s->exp_counts    = (int32_t *)qw_eng_pool_take(s->branch_pool, &off_moe, 256u * sizeof(int32_t));
    s->exp_offsets   = (int32_t *)qw_eng_pool_take(s->branch_pool, &off_moe, 257u * sizeof(int32_t));
    s->sorted_tok    = (int32_t *)qw_eng_pool_take(s->branch_pool, &off_moe, c * 8u * sizeof(int32_t));
    s->sorted_slot   = (int32_t *)qw_eng_pool_take(s->branch_pool, &off_moe, c * 8u * sizeof(int32_t));
    s->work_items    = (int32_t *)qw_eng_pool_take(s->branch_pool, &off_moe, 2u * max_work * sizeof(int32_t));
    s->exp_act       = (uint16_t *)qw_eng_pool_take(s->branch_pool, &off_moe, c * 8u * 512u * sizeof(uint16_t));
    s->exp_out       = (uint16_t *)qw_eng_pool_take(s->branch_pool, &off_moe, c * 8u * 2048u * sizeof(uint16_t));
    s->moe_out       = (uint16_t *)qw_eng_pool_take(s->branch_pool, &off_moe, c * 2048u * sizeof(uint16_t));
    s->sh_gate       = (uint16_t *)qw_eng_pool_take(s->branch_pool, &off_moe, c * 512u * sizeof(uint16_t));
    s->sh_up         = (uint16_t *)qw_eng_pool_take(s->branch_pool, &off_moe, c * 512u * sizeof(uint16_t));
    s->sh_down       = (uint16_t *)qw_eng_pool_take(s->branch_pool, &off_moe, c * 2048u * sizeof(uint16_t));
    s->sh_scalar     = (uint16_t *)qw_eng_pool_take(s->branch_pool, &off_moe, c * sizeof(uint16_t));
    return 0;
}

void qw_scratch_free(qw_scratch *s) {
    if (!s) return;
    cudaFree(s->branch_pool);
    cudaFree(s->fixed_pool);
    memset(s, 0, sizeof(*s));
}

/* Ensure active GDN recurrent & conv states reside in primary bank 0 before non-spec paths touch e->gdn_states. */
int qw_eng_ensure_gdn_bank0(qw_engine *e) {
    if (!e || !e->mtp.enabled || e->mtp.gdn_bank == 0) return 0;
    if (cudaMemcpyAsync(e->gdn_states[0], e->mtp.gdn_states_alt[0],
                        (size_t)QW_NUM_GDN_LAYERS * 32u * 128u * 128u * sizeof(float),
                        cudaMemcpyDeviceToDevice, e->stream) != cudaSuccess ||
        cudaMemcpyAsync(e->gdn_conv_states[0], e->mtp.gdn_conv_states_alt[0],
                        (size_t)QW_NUM_GDN_LAYERS * 8192u * 3u * sizeof(uint16_t),
                        cudaMemcpyDeviceToDevice, e->stream) != cudaSuccess) {
        return -1;
    }
    e->mtp.gdn_bank = 0;
    return 0;
}

int qw_eng_zero_recurrent_states(qw_engine *e) {
    int old_pos = qw_eng_load_pos(e);
    if (e->opt.kv_dtype == QW_KV_INT8 && old_pos > 0) {
        int old_blks = (old_pos + QW_KV_BLOCK_TOKENS - 1) / QW_KV_BLOCK_TOKENS;
        qw_kv_paged_free_seq_blocks(&e->kv_i8, 0, old_blks);
    }
    qw_eng_store_pos(e, 0);
    e->logits_valid = 0;
    e->live_logits = e->sc.logits;
    e->mtp.kv_pos = 0;
    e->mtp.gdn_bank = 0;
    e->rope_delta = 0;
    e->has_vision = 0;
    e->seq[0].has_vision = 0;
    e->lookup_streak = 0;
    qw_prompt_lookup_reset(&e->lookup);
    qw_ple_init(&e->ple_host_state, e->w->cfg.eos_token_id);

    if (cudaMemsetAsync(e->d_rope_delta, 0, sizeof(int), e->stream) != cudaSuccess ||
        cudaMemsetAsync(e->d_qsa_tail_pos3d, 0, (size_t)QW_KV_MAX_QSA_LAYERS * 3u * sizeof(int32_t),
                        e->stream) != cudaSuccess ||
        cudaMemsetAsync(e->ple_conv_state, 0, 8192u * 9u * sizeof(uint16_t), e->stream) != cudaSuccess ||
        cudaMemsetAsync(e->gdn_states[0], 0, (size_t)QW_NUM_GDN_LAYERS * 32u * 128u * 128u * sizeof(float),
                        e->stream) != cudaSuccess ||
        cudaMemsetAsync(e->gdn_conv_states[0], 0, (size_t)QW_NUM_GDN_LAYERS * 8192u * 3u * sizeof(uint16_t),
                        e->stream) != cudaSuccess) {
        return -1;
    }
    if (e->mtp.enabled &&
        cudaMemsetAsync(e->mtp.last_res_hc, 0, 8192u * sizeof(uint16_t), e->stream) != cudaSuccess) {
        return -1;
    }
    if (e->opt.kv_dtype == QW_KV_INT8) {
        if (e->radix.n_nodes == 0 && e->kv_i8.n_phys_used == 0) {
            if (qw_kv_tiered_reset(&e->kv_i8, e->stream) != 0) return -1;
        } else {
            if (qw_kv_tiered_reset_scratch(&e->kv_i8, e->stream) != 0) return -1;
        }
    } else {
        for (int i = 0; i < QW_NUM_QSA_LAYERS; i++) {
            if (cudaMemsetAsync(e->qsa_tail[i], 0, 4u * 128u * sizeof(uint16_t), e->stream) != cudaSuccess) {
                return -1;
            }
        }
    }
    if (cudaStreamSynchronize(e->stream) != cudaSuccess) return -1;
    e->h2d_pending = 0;
    for (int st_i = 0; st_i < QW_PLE_STAGE_SLOTS; st_i++) e->h2d_stage_pending[st_i] = 0;
    return 0;
}

void qw_eng_sync_seq0_from_primary(qw_engine *e) {
    qw_batch_seq *s0 = &e->seq[0];
    s0->pos = qw_eng_load_pos(e);
    s0->rope_delta = e->rope_delta;
    s0->has_vision = e->has_vision;
    s0->logits_valid = e->logits_valid;
    s0->live_logits = e->live_logits ? e->live_logits : e->sc.logits;
    s0->mtp_kv_pos = e->mtp.enabled ? e->mtp.kv_pos : 0;
    s0->ple_host_state = e->ple_host_state;
    s0->rng_state = e->rng_state;
    s0->rng_seed_tag = e->rng_seed_tag;
    s0->rng_seeded = e->rng_seeded;
}

void qw_eng_sync_primary_from_seq0(qw_engine *e) {
    const qw_batch_seq *s0 = &e->seq[0];
    qw_eng_store_pos(e, s0->pos);
    e->rope_delta = s0->rope_delta;
    e->has_vision = s0->has_vision;
    e->logits_valid = s0->logits_valid;
    e->live_logits = s0->live_logits ? s0->live_logits : e->sc.logits;
    if (e->mtp.enabled) e->mtp.kv_pos = s0->mtp_kv_pos;
    e->ple_host_state = s0->ple_host_state;
    e->rng_state = s0->rng_state;
    e->rng_seed_tag = s0->rng_seed_tag;
    e->rng_seeded = s0->rng_seeded;
}

int qw_reset_presence(qw_engine *e) {
    if (!e) return -1;
    e->rng_seeded = 0;
    size_t v = (size_t)e->w->cfg.vocab_size;
    if (cudaMemsetAsync(e->d_presence, 0, v, e->stream) != cudaSuccess ||
        cudaMemsetAsync(e->d_tok_counts, 0, v * sizeof(uint16_t), e->stream) != cudaSuccess) {
        return -1;
    }
    return 0;
}

int qw_engine_reset(qw_engine *e) {
    if (!e) return -1;
    qw_snapshot_pool_clear(&e->snapshots);
    if (qw_eng_zero_recurrent_states(e) != 0) return -1;
    return qw_reset_presence(e);
}

qw_engine *qw_open(const char *weights_dir, const qw_options *opt) {
    qw_engine *e = (qw_engine *)calloc(1, sizeof(qw_engine));
    if (!e) return NULL;

    if (opt) {
        e->opt = *opt;
    } else {
        e->opt.max_context = 16384;
        e->opt.kv_dtype = QW_KV_BF16;
    }
    if (e->opt.max_context <= 0) e->opt.max_context = 16384;
    if (e->opt.kv_dtype != QW_KV_BF16 && e->opt.kv_dtype != QW_KV_INT8) {
        fprintf(stderr, "qw_open: unsupported kv_dtype=%d\n", e->opt.kv_dtype);
        free(e);
        return NULL;
    }
    if (e->opt.use_mtp != 0) {
        e->opt.use_mtp = 1;
        e->opt.kv_dtype = QW_KV_INT8;
    }

    int use_int8_dense = (e->opt.kv_dtype == QW_KV_INT8) ? 1 : 0;
    const char *env_i8 = getenv("QWEN_DENSE_INT8");
    if (env_i8 != NULL && !e->opt.use_mtp) {
        use_int8_dense = (atoi(env_i8) != 0);
    }

    /* Overlap 1M cold-KV mmap + MADV_POPULATE_WRITE with weight uploads when cold tier is likely needed. */
    if (e->opt.kv_dtype == QW_KV_INT8 && e->opt.max_context > 327680 && e->opt.max_context <= 1048576) {
        int prep_layers = e->opt.use_mtp ? QW_KV_MAX_QSA_LAYERS : QW_KV_NUM_QSA_LAYERS;
        e->kv_prep = qw_kv_host_prep_start(e->opt.max_context, prep_layers);
    }

    e->w = qw_weights_open_dense(weights_dir, 1, use_int8_dense);
    if (!e->w) {
        qw_close(e);
        return NULL;
    }
    if (e->opt.use_mtp) {
        if (qw_weights_load_mtp(e->w, weights_dir) != 0) {
            qw_close(e);
            return NULL;
        }
        e->mtp.enabled = 1;
        e->mtp.draft_steps = 2;
        e->mtp.adaptive_prob = 0.85f;
        e->mtp.shortlist_tail_start = (e->w->cfg.vocab_size > 248044) ? 248044 : e->w->cfg.vocab_size;
        e->mtp.shortlist_v = 65536;
        if (e->mtp.shortlist_v >= e->mtp.shortlist_tail_start) e->mtp.shortlist_v = 0;
        const char *env_sl = getenv("QWEN_MTP_SHORTLIST");
        if (env_sl != NULL) {
            int sl = atoi(env_sl);
            e->mtp.shortlist_v = (sl > 0 && sl < e->mtp.shortlist_tail_start) ? sl : 0;
        }
        const char *env_d = getenv("QWEN_MTP_DRAFT_STEPS");
        if (env_d != NULL) {
            int d = atoi(env_d);
            if (d >= 1 && d <= QW_MTP_MAX_SELF_DRAFT) e->mtp.draft_steps = d;
        }
        const char *env_ap = getenv("QWEN_MTP_ADAPTIVE");
        if (env_ap != NULL) {
            float ap = strtof(env_ap, NULL);
            if (isfinite(ap) && ap >= 0.0f && ap < 1.0f) e->mtp.adaptive_prob = ap;
        }
    }
    e->prompt_lookup_enabled = 1;
    const char *env_pl = getenv("QWEN_PROMPT_LOOKUP");
    if (env_pl != NULL) {
        e->prompt_lookup_enabled = (atoi(env_pl) != 0);
    }
    e->prompt_lookup_3gram_max_k = 0;
    const char *env_pl3 = getenv("QWEN_PROMPT_LOOKUP_3GRAM");
    if (env_pl3 != NULL) {
        int v3 = atoi(env_pl3);
        if (v3 < 0) v3 = 0;
        if (v3 > QW_MTP_MAX_VERIFY - 1) v3 = QW_MTP_MAX_VERIFY - 1;
        e->prompt_lookup_3gram_max_k = v3;
    }
    qw_weights_release_upload_ring();
    if (e->opt.max_context > e->w->cfg.max_position_embeddings || e->opt.max_context > INT_MAX - 3) {
        fprintf(stderr, "qw_open: max_context=%d exceeds model limit %d\n",
                e->opt.max_context, e->w->cfg.max_position_embeddings);
        qw_close(e);
        return NULL;
    }
    e->max_context = e->opt.max_context;
    e->max_blocks = (e->max_context + 3) / 4;
    e->snapshot_interval = (e->max_context >= 131072) ? 32768 : QW_SNAPSHOT_INTERVAL;
    atomic_init(&e->pos, 0);

    e->token_history = (int32_t *)malloc((size_t)e->max_context * sizeof(int32_t));
    e->h_ple_rows = (int64_t *)malloc((size_t)QW_PREFILL_CHUNK * (size_t)QW_PLE_HEADS * sizeof(int64_t));
    if (!e->token_history || !e->h_ple_rows ||
        qw_prompt_lookup_init(&e->lookup, e->max_context) != 0 ||
        qw_snapshot_pool_init(&e->snapshots, QW_DEFAULT_MAX_SNAPSHOTS) != 0) {
        qw_close(e);
        return NULL;
    }

    e->active_slot = 0;
    atomic_init(&e->slot_ram_used, 0);
    atomic_init(&e->batch_active_cnt, 0);
    if (e->opt.kv_dtype == QW_KV_INT8) {
        e->n_slots = QW_MAX_SLOTS;
        size_t ram_budget = QW_DEFAULT_SLOT_RAM_BYTES;
        const char *env_ram = getenv("QWEN_SLOT_RAM_MIB");
        if (env_ram != NULL) {
            long long mib = atoll(env_ram);
            if (mib < 0) mib = 0;
            ram_budget = (size_t)mib * (1024u * 1024u);
        }
        atomic_init(&e->slot_ram_budget, ram_budget);

        int smax = e->max_context;
        const char *env_smax = getenv("QWEN_SLOT_MAX_TOKENS");
        if (env_smax != NULL) {
            smax = atoi(env_smax);
            if (smax < 0) smax = 0;
        }
        if (smax > e->max_context) smax = e->max_context;
        e->slot_max_tokens = smax;
        for (int si = 0; si < QW_MAX_SLOTS; si++) {
            qw_kv_snapshot_init(&e->slots[si].kv_snap);
            if (qw_snapshot_pool_init_shared(&e->slots[si].snapshots, QW_DEFAULT_MAX_SNAPSHOTS,
                                             e->snapshots.stage) != 0) {
                qw_close(e);
                return NULL;
            }
        }
    } else {
        e->n_slots = 1;
        e->slot_max_tokens = 0;
        atomic_init(&e->slot_ram_budget, 0);
    }

    e->max_batch = (e->opt.kv_dtype == QW_KV_INT8 && e->w->dense_is_int8) ? QW_MAX_BATCH : 1;
    e->mask_words = ((size_t)e->w->cfg.vocab_size + 31u) / 32u;

    /* Coalesced small pinned host slab: decode staging + 8 constrained mask slots + logit bias mirror. */
    size_t h_small_bytes = 0;
    qw_eng_pool_take(NULL, &h_small_bytes, 2048u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &h_small_bytes, sizeof(int));
    qw_eng_pool_take(NULL, &h_small_bytes, sizeof(int));
    for (int b = 0; b < QW_SPEC_MAX_OUT; b++) {
        qw_eng_pool_take(NULL, &h_small_bytes, e->mask_words * sizeof(uint32_t));
    }
    qw_eng_pool_take(NULL, &h_small_bytes, (size_t)QW_MAX_LOGIT_BIAS * sizeof(int32_t));
    qw_eng_pool_take(NULL, &h_small_bytes, (size_t)QW_MAX_LOGIT_BIAS * sizeof(float));
    h_small_bytes = qw_eng_align256_sz(h_small_bytes);

    /* Coalesced primary GPU state slab: pos/rope/masks/presence/counts/ext_logits/bias/PLE conv + contiguous GDN. */
    size_t state_bytes = 0;
    qw_eng_pool_take(NULL, &state_bytes, sizeof(int));
    qw_eng_pool_take(NULL, &state_bytes, sizeof(int));
    qw_eng_pool_take(NULL, &state_bytes, (size_t)QW_PREFILL_CHUNK * 3u * sizeof(int32_t));
    qw_eng_pool_take(NULL, &state_bytes, (size_t)QW_KV_MAX_QSA_LAYERS * 3u * sizeof(int32_t));
    for (int b = 0; b < QW_SPEC_MAX_OUT; b++) {
        qw_eng_pool_take(NULL, &state_bytes, e->mask_words * sizeof(uint32_t));
    }
    qw_eng_pool_take(NULL, &state_bytes, (size_t)e->w->cfg.vocab_size);
    qw_eng_pool_take(NULL, &state_bytes, (size_t)e->w->cfg.vocab_size * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &state_bytes, (size_t)e->w->cfg.vocab_size * sizeof(float));
    qw_eng_pool_take(NULL, &state_bytes, (size_t)QW_MAX_LOGIT_BIAS * sizeof(int32_t));
    qw_eng_pool_take(NULL, &state_bytes, (size_t)QW_MAX_LOGIT_BIAS * sizeof(float));
    qw_eng_pool_take(NULL, &state_bytes, 8192u * 9u * sizeof(uint16_t));
    qw_eng_pool_take(NULL, &state_bytes, (size_t)QW_NUM_GDN_LAYERS * 32u * 128u * 128u * sizeof(float));
    qw_eng_pool_take(NULL, &state_bytes, (size_t)QW_NUM_GDN_LAYERS * 8192u * 3u * sizeof(uint16_t));
    state_bytes = qw_eng_align256_sz(state_bytes);

    qw_eng_radix_init(&e->radix);

    if (cudaStreamCreate(&e->stream) != cudaSuccess ||
        cudaEventCreateWithFlags(&e->h2d_done, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&e->chunk_done, cudaEventDisableTiming) != cudaSuccess ||
        cudaHostAlloc((void **)&e->h_embed_stage[0], (size_t)QW_PREFILL_CHUNK * 8192u * sizeof(uint16_t),
                      cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void **)&e->h_embed_stage[1], (size_t)QW_PREFILL_CHUNK * 2048u * sizeof(uint16_t),
                      cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void **)&e->h_small_slab, h_small_bytes, cudaHostAllocDefault) != cudaSuccess ||
        qw_eng_alloc_dev((void **)&e->state_slab, state_bytes) != 0) {
        qw_close(e);
        return NULL;
    }
    size_t hs_off = 0;
    e->h_embed_one  = (uint16_t *)qw_eng_pool_take(e->h_small_slab, &hs_off, 2048u * sizeof(uint16_t));
    e->h_decode_pos = (int *)qw_eng_pool_take(e->h_small_slab, &hs_off, sizeof(int));
    e->h_rope_delta = (int *)qw_eng_pool_take(e->h_small_slab, &hs_off, sizeof(int));
    for (int b = 0; b < QW_SPEC_MAX_OUT; b++) {
        e->h_allowed_mask[b] = (uint32_t *)qw_eng_pool_take(e->h_small_slab, &hs_off, e->mask_words * sizeof(uint32_t));
    }
    e->h_bias_ids  = (int32_t *)qw_eng_pool_take(e->h_small_slab, &hs_off, (size_t)QW_MAX_LOGIT_BIAS * sizeof(int32_t));
    e->h_bias_vals = (float *)qw_eng_pool_take(e->h_small_slab, &hs_off, (size_t)QW_MAX_LOGIT_BIAS * sizeof(float));

    size_t st_off = 0;
    e->d_decode_pos     = (int *)qw_eng_pool_take(e->state_slab, &st_off, sizeof(int));
    e->d_rope_delta     = (int *)qw_eng_pool_take(e->state_slab, &st_off, sizeof(int));
    e->d_pos3d          = (int32_t *)qw_eng_pool_take(e->state_slab, &st_off, (size_t)QW_PREFILL_CHUNK * 3u * sizeof(int32_t));
    e->d_qsa_tail_pos3d = (int32_t *)qw_eng_pool_take(e->state_slab, &st_off, (size_t)QW_KV_MAX_QSA_LAYERS * 3u * sizeof(int32_t));
    for (int b = 0; b < QW_SPEC_MAX_OUT; b++) {
        e->d_allowed_mask[b] = (uint32_t *)qw_eng_pool_take(e->state_slab, &st_off, e->mask_words * sizeof(uint32_t));
        e->d_allowed_mask_id[b] = 0ULL;
    }
    e->d_presence     = (uint8_t *)qw_eng_pool_take(e->state_slab, &st_off, (size_t)e->w->cfg.vocab_size);
    e->d_tok_counts   = (uint16_t *)qw_eng_pool_take(e->state_slab, &st_off, (size_t)e->w->cfg.vocab_size * sizeof(uint16_t));
    e->d_ext_logits   = (float *)qw_eng_pool_take(e->state_slab, &st_off, (size_t)e->w->cfg.vocab_size * sizeof(float));
    e->d_bias_ids     = (int32_t *)qw_eng_pool_take(e->state_slab, &st_off, (size_t)QW_MAX_LOGIT_BIAS * sizeof(int32_t));
    e->d_bias_vals    = (float *)qw_eng_pool_take(e->state_slab, &st_off, (size_t)QW_MAX_LOGIT_BIAS * sizeof(float));
    e->ple_conv_state = (uint16_t *)qw_eng_pool_take(e->state_slab, &st_off, 8192u * 9u * sizeof(uint16_t));
    float *gdn_s_base = (float *)qw_eng_pool_take(e->state_slab, &st_off, (size_t)QW_NUM_GDN_LAYERS * 32u * 128u * 128u * sizeof(float));
    uint16_t *gdn_c_base = (uint16_t *)qw_eng_pool_take(e->state_slab, &st_off, (size_t)QW_NUM_GDN_LAYERS * 8192u * 3u * sizeof(uint16_t));
    for (int i = 0; i < QW_NUM_GDN_LAYERS; i++) {
        e->gdn_states[i] = gdn_s_base + (size_t)i * (32u * 128u * 128u);
        e->gdn_conv_states[i] = gdn_c_base + (size_t)i * (8192u * 3u);
    }

    for (int st_i = 0; st_i < QW_PLE_STAGE_SLOTS; st_i++) {
        if (cudaHostAlloc((void **)&e->h_ple_fp8_stage[st_i], (size_t)QW_PREFILL_CHUNK * 2048u,
                          cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc((void **)&e->h_pos3d_stage[st_i], (size_t)QW_PREFILL_CHUNK * 3u * sizeof(int32_t),
                          cudaHostAllocDefault) != cudaSuccess ||
            cudaEventCreateWithFlags(&e->h2d_stage_done[st_i], cudaEventDisableTiming) != cudaSuccess) {
            qw_close(e);
            return NULL;
        }
    }
    e->h_embed_hc = e->h_embed_stage[0];
    e->h_ple_fp8 = e->h_ple_fp8_stage[0];
    e->h_pos3d = e->h_pos3d_stage[0];

    e->ple_async = qw_ple_async_create(
        e->w->host_embed_tokens, e->w->cfg.vocab_size,
        e->w->host_ple_table, e->w->ple_table_rows,
        e->w->ple_multipliers, e->w->ple_head_vocab_sizes, e->w->ple_head_offsets,
        QW_PREFILL_CHUNK,
        e->h_embed_stage, e->h_ple_fp8_stage, e->h_pos3d_stage);
    if (!e->ple_async) {
        qw_close(e);
        return NULL;
    }

    e->use_fast_decode = 1;
    e->use_fast_prefill = 1;

    if (qw_scratch_alloc(&e->sc, QW_PREFILL_CHUNK, e->max_blocks, e->w->cfg.vocab_size) != 0 ||
        qw_sample_scratch_alloc(&e->sample_sc, e->w->cfg.vocab_size) != 0) {
        qw_close(e);
        return NULL;
    }
    e->live_logits = e->sc.logits;

    /* Allocate MTP and extra batch seq GPU slabs BEFORE qw_kv_tiered_alloc for VRAM cap sizing! */
    if (e->mtp.enabled && qw_eng_mtp_alloc(e) != 0) {
        qw_close(e);
        return NULL;
    }
    if (e->max_batch > 1 && qw_eng_batch_alloc(e) != 0) {
        qw_close(e);
        return NULL;
    }

    if (e->opt.kv_dtype == QW_KV_INT8) {
        int n_qsa_layers = e->mtp.enabled ? QW_KV_MAX_QSA_LAYERS : QW_KV_NUM_QSA_LAYERS;
        qw_kv_host_prep *prep = e->kv_prep;
        e->kv_prep = NULL;
        if (qw_kv_tiered_alloc_with_prep(&e->kv_i8, e->max_context, n_qsa_layers,
                                         e->opt.vram_reserve_bytes, prep) != 0) {
            qw_close(e);
            return NULL;
        }
        e->kv_i8.evict_cb = qw_eng_radix_evict_cb;
        e->kv_i8.evict_ctx = e;
        for (int i = 0; i < QW_NUM_QSA_LAYERS; i++) {
            e->qsa_tail[i] = e->kv_i8.tail_buf[i];
        }
        if (e->mtp.enabled &&
            cudaMemcpy(e->mtp.d_qsa_tail_ptrs, e->kv_i8.tail_buf,
                       (size_t)QW_KV_MAX_QSA_LAYERS * sizeof(uint16_t *), cudaMemcpyHostToDevice) != cudaSuccess) {
            qw_close(e);
            return NULL;
        }
    } else {
        size_t kv_layer_bytes = (size_t)e->max_context * 2u * 256u * sizeof(uint16_t);
        size_t pool_layer_bytes = (size_t)e->max_blocks * 128u * sizeof(uint16_t);
        for (int i = 0; i < QW_NUM_QSA_LAYERS; i++) {
            if (qw_eng_alloc_dev((void **)&e->qsa_k_cache[i], kv_layer_bytes) != 0 ||
                qw_eng_alloc_dev((void **)&e->qsa_v_cache[i], kv_layer_bytes) != 0 ||
                qw_eng_alloc_dev((void **)&e->qsa_tail[i], 4u * 128u * sizeof(uint16_t)) != 0 ||
                qw_eng_alloc_dev((void **)&e->qsa_pooled_k[i], pool_layer_bytes) != 0) {
                qw_close(e);
                return NULL;
            }
        }
    }

    /* Wire seq[0] to alias the primary engine state (0 extra VRAM, zero-copy B=1 <-> B=2..4!). */
    e->seq[0].token_history = e->token_history;
    e->seq[0].ple_conv_state = e->ple_conv_state;
    for (int i = 0; i < QW_NUM_GDN_LAYERS; i++) {
        e->seq[0].gdn_states[i] = e->gdn_states[i];
        e->seq[0].gdn_conv_states[i] = e->gdn_conv_states[i];
    }
    for (int l = 0; l < QW_NUM_QSA_LAYERS; l++) {
        e->seq[0].qsa_tail[l] = e->qsa_tail[l];
    }
    if (e->opt.kv_dtype == QW_KV_INT8 && e->mtp.enabled) {
        e->seq[0].qsa_tail[QW_NUM_QSA_LAYERS] = e->kv_i8.tail_buf[QW_NUM_QSA_LAYERS];
    }
    e->seq[0].d_qsa_tail_pos3d = e->d_qsa_tail_pos3d;
    e->seq[0].last_res_hc = e->mtp.enabled ? e->mtp.last_res_hc : NULL;
    e->seq[0].final_hidden = e->sc.final_hidden;
    e->seq[0].logits = e->sc.logits;
    e->seq[0].live_logits = e->sc.logits;
    e->seq[0].d_presence = e->d_presence;
    e->seq[0].d_tok_counts = e->d_tok_counts;
    e->seq[0].is_identity = 1;

    if (qw_engine_reset(e) != 0) {
        qw_close(e);
        return NULL;
    }
    /* Start non-blocking cancellable background prefault of embed_tokens + ple_fp8 after boot finishes. */
    qw_weights_start_bg_prefault(e->w);
    return e;
}

void qw_close(qw_engine *e) {
    if (!e) return;
    if (e->ple_async) {
        qw_ple_async_destroy(e->ple_async);
        e->ple_async = NULL;
    }
    if (e->kv_prep) {
        qw_kv_host_prep_discard(e->kv_prep);
        e->kv_prep = NULL;
    }
    if (e->stream) {
        cudaStreamSynchronize(e->stream);
    }
    if (e->graph_l0) cudaGraphExecDestroy(e->graph_l0);
    if (e->graph_l1_39) cudaGraphExecDestroy(e->graph_l1_39);
    qw_eng_batch_free(e);
    qw_eng_mtp_free(e);
    qw_vision_runtime_free(&e->vis_rt);
    if (e->owns_dumper && e->dumper) qw_dumper_close(e->dumper);
    (void)qw_radix_clear(e);
    if (e->opt.kv_dtype == QW_KV_INT8) {
        qw_kv_tiered_free(&e->kv_i8);
        for (int i = 0; i < QW_NUM_QSA_LAYERS; i++) e->qsa_tail[i] = NULL;
    } else {
        for (int i = 0; i < QW_NUM_QSA_LAYERS; i++) {
            cudaFree(e->qsa_k_cache[i]);
            cudaFree(e->qsa_v_cache[i]);
            cudaFree(e->qsa_tail[i]);
            cudaFree(e->qsa_pooled_k[i]);
        }
    }
    cudaFree(e->state_slab);
    qw_sample_scratch_free(&e->sample_sc);
    qw_scratch_free(&e->sc);
    for (int st_i = 0; st_i < QW_PLE_STAGE_SLOTS; st_i++) {
        if (e->h_embed_stage[st_i]) cudaFreeHost(e->h_embed_stage[st_i]);
        if (e->h_ple_fp8_stage[st_i]) cudaFreeHost(e->h_ple_fp8_stage[st_i]);
        if (e->h_pos3d_stage[st_i]) cudaFreeHost(e->h_pos3d_stage[st_i]);
        if (e->h2d_stage_done[st_i]) cudaEventDestroy(e->h2d_stage_done[st_i]);
    }
    if (e->h_small_slab) cudaFreeHost(e->h_small_slab);
    free(e->h_mtp_vis_emb);
    if (e->chunk_done) cudaEventDestroy(e->chunk_done);
    if (e->h2d_done) cudaEventDestroy(e->h2d_done);
    if (e->stream) cudaStreamDestroy(e->stream);
    /* Free parked slots strictly BEFORE e->snapshots (which owns the shared pinned stage buffer). */
    for (int si = 0; si < QW_MAX_SLOTS; si++) {
        qw_snapshot_pool_free(&e->slots[si].snapshots);
        qw_snapshot_item_free(&e->slots[si].active_state);
        qw_kv_snapshot_free(&e->slots[si].kv_snap);
        free(e->slots[si].token_history);
        e->slots[si].token_history = NULL;
        e->slots[si].token_cap = 0;
        e->slots[si].occupied = 0;
        e->slots[si].pos = 0;
    }
    qw_snapshot_pool_free(&e->snapshots);
    qw_prompt_lookup_free(&e->lookup);
    free(e->h_ple_rows);
    free(e->token_history);
    qw_weights_close(e->w);
    free(e);
}

int qw_engine_pos(const qw_engine *e) {
    return e ? qw_eng_load_pos(e) : -1;
}

void qw_engine_set_fast_decode(qw_engine *e, int enable) {
    if (e) e->use_fast_decode = (enable != 0);
}

void qw_engine_set_fast_prefill(qw_engine *e, int enable) {
    if (e) e->use_fast_prefill = (enable != 0);
}

int qw_vocab_size(const qw_engine *e) {
    return (e && e->w) ? e->w->cfg.vocab_size : -1;
}

int qw_pos(const qw_engine *e) {
    return qw_engine_pos(e);
}

int qw_history(const qw_engine *e, int32_t *out, int max_n) {
    if (!e || (!out && max_n > 0) || max_n < 0) return -1;
    int pos = qw_eng_load_pos(e);
    int n = (pos < max_n) ? pos : max_n;
    if (n > 0) {
        memcpy(out, e->token_history, (size_t)n * sizeof(int32_t));
    }
    return pos;
}

int qw_save_snapshot(qw_engine *e) {
    int pos = e ? qw_eng_load_pos(e) : 0;
    if (!e || pos <= 0) return -1;
    if (qw_eng_ensure_gdn_bank0(e) != 0) return -1;
    const uint16_t *d_fh = e->logits_valid ? e->sc.final_hidden : NULL;
    const uint16_t *d_mr = e->mtp.enabled ? e->mtp.last_res_hc : NULL;
    const uint16_t *d_mt = e->mtp.enabled ? e->kv_i8.tail_buf[QW_NUM_QSA_LAYERS] : NULL;
    int rc = qw_snapshot_save_mrope(
        &e->snapshots, pos, e->rope_delta, e->d_qsa_tail_pos3d,
        &e->ple_host_state, d_fh, d_mr, d_mt,
        e->ple_conv_state, e->gdn_states, e->gdn_conv_states, e->qsa_tail, e->stream);
    if (rc == 0) {
        e->h2d_pending = 0;
        if (e->opt.kv_dtype == QW_KV_INT8 && !e->batch_mode) {
            (void)qw_eng_radix_insert_seq(e, 0, 0);
        }
    }
    return rc;
}

static size_t read_self_vmrss_bytes(void) {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return 0;
    char line[256];
    size_t rss = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmRSS:", 6) == 0) {
            unsigned long kb = 0;
            if (sscanf(line + 6, "%lu", &kb) == 1) {
                rss = (size_t)kb * 1024u;
            }
            break;
        }
    }
    fclose(f);
    return rss;
}

int qw_mem_info(
    const qw_engine *e,
    size_t *vram_used,
    size_t *vram_total,
    size_t *host_rss,
    int *n_snapshots
) {
    if (!e) return -1;
    size_t vfree = 0, vtot = 0;
    if (cudaMemGetInfo(&vfree, &vtot) != cudaSuccess) return -1;
    if (vram_used) *vram_used = vtot - vfree;
    if (vram_total) *vram_total = vtot;
    if (host_rss) *host_rss = read_self_vmrss_bytes();
    if (n_snapshots) *n_snapshots = qw_snapshot_pool_count(&e->snapshots);
    return 0;
}

int qw_kv_pool_stats(const qw_engine *e, int *out_phys_used, int *out_phys_shared, int *out_max_blocks) {
    if (!e || e->opt.kv_dtype != QW_KV_INT8) return -1;
    if (out_phys_used) *out_phys_used = e->kv_i8.n_phys_used;
    if (out_phys_shared) *out_phys_shared = e->kv_i8.n_phys_shared;
    if (out_max_blocks) *out_max_blocks = e->kv_i8.max_blocks;
    return 0;
}
