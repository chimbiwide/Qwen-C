#define _POSIX_C_SOURCE 200809L
#include "engine_internal.h"

#include <math.h>
#include <string.h>
#include <time.h>

uint64_t qw_eng_default_entropy_seed(const void *ptr) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ((uint64_t)ts.tv_sec << 32) ^ (uint64_t)ts.tv_nsec ^ (uint64_t)(uintptr_t)ptr;
}

int qw_logits(qw_engine *e, float *out, int n_vocab) {
    if (!e || !out || !e->logits_valid || n_vocab <= 0 || n_vocab > e->w->cfg.vocab_size) return -1;
    const float *src = e->live_logits ? e->live_logits : e->sc.logits;
    if (cudaMemcpyAsync(out, src, (size_t)n_vocab * sizeof(float),
                        cudaMemcpyDeviceToHost, e->stream) != cudaSuccess ||
        cudaStreamSynchronize(e->stream) != cudaSuccess) {
        return -1;
    }
    e->h2d_pending = 0;
    return 0;
}

int qw_engine_argmax_logit(qw_engine *e, int32_t *out_token) {
    if (!e || !out_token || !e->logits_valid) return -1;
    const float *src = e->live_logits ? e->live_logits : e->sc.logits;
    if (qw_sample_gpu(
            src, NULL, e->w->cfg.vocab_size,
            0.0f, 1.0f, 1, 0.0f, 0.0f, 0.0f,
            &e->sample_sc, out_token, e->stream) != cudaSuccess) {
        return -1;
    }
    e->h2d_pending = 0;
    return 0;
}

const uint32_t *qw_eng_stage_allowed_mask_cached(
    qw_engine *e,
    const uint32_t *host_mask,
    uint64_t mask_id,
    int preferred_slot,
    unsigned int *used_slots_mask,
    cudaStream_t st,
    int *err_out
) {
    if (err_out) *err_out = 0;
    if (!host_mask) return NULL;

    if (mask_id != 0ULL) {
        for (int k = 0; k < QW_SPEC_MAX_OUT; k++) {
            if (e->d_allowed_mask_id[k] == mask_id) {
                *used_slots_mask |= (1u << (unsigned)k);
                return e->d_allowed_mask[k];
            }
        }
    }

    int slot = -1;
    if (preferred_slot >= 0 && preferred_slot < QW_SPEC_MAX_OUT &&
        !(*used_slots_mask & (1u << (unsigned)preferred_slot)) &&
        e->d_allowed_mask_id[preferred_slot] == 0ULL) {
        slot = preferred_slot;
    }
    if (slot < 0) {
        for (int k = 0; k < QW_SPEC_MAX_OUT; k++) {
            if (!(*used_slots_mask & (1u << (unsigned)k)) && e->d_allowed_mask_id[k] == 0ULL) {
                slot = k;
                break;
            }
        }
    }
    if (slot < 0) {
        if (preferred_slot >= 0 && preferred_slot < QW_SPEC_MAX_OUT &&
            !(*used_slots_mask & (1u << (unsigned)preferred_slot))) {
            slot = preferred_slot;
        } else {
            for (int k = 0; k < QW_SPEC_MAX_OUT; k++) {
                if (!(*used_slots_mask & (1u << (unsigned)k))) {
                    slot = k;
                    break;
                }
            }
        }
    }
    if (slot < 0) {
        if (err_out) *err_out = -1;
        return NULL;
    }

    memcpy(e->h_allowed_mask[slot], host_mask, e->mask_words * sizeof(uint32_t));
    if (cudaMemcpyAsync(e->d_allowed_mask[slot], e->h_allowed_mask[slot],
                        e->mask_words * sizeof(uint32_t),
                        cudaMemcpyHostToDevice, st) != cudaSuccess) {
        if (err_out) *err_out = -1;
        return NULL;
    }
    e->d_allowed_mask_id[slot] = mask_id;
    *used_slots_mask |= (1u << (unsigned)slot);
    return e->d_allowed_mask[slot];
}

int qw_sample_masked_cached(
    qw_engine *e,
    const qw_sampling *s,
    const uint32_t *allowed_mask,
    uint64_t mask_id,
    int32_t *token
) {
    if (!e || !token || !e->logits_valid) return -1;

    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    float min_p = 0.0f;
    float presence_penalty = 0.0f;
    uint64_t seed = 0;

    if (s) {
        temperature = s->temperature;
        top_p = s->top_p;
        top_k = s->top_k;
        min_p = s->min_p;
        presence_penalty = s->presence_penalty;
        seed = s->seed;
    }

    if (!e->rng_seeded || (seed != 0 && seed != e->rng_seed_tag)) {
        e->rng_state = (seed != 0) ? seed : qw_eng_default_entropy_seed(e);
        e->rng_seed_tag = seed;
        e->rng_seeded = 1;
    }

    /* Uniform float in [0, 1) from top 24 bits of SplitMix64. */
    uint64_t r = qw_eng_splitmix64_next(&e->rng_state);
    float rand_u = (float)((r >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
    const float *src_logits = e->live_logits ? e->live_logits : e->sc.logits;

    cudaError_t serr;
    if (allowed_mask != NULL) {
        unsigned int used_slots = 0u;
        int merr = 0;
        const uint32_t *d_mask = qw_eng_stage_allowed_mask_cached(
            e, allowed_mask, mask_id, 0, &used_slots, e->stream, &merr);
        if (merr != 0) return -1;
        serr = qw_sample_masked_gpu(
            src_logits,
            (presence_penalty != 0.0f) ? e->d_presence : NULL,
            d_mask,
            e->w->cfg.vocab_size,
            temperature, top_p, top_k, min_p, presence_penalty, rand_u,
            &e->sample_sc, token, e->stream);
    } else {
        serr = qw_sample_gpu(
            src_logits,
            (presence_penalty != 0.0f) ? e->d_presence : NULL,
            e->w->cfg.vocab_size,
            temperature, top_p, top_k, min_p, presence_penalty, rand_u,
            &e->sample_sc, token, e->stream);
    }
    if (serr != cudaSuccess) {
        return -1;
    }
    e->h2d_pending = 0;

    if (*token >= 0 && *token < e->w->cfg.vocab_size) {
        if (cudaMemsetAsync(e->d_presence + *token, 1, 1u, e->stream) != cudaSuccess ||
            qw_inc_tok_count_gpu(e->d_tok_counts, *token, e->w->cfg.vocab_size, e->stream) != cudaSuccess) {
            return -1;
        }
    }
    return 0;
}

static int sample_ext_impl(
    qw_engine *e,
    const float *src_logits,
    uint8_t *d_presence,
    uint16_t *d_tok_counts,
    uint64_t *rng_state,
    uint64_t *rng_seed_tag,
    int *rng_seeded,
    const void *entropy_tag,
    int mask_pref_slot,
    const qw_sampling *s,
    const qw_sampling_ext *ext,
    const uint32_t *allowed_mask,
    uint64_t mask_id,
    int top_logprobs,
    int32_t *out_token,
    qw_token_logprobs *out_lp
) {
    if (ext != NULL &&
        (ext->n_bias < 0 || ext->n_bias > QW_MAX_LOGIT_BIAS ||
         (ext->n_bias > 0 && (!ext->bias_ids || !ext->bias_vals)))) {
        return -1;
    }
    if (out_lp != NULL) {
        if (top_logprobs < 0) return -1;
        if (top_logprobs > QW_MAX_TOP_LOGPROBS) top_logprobs = QW_MAX_TOP_LOGPROBS;
    }

    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    float min_p = 0.0f;
    float presence_penalty = 0.0f;
    uint64_t seed = 0;
    if (s) {
        temperature = s->temperature;
        top_p = s->top_p;
        top_k = s->top_k;
        min_p = s->min_p;
        presence_penalty = s->presence_penalty;
        seed = s->seed;
    }

    float freq_pen = (ext && isfinite(ext->frequency_penalty)) ? ext->frequency_penalty : 0.0f;
    float rep_pen = (ext && isfinite(ext->repetition_penalty) && ext->repetition_penalty > 0.0f)
        ? ext->repetition_penalty : 1.0f;
    int n_bias = ext ? ext->n_bias : 0;
    int ext_active = (freq_pen != 0.0f || rep_pen != 1.0f || n_bias > 0);

    if (!*rng_seeded || (seed != 0 && seed != *rng_seed_tag)) {
        *rng_state = (seed != 0) ? seed : qw_eng_default_entropy_seed(entropy_tag);
        *rng_seed_tag = seed;
        *rng_seeded = 1;
    }

    uint64_t r = qw_eng_splitmix64_next(rng_state);
    float rand_u = (float)((r >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
    int V = e->w->cfg.vocab_size;

    const uint32_t *d_mask = NULL;
    if (allowed_mask != NULL) {
        unsigned int used_slots = 0u;
        int merr = 0;
        d_mask = qw_eng_stage_allowed_mask_cached(
            e, allowed_mask, mask_id, mask_pref_slot, &used_slots, e->stream, &merr);
        if (merr != 0) return -1;
    }

    const float *sample_logits = src_logits;
    float sample_pres_pen = presence_penalty;
    int need_transform = ext_active || (out_lp != NULL && presence_penalty != 0.0f);
    if (need_transform) {
        const int32_t *d_bids = NULL;
        const float *d_bvals = NULL;
        if (n_bias > 0) {
            memcpy(e->h_bias_ids, ext->bias_ids, (size_t)n_bias * sizeof(int32_t));
            memcpy(e->h_bias_vals, ext->bias_vals, (size_t)n_bias * sizeof(float));
            if (cudaMemcpyAsync(e->d_bias_ids, e->h_bias_ids, (size_t)n_bias * sizeof(int32_t),
                                cudaMemcpyHostToDevice, e->stream) != cudaSuccess ||
                cudaMemcpyAsync(e->d_bias_vals, e->h_bias_vals, (size_t)n_bias * sizeof(float),
                                cudaMemcpyHostToDevice, e->stream) != cudaSuccess) {
                return -1;
            }
            d_bids = e->d_bias_ids;
            d_bvals = e->d_bias_vals;
        }
        if (qw_sample_transform_logits_gpu(
                src_logits, e->d_ext_logits, d_presence, d_tok_counts, V,
                presence_penalty, freq_pen, rep_pen, d_bids, d_bvals, n_bias, e->stream) != cudaSuccess) {
            return -1;
        }
        sample_logits = e->d_ext_logits;
        sample_pres_pen = 0.0f;
    }

    cudaError_t serr = (d_mask != NULL)
        ? qw_sample_masked_gpu(
              sample_logits, (sample_pres_pen != 0.0f) ? d_presence : NULL, d_mask, V,
              temperature, top_p, top_k, min_p, sample_pres_pen, rand_u,
              &e->sample_sc, out_token, e->stream)
        : qw_sample_gpu(
              sample_logits, (sample_pres_pen != 0.0f) ? d_presence : NULL, V,
              temperature, top_p, top_k, min_p, sample_pres_pen, rand_u,
              &e->sample_sc, out_token, e->stream);
    if (serr != cudaSuccess) return -1;
    e->h2d_pending = 0;

    if (out_lp != NULL) {
        memset(out_lp, 0, sizeof(*out_lp));
        out_lp->token_id = *out_token;
        int32_t top_ids[QW_MAX_TOP_LOGPROBS];
        float top_lps[QW_MAX_TOP_LOGPROBS];
        int n_top = 0;
        if (qw_sample_logprobs_gpu(
                sample_logits, d_mask, V, *out_token, top_logprobs, &e->sample_sc,
                &out_lp->logprob,
                (top_logprobs > 0) ? top_ids : NULL,
                (top_logprobs > 0) ? top_lps : NULL,
                &n_top, e->stream) != cudaSuccess) {
            return -1;
        }
        out_lp->n_top = n_top;
        for (int i = 0; i < n_top; i++) {
            out_lp->top[i].token_id = top_ids[i];
            out_lp->top[i].logprob = top_lps[i];
        }
    }

    if (*out_token >= 0 && *out_token < V) {
        if (cudaMemsetAsync(d_presence + *out_token, 1, 1u, e->stream) != cudaSuccess ||
            qw_inc_tok_count_gpu(d_tok_counts, *out_token, V, e->stream) != cudaSuccess) {
            return -1;
        }
    }
    return 0;
}

int qw_sample_ext_cached(
    qw_engine *e,
    const qw_sampling *s,
    const qw_sampling_ext *ext,
    const uint32_t *allowed_mask,
    uint64_t mask_id,
    int top_logprobs,
    int32_t *token,
    qw_token_logprobs *out_lp
) {
    if (!e || !token || !e->logits_valid) return -1;
    int ext_active = (ext != NULL) &&
        ((isfinite(ext->frequency_penalty) && ext->frequency_penalty != 0.0f) ||
         (isfinite(ext->repetition_penalty) && ext->repetition_penalty > 0.0f && ext->repetition_penalty != 1.0f) ||
         ext->n_bias > 0);
    if (!ext_active && out_lp == NULL &&
        (ext == NULL || (ext->n_bias == 0))) {
        return qw_sample_masked_cached(e, s, allowed_mask, mask_id, token);
    }
    const float *src_logits = e->live_logits ? e->live_logits : e->sc.logits;
    return sample_ext_impl(
        e, src_logits, e->d_presence, e->d_tok_counts,
        &e->rng_state, &e->rng_seed_tag, &e->rng_seeded, e, 0,
        s, ext, allowed_mask, mask_id, top_logprobs, token, out_lp);
}

int qw_compute_logprobs(
    qw_engine *e,
    int seq_id,
    const uint32_t *allowed_mask,
    uint64_t mask_id,
    int32_t chosen_token,
    int top_logprobs,
    qw_token_logprobs *out_lp
) {
    if (!e || !out_lp || seq_id < 0 || seq_id >= e->max_batch || top_logprobs < 0) return -1;
    if (top_logprobs > QW_MAX_TOP_LOGPROBS) top_logprobs = QW_MAX_TOP_LOGPROBS;

    const float *src_logits = NULL;
    if (!e->batch_mode && seq_id == 0) {
        if (!e->logits_valid) return -1;
        src_logits = e->live_logits ? e->live_logits : e->sc.logits;
    } else {
        const qw_batch_seq *sq = &e->seq[seq_id];
        if (!sq->active || !sq->logits_valid) return -1;
        src_logits = sq->live_logits ? sq->live_logits : sq->logits;
    }

    const uint32_t *d_mask = NULL;
    if (allowed_mask != NULL) {
        unsigned int used_slots = 0u;
        int merr = 0;
        d_mask = qw_eng_stage_allowed_mask_cached(
            e, allowed_mask, mask_id, seq_id, &used_slots, e->stream, &merr);
        if (merr != 0) return -1;
    }

    memset(out_lp, 0, sizeof(*out_lp));
    out_lp->token_id = chosen_token;
    int32_t top_ids[QW_MAX_TOP_LOGPROBS];
    float top_lps[QW_MAX_TOP_LOGPROBS];
    int n_top = 0;
    if (qw_sample_logprobs_gpu(
            src_logits, d_mask, e->w->cfg.vocab_size, chosen_token, top_logprobs, &e->sample_sc,
            &out_lp->logprob,
            (top_logprobs > 0) ? top_ids : NULL,
            (top_logprobs > 0) ? top_lps : NULL,
            &n_top, e->stream) != cudaSuccess) {
        return -1;
    }
    e->h2d_pending = 0;
    out_lp->n_top = n_top;
    for (int i = 0; i < n_top; i++) {
        out_lp->top[i].token_id = top_ids[i];
        out_lp->top[i].logprob = top_lps[i];
    }
    return 0;
}

int qw_sample_masked(
    qw_engine *e,
    const qw_sampling *s,
    const uint32_t *allowed_mask,
    int32_t *token
) {
    return qw_sample_masked_cached(e, s, allowed_mask, 0ULL, token);
}

int qw_sample(qw_engine *e, const qw_sampling *s, int32_t *token) {
    return qw_sample_masked(e, s, NULL, token);
}

int qw_batch_sample_seq_cached(
    qw_engine *e,
    int seq_id,
    const qw_sampling *s,
    const uint32_t *allowed_mask,
    uint64_t mask_id,
    int32_t *out_token
) {
    if (!e || !out_token || seq_id < 0 || seq_id >= e->max_batch) return -1;
    if (!e->batch_mode && seq_id == 0) {
        return qw_sample_masked_cached(e, s, allowed_mask, mask_id, out_token);
    }
    qw_batch_seq *sq = &e->seq[seq_id];
    if (!sq->active || !sq->logits_valid) return -1;

    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    float min_p = 0.0f;
    float presence_penalty = 0.0f;
    uint64_t seed = 0;
    if (s) {
        temperature = s->temperature;
        top_p = s->top_p;
        top_k = s->top_k;
        min_p = s->min_p;
        presence_penalty = s->presence_penalty;
        seed = s->seed;
    }

    if (!sq->rng_seeded || (seed != 0 && seed != sq->rng_seed_tag)) {
        sq->rng_state = (seed != 0) ? seed : qw_eng_default_entropy_seed(sq);
        sq->rng_seed_tag = seed;
        sq->rng_seeded = 1;
    }
    uint64_t r = qw_eng_splitmix64_next(&sq->rng_state);
    float rand_u = (float)((r >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
    const float *src_logits = sq->live_logits ? sq->live_logits : sq->logits;

    cudaError_t serr;
    if (allowed_mask != NULL) {
        unsigned int used_slots = 0u;
        int merr = 0;
        const uint32_t *d_mask = qw_eng_stage_allowed_mask_cached(
            e, allowed_mask, mask_id, seq_id, &used_slots, e->stream, &merr);
        if (merr != 0) return -1;
        serr = qw_sample_masked_gpu(
            src_logits,
            (presence_penalty != 0.0f) ? sq->d_presence : NULL,
            d_mask,
            e->w->cfg.vocab_size,
            temperature, top_p, top_k, min_p, presence_penalty, rand_u,
            &e->sample_sc, out_token, e->stream);
    } else {
        serr = qw_sample_gpu(
            src_logits,
            (presence_penalty != 0.0f) ? sq->d_presence : NULL,
            e->w->cfg.vocab_size,
            temperature, top_p, top_k, min_p, presence_penalty, rand_u,
            &e->sample_sc, out_token, e->stream);
    }
    if (serr != cudaSuccess) return -1;
    e->h2d_pending = 0;

    if (*out_token >= 0 && *out_token < e->w->cfg.vocab_size) {
        if (cudaMemsetAsync(sq->d_presence + *out_token, 1, 1u, e->stream) != cudaSuccess ||
            qw_inc_tok_count_gpu(sq->d_tok_counts, *out_token, e->w->cfg.vocab_size, e->stream) != cudaSuccess) {
            return -1;
        }
    }
    if (seq_id == 0) {
        e->rng_state = sq->rng_state;
        e->rng_seed_tag = sq->rng_seed_tag;
        e->rng_seeded = sq->rng_seeded;
    }
    return 0;
}

int qw_batch_sample_seq_ext_cached(
    qw_engine *e,
    int seq_id,
    const qw_sampling *s,
    const qw_sampling_ext *ext,
    const uint32_t *allowed_mask,
    uint64_t mask_id,
    int top_logprobs,
    int32_t *out_token,
    qw_token_logprobs *out_lp
) {
    if (!e || !out_token || seq_id < 0 || seq_id >= e->max_batch) return -1;
    if (!e->batch_mode && seq_id == 0) {
        return qw_sample_ext_cached(e, s, ext, allowed_mask, mask_id, top_logprobs, out_token, out_lp);
    }
    qw_batch_seq *sq = &e->seq[seq_id];
    if (!sq->active || !sq->logits_valid) return -1;

    int ext_active = (ext != NULL) &&
        ((isfinite(ext->frequency_penalty) && ext->frequency_penalty != 0.0f) ||
         (isfinite(ext->repetition_penalty) && ext->repetition_penalty > 0.0f && ext->repetition_penalty != 1.0f) ||
         ext->n_bias > 0);
    if (!ext_active && out_lp == NULL && (ext == NULL || ext->n_bias == 0)) {
        return qw_batch_sample_seq_cached(e, seq_id, s, allowed_mask, mask_id, out_token);
    }

    const float *src_logits = sq->live_logits ? sq->live_logits : sq->logits;
    int rc = sample_ext_impl(
        e, src_logits, sq->d_presence, sq->d_tok_counts,
        &sq->rng_state, &sq->rng_seed_tag, &sq->rng_seeded, sq, seq_id,
        s, ext, allowed_mask, mask_id, top_logprobs, out_token, out_lp);
    if (rc == 0 && seq_id == 0) {
        e->rng_state = sq->rng_state;
        e->rng_seed_tag = sq->rng_seed_tag;
        e->rng_seeded = sq->rng_seeded;
    }
    return rc;
}

int qw_batch_sample_seq(
    qw_engine *e,
    int seq_id,
    const qw_sampling *s,
    const uint32_t *allowed_mask,
    int32_t *out_token
) {
    return qw_batch_sample_seq_cached(e, seq_id, s, allowed_mask, 0ULL, out_token);
}
