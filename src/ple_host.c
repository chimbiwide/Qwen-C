#define _POSIX_C_SOURCE 200809L
#include "ple_host.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#define QW_PLE_NUM_WORKERS 4
#define QW_PLE_MT_THRESH 128

void qw_ple_init(qw_ple_state *st, int64_t eos_token_id) {
    st->eos_token_id = eos_token_id;
    st->prev[0] = eos_token_id;
    st->prev[1] = eos_token_id;
}

void qw_ple_state_advance(qw_ple_state *st, const int32_t *tokens, int n_tokens) {
    if (!st || !tokens || n_tokens <= 0) return;
    if (n_tokens == 1) {
        st->prev[0] = st->prev[1];
        st->prev[1] = (int64_t)tokens[0];
    } else {
        st->prev[0] = (int64_t)tokens[n_tokens - 2];
        st->prev[1] = (int64_t)tokens[n_tokens - 1];
    }
}

void qw_ple_div_init(const int64_t vocab_sizes[QW_PLE_HEADS], qw_ple_div_magic out[QW_PLE_HEADS]) {
    for (int h = 0; h < QW_PLE_HEADS; h++) {
        int64_t v = vocab_sizes[h];
        if (v <= 1) {
            out[h].d = (v == 1) ? 1u : 0u;
            out[h].mult = 0u;
            out[h].shift = 0u;
            out[h].pad = 1u;
            continue;
        }
        uint64_t d = (uint64_t)v;
        /* l = ceil(log2(d)) in [1..63] since 2 <= d <= 2^63 - 1.
         * Exact Granlund-Montgomery reciprocal for all 0 <= n < 2^63:
         *   m = ceil(2^(63 + l) / d) < 2^64,
         *   floor((n * m) / 2^(63 + l)) == floor(n / d). */
        int l = 64 - __builtin_clzll(d - 1u);
        unsigned __int128 num = ((unsigned __int128)1u << (63 + l)) + (unsigned __int128)(d - 1u);
        out[h].d = d;
        out[h].mult = (uint64_t)(num / (unsigned __int128)d);
        out[h].shift = (uint32_t)(l - 1);
        out[h].pad = 0u;
    }
}

static inline uint64_t ple_rem_u63(uint64_t n, const qw_ple_div_magic *m) {
    uint64_t hi = (uint64_t)(((unsigned __int128)n * (unsigned __int128)m->mult) >> 64);
    uint64_t q = hi >> m->shift;
    return n - q * m->d;
}

static __attribute__((noinline)) void ple_hash_fallback_row(
    uint64_t mix2,
    uint64_t mix3,
    const qw_ple_div_magic div_magic[QW_PLE_HEADS],
    const int64_t offsets[QW_PLE_HEADS],
    int64_t dst[QW_PLE_HEADS]
) {
    for (int h = 0; h < 8; h++) {
        int64_t v = (int64_t)div_magic[h].d;
        int64_t rem = (int64_t)mix2 % v;
        if (rem < 0) rem += v;
        dst[h] = rem + offsets[h];
    }
    for (int h = 8; h < 16; h++) {
        int64_t v = (int64_t)div_magic[h].d;
        int64_t rem = (int64_t)mix3 % v;
        if (rem < 0) rem += v;
        dst[h] = rem + offsets[h];
    }
}

void qw_ple_hash_tokens_fast(
    qw_ple_state *st,
    const int32_t *tokens,
    int n_tokens,
    const int64_t multipliers[3],
    const qw_ple_div_magic div_magic[QW_PLE_HEADS],
    const int64_t offsets[QW_PLE_HEADS],
    int64_t *out_rows
) {
    const int64_t eos = st->eos_token_id;
    const uint64_t m0 = (uint64_t)multipliers[0];
    const uint64_t m1 = (uint64_t)multipliers[1];
    const uint64_t m2 = (uint64_t)multipliers[2];

    int all_fast = 1;
    for (int h = 0; h < QW_PLE_HEADS; h++) {
        if (div_magic[h].pad != 0u) {
            all_fast = 0;
            break;
        }
    }

    int64_t p0 = st->prev[0];
    int64_t p1 = st->prev[1];

    for (int t = 0; t < n_tokens; t++) {
        int64_t tok = (int64_t)tokens[t];
        int64_t s0 = tok;
        int64_t s1 = p1;
        int64_t s2 = (p1 == eos) ? eos : p0;

        /* max_tok * max_mult < 2^63 - 1, so unsigned XOR + mod equals PyTorch int64 remainder. */
        uint64_t x0 = (uint64_t)s0 * m0;
        uint64_t x1 = (uint64_t)s1 * m1;
        uint64_t x2 = (uint64_t)s2 * m2;
        uint64_t mix2 = x0 ^ x1;
        uint64_t mix3 = mix2 ^ x2;

        int64_t *dst = out_rows + (size_t)t * QW_PLE_HEADS;
        if (__builtin_expect((((mix2 | mix3) >> 63) == 0u) && all_fast, 1)) {
            for (int h = 0; h < 8; h++) {
                dst[h] = (int64_t)ple_rem_u63(mix2, &div_magic[h]) + offsets[h];
            }
            for (int h = 8; h < 16; h++) {
                dst[h] = (int64_t)ple_rem_u63(mix3, &div_magic[h]) + offsets[h];
            }
        } else {
            ple_hash_fallback_row(mix2, mix3, div_magic, offsets, dst);
        }

        p0 = p1;
        p1 = tok;
    }

    st->prev[0] = p0;
    st->prev[1] = p1;
}

void qw_ple_hash_tokens(
    qw_ple_state *st,
    const int32_t *tokens,
    int n_tokens,
    const int64_t multipliers[3],
    const int64_t vocab_sizes[16],
    const int64_t offsets[16],
    int64_t *out_rows
) {
    static _Thread_local int tl_valid = 0;
    static _Thread_local int64_t tl_vocab[QW_PLE_HEADS];
    static _Thread_local qw_ple_div_magic tl_magic[QW_PLE_HEADS];

    if (__builtin_expect(!tl_valid || memcmp(tl_vocab, vocab_sizes, sizeof(tl_vocab)) != 0, 0)) {
        qw_ple_div_init(vocab_sizes, tl_magic);
        memcpy(tl_vocab, vocab_sizes, sizeof(tl_vocab));
        tl_valid = 1;
    }
    qw_ple_hash_tokens_fast(st, tokens, n_tokens, multipliers, tl_magic, offsets, out_rows);
}

static void ple_gather_fp8_range(
    const uint8_t *ple_table,
    const int64_t *rows_16,
    int t_start,
    int t_end,
    uint8_t *out_fp8
) {
    if (t_end <= t_start) return;
    size_t i_start = (size_t)t_start * QW_PLE_HEADS;
    size_t i_end = (size_t)t_end * QW_PLE_HEADS;
    size_t count = i_end - i_start;
    const size_t pf_dist = 16u;
    size_t prime = (count < pf_dist) ? count : pf_dist;

    for (size_t p = 0; p < prime; p++) {
        int64_t pf_row = rows_16[i_start + p];
        const uint8_t *pf_src = ple_table + (size_t)pf_row * QW_PLE_HEAD_DIM;
        __builtin_prefetch(pf_src, 0, 0);
        __builtin_prefetch(pf_src + 64, 0, 0);
    }

    size_t main_end = i_end - prime;
    for (size_t i = i_start; i < main_end; i++) {
        int64_t pf_row = rows_16[i + pf_dist];
        const uint8_t *pf_src = ple_table + (size_t)pf_row * QW_PLE_HEAD_DIM;
        __builtin_prefetch(pf_src, 0, 0);
        __builtin_prefetch(pf_src + 64, 0, 0);

        int64_t row = rows_16[i];
        const uint8_t *src = ple_table + (size_t)row * QW_PLE_HEAD_DIM;
        uint8_t *dst = out_fp8 + i * QW_PLE_HEAD_DIM;
        memcpy(dst, src, QW_PLE_HEAD_DIM);
    }
    for (size_t i = main_end; i < i_end; i++) {
        int64_t row = rows_16[i];
        const uint8_t *src = ple_table + (size_t)row * QW_PLE_HEAD_DIM;
        uint8_t *dst = out_fp8 + i * QW_PLE_HEAD_DIM;
        memcpy(dst, src, QW_PLE_HEAD_DIM);
    }
}

int qw_ple_gather_fp8(
    const uint8_t *ple_table,
    int64_t table_rows,
    const int64_t *rows_16,
    int n_tokens,
    uint8_t *out_fp8
) {
    if (n_tokens < 0) return -1;
    if (n_tokens == 0) return 0;
    size_t total_heads = (size_t)n_tokens * QW_PLE_HEADS;
    const size_t pf_dist = 16u;
    size_t prime = (total_heads < pf_dist) ? total_heads : pf_dist;

    /* Prime min(total_heads, 16) prefetches before the gather loop (fixes n_tokens == 1 and B=2..8). */
    for (size_t p = 0; p < prime; p++) {
        int64_t pf_row = rows_16[p];
        if ((uint64_t)pf_row < (uint64_t)table_rows) {
            const uint8_t *pf_src = ple_table + (size_t)pf_row * QW_PLE_HEAD_DIM;
            __builtin_prefetch(pf_src, 0, 0);
            __builtin_prefetch(pf_src + 64, 0, 0);
        }
    }

    size_t main_end = total_heads - prime;
    for (size_t i = 0; i < main_end; i++) {
        int64_t pf_row = rows_16[i + pf_dist];
        if ((uint64_t)pf_row < (uint64_t)table_rows) {
            const uint8_t *pf_src = ple_table + (size_t)pf_row * QW_PLE_HEAD_DIM;
            __builtin_prefetch(pf_src, 0, 0);
            __builtin_prefetch(pf_src + 64, 0, 0);
        }
        int64_t row = rows_16[i];
        if ((uint64_t)row >= (uint64_t)table_rows) return -1;
        const uint8_t *src = ple_table + (size_t)row * QW_PLE_HEAD_DIM;
        uint8_t *dst = out_fp8 + i * QW_PLE_HEAD_DIM;
        memcpy(dst, src, QW_PLE_HEAD_DIM);
    }
    for (size_t i = main_end; i < total_heads; i++) {
        int64_t row = rows_16[i];
        if ((uint64_t)row >= (uint64_t)table_rows) return -1;
        const uint8_t *src = ple_table + (size_t)row * QW_PLE_HEAD_DIM;
        uint8_t *dst = out_fp8 + i * QW_PLE_HEAD_DIM;
        memcpy(dst, src, QW_PLE_HEAD_DIM);
    }
    return 0;
}

/* ======================= ASYNC OVERLAPPED PLE + EMBED STAGER ======================= */

enum {
    PLE_SLOT_IDLE = 0,
    PLE_SLOT_QUEUED = 1,
    PLE_SLOT_RUNNING = 2,
    PLE_SLOT_DONE = 3
};

typedef struct {
    int state;
    qw_ple_stage_req req;
    qw_ple_stage_buf out;
    int64_t *rows_buf;   /* [max_chunk * QW_PLE_HEADS] */
    int *vis_idx_buf;    /* [max_chunk]: >= 0 vision embed index, -1 text token */
} ple_async_slot;

typedef struct {
    qw_ple_async *pa;
    int wid;
} ple_helper_arg;

struct qw_ple_async {
    const uint16_t *host_embed_tokens;
    int vocab_size;
    const uint8_t *host_ple_table;
    int64_t ple_table_rows;
    int64_t multipliers[3];
    int64_t vocab_sizes[16];
    qw_ple_div_magic div_magic[QW_PLE_HEADS];
    int64_t offsets[16];
    int max_chunk;

    ple_async_slot slots[QW_PLE_STAGE_SLOTS];

    pthread_mutex_t mu;
    pthread_cond_t cv_coord;
    pthread_cond_t cv_helpers;
    pthread_cond_t cv_helpers_done;
    pthread_cond_t cv_done;

    int queue[QW_PLE_STAGE_SLOTS];
    int q_head;
    int q_tail;
    int q_count;

    int active_slot;
    int active_n_workers;
    uint64_t job_epoch;
    int workers_done;
    int shutdown;

    pthread_t th_coord;
    pthread_t th_helpers[QW_PLE_NUM_WORKERS - 1];
    ple_helper_arg helper_args[QW_PLE_NUM_WORKERS - 1];
    int coord_started;
    int helpers_started[QW_PLE_NUM_WORKERS - 1];
};

static void ple_stage_slice(const qw_ple_async *pa, const ple_async_slot *sl, int wid, int n_workers) {
    int n = sl->req.n_tokens;
    int t_start = (n * wid) / n_workers;
    int t_end = (n * (wid + 1)) / n_workers;
    if (t_end <= t_start) return;

    const int32_t *tokens = sl->req.tokens;
    const uint16_t *emb_tbl = pa->host_embed_tokens;
    uint16_t *dst_emb = sl->out.h_embed;

    if (sl->req.vis_embeds == NULL) {
        const int pf_dist = 4;
        int prime_end = t_start + pf_dist;
        if (prime_end > t_end) prime_end = t_end;
        for (int p = t_start; p < prime_end; p++) {
            const uint16_t *pf = emb_tbl + (size_t)tokens[p] * QW_PLE_EMBED_DIM;
            __builtin_prefetch(pf, 0, 0);
            __builtin_prefetch(pf + 32, 0, 0);
        }
        for (int t = t_start; t < t_end; t++) {
            if (t + pf_dist < t_end) {
                const uint16_t *pf = emb_tbl + (size_t)tokens[t + pf_dist] * QW_PLE_EMBED_DIM;
                __builtin_prefetch(pf, 0, 0);
                __builtin_prefetch(pf + 32, 0, 0);
            }
            const uint16_t *src = emb_tbl + (size_t)tokens[t] * QW_PLE_EMBED_DIM;
            memcpy(dst_emb + (size_t)t * QW_PLE_EMBED_DIM, src, QW_PLE_EMBED_DIM * sizeof(uint16_t));
        }
    } else {
        const uint16_t *vis = sl->req.vis_embeds;
        const int *vidx = sl->vis_idx_buf;
        for (int t = t_start; t < t_end; t++) {
            const uint16_t *src = (vidx[t] >= 0)
                ? (vis + (size_t)vidx[t] * QW_PLE_EMBED_DIM)
                : (emb_tbl + (size_t)tokens[t] * QW_PLE_EMBED_DIM);
            memcpy(dst_emb + (size_t)t * QW_PLE_EMBED_DIM, src, QW_PLE_EMBED_DIM * sizeof(uint16_t));
        }
    }

    ple_gather_fp8_range(pa->host_ple_table, sl->rows_buf, t_start, t_end, sl->out.h_ple_fp8);
}

static void *ple_helper_main(void *arg) {
    ple_helper_arg *ha = (ple_helper_arg *)arg;
    qw_ple_async *pa = ha->pa;
    int wid = ha->wid;
    uint64_t seen_epoch = 0u;

    for (;;) {
        pthread_mutex_lock(&pa->mu);
        while (!pa->shutdown && pa->job_epoch == seen_epoch) {
            pthread_cond_wait(&pa->cv_helpers, &pa->mu);
        }
        if (pa->shutdown) {
            pthread_mutex_unlock(&pa->mu);
            return NULL;
        }
        seen_epoch = pa->job_epoch;
        int slot_idx = pa->active_slot;
        int n_workers = pa->active_n_workers;
        pthread_mutex_unlock(&pa->mu);

        if (slot_idx >= 0 && slot_idx < QW_PLE_STAGE_SLOTS && wid < n_workers) {
            ple_stage_slice(pa, &pa->slots[slot_idx], wid, n_workers);
        }

        pthread_mutex_lock(&pa->mu);
        pa->workers_done++;
        if (pa->workers_done >= n_workers) {
            pthread_cond_signal(&pa->cv_helpers_done);
        }
        pthread_mutex_unlock(&pa->mu);
    }
}

static void *ple_coord_main(void *arg) {
    qw_ple_async *pa = (qw_ple_async *)arg;

    for (;;) {
        pthread_mutex_lock(&pa->mu);
        while (!pa->shutdown && pa->q_count == 0) {
            pthread_cond_wait(&pa->cv_coord, &pa->mu);
        }
        if (pa->shutdown && pa->q_count == 0) {
            pthread_mutex_unlock(&pa->mu);
            return NULL;
        }
        int slot_idx = pa->queue[pa->q_head];
        pa->q_head = (pa->q_head + 1) % QW_PLE_STAGE_SLOTS;
        pa->q_count--;
        ple_async_slot *sl = &pa->slots[slot_idx];
        sl->state = PLE_SLOT_RUNNING;
        pthread_mutex_unlock(&pa->mu);

        /* Phase 1: Validate inputs, resolve multimodal cursor map, hash PLE rows, copy pos3d. */
        const qw_ple_stage_req *req = &sl->req;
        int n = req->n_tokens;
        int err = 0;
        int vis_cur = req->vis_cursor_in;
        qw_ple_state st = req->ple_state_in;

        if (n < 0 || n > pa->max_chunk || (n > 0 && req->tokens == NULL)) {
            err = -1;
        }
        if (!err && n > 0) {
            if (req->vis_embeds == NULL) {
                for (int t = 0; t < n; t++) {
                    int32_t tok = req->tokens[t];
                    if (tok < 0 || tok >= pa->vocab_size) {
                        err = -1;
                        break;
                    }
                }
            } else {
                for (int t = 0; t < n; t++) {
                    int32_t tok = req->tokens[t];
                    if (tok < 0 || tok >= pa->vocab_size) {
                        err = -1;
                        break;
                    }
                    if (tok == req->img_tok_id) {
                        if (vis_cur < 0 || vis_cur >= req->n_vis_avail) {
                            err = -1;
                            break;
                        }
                        sl->vis_idx_buf[t] = vis_cur++;
                    } else {
                        sl->vis_idx_buf[t] = -1;
                    }
                }
            }
        }
        if (!err && n > 0) {
            qw_ple_hash_tokens_fast(
                &st, req->tokens, n,
                pa->multipliers, pa->div_magic, pa->offsets, sl->rows_buf);
            size_t total_heads = (size_t)n * QW_PLE_HEADS;
            for (size_t i = 0; i < total_heads; i++) {
                int64_t r = sl->rows_buf[i];
                if (r < 0 || r >= pa->ple_table_rows) {
                    err = -1;
                    break;
                }
            }
        }

        int has_pos3d = 0;
        if (!err && req->pos3d != NULL) {
            if (sl->out.h_pos3d == NULL) {
                err = -1;
            } else {
                if (n > 0) {
                    memcpy(sl->out.h_pos3d, req->pos3d, (size_t)n * 3u * sizeof(int32_t));
                }
                has_pos3d = 1;
            }
        }

        sl->out.status = err;
        sl->out.n_tokens = err ? 0 : n;
        sl->out.ple_state_out = st;
        sl->out.vis_cursor_out = vis_cur;
        sl->out.has_pos3d = has_pos3d;

        /* Phase 2: Parallel host embed + PLE FP8 gather across 4 persistent threads. */
        if (!err && n > 0) {
            if (n < QW_PLE_MT_THRESH || QW_PLE_NUM_WORKERS <= 1) {
                ple_stage_slice(pa, sl, 0, 1);
            } else {
                pthread_mutex_lock(&pa->mu);
                pa->active_slot = slot_idx;
                pa->active_n_workers = QW_PLE_NUM_WORKERS;
                pa->workers_done = 0;
                pa->job_epoch++;
                pthread_cond_broadcast(&pa->cv_helpers);
                pthread_mutex_unlock(&pa->mu);

                ple_stage_slice(pa, sl, 0, QW_PLE_NUM_WORKERS);

                pthread_mutex_lock(&pa->mu);
                pa->workers_done++;
                while (pa->workers_done < QW_PLE_NUM_WORKERS) {
                    pthread_cond_wait(&pa->cv_helpers_done, &pa->mu);
                }
                pa->active_slot = -1;
                pthread_mutex_unlock(&pa->mu);
            }
        }

        pthread_mutex_lock(&pa->mu);
        sl->state = PLE_SLOT_DONE;
        pthread_cond_broadcast(&pa->cv_done);
        pthread_mutex_unlock(&pa->mu);
    }
}

qw_ple_async *qw_ple_async_create(
    const uint16_t *host_embed_tokens,
    int vocab_size,
    const uint8_t *host_ple_table,
    int64_t ple_table_rows,
    const int64_t multipliers[3],
    const int64_t vocab_sizes[16],
    const int64_t offsets[16],
    int max_chunk,
    uint16_t *h_embed_slots[QW_PLE_STAGE_SLOTS],
    uint8_t *h_ple_fp8_slots[QW_PLE_STAGE_SLOTS],
    int32_t *h_pos3d_slots[QW_PLE_STAGE_SLOTS]
) {
    if (!host_embed_tokens || vocab_size <= 0 || !host_ple_table || ple_table_rows <= 0 ||
        !multipliers || !vocab_sizes || !offsets || max_chunk <= 0 ||
        !h_embed_slots || !h_ple_fp8_slots) {
        return NULL;
    }
    for (int s = 0; s < QW_PLE_STAGE_SLOTS; s++) {
        if (!h_embed_slots[s] || !h_ple_fp8_slots[s]) return NULL;
    }

    qw_ple_async *pa = (qw_ple_async *)calloc(1, sizeof(*pa));
    if (!pa) return NULL;

    pa->host_embed_tokens = host_embed_tokens;
    pa->vocab_size = vocab_size;
    pa->host_ple_table = host_ple_table;
    pa->ple_table_rows = ple_table_rows;
    memcpy(pa->multipliers, multipliers, sizeof(pa->multipliers));
    memcpy(pa->vocab_sizes, vocab_sizes, sizeof(pa->vocab_sizes));
    qw_ple_div_init(vocab_sizes, pa->div_magic);
    memcpy(pa->offsets, offsets, sizeof(pa->offsets));
    pa->max_chunk = max_chunk;
    pa->active_slot = -1;

    for (int s = 0; s < QW_PLE_STAGE_SLOTS; s++) {
        pa->slots[s].out.h_embed = h_embed_slots[s];
        pa->slots[s].out.h_ple_fp8 = h_ple_fp8_slots[s];
        pa->slots[s].out.h_pos3d = h_pos3d_slots ? h_pos3d_slots[s] : NULL;
        pa->slots[s].rows_buf = (int64_t *)malloc((size_t)max_chunk * QW_PLE_HEADS * sizeof(int64_t));
        pa->slots[s].vis_idx_buf = (int *)malloc((size_t)max_chunk * sizeof(int));
        if (!pa->slots[s].rows_buf || !pa->slots[s].vis_idx_buf) {
            for (int k = 0; k <= s; k++) {
                free(pa->slots[k].rows_buf);
                free(pa->slots[k].vis_idx_buf);
            }
            free(pa);
            return NULL;
        }
    }

    pthread_mutex_init(&pa->mu, NULL);
    pthread_cond_init(&pa->cv_coord, NULL);
    pthread_cond_init(&pa->cv_helpers, NULL);
    pthread_cond_init(&pa->cv_helpers_done, NULL);
    pthread_cond_init(&pa->cv_done, NULL);

    if (pthread_create(&pa->th_coord, NULL, ple_coord_main, pa) != 0) {
        qw_ple_async_destroy(pa);
        return NULL;
    }
    pa->coord_started = 1;

    for (int i = 0; i < QW_PLE_NUM_WORKERS - 1; i++) {
        pa->helper_args[i].pa = pa;
        pa->helper_args[i].wid = i + 1;
        if (pthread_create(&pa->th_helpers[i], NULL, ple_helper_main, &pa->helper_args[i]) != 0) {
            qw_ple_async_destroy(pa);
            return NULL;
        }
        pa->helpers_started[i] = 1;
    }
    return pa;
}

void qw_ple_async_destroy(qw_ple_async *pa) {
    if (!pa) return;
    qw_ple_async_drain(pa);

    pthread_mutex_lock(&pa->mu);
    pa->shutdown = 1;
    pthread_cond_broadcast(&pa->cv_coord);
    pthread_cond_broadcast(&pa->cv_helpers);
    pthread_mutex_unlock(&pa->mu);

    if (pa->coord_started) {
        pthread_join(pa->th_coord, NULL);
    }
    for (int i = 0; i < QW_PLE_NUM_WORKERS - 1; i++) {
        if (pa->helpers_started[i]) {
            pthread_join(pa->th_helpers[i], NULL);
        }
    }

    pthread_cond_destroy(&pa->cv_done);
    pthread_cond_destroy(&pa->cv_helpers_done);
    pthread_cond_destroy(&pa->cv_helpers);
    pthread_cond_destroy(&pa->cv_coord);
    pthread_mutex_destroy(&pa->mu);

    for (int s = 0; s < QW_PLE_STAGE_SLOTS; s++) {
        free(pa->slots[s].rows_buf);
        free(pa->slots[s].vis_idx_buf);
    }
    free(pa);
}

int qw_ple_async_submit(qw_ple_async *pa, int slot_idx, const qw_ple_stage_req *req) {
    if (!pa || !req || slot_idx < 0 || slot_idx >= QW_PLE_STAGE_SLOTS) return -1;
    if (req->n_tokens < 0 || req->n_tokens > pa->max_chunk) return -1;

    pthread_mutex_lock(&pa->mu);
    while (pa->slots[slot_idx].state == PLE_SLOT_QUEUED ||
           pa->slots[slot_idx].state == PLE_SLOT_RUNNING) {
        pthread_cond_wait(&pa->cv_done, &pa->mu);
    }
    pa->slots[slot_idx].req = *req;
    pa->slots[slot_idx].state = PLE_SLOT_QUEUED;
    pa->queue[pa->q_tail] = slot_idx;
    pa->q_tail = (pa->q_tail + 1) % QW_PLE_STAGE_SLOTS;
    pa->q_count++;
    pthread_cond_signal(&pa->cv_coord);
    pthread_mutex_unlock(&pa->mu);
    return 0;
}

const qw_ple_stage_buf *qw_ple_async_wait(qw_ple_async *pa, int slot_idx) {
    if (!pa || slot_idx < 0 || slot_idx >= QW_PLE_STAGE_SLOTS) return NULL;

    pthread_mutex_lock(&pa->mu);
    while (pa->slots[slot_idx].state == PLE_SLOT_QUEUED ||
           pa->slots[slot_idx].state == PLE_SLOT_RUNNING) {
        pthread_cond_wait(&pa->cv_done, &pa->mu);
    }
    pa->slots[slot_idx].state = PLE_SLOT_IDLE;
    pthread_mutex_unlock(&pa->mu);
    return &pa->slots[slot_idx].out;
}

void qw_ple_async_drain(qw_ple_async *pa) {
    if (!pa) return;
    pthread_mutex_lock(&pa->mu);
    for (;;) {
        int busy = 0;
        for (int s = 0; s < QW_PLE_STAGE_SLOTS; s++) {
            if (pa->slots[s].state == PLE_SLOT_QUEUED ||
                pa->slots[s].state == PLE_SLOT_RUNNING) {
                busy = 1;
                break;
            }
        }
        if (!busy) break;
        pthread_cond_wait(&pa->cv_done, &pa->mu);
    }
    pthread_mutex_unlock(&pa->mu);
}
