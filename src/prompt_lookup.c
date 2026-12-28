#include "prompt_lookup.h"

#include <stdlib.h>
#include <string.h>

#define PL_MAX_PROBE 16
#define PL_MAX_NGRAM 8
#define PL_MAX_K_BUF 16
#define PL_QWEN_SPECIAL_BASE 248044

static inline uint32_t pl_hash3(int32_t a, int32_t b, int32_t c, uint32_t mask) {
    uint64_t h = (uint64_t)(uint32_t)a * 0x9E3779B97F4A7C15ULL;
    h ^= (uint64_t)(uint32_t)b * 0xBF58476D1CE4E5B9ULL;
    h ^= (uint64_t)(uint32_t)c * 0x94D049BB133111EBULL;
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27;
    return (uint32_t)h & mask;
}

static inline uint32_t pl_hash4(int32_t a, int32_t b, int32_t c, int32_t d, uint32_t mask) {
    uint64_t h = (uint64_t)(uint32_t)a * 0x9E3779B97F4A7C15ULL;
    h ^= (uint64_t)(uint32_t)b * 0xBF58476D1CE4E5B9ULL;
    h ^= (uint64_t)(uint32_t)c * 0x94D049BB133111EBULL;
    h ^= (uint64_t)(uint32_t)d * 0xD6E8FEB86659FD93ULL;
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27;
    return (uint32_t)h & mask;
}

static inline int pl_is_stop_or_invalid(
    int32_t tok,
    int vocab_size,
    int32_t eos_token_id,
    const int32_t *stop_ids,
    int n_stop_ids
) {
    if (tok < 0 || tok >= vocab_size) return 1;
    if (eos_token_id >= 0 && tok == eos_token_id) return 1;
    for (int i = 0; i < n_stop_ids; i++) {
        if (stop_ids[i] == tok) return 1;
    }
    return 0;
}

static inline int pl_is_qwen_special(int32_t tok, int vocab_size) {
    return (vocab_size > PL_QWEN_SPECIAL_BASE && tok >= PL_QWEN_SPECIAL_BASE);
}

int qw_prompt_lookup_init(qw_prompt_lookup *pl, int max_context) {
    if (!pl || max_context <= 0) return -1;
    memset(pl, 0, sizeof(*pl));

    int32_t nb = 32768;
    if (max_context > 131072) nb = 262144;
    else if (max_context > 16384) nb = 131072;

    pl->head3 = (int32_t *)malloc((size_t)nb * sizeof(int32_t));
    pl->head4 = (int32_t *)malloc((size_t)nb * sizeof(int32_t));
    pl->prev3 = (int32_t *)malloc((size_t)max_context * sizeof(int32_t));
    pl->prev4 = (int32_t *)malloc((size_t)max_context * sizeof(int32_t));
    if (!pl->head3 || !pl->head4 || !pl->prev3 || !pl->prev4) {
        qw_prompt_lookup_free(pl);
        return -1;
    }
    pl->max_ctx = max_context;
    pl->nbuckets = nb;
    pl->mask = nb - 1;
    qw_prompt_lookup_reset(pl);
    return 0;
}

void qw_prompt_lookup_free(qw_prompt_lookup *pl) {
    if (!pl) return;
    free(pl->head3);
    free(pl->head4);
    free(pl->prev3);
    free(pl->prev4);
    memset(pl, 0, sizeof(*pl));
}

void qw_prompt_lookup_reset(qw_prompt_lookup *pl) {
    if (!pl || !pl->head3 || !pl->head4) return;
    memset(pl->head3, 0xFF, (size_t)pl->nbuckets * sizeof(int32_t));
    memset(pl->head4, 0xFF, (size_t)pl->nbuckets * sizeof(int32_t));
    pl->indexed_len = 0;
}

void qw_prompt_lookup_advance(qw_prompt_lookup *pl, const int32_t *history, int new_len) {
    if (!pl || !pl->head3 || !pl->head4 || !history) return;
    if (new_len < 0) new_len = 0;
    if (new_len > pl->max_ctx) new_len = pl->max_ctx;
    if (new_len <= pl->indexed_len) return;

    uint32_t mask = (uint32_t)pl->mask;
    for (int p = pl->indexed_len; p < new_len; p++) {
        if (p >= 2) {
            uint32_t b3 = pl_hash3(history[p - 2], history[p - 1], history[p], mask);
            pl->prev3[p] = pl->head3[b3];
            pl->head3[b3] = p;
        } else {
            pl->prev3[p] = -1;
        }
        if (p >= 3) {
            uint32_t b4 = pl_hash4(history[p - 3], history[p - 2], history[p - 1], history[p], mask);
            pl->prev4[p] = pl->head4[b4];
            pl->head4[b4] = p;
        } else {
            pl->prev4[p] = -1;
        }
    }
    pl->indexed_len = new_len;
}

void qw_prompt_lookup_truncate(qw_prompt_lookup *pl, const int32_t *history, int new_len) {
    if (!pl || !pl->head3 || !pl->head4) return;
    if (new_len < 0) new_len = 0;
    if (new_len > pl->max_ctx) new_len = pl->max_ctx;
    if (new_len >= pl->indexed_len) return;
    if (new_len == 0) {
        qw_prompt_lookup_reset(pl);
        return;
    }

    int delta = pl->indexed_len - new_len;
    if (!history || delta > new_len + 65536) {
        qw_prompt_lookup_rebuild(pl, history, new_len);
        return;
    }

    uint32_t mask = (uint32_t)pl->mask;
    for (int p = pl->indexed_len - 1; p >= new_len; p--) {
        if (p >= 3) {
            uint32_t b4 = pl_hash4(history[p - 3], history[p - 2], history[p - 1], history[p], mask);
            if (pl->head4[b4] == p) {
                pl->head4[b4] = pl->prev4[p];
            }
            pl->prev4[p] = -1;
        }
        if (p >= 2) {
            uint32_t b3 = pl_hash3(history[p - 2], history[p - 1], history[p], mask);
            if (pl->head3[b3] == p) {
                pl->head3[b3] = pl->prev3[p];
            }
            pl->prev3[p] = -1;
        }
    }
    pl->indexed_len = new_len;
}

void qw_prompt_lookup_rebuild(qw_prompt_lookup *pl, const int32_t *history, int len) {
    if (!pl || !pl->head3 || !pl->head4) return;
    qw_prompt_lookup_reset(pl);
    if (history && len > 0) {
        qw_prompt_lookup_advance(pl, history, len);
    }
}

static int pl_collect_continuation(
    const int32_t *history,
    int hist_len,
    int match_end_pos,
    int min_k,
    int max_k,
    int vocab_size,
    int32_t eos_token_id,
    const int32_t *stop_ids,
    int n_stop_ids,
    int32_t *out_drafts
) {
    int avail = hist_len - 1 - match_end_pos;
    if (avail < min_k) return 0;
    if (avail > max_k) avail = max_k;

    int k = 0;
    for (int j = 0; j < avail; j++) {
        int32_t tok = history[match_end_pos + 1 + j];
        if (pl_is_stop_or_invalid(tok, vocab_size, eos_token_id, stop_ids, n_stop_ids)) {
            break;
        }
        out_drafts[k++] = tok;
    }
    return (k >= min_k) ? k : 0;
}

int qw_prompt_lookup_match(
    const qw_prompt_lookup *pl,
    const int32_t *history,
    int hist_len,
    const int32_t *suffix,
    int suffix_len,
    int min_ngram,
    int min_k,
    int max_k,
    int max_k_3gram,
    int vocab_size,
    int32_t eos_token_id,
    const int32_t *stop_ids,
    int n_stop_ids,
    int32_t *out_drafts,
    int *out_match_ngram
) {
    if (out_match_ngram) *out_match_ngram = 0;
    if (!pl || !pl->head3 || !pl->head4 || !history || !suffix || !out_drafts) return 0;
    if (min_k <= 0 || max_k < min_k || vocab_size <= 0) return 0;
    if (min_ngram < 3) min_ngram = 3;

    int lim = hist_len;
    if (lim > pl->indexed_len) lim = pl->indexed_len;
    if (lim < 3 + min_k) return 0;

    uint32_t mask = (uint32_t)pl->mask;

    /* 1. Check 4..8-gram via the 4-gram hash chain (preferring longest match up to 8-gram, recency tie-break). */
    if (suffix_len >= 4 && lim >= 4 + min_k) {
        int32_t t0 = suffix[suffix_len - 4];
        int32_t t1 = suffix[suffix_len - 3];
        int32_t t2 = suffix[suffix_len - 2];
        int32_t t3 = suffix[suffix_len - 1];
        int max_ng = (suffix_len < PL_MAX_NGRAM) ? suffix_len : PL_MAX_NGRAM;

        if (!pl_is_qwen_special(t0, vocab_size) &&
            !pl_is_qwen_special(t1, vocab_size) &&
            !pl_is_qwen_special(t2, vocab_size) &&
            !pl_is_qwen_special(t3, vocab_size)) {
            uint32_t b4 = pl_hash4(t0, t1, t2, t3, mask);
            int best_ng = 0;
            int best_k = 0;
            int32_t best_buf[PL_MAX_K_BUF];
            int cap_k = (max_k <= PL_MAX_K_BUF) ? max_k : PL_MAX_K_BUF;

            int p = pl->head4[b4];
            for (int probe = 0; p >= 3 && probe < PL_MAX_PROBE; probe++, p = pl->prev4[p]) {
                if (p + min_k >= lim) continue;
                if (history[p - 3] == t0 &&
                    history[p - 2] == t1 &&
                    history[p - 1] == t2 &&
                    history[p] == t3) {
                    int ng = 4;
                    while (ng < max_ng && p >= ng) {
                        int32_t st = suffix[suffix_len - 1 - ng];
                        if (pl_is_qwen_special(st, vocab_size) || history[p - ng] != st) break;
                        ng++;
                    }
                    if (ng < min_ngram) continue;
                    if (ng == max_ng) {
                        int k = pl_collect_continuation(
                            history, lim, p, min_k, cap_k,
                            vocab_size, eos_token_id, stop_ids, n_stop_ids, out_drafts);
                        if (k >= min_k) {
                            if (out_match_ngram) *out_match_ngram = ng;
                            return k;
                        }
                    } else if (ng > best_ng) {
                        int k = pl_collect_continuation(
                            history, lim, p, min_k, cap_k,
                            vocab_size, eos_token_id, stop_ids, n_stop_ids, best_buf);
                        if (k >= min_k) {
                            best_ng = ng;
                            best_k = k;
                        }
                    }
                }
            }
            if (best_ng > 0) {
                memcpy(out_drafts, best_buf, (size_t)best_k * sizeof(int32_t));
                if (out_match_ngram) *out_match_ngram = best_ng;
                return best_k;
            }
        }
    }

    /* 2. Fall back to 3-gram match (when allowed and capped to max_k_3gram). */
    int mk3 = (max_k_3gram > max_k) ? max_k : max_k_3gram;
    if (mk3 > PL_MAX_K_BUF) mk3 = PL_MAX_K_BUF;
    if (min_ngram <= 3 && mk3 >= min_k && suffix_len >= 3) {
        int32_t t0 = suffix[suffix_len - 3];
        int32_t t1 = suffix[suffix_len - 2];
        int32_t t2 = suffix[suffix_len - 1];
        if (!pl_is_qwen_special(t0, vocab_size) &&
            !pl_is_qwen_special(t1, vocab_size) &&
            !pl_is_qwen_special(t2, vocab_size)) {
            uint32_t b3 = pl_hash3(t0, t1, t2, mask);
            int p = pl->head3[b3];
            for (int probe = 0; p >= 2 && probe < PL_MAX_PROBE; probe++, p = pl->prev3[p]) {
                if (p + min_k >= lim) continue;
                if (history[p - 2] == t0 &&
                    history[p - 1] == t1 &&
                    history[p] == t2) {
                    int k = pl_collect_continuation(
                        history, lim, p, min_k, mk3,
                        vocab_size, eos_token_id, stop_ids, n_stop_ids, out_drafts);
                    if (k >= min_k) {
                        if (out_match_ngram) *out_match_ngram = 3;
                        return k;
                    }
                }
            }
        }
    }

    return 0;
}

int qw_prompt_lookup_match_streak(
    const qw_prompt_lookup *pl,
    const int32_t *history,
    int hist_len,
    const int32_t *suffix,
    int suffix_len,
    int streak,
    int is_ext,
    int min_k,
    int max_k,
    int max_k_3gram,
    int vocab_size,
    int32_t eos_token_id,
    const int32_t *stop_ids,
    int n_stop_ids,
    int32_t *out_drafts,
    int *out_match_ngram
) {
    if (out_match_ngram) *out_match_ngram = 0;
    if (min_k <= 0 || max_k < min_k) return 0;
    if (streak < 0) streak = 0;

    int min_ng;
    int mk3 = max_k_3gram;
    if (is_ext) {
        min_ng = 4;
        mk3 = 0;
    } else if (streak > 0) {
        min_ng = (mk3 > 0) ? 3 : 4;
    } else {
        min_ng = 5;
        mk3 = 0;
    }

    int ng = 0;
    int k = qw_prompt_lookup_match(
        pl, history, hist_len, suffix, suffix_len,
        min_ng, min_k, max_k, mk3,
        vocab_size, eos_token_id, stop_ids, n_stop_ids,
        out_drafts, &ng);
    if (k < min_k) return 0;

    int ramp_cap = max_k;
    if (ng >= 6) {
        if (streak == 0) ramp_cap = is_ext ? 3 : 4;
        else if (streak == 1) ramp_cap = is_ext ? 5 : 6;
        else ramp_cap = 7;
    } else if (ng == 5) {
        if (streak == 0) ramp_cap = 3;
        else if (streak == 1) ramp_cap = is_ext ? 4 : 5;
        else ramp_cap = 7;
    } else if (ng == 4) {
        if (streak == 0) ramp_cap = 2;
        else if (streak == 1) ramp_cap = is_ext ? 3 : 4;
        else if (streak == 2) ramp_cap = 5;
        else ramp_cap = 7;
    } else {
        ramp_cap = mk3;
    }

    if (ramp_cap > max_k) ramp_cap = max_k;
    if (k > ramp_cap) k = ramp_cap;
    if (k < min_k) {
        if (out_match_ngram) *out_match_ngram = 0;
        return 0;
    }
    if (out_match_ngram) *out_match_ngram = ng;
    return k;
}
