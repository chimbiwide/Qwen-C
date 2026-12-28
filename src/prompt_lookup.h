#ifndef QWEN_PROMPT_LOOKUP_H
#define QWEN_PROMPT_LOOKUP_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * O(1) incremental 3-gram & 4-gram suffix hash index over token_history[0..len-1].
 * - Zero VRAM, small bounded host RAM (~10 MB at 1M context, ~2.1 MB at 16K).
 * - Exact reversible truncate (O(delta) reverse stack-unlink or O(new_len) rebuild).
 * - ~1-2 us lookup returning continuation tokens not crossing stop/EOS.
 */
typedef struct {
    int32_t *head3;       /* [nbuckets] newest pos p >= 2 in 3-gram bucket, or -1 */
    int32_t *head4;       /* [nbuckets] newest pos p >= 3 in 4-gram bucket, or -1 */
    int32_t *prev3;       /* [max_ctx] previous pos < p in same 3-gram bucket, or -1 */
    int32_t *prev4;       /* [max_ctx] previous pos < p in same 4-gram bucket, or -1 */
    int32_t max_ctx;
    int32_t nbuckets;     /* power of 2 */
    int32_t mask;         /* nbuckets - 1 */
    int32_t indexed_len;  /* count of indexed tokens [0 .. indexed_len - 1] */
} qw_prompt_lookup;

int qw_prompt_lookup_init(qw_prompt_lookup *pl, int max_context);
void qw_prompt_lookup_free(qw_prompt_lookup *pl);
void qw_prompt_lookup_reset(qw_prompt_lookup *pl);

/* Index newly appended tokens [pl->indexed_len .. new_len - 1] from history[0 .. new_len - 1]. */
void qw_prompt_lookup_advance(qw_prompt_lookup *pl, const int32_t *history, int new_len);

/*
 * Truncate index from pl->indexed_len down to new_len.
 * Caller must invoke while history[0 .. pl->indexed_len - 1] still holds pre-truncate tokens.
 */
void qw_prompt_lookup_truncate(qw_prompt_lookup *pl, const int32_t *history, int new_len);

/* Reset and rebuild index from scratch over history[0 .. len - 1] (safe after slot switch). */
void qw_prompt_lookup_rebuild(qw_prompt_lookup *pl, const int32_t *history, int len);

/*
 * Match suffix[0 .. suffix_len - 1] against history[0 .. hist_len - 1].
 * Prefers longest n-gram match up to 8-gram (and most recent among equal lengths),
 * checking >=5-gram first (if suffix_len >= 5), then 4-gram (if min_ngram <= 4 and suffix_len >= 4),
 * then 3-gram (if min_ngram <= 3 and max_k_3gram >= min_k and suffix_len >= 3).
 * Extracts continuation tokens strictly in [0, vocab_size), stopping before eos_token_id or stop_ids.
 * Returns number of continuation tokens k in [min_k .. max_k], or 0 on miss.
 * If out_match_ngram != NULL, writes matched n-gram length in [3..8] (or 0 on miss).
 */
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
);

/*
 * Streak-aware prompt-lookup match for B_max=8 speculative bursts (K up to 7):
 * - Ramps proposed draft count based on consecutive accepted lookup streak and match n-gram precision:
 *     cold (streak==0): 5-gram -> cap 3 (6+-gram -> 4), 4-gram (ext only) -> cap 2
 *     streak==1:        5-gram -> cap 5 (6+-gram -> 6), 4-gram -> cap 4 (ext: 3..5)
 *     streak>=2:        5+-gram -> cap 7, 4-gram -> cap 5 (streak>=3 -> cap 7)
 * - O(1) lookup (~0.03 us), 0 VRAM.
 */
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
);

#ifdef __cplusplus
}
#endif

#endif
