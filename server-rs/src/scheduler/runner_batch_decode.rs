use std::cell::Cell;
use std::ffi::c_int;
use std::ptr;
use std::sync::atomic::Ordering;
use std::time::Instant;

use super::super::request::{ActiveReq, ReqPhase};
use super::super::{
    is_stop_tok, AppState, BATCH_PREFILL_CHUNK_INTERLEAVED, BATCH_PREFILL_CHUNK_SOLO,
};
use crate::ffi::{
    QwBatchStepItem, QwSampling, QwenEngine, QW_MAX_BATCH, STOP_TOKEN_IDS,
};
use crate::grammar::ConstrainedDecoder;

const BATCH_PREFILL_CHUNK_INTERLEAVED_B2: usize = 256;
const BATCH_PREFILL_CHUNK_INTERLEAVED_LONG: usize = 128;
const BATCH_LONG_CTX_THRESHOLD: usize = 65_536;

pub(in crate::scheduler) const B1_PROMOTE_MIN_STEPS: u32 = 16;
pub(in crate::scheduler) const B1_PROMOTE_MIN_ELAPSED_MS: u64 = 40;
pub(in crate::scheduler) const B1_PROMOTE_MIN_REM_TOKENS: usize = 96;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::scheduler) struct SoloHysteresis {
    pub turn_id: u64,
    pub steps: u32,
    pub since: Instant,
}

thread_local! {
    static SOLO_HYSTERESIS: Cell<Option<SoloHysteresis>> = const { Cell::new(None) };
}

#[inline]
pub(super) fn reset_solo_hysteresis() {
    SOLO_HYSTERESIS.with(|h| h.set(None));
}

#[inline]
pub(super) fn poll_solo_promotion_hysteresis(turn_id: u64, rem_toks: usize) -> bool {
    SOLO_HYSTERESIS.with(|cell| {
        let mut h = cell.get();
        let ready = update_solo_promotion_hysteresis(&mut h, turn_id, rem_toks, Instant::now());
        cell.set(if ready { None } else { h });
        ready
    })
}

/// Returns `true` when retiring a completed batch request can skip the synchronous host KV slot
/// copy because peer sequences are actively running and the GPU Radix Cache retained it zero-copy.
#[inline]
pub(in crate::scheduler) fn should_skip_slot_save_on_retire(
    peers_still_active: bool,
    n_images: usize,
    rope_delta: i32,
    radix_retained_ok: bool,
) -> bool {
    peers_still_active && n_images == 0 && rope_delta == 0 && radix_retained_ok
}

/// Computes `max_new` (`1` or `2`) for one decoding sequence in `qw_batch_spec_step_cached`,
/// clamping to `1` at `max_tokens` and `thinking_budget` boundaries.
#[inline]
pub(in crate::scheduler) fn compute_batch_spec_max_new(
    max_tokens: usize,
    completion_tokens: usize,
    in_thinking: bool,
    thinking_budget: usize,
    reason_tokens: usize,
) -> c_int {
    let mut rem = max_tokens.saturating_sub(completion_tokens).clamp(1, 2);
    if in_thinking && thinking_budget > 0 && reason_tokens.saturating_add(1) >= thinking_budget {
        rem = 1;
    }
    rem as c_int
}

/// Adaptive interleaved prefill chunk size: prevents long-context prefills from stalling active
/// `B >= 2` decoding streams while keeping solo prefill at full `BATCH_PREFILL_CHUNK_SOLO`.
#[inline]
pub(in crate::scheduler) fn adaptive_prefill_chunk_size(
    n_decoding_before: usize,
    max_active_pos_or_cursor: usize,
) -> usize {
    if n_decoding_before == 0 {
        BATCH_PREFILL_CHUNK_SOLO
    } else if n_decoding_before == 1 {
        BATCH_PREFILL_CHUNK_INTERLEAVED
    } else if max_active_pos_or_cursor >= BATCH_LONG_CTX_THRESHOLD {
        BATCH_PREFILL_CHUNK_INTERLEAVED_LONG
    } else {
        BATCH_PREFILL_CHUNK_INTERLEAVED_B2
    }
}

/// Hysteresis gate for non-zero-copy `B -> 1` slot migration (`seq_id != 0` or non-identity seq 0).
pub(in crate::scheduler) fn update_solo_promotion_hysteresis(
    state: &mut Option<SoloHysteresis>,
    turn_id: u64,
    rem_toks: usize,
    now: Instant,
) -> bool {
    if rem_toks < B1_PROMOTE_MIN_REM_TOKENS {
        *state = None;
        return false;
    }
    match state {
        Some(h) if h.turn_id == turn_id => {
            h.steps = h.steps.saturating_add(1);
            let elapsed_ms = now.saturating_duration_since(h.since).as_millis() as u64;
            h.steps >= B1_PROMOTE_MIN_STEPS || elapsed_ms >= B1_PROMOTE_MIN_ELAPSED_MS
        }
        _ => {
            *state = Some(SoloHysteresis {
                turn_id,
                steps: 1,
                since: now,
            });
            false
        }
    }
}

/// Pure outcome of stepping 1 or 2 speculative tokens through stop-token / post-token checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::scheduler) struct SpecTokenLoopResult {
    pub processed: u64,
    pub last_tok: i32,
    pub stopped: bool,
    pub hit_stop_tok: bool,
}

/// Core state machine for processing `1` or `2` emitted tokens from `qw_batch_spec_step_cached`,
/// matching `runner_b1.rs` (stop token -> finish_reason="stop", non-stop -> `on_token(tid, coalesce)`,
/// immediate break if `on_token` reports stopped by string filter / loop guard / max_tokens / cancel).
pub(in crate::scheduler) fn drive_batch_spec_tokens<F>(
    emitted: &[i32],
    pending_tok: i32,
    coalesce: bool,
    mut on_token: F,
) -> SpecTokenLoopResult
where
    F: FnMut(i32, bool) -> bool,
{
    let mut stopped = emitted.is_empty();
    let mut hit_stop_tok = false;
    let mut last_tok = pending_tok;
    let mut processed: u64 = 0;
    for &tid in emitted {
        processed += 1;
        if is_stop_tok(tid) {
            hit_stop_tok = true;
            stopped = true;
            break;
        }
        let stop_after = on_token(tid, coalesce);
        last_tok = tid;
        if stop_after {
            stopped = true;
            break;
        }
    }
    SpecTokenLoopResult {
        processed,
        last_tok,
        stopped,
        hit_stop_tok,
    }
}

/// Processes `1` or `2` emitted tokens from `qw_batch_spec_step_cached` matching `runner_b1.rs`'s
/// exact stop-token, string-stop, loop-guard, max-tokens, cancel, and SSE-coalesce state machine.
fn apply_batch_spec_tokens(
    req: &mut ActiveReq,
    emitted: &[i32],
    pending_tok: i32,
    state: &AppState,
) -> u64 {
    let coalesce = emitted.len() > 1 && req.sse.is_some();
    let res = drive_batch_spec_tokens(emitted, pending_tok, coalesce, |tid, coal| {
        req.process_token_ex(tid, state, coal);
        req.is_stopped_after_token()
    });
    if res.hit_stop_tok {
        req.finish_reason = "stop";
    }
    if coalesce {
        req.flush_sse_coalesce();
    }
    req.phase = if res.stopped {
        ReqPhase::Done
    } else {
        ReqPhase::Decoding {
            pending_tok: res.last_tok,
        }
    };
    res.processed
}

/// Runs ONE batched decode step across `decoding_idxs`:
/// - Uses `qw_batch_spec_step_cached` (`B=1..4`, `D=1`) when MTP is enabled and no stream needs
///   extended sampling penalties/logit_bias/logprobs.
/// - Otherwise falls back to `batch_decode_step_cached` + `batch_sample_seq_ext_cached`, warming
///   dirty grammar masks on the persistent 3-worker pool.
pub(super) fn run_batch_decode_step(
    eng: &mut QwenEngine,
    state: &AppState,
    active: &mut [Box<ActiveReq>],
    decoding_idxs: &[usize],
) {
    let n_decoding = decoding_idxs.len();
    if n_decoding == 0 {
        return;
    }
    let any_need_ext = decoding_idxs.iter().any(|&idx| active[idx].need_ext_sample());
    if eng.use_mtp && !any_need_ext {
        run_batch_decode_spec(eng, state, active, decoding_idxs);
    } else {
        run_batch_decode_fallback(eng, state, active, decoding_idxs);
    }
}

fn run_batch_decode_spec(
    eng: &mut QwenEngine,
    state: &AppState,
    active: &mut [Box<ActiveReq>],
    decoding_idxs: &[usize],
) {
    let n_decoding = decoding_idxs.len();
    let zero_samp = QwSampling {
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        min_p: 0.0,
        presence_penalty: 0.0,
        seed: 1,
    };
    let mut seq_ids = [0 as c_int; QW_MAX_BATCH];
    let mut tokens = [0i32; QW_MAX_BATCH];
    let mut max_news = [1 as c_int; QW_MAX_BATCH];
    let mut samplings = [zero_samp; QW_MAX_BATCH];
    let mut constraints: [Option<&mut ConstrainedDecoder>; QW_MAX_BATCH] = [None, None, None, None];
    let mut k = 0usize;
    for r in active.iter_mut() {
        if let ReqPhase::Decoding { pending_tok } = r.phase {
            if k < n_decoding {
                seq_ids[k] = r.seq_id;
                tokens[k] = pending_tok;
                max_news[k] = compute_batch_spec_max_new(
                    r.max_tokens,
                    r.completion_tokens,
                    r.in_thinking,
                    r.thinking_budget,
                    r.reason_tokens,
                );
                samplings[k] = r.sampling;
                constraints[k] = r.constraint.as_mut();
                k += 1;
            }
        }
    }
    let mut out_tokens = [0i32; QW_MAX_BATCH * 2];
    let mut out_counts = [0 as c_int; QW_MAX_BATCH];
    match eng.batch_spec_step_cached(
        &seq_ids[..n_decoding],
        &tokens[..n_decoding],
        &max_news[..n_decoding],
        &samplings[..n_decoding],
        &mut constraints[..n_decoding],
        &STOP_TOKEN_IDS,
        &mut out_tokens[..n_decoding * 2],
        &mut out_counts[..n_decoding],
    ) {
        Ok(()) => {
            let mut total_emitted: u64 = 0;
            for (k, &idx) in decoding_idxs.iter().enumerate() {
                let req = &mut *active[idx];
                let cnt = out_counts[k];
                if !(0..=2).contains(&cnt) {
                    req.error = Some(format!(
                        "qw_batch_spec_step_cached returned invalid out_counts[{k}]={cnt}"
                    ));
                    req.phase = ReqPhase::Done;
                    continue;
                }
                let emitted = &out_tokens[k * 2..k * 2 + cnt as usize];
                total_emitted += apply_batch_spec_tokens(req, emitted, tokens[k], state);
            }
            state.telemetry.batch_steps.fetch_add(1, Ordering::Relaxed);
            state
                .telemetry
                .batch_tokens
                .fetch_add(total_emitted, Ordering::Relaxed);
        }
        Err(e) => {
            for &idx in decoding_idxs {
                active[idx].error = Some(e.clone());
                active[idx].phase = ReqPhase::Done;
            }
        }
    }
}

fn run_batch_decode_fallback(
    eng: &mut QwenEngine,
    state: &AppState,
    active: &mut [Box<ActiveReq>],
    decoding_idxs: &[usize],
) {
    let n_decoding = decoding_idxs.len();
    let n_dirty_masks = decoding_idxs
        .iter()
        .filter(|&&idx| active[idx].needs_mask_rebuild())
        .count();
    if n_dirty_masks >= 2 {
        let mut constraints: [Option<&mut ConstrainedDecoder>; QW_MAX_BATCH] =
            [None, None, None, None];
        let mut k = 0usize;
        for r in active.iter_mut() {
            if matches!(r.phase, ReqPhase::Decoding { .. })
                && r.needs_mask_rebuild()
                && k < QW_MAX_BATCH
            {
                constraints[k] = r.constraint.as_mut();
                k += 1;
            }
        }
        QwenEngine::warm_batch_masks(&mut constraints[..k]);
    }

    let zero_item = QwBatchStepItem {
        seq_id: 0,
        token: 0,
        sampling: QwSampling {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            presence_penalty: 0.0,
            seed: 1,
        },
        allowed_mask: ptr::null(),
        skip_sample: 0,
    };
    let mut items = [zero_item; QW_MAX_BATCH];
    let mut mask_ids = [0u64; QW_MAX_BATCH];
    let mut ext_skip = [false; QW_MAX_BATCH];
    for (k, &idx) in decoding_idxs.iter().enumerate() {
        let req = &mut *active[idx];
        let pending_tok = match req.phase {
            ReqPhase::Decoding { pending_tok } => pending_tok,
            _ => unreachable!(),
        };
        let need_ext = req.need_ext_sample();
        ext_skip[k] = need_ext;
        let (mask_ptr, mask_id) = if need_ext {
            (ptr::null(), 0)
        } else {
            req.allowed_mask_ptr_and_id()
        };
        mask_ids[k] = mask_id;
        items[k] = QwBatchStepItem {
            seq_id: req.seq_id,
            token: pending_tok,
            sampling: req.sampling,
            allowed_mask: mask_ptr,
            skip_sample: if need_ext { 1 } else { 0 },
        };
    }

    let mut out_tokens = [0i32; QW_MAX_BATCH];
    match eng.batch_decode_step_cached(
        &items[..n_decoding],
        &mask_ids[..n_decoding],
        &mut out_tokens[..n_decoding],
    ) {
        Ok(()) => {
            state.telemetry.batch_steps.fetch_add(1, Ordering::Relaxed);
            state
                .telemetry
                .batch_tokens
                .fetch_add(n_decoding as u64, Ordering::Relaxed);
            for (k, &idx) in decoding_idxs.iter().enumerate() {
                let req = &mut *active[idx];
                let sampled = if ext_skip[k] {
                    let seq_id = req.seq_id;
                    let sampling = req.sampling;
                    let ext = req.sampling_ext.clone();
                    let top_lp = req.logprobs_top_k;
                    let mask = req.allowed_mask_with_id();
                    eng.batch_sample_seq_ext_cached(seq_id, &sampling, Some(&ext), mask, top_lp)
                } else {
                    Ok((out_tokens[k], None))
                };
                match sampled {
                    Ok((tid, lp)) => {
                        if is_stop_tok(tid) {
                            req.finish_reason = "stop";
                            req.phase = ReqPhase::Done;
                        } else {
                            req.process_token_with_lp(tid, lp, state, false);
                            if req.is_stopped_after_token() {
                                req.phase = ReqPhase::Done;
                            } else {
                                req.phase = ReqPhase::Decoding { pending_tok: tid };
                            }
                        }
                    }
                    Err(e) => {
                        req.error = Some(e);
                        req.phase = ReqPhase::Done;
                    }
                }
            }
        }
        Err(e) => {
            for &idx in decoding_idxs {
                active[idx].error = Some(e.clone());
                active[idx].phase = ReqPhase::Done;
            }
        }
    }
}
