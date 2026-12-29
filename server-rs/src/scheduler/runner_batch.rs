#[path = "runner_batch_decode.rs"]
mod decode;

use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::time::Instant;
use tokio::sync::mpsc;

use decode::{
    adaptive_prefill_chunk_size, poll_solo_promotion_hysteresis, reset_solo_hysteresis,
    run_batch_decode_step, should_skip_slot_save_on_retire,
};
#[cfg(test)]
pub(super) use decode::{
    adaptive_prefill_chunk_size as batch_adaptive_prefill_chunk_size,
    compute_batch_spec_max_new, drive_batch_spec_tokens,
    should_skip_slot_save_on_retire as batch_should_skip_slot_save_on_retire,
    update_solo_promotion_hysteresis, SoloHysteresis, B1_PROMOTE_MIN_ELAPSED_MS,
    B1_PROMOTE_MIN_REM_TOKENS, B1_PROMOTE_MIN_STEPS,
};

use super::request::{ActiveReq, ReqPhase};
use super::{
    drain_incoming, is_stop_tok, job_is_cancelled, job_matches_active_model, reject_job_early,
    AppState, ClearSlotReq, SchedJob, SchedMode, SchedMsg, BATCH_SHORT_PREFILL_FAST_ADMIT,
};
use crate::ffi::{CachedImageSpan, EngineErr, PreppedImage, QwenEngine, QW_MAX_BATCH, QW_MAX_SLOTS};
use crate::tokenizer::IMAGE_TOKEN_ID;

#[inline]
fn any_active_peer(active: &[Box<ActiveReq>]) -> bool {
    active.iter().any(|r| {
        !matches!(r.phase, ReqPhase::Done)
            && !r.disconnected
            && r.cancel_flag.load(Ordering::Acquire) == 0
            && !r.sse.is_closed()
    })
}

fn sample_first_batch_token(eng: &mut QwenEngine, state: &AppState, req: &mut ActiveReq) {
    if let Some(rtx) = req.ready_tx.take() {
        let _ = rtx.send(Ok(()));
    }
    if req.is_cancelled() {
        req.phase = ReqPhase::Done;
        return;
    }
    req.sse.send_start(
        req.prompt_tokens.len(),
        req.cached_tokens,
        &mut req.disconnected,
    );
    let seq_id = req.seq_id;
    let sampling = req.sampling;
    let need_ext = req.need_ext_sample();
    let top_lp = req.logprobs_top_k;
    let sample_res = if need_ext {
        let ext = req.sampling_ext.clone();
        let mask = req.allowed_mask_with_id();
        eng.batch_sample_seq_ext_cached(seq_id, &sampling, Some(&ext), mask, top_lp)
    } else {
        let mask = req.allowed_mask_with_id();
        eng.batch_sample_seq_cached(seq_id, &sampling, mask)
            .map(|t| (t, None))
    };
    match sample_res {
        Ok((tok_0, lp_0)) => {
            req.t_first_tok = Some(Instant::now());
            if is_stop_tok(tok_0) {
                req.finish_reason = "stop";
                req.phase = ReqPhase::Done;
                return;
            }
            req.process_token_with_lp(tok_0, lp_0, state, false);
            req.phase = if req.is_stopped_after_token() {
                ReqPhase::Done
            } else {
                ReqPhase::Decoding { pending_tok: tok_0 }
            };
        }
        Err(e) => {
            req.error = Some(e);
            req.phase = ReqPhase::Done;
        }
    }
}

fn admit_batch_request(
    eng: &mut QwenEngine,
    state: &AppState,
    active: &mut Vec<Box<ActiveReq>>,
    job: SchedJob,
) {
    if job_is_cancelled(&job) {
        reject_job_early(job, state, None);
        return;
    }
    let prompt_len = job.parsed.prompt_tokens.len();
    let avail = (eng.max_context as isize) - (prompt_len as isize);
    if avail <= 0 {
        reject_job_early(
            job,
            state,
            Some(format!(
                "Prompt length {prompt_len} exceeds max_context {}",
                eng.max_context
            )),
        );
        return;
    }
    let max_tokens = job.max_tokens_req.min(avail as usize);
    let wait_s = job.enqueue_time.elapsed().as_secs_f64();
    let turn_id = state.turn_counter.fetch_add(1, Ordering::Relaxed) + 1;

    let mut seq_id = match eng.batch_alloc_seq() {
        Ok(id) => id,
        Err(e) => {
            reject_job_early(job, state, Some(e));
            return;
        }
    };

    let mut pinned = [false; QW_MAX_SLOTS];
    for r in active.iter() {
        if r.slot_id < QW_MAX_SLOTS {
            pinned[r.slot_id] = true;
        }
    }

    let (slot_id, restored_pos) = match eng.batch_choose_slot_and_load(
        &mut seq_id,
        &job.parsed.prompt_tokens,
        &job.parsed.images_meta,
        &pinned,
        &state.telemetry,
    ) {
        Ok(v) => v,
        Err(e) => {
            let _ = eng.batch_free_seq(seq_id);
            reject_job_early(job, state, Some(e));
            return;
        }
    };

    if let Err(e) = eng.batch_seq_reset_presence(seq_id) {
        let _ = eng.batch_free_seq(seq_id);
        reject_job_early(job, state, Some(e));
        return;
    }

    let suffix_start = restored_pos.min(prompt_len);
    let prefilled_tokens = prompt_len - suffix_start;
    let suffix = &job.parsed.prompt_tokens[suffix_start..];

    // If multimodal suffix images exist, encode ViT embeddings now (checking cancel between images).
    let (vis_embeds, pos3d, next_rope_delta, suffix_images) = if !suffix.is_empty()
        && job
            .parsed
            .images_meta
            .iter()
            .any(|im| im.start >= suffix_start)
    {
        let imgs: Vec<&PreppedImage> = job
            .parsed
            .images_meta
            .iter()
            .filter(|im| im.start >= suffix_start)
            .collect();
        let start_delta = eng.batch_seq_rope_delta(seq_id);
        let grids: Vec<(i32, i32)> = imgs.iter().map(|im| (im.grid_h, im.grid_w)).collect();
        let (p3d, ndelta) = match crate::vision::compute_mrope_positions(
            suffix,
            &grids,
            suffix_start as i32,
            start_delta,
        ) {
            Ok(v) => v,
            Err(e) => {
                let _ = eng.batch_free_seq(seq_id);
                reject_job_early(job, state, Some(e));
                return;
            }
        };
        let mut vis_all: Vec<u16> = Vec::new();
        for im in &imgs {
            if job.cancel_flag.load(Ordering::Acquire) != 0 {
                let _ = eng.batch_free_seq(seq_id);
                reject_job_early(job, state, None);
                return;
            }
            match eng.encode_image(&im.patches, im.grid_h, im.grid_w) {
                Ok(emb) => vis_all.extend_from_slice(&emb),
                Err(e) => {
                    let _ = eng.batch_free_seq(seq_id);
                    reject_job_early(job, state, Some(e));
                    return;
                }
            }
        }
        let spans: Vec<CachedImageSpan> = imgs
            .iter()
            .map(|im| CachedImageSpan {
                start: im.start,
                end: im.end,
                hash: im.hash.clone(),
            })
            .collect();
        (Some(vis_all), Some(p3d), ndelta, spans)
    } else {
        (None, None, 0, Vec::new())
    };

    let spec_before = eng.spec_stats();
    let phase = if prefilled_tokens == 0 {
        ReqPhase::Done // handled immediately below via sample
    } else {
        ReqPhase::Prefilling {
            suffix_start,
            cursor: suffix_start,
            vis_cursor: 0,
            vis_embeds,
            pos3d,
            next_rope_delta,
            suffix_images,
        }
    };

    let mut req = Box::new(ActiveReq::new(
        job,
        turn_id,
        seq_id,
        slot_id,
        None,
        suffix_start,
        prefilled_tokens,
        max_tokens,
        phase,
        spec_before,
        wait_s,
        state.loop_guard,
    ));

    if prefilled_tokens == 0 {
        // Exact 100% cache hit in batch mode: logits restored by radix/slot load.
        state
            .telemetry
            .last_prefix_reused
            .store(suffix_start as u64, Ordering::Relaxed);
        state.telemetry.last_prefilled.store(0, Ordering::Relaxed);
        sample_first_batch_token(eng, state, &mut req);
        if matches!(req.phase, ReqPhase::Done) {
            let peers_active = any_active_peer(active);
            let skip_save = req.disconnected && req.t_first_tok.is_none();
            retire_single_batch_req(eng, state, *req, active.len(), peers_active, !skip_save);
            return;
        }
    }

    active.push(req);
    let b = active.len();
    for r in active.iter_mut() {
        r.peak_batch = r.peak_batch.max(b);
    }
    state
        .telemetry
        .active_batch_size
        .store(b as u64, Ordering::Relaxed);
}

/// Runs ONE prefill chunk of up to `max_chunk` tokens for `req` (must be in `ReqPhase::Prefilling`).
fn step_batch_prefill_chunk(
    eng: &mut QwenEngine,
    state: &AppState,
    req: &mut ActiveReq,
    max_chunk: usize,
) {
    if req.is_cancelled() {
        req.cancelled_in_prefill = true;
        req.phase = ReqPhase::Done;
        return;
    }

    let prompt_len = req.prompt_tokens.len();
    let (
        suffix_start,
        cursor,
        chunk_end,
        is_last,
        is_sys_boundary,
        vis_chunk_range,
        next_vis_cursor,
        pos3d_range,
        next_rope_delta,
    ) = match &req.phase {
        ReqPhase::Prefilling {
            suffix_start,
            cursor,
            vis_cursor,
            vis_embeds,
            next_rope_delta,
            ..
        } => {
            let mut chunk_end = (*cursor + max_chunk).min(prompt_len);
            let mut is_sys_boundary = false;
            if vis_embeds.is_none()
                && req.system_prefix_len >= 64
                && *cursor < req.system_prefix_len
                && chunk_end >= req.system_prefix_len
                && req.system_prefix_len < prompt_len
            {
                chunk_end = req.system_prefix_len;
                is_sys_boundary = true;
            }
            let is_last = chunk_end == prompt_len;
            let (v_range, next_vc, p3d_range) = if vis_embeds.is_some() {
                let n_vis_in_chunk = req.prompt_tokens[*cursor..chunk_end]
                    .iter()
                    .filter(|&&t| t == IMAGE_TOKEN_ID)
                    .count();
                let v0 = *vis_cursor * 2048;
                let v1 = (*vis_cursor + n_vis_in_chunk) * 2048;
                let p0 = (*cursor - *suffix_start) * 3;
                let p1 = (chunk_end - *suffix_start) * 3;
                (Some((v0, v1)), *vis_cursor + n_vis_in_chunk, Some((p0, p1)))
            } else {
                (None, *vis_cursor, None)
            };
            (
                *suffix_start,
                *cursor,
                chunk_end,
                is_last,
                is_sys_boundary,
                v_range,
                next_vc,
                p3d_range,
                *next_rope_delta,
            )
        }
        _ => return,
    };

    let t0 = Instant::now();
    let chunk_toks = &req.prompt_tokens[cursor..chunk_end];
    let res = match (&req.phase, vis_chunk_range, pos3d_range) {
        (
            ReqPhase::Prefilling {
                vis_embeds: Some(ref vis_all),
                pos3d: Some(ref p3d_all),
                ..
            },
            Some((v0, v1)),
            Some((p0, p1)),
        ) => {
            let vis_slice = if v1 > v0 {
                Some(&vis_all[v0..v1])
            } else {
                None
            };
            eng.batch_prefill_multimodal_chunk(
                req.seq_id,
                chunk_toks,
                vis_slice,
                &p3d_all[p0..p1],
                is_last,
                next_rope_delta,
                is_last,
                &req.cancel_flag,
            )
        }
        _ => eng.batch_prefill_chunk(
            req.seq_id,
            chunk_toks,
            is_last || is_sys_boundary,
            &req.cancel_flag,
        ),
    };
    req.prefill_s += t0.elapsed().as_secs_f64();

    match res {
        Ok(()) => {}
        Err(EngineErr::Cancelled) => {
            req.cancelled_in_prefill = true;
            req.disconnected = true;
            req.phase = ReqPhase::Done;
            return;
        }
        Err(EngineErr::Msg(e)) => {
            req.error = Some(e);
            req.phase = ReqPhase::Done;
            return;
        }
    }

    if !is_last {
        if let ReqPhase::Prefilling {
            cursor: ref mut c,
            vis_cursor: ref mut vc,
            ..
        } = req.phase
        {
            *c = chunk_end;
            *vc = next_vis_cursor;
        }
        return;
    }

    // Final prefill chunk finished!
    if let ReqPhase::Prefilling {
        ref suffix_images, ..
    } = req.phase
    {
        if !suffix_images.is_empty() {
            eng.record_seq_images(req.seq_id, suffix_images);
        }
    }
    state
        .telemetry
        .last_prefix_reused
        .store(suffix_start as u64, Ordering::Relaxed);
    state
        .telemetry
        .last_prefilled
        .store(req.prefilled_tokens as u64, Ordering::Relaxed);
    sample_first_batch_token(eng, state, req);
}

fn retire_single_batch_req(
    eng: &mut QwenEngine,
    state: &AppState,
    mut req: ActiveReq,
    remaining_active_len: usize,
    peers_still_active: bool,
    allow_cache_save: bool,
) {
    let t_decode_end = Instant::now();
    let seq_pos = eng.batch_seq_pos(req.seq_id);
    if matches!(req.phase, ReqPhase::Prefilling { .. }) && req.disconnected {
        req.cancelled_in_prefill = true;
    }

    // Retain valid prefix+generation state in GPU Radix Cache (zero-copy) BEFORE freeing seq.
    // While peer streams remain active and Radix retained the sequence, skip the ~200 ms host
    // KV slot copy so active peer streams suffer 0 ms stall; still save to slot on retire-to-Idle
    // or whenever Radix did not retain the sequence (multimodal, rope_delta != 0, or low budget).
    if allow_cache_save && req.error.is_none() && !req.cancelled_in_prefill && seq_pos > 0 {
        let rope_delta = eng.batch_seq_rope_delta(req.seq_id);
        let radix_retained_ok = if req.n_images == 0 {
            match eng.batch_radix_insert(req.seq_id) {
                Ok(retained) => retained,
                Err(e) => {
                    eprintln!(
                        "[server-rs] turn #{} warning: batch_radix_insert(seq={}) failed: {e}",
                        req.turn_id, req.seq_id
                    );
                    false
                }
            }
        } else {
            false
        };
        if !should_skip_slot_save_on_retire(
            peers_still_active,
            req.n_images,
            rope_delta,
            radix_retained_ok,
        ) {
            if let Err(e) = eng.batch_save_to_slot(req.seq_id, req.slot_id, &state.telemetry) {
                eprintln!(
                    "[server-rs] turn #{} warning: batch_save_to_slot(seq={}, slot={}) failed: {e}",
                    req.turn_id, req.seq_id, req.slot_id
                );
            }
        }
    }
    if eng.batch_seq_is_active(req.seq_id) {
        if let Err(e) = eng.batch_free_seq(req.seq_id) {
            eprintln!(
                "[server-rs] turn #{} warning: batch_free_seq({}) failed: {e}",
                req.turn_id, req.seq_id
            );
        }
    }

    // Refresh lock-free telemetry BEFORE sending [DONE] so immediate GET /v1/memory sees latest state.
    state
        .telemetry
        .active_batch_size
        .store(remaining_active_len as u64, Ordering::Relaxed);
    eng.sync_slot_telemetry(&state.telemetry);
    let spec_after = eng.spec_stats();
    state.telemetry.store_spec_stats(&spec_after);
    let mem_info = if remaining_active_len == 0 {
        state.mem_snap.update_from_engine(eng, &state.telemetry)
    } else {
        None
    };
    let n_slots = eng.slot_count();
    req.phase = ReqPhase::Done;
    req.finalize_and_log(state, mem_info, spec_after, n_slots, seq_pos, t_decode_end);
}

fn retire_done_batch_requests(
    eng: &mut QwenEngine,
    state: &AppState,
    active: &mut Vec<Box<ActiveReq>>,
) {
    let mut i = 0usize;
    while i < active.len() {
        let is_done = matches!(active[i].phase, ReqPhase::Done) || active[i].is_cancelled();
        if !is_done {
            i += 1;
            continue;
        }
        let req = active.remove(i);
        let peers_still_active = any_active_peer(active);
        retire_single_batch_req(eng, state, *req, active.len(), peers_still_active, true);
    }
}

/// Runs ONE step of `SchedMode::Batched` (B=1..4 continuous batching, chunked prefill interleaving,
/// radix sharing, batched speculative decode, persistent mask pool, and post-step ext sampling).
/// Returns `None` on scheduler shutdown, or `Some(next_mode)` to continue.
#[allow(clippy::too_many_arguments)]
pub(super) fn step_batched_mode(
    eng: &mut QwenEngine,
    state: &AppState,
    rx: &mut mpsc::UnboundedReceiver<SchedMsg>,
    waiting: &mut VecDeque<SchedJob>,
    pending_clears: &mut VecDeque<ClearSlotReq>,
    max_batch_eff: usize,
    prefill_rr: &mut usize,
    mut active: Vec<Box<ActiveReq>>,
) -> Option<SchedMode> {
    if drain_incoming(rx, waiting, pending_clears, eng, state) {
        reset_solo_hysteresis();
        for r in active.drain(..) {
            let _ = eng.batch_free_seq(r.seq_id);
        }
        return None;
    }

    let cur_idx = state.active_model_idx.load(Ordering::Acquire);
    // 1. Admit new same-model requests up to max_batch_eff (and available prefix-cache slots).
    let slot_cap = eng.slot_count().min(max_batch_eff);
    while active.len() < slot_cap
        && waiting
            .front()
            .map_or(false, |j| job_matches_active_model(j, cur_idx))
    {
        if let Some(job) = waiting.pop_front() {
            state
                .telemetry
                .queued_requests
                .store(waiting.len() as u64, Ordering::Relaxed);
            admit_batch_request(eng, state, &mut active, job);
        }
    }

    // 2. Retire any requests cancelled before stepping.
    retire_done_batch_requests(eng, state, &mut active);

    // 3. Adaptive Interleaved Chunked Prefill:
    let n_decoding_before = active
        .iter()
        .filter(|r| matches!(r.phase, ReqPhase::Decoding { .. }))
        .count();
    let max_ctx_pos = active
        .iter()
        .map(|r| {
            let seq_pos = eng.batch_seq_pos(r.seq_id).max(0) as usize;
            match r.phase {
                ReqPhase::Prefilling { cursor, .. } => seq_pos.max(cursor),
                _ => seq_pos,
            }
        })
        .max()
        .unwrap_or(0);
    let chunk_sz = adaptive_prefill_chunk_size(n_decoding_before, max_ctx_pos);
    let fast_admit_thresh = if n_decoding_before >= 2 {
        BATCH_SHORT_PREFILL_FAST_ADMIT.min(chunk_sz)
    } else {
        BATCH_SHORT_PREFILL_FAST_ADMIT
    };

    // First fast-admit any short prefilling requests (<= fast_admit_thresh tok).
    let mut ran_any_prefill = false;
    for idx in 0..active.len() {
        let rem = match active[idx].phase {
            ReqPhase::Prefilling { cursor, .. } => {
                active[idx].prompt_tokens.len().saturating_sub(cursor)
            }
            _ => continue,
        };
        if rem <= fast_admit_thresh {
            step_batch_prefill_chunk(eng, state, &mut active[idx], fast_admit_thresh);
            ran_any_prefill = true;
        }
    }

    // Then advance ONE long prefilling request by 1 adaptive chunk (round-robin, zero heap alloc).
    if !active.is_empty() {
        let mut prefill_idxs = [0usize; QW_MAX_BATCH];
        let mut n_prefill = 0usize;
        for (i, r) in active.iter().enumerate() {
            if matches!(r.phase, ReqPhase::Prefilling { .. }) && n_prefill < QW_MAX_BATCH {
                prefill_idxs[n_prefill] = i;
                n_prefill += 1;
            }
        }
        if n_prefill > 0 {
            let pick = prefill_idxs[*prefill_rr % n_prefill];
            *prefill_rr = prefill_rr.wrapping_add(1);
            step_batch_prefill_chunk(eng, state, &mut active[pick], chunk_sz);
            ran_any_prefill = true;
        }
    }

    if ran_any_prefill {
        retire_done_batch_requests(eng, state, &mut active);
    }

    // 4. Thinking-budget cap check for all Decoding requests.
    let mut ran_budget_close = false;
    for r in active.iter_mut() {
        if matches!(r.phase, ReqPhase::Decoding { .. }) && r.needs_thinking_budget_close() {
            if let Err(e) = r.apply_thinking_budget_close(eng, state, true) {
                r.error = Some(e);
                r.phase = ReqPhase::Done;
            }
            ran_budget_close = true;
        }
    }
    if ran_budget_close {
        retire_done_batch_requests(eng, state, &mut active);
    }

    // 5. Batched Multi-Sequence Decode Step:
    //    - When MTP is enabled and no stream needs extended penalties/logprobs, run lossless
    //      batched speculative decoding (B=1..4, D=1 -> M <= 8 verify + overlapped mask callback).
    //    - Otherwise fall back to batch_decode_step_cached + persistent worker pool masks.
    let mut decoding_idxs = [0usize; QW_MAX_BATCH];
    let mut n_decoding = 0usize;
    for (i, r) in active.iter().enumerate() {
        if matches!(r.phase, ReqPhase::Decoding { .. }) && n_decoding < QW_MAX_BATCH {
            decoding_idxs[n_decoding] = i;
            n_decoding += 1;
        }
    }

    run_batch_decode_step(eng, state, &mut active, &decoding_idxs[..n_decoding]);

    // 6. Retire finished / cancelled requests.
    retire_done_batch_requests(eng, state, &mut active);

    // 7. Transition back to Idle or B=1 fast path:
    //    - Instant zero-copy release when `batch_can_use_b1_fast(seq_id)` (< 0.05 ms).
    //    - Hysteresis (16 steps / 40 ms + waiting.is_empty() + rem_toks >= 96) before paying
    //      the host-slot migration copy for `seq_id != 0` (or non-identity seq 0), avoiding
    //      ping-pong thrashing while B=1 inside Batched mode still runs D=1 speculative decode.
    let no_same_model_waiting = waiting
        .front()
        .map_or(true, |j| !job_matches_active_model(j, cur_idx));
    if active.is_empty() {
        reset_solo_hysteresis();
        state
            .telemetry
            .active_batch_size
            .store(0, Ordering::Relaxed);
        Some(SchedMode::Idle)
    } else if active.len() == 1
        && no_same_model_waiting
        && matches!(active[0].phase, ReqPhase::Decoding { .. })
    {
        let seq_id = active[0].seq_id;
        let slot_id = active[0].slot_id;
        if eng.batch_can_use_b1_fast(seq_id) {
            reset_solo_hysteresis();
            if let Ok(active_slot) = eng.batch_release_to_b1_fast(slot_id) {
                eng.sync_slot_telemetry(&state.telemetry);
                let mut req0 = active.pop().unwrap();
                req0.slot_id = active_slot;
                Some(SchedMode::Single(req0))
            } else {
                Some(SchedMode::Batched(active))
            }
        } else if waiting.is_empty()
            && eng.use_mtp
            && !active[0].need_ext_sample()
            && !active[0].promotion_attempted
        {
            let rem_toks = active[0]
                .max_tokens
                .saturating_sub(active[0].completion_tokens);
            if !poll_solo_promotion_hysteresis(active[0].turn_id, rem_toks) {
                return Some(SchedMode::Batched(active));
            }
            active[0].promotion_attempted = true;
            match eng.batch_promote_seq_to_b1_fast(seq_id, slot_id, &state.telemetry) {
                Ok(()) => {
                    let mut req0 = active.pop().unwrap();
                    req0.seq_id = 0;
                    Some(SchedMode::Single(req0))
                }
                Err(e) => {
                    if eng.batch_seq_is_active(seq_id) {
                        Some(SchedMode::Batched(active))
                    } else {
                        active[0].error = Some(e);
                        active[0].phase = ReqPhase::Done;
                        retire_done_batch_requests(eng, state, &mut active);
                        state
                            .telemetry
                            .active_batch_size
                            .store(0, Ordering::Relaxed);
                        Some(SchedMode::Idle)
                    }
                }
            }
        } else {
            reset_solo_hysteresis();
            Some(SchedMode::Batched(active))
        }
    } else {
        reset_solo_hysteresis();
        Some(SchedMode::Batched(active))
    }
}
