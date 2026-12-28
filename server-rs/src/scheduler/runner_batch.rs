use std::collections::VecDeque;
use std::ptr;
use std::sync::atomic::Ordering;
use std::time::Instant;
use tokio::sync::mpsc;

use super::request::{ActiveReq, ReqPhase};
use super::{
    drain_incoming, is_stop_tok, job_is_cancelled, job_matches_active_model, reject_job_early,
    AppState, ClearSlotReq, SchedJob, SchedMode, SchedMsg, BATCH_PREFILL_CHUNK_INTERLEAVED,
    BATCH_PREFILL_CHUNK_SOLO, BATCH_SHORT_PREFILL_FAST_ADMIT,
};
use crate::ffi::{
    CachedImageSpan, EngineErr, PreppedImage, QwBatchStepItem, QwSampling, QwenEngine,
    QW_MAX_BATCH, QW_MAX_SLOTS,
};
use crate::tokenizer::IMAGE_TOKEN_ID;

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
        // Exact 100% cache hit in batch mode: logits restored by qw_batch_load_slot.
        state
            .telemetry
            .last_prefix_reused
            .store(suffix_start as u64, Ordering::Relaxed);
        state.telemetry.last_prefilled.store(0, Ordering::Relaxed);
        if let Some(rtx) = req.ready_tx.take() {
            let _ = rtx.send(Ok(()));
        }
        if req.is_cancelled() {
            let _ = eng.batch_free_seq(seq_id);
            let spec_after = eng.spec_stats();
            req.finalize_and_log(state, None, spec_after, eng.slot_count(), 0, Instant::now());
            return;
        }
        req.sse.send_start(
            req.prompt_tokens.len(),
            req.cached_tokens,
            &mut req.disconnected,
        );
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
                    let _ = eng.batch_save_to_slot(seq_id, req.slot_id, &state.telemetry);
                    let pos = eng.batch_seq_pos(seq_id);
                    let _ = eng.batch_free_seq(seq_id);
                    let spec_after = eng.spec_stats();
                    req.finalize_and_log(
                        state,
                        None,
                        spec_after,
                        eng.slot_count(),
                        pos,
                        Instant::now(),
                    );
                    return;
                }
                req.process_token_with_lp(tok_0, lp_0, state, false);
                if req.is_stopped_after_token() {
                    let _ = eng.batch_save_to_slot(seq_id, req.slot_id, &state.telemetry);
                    let pos = eng.batch_seq_pos(seq_id);
                    let _ = eng.batch_free_seq(seq_id);
                    let spec_after = eng.spec_stats();
                    req.finalize_and_log(
                        state,
                        None,
                        spec_after,
                        eng.slot_count(),
                        pos,
                        Instant::now(),
                    );
                    return;
                }
                req.phase = ReqPhase::Decoding { pending_tok: tok_0 };
            }
            Err(e) => {
                let _ = eng.batch_free_seq(seq_id);
                req.error = Some(e);
                let spec_after = eng.spec_stats();
                req.finalize_and_log(state, None, spec_after, eng.slot_count(), 0, Instant::now());
                return;
            }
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
            if req.is_stopped_after_token() {
                req.phase = ReqPhase::Done;
            } else {
                req.phase = ReqPhase::Decoding { pending_tok: tok_0 };
            }
        }
        Err(e) => {
            req.error = Some(e);
            req.phase = ReqPhase::Done;
        }
    }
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
        let mut req = active.remove(i);
        let t_decode_end = Instant::now();
        let seq_pos = eng.batch_seq_pos(req.seq_id);
        if matches!(req.phase, ReqPhase::Prefilling { .. }) && req.disconnected {
            req.cancelled_in_prefill = true;
        }

        // Save valid prefix+generation state to prefix-cache slot unless cancelled mid-prefill or errored.
        if req.error.is_none() && !req.cancelled_in_prefill && seq_pos > 0 {
            if let Err(e) = eng.batch_save_to_slot(req.seq_id, req.slot_id, &state.telemetry) {
                eprintln!(
                    "[server-rs] turn #{} warning: batch_save_to_slot(seq={}, slot={}) failed: {e}",
                    req.turn_id, req.seq_id, req.slot_id
                );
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
            .store(active.len() as u64, Ordering::Relaxed);
        eng.sync_slot_telemetry(&state.telemetry);
        let spec_after = eng.spec_stats();
        state.telemetry.store_spec_stats(&spec_after);
        let mem_info = if active.is_empty() {
            state.mem_snap.update_from_engine(eng, &state.telemetry)
        } else {
            None
        };
        let n_slots = eng.slot_count();
        req.phase = ReqPhase::Done;
        req.finalize_and_log(state, mem_info, spec_after, n_slots, seq_pos, t_decode_end);
    }
}

/// Runs ONE step of `SchedMode::Batched` (B=1..4 continuous batching, chunked prefill interleaving,
/// radix sharing, parallel grammar masks, and post-step extended sampling/logprobs).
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

    // 3. Interleaved Chunked Prefill:
    let n_decoding_before = active
        .iter()
        .filter(|r| matches!(r.phase, ReqPhase::Decoding { .. }))
        .count();

    // First fast-admit any short prefilling requests (<= BATCH_SHORT_PREFILL_FAST_ADMIT tok).
    let mut ran_any_prefill = false;
    for idx in 0..active.len() {
        let rem = match active[idx].phase {
            ReqPhase::Prefilling { cursor, .. } => {
                active[idx].prompt_tokens.len().saturating_sub(cursor)
            }
            _ => continue,
        };
        if rem <= BATCH_SHORT_PREFILL_FAST_ADMIT {
            step_batch_prefill_chunk(eng, state, &mut active[idx], BATCH_SHORT_PREFILL_FAST_ADMIT);
            ran_any_prefill = true;
        }
    }

    // Then advance ONE long prefilling request by 1 chunk (round-robin, zero heap alloc).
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
            let chunk_sz = if n_decoding_before > 0 {
                BATCH_PREFILL_CHUNK_INTERLEAVED
            } else {
                BATCH_PREFILL_CHUNK_SOLO
            };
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

    // 5. Batched Multi-Sequence Decode Step (ONE shared trunk pass + 1-sync sample for B=1..4; 0 heap alloc!).
    let mut decoding_idxs = [0usize; QW_MAX_BATCH];
    let mut n_decoding = 0usize;
    for (i, r) in active.iter().enumerate() {
        if matches!(r.phase, ReqPhase::Decoding { .. }) && n_decoding < QW_MAX_BATCH {
            decoding_idxs[n_decoding] = i;
            n_decoding += 1;
        }
    }

    if n_decoding > 0 {
        // Parallelize constrained mask building across CPU cores whenever >= 2 batch
        // streams need fresh grammar masks on this step!
        let n_dirty_masks = decoding_idxs[..n_decoding]
            .iter()
            .filter(|&&idx| active[idx].needs_mask_rebuild())
            .count();
        if n_dirty_masks >= 2 {
            std::thread::scope(|sc| {
                for r in active.iter_mut() {
                    if matches!(r.phase, ReqPhase::Decoding { .. }) && r.needs_mask_rebuild() {
                        sc.spawn(move || {
                            let _ = r.allowed_mask_with_id();
                        });
                    }
                }
            });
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
        for (k, &idx) in decoding_idxs[..n_decoding].iter().enumerate() {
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
        let n_items = n_decoding;
        match eng.batch_decode_step_cached(
            &items[..n_items],
            &mask_ids[..n_items],
            &mut out_tokens[..n_items],
        ) {
            Ok(()) => {
                state.telemetry.batch_steps.fetch_add(1, Ordering::Relaxed);
                state
                    .telemetry
                    .batch_tokens
                    .fetch_add(n_items as u64, Ordering::Relaxed);
                for (k, &idx) in decoding_idxs[..n_decoding].iter().enumerate() {
                    let req = &mut *active[idx];
                    let sampled = if ext_skip[k] {
                        let seq_id = req.seq_id;
                        let sampling = req.sampling;
                        let ext = req.sampling_ext.clone();
                        let top_lp = req.logprobs_top_k;
                        let mask = req.allowed_mask_with_id();
                        eng.batch_sample_seq_ext_cached(
                            seq_id,
                            &sampling,
                            Some(&ext),
                            mask,
                            top_lp,
                        )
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
                for &idx in &decoding_idxs[..n_decoding] {
                    active[idx].error = Some(e.clone());
                    active[idx].phase = ReqPhase::Done;
                }
            }
        }
    }

    // 6. Retire finished / cancelled requests.
    retire_done_batch_requests(eng, state, &mut active);

    // 7. Transition back to Idle or B=1 fast path (including promoting a lone surviving
    //    seq != 0 back to primary B=1 MTP when remaining tokens justify migration!).
    let no_same_model_waiting = waiting
        .front()
        .map_or(true, |j| !job_matches_active_model(j, cur_idx));
    if active.is_empty() {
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
        if seq_id == 0 && eng.batch_can_use_b1_fast(0) {
            if eng.batch_release_to_b1_fast(slot_id).is_ok() {
                let req0 = active.pop().unwrap();
                Some(SchedMode::Single(req0))
            } else {
                Some(SchedMode::Batched(active))
            }
        } else if eng.use_mtp
            && !active[0].need_ext_sample()
            && !active[0].promotion_attempted
            && active[0]
                .max_tokens
                .saturating_sub(active[0].completion_tokens)
                >= 8
        {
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
            Some(SchedMode::Batched(active))
        }
    } else {
        Some(SchedMode::Batched(active))
    }
}
