use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::time::Instant;
use tokio::sync::mpsc;

use super::request::{ActiveReq, ReqPhase};
use super::turn_log::fmt_dur;
use super::{
    drain_incoming, is_stop_tok, job_is_cancelled, job_matches_active_model, reject_job_early,
    AppState, ClearSlotReq, SchedJob, SchedMode, SchedMsg,
};
use crate::ffi::{
    EngineErr, QwTokenLogprobs, QwenEngine, STOP_AND_THINK_END_IDS, STOP_TOKEN_IDS,
};

pub(super) fn start_single_request(
    eng: &mut QwenEngine,
    state: &AppState,
    mut job: SchedJob,
) -> Option<Box<ActiveReq>> {
    if job_is_cancelled(&job) {
        reject_job_early(job, state, None);
        return None;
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
        return None;
    }
    let max_tokens = job.max_tokens_req.min(avail as usize);
    let wait_s = job.enqueue_time.elapsed().as_secs_f64();
    let turn_id = state.turn_counter.fetch_add(1, Ordering::Relaxed) + 1;

    state
        .telemetry
        .active_batch_size
        .store(1, Ordering::Relaxed);

    let t_prefill = Instant::now();
    let prep_out = match eng.prepare_prompt_cancellable(
        &job.parsed.prompt_tokens,
        job.parsed.system_prefix_len,
        &job.parsed.images_meta,
        &job.cancel_flag,
        &state.telemetry,
    ) {
        Ok(v) => v,
        Err(EngineErr::Cancelled) => {
            state.mem_snap.update_from_engine(eng, &state.telemetry);
            state
                .telemetry
                .active_batch_size
                .store(0, Ordering::Relaxed);
            if state.log_turns {
                let mode = if job.stream_sink.is_some() {
                    "stream"
                } else {
                    "sync"
                };
                eprintln!(
                    "[server-rs] turn #{turn_id} [{mode}/aborted] | effort={} | prompt={prompt_len} | wait={} | cancelled mid-prefill | total={}",
                    job.parsed.effective_effort,
                    fmt_dur(wait_s),
                    fmt_dur(job.req_start.elapsed().as_secs_f64())
                );
            }
            if let Some(rtx) = job.ready_tx.take() {
                let _ = rtx.send(Err("client disconnected".to_string()));
            }
            if let Some(dtx) = job.done_tx.take() {
                let _ = dtx.send(Err("client disconnected".to_string()));
            }
            return None;
        }
        Err(EngineErr::Msg(e)) => {
            state.mem_snap.update_from_engine(eng, &state.telemetry);
            state
                .telemetry
                .active_batch_size
                .store(0, Ordering::Relaxed);
            if state.log_turns {
                let mode = if job.stream_sink.is_some() {
                    "stream"
                } else {
                    "sync"
                };
                eprintln!(
                    "[server-rs] turn #{turn_id} [{mode}/error] | effort={} | prompt={prompt_len} | err={e} | total={}",
                    job.parsed.effective_effort,
                    fmt_dur(job.req_start.elapsed().as_secs_f64())
                );
            }
            if let Some(rtx) = job.ready_tx.take() {
                let _ = rtx.send(Err(e.clone()));
            }
            if let Some(dtx) = job.done_tx.take() {
                let _ = dtx.send(Err(e));
            }
            return None;
        }
    };
    let prefill_s = t_prefill.elapsed().as_secs_f64();

    let in_batch_seq0 = eng.batch_seq_is_active(0);
    let pres_res = if in_batch_seq0 {
        eng.batch_seq_reset_presence(0)
    } else {
        eng.reset_presence()
    };
    if let Err(e) = pres_res {
        if in_batch_seq0 {
            let _ = eng.batch_free_seq(0);
        }
        state.mem_snap.update_from_engine(eng, &state.telemetry);
        state
            .telemetry
            .active_batch_size
            .store(0, Ordering::Relaxed);
        if let Some(rtx) = job.ready_tx.take() {
            let _ = rtx.send(Err(e.clone()));
        }
        if let Some(dtx) = job.done_tx.take() {
            let _ = dtx.send(Err(e));
        }
        return None;
    }

    if let Some(rtx) = job.ready_tx.take() {
        let _ = rtx.send(Ok(()));
    }

    let spec_before = eng.spec_stats();
    let mut req = Box::new(ActiveReq::new(
        job,
        turn_id,
        0,
        prep_out.slot_id,
        prep_out.switched_from,
        prep_out.cached_tokens,
        prep_out.prefilled_tokens,
        max_tokens,
        ReqPhase::Done,
        spec_before,
        wait_s,
        state.loop_guard,
    ));
    req.prefill_s = prefill_s;

    if req.is_cancelled() {
        finish_single_radix_or_b1(eng, state, *req, in_batch_seq0, false);
        return None;
    }

    req.sse.send_start(
        req.prompt_tokens.len(),
        req.cached_tokens,
        &mut req.disconnected,
    );

    // Sample first token immediately after prefill (keeps TTFT minimal and maintains uniform pending_tok invariant).
    let sampling = req.sampling;
    let need_ext = req.need_ext_sample();
    let top_lp = req.logprobs_top_k;
    let sample_res = if need_ext {
        let ext = req.sampling_ext.clone();
        let mask = req.allowed_mask_with_id();
        if in_batch_seq0 {
            eng.batch_sample_seq_ext_cached(0, &sampling, Some(&ext), mask, top_lp)
        } else {
            eng.sample_ext_cached(&sampling, Some(&ext), mask, top_lp)
        }
    } else {
        let mask = req.allowed_mask_with_id();
        if in_batch_seq0 {
            eng.batch_sample_seq_cached(0, &sampling, mask)
                .map(|t| (t, None))
        } else {
            eng.sample_masked_cached(&sampling, mask).map(|t| (t, None))
        }
    };
    match sample_res {
        Ok((tok_0, lp_0)) => {
            req.t_first_tok = Some(Instant::now());
            if is_stop_tok(tok_0) {
                req.finish_reason = "stop";
                finish_single_radix_or_b1(eng, state, *req, in_batch_seq0, true);
                return None;
            }
            req.process_token_with_lp(tok_0, lp_0, state, false);
            if req.is_stopped_after_token() {
                finish_single_radix_or_b1(eng, state, *req, in_batch_seq0, true);
                return None;
            }
            req.phase = ReqPhase::Decoding { pending_tok: tok_0 };
            Some(req)
        }
        Err(e) => {
            if !in_batch_seq0 {
                let _ = eng.truncate(0);
            }
            req.error = Some(e);
            finish_single_radix_or_b1(eng, state, *req, in_batch_seq0, false);
            None
        }
    }
}

fn finish_single_radix_or_b1(
    eng: &mut QwenEngine,
    state: &AppState,
    req: ActiveReq,
    in_batch_seq0: bool,
    save_state: bool,
) {
    if !in_batch_seq0 {
        finish_single_request(eng, state, req);
        return;
    }
    let seq_pos = eng.batch_seq_pos(0);
    if save_state && req.error.is_none() && seq_pos > 0 {
        if req.n_images == 0 {
            let _ = eng.batch_radix_insert(0);
        }
        let _ = eng.batch_save_to_slot(0, req.slot_id, &state.telemetry);
    }
    if eng.batch_seq_is_active(0) {
        let _ = eng.batch_free_seq(0);
    }
    finish_single_request_at(eng, state, req, seq_pos);
}

fn finish_single_request_at(eng: &mut QwenEngine, state: &AppState, req: ActiveReq, pos: i32) {
    let t_decode_end = Instant::now();
    let spec_after = eng.spec_stats();
    state.telemetry.store_spec_stats(&spec_after);
    let n_slots = eng.slot_count();
    state
        .telemetry
        .active_batch_size
        .store(0, Ordering::Relaxed);
    let mem_info = state.mem_snap.update_from_engine(eng, &state.telemetry);
    req.finalize_and_log(state, mem_info, spec_after, n_slots, pos, t_decode_end);
}

pub(super) fn finish_single_request(eng: &mut QwenEngine, state: &AppState, req: ActiveReq) {
    let pos = eng.pos();
    finish_single_request_at(eng, state, req, pos);
}

/// Runs ONE step of `SchedMode::Single` (B=1 MTP + prompt-lookup + constrained decoding).
/// Returns `None` on scheduler shutdown, or `Some(next_mode)` to continue.
pub(super) fn step_single_mode(
    eng: &mut QwenEngine,
    state: &AppState,
    rx: &mut mpsc::UnboundedReceiver<SchedMsg>,
    waiting: &mut VecDeque<SchedJob>,
    pending_clears: &mut VecDeque<ClearSlotReq>,
    max_batch_eff: usize,
    mut req: Box<ActiveReq>,
) -> Option<SchedMode> {
    if eng.batch_seq_is_active(req.seq_id) {
        if drain_incoming(rx, waiting, pending_clears, eng, state) {
            let seq_pos = eng.batch_seq_pos(req.seq_id);
            let _ = eng.batch_free_seq(req.seq_id);
            req.disconnected = true;
            finish_single_request_at(eng, state, *req, seq_pos);
            return None;
        }
        return Some(SchedMode::Batched(vec![req]));
    }

    if drain_incoming(rx, waiting, pending_clears, eng, state) {
        req.disconnected = true;
        finish_single_request(eng, state, *req);
        return None;
    }

    let cur_idx = state.active_model_idx.load(Ordering::Acquire);
    // Seamless zero-copy transition B=1 -> B=2..4 when another same-model request arrives!
    if waiting
        .front()
        .map_or(false, |j| job_matches_active_model(j, cur_idx))
        && max_batch_eff > 1
    {
        match eng.batch_adopt_active(req.slot_id) {
            Ok(seq0) => {
                req.seq_id = seq0;
                return Some(SchedMode::Batched(vec![req]));
            }
            Err(e) => {
                eprintln!(
                    "[server-rs] warning: qw_batch_adopt_active failed ({e}); continuing in B=1"
                );
            }
        }
    }

    if req.is_cancelled() {
        finish_single_request(eng, state, *req);
        return Some(SchedMode::Idle);
    }

    // Thinking-budget cap injection in B=1 mode (keeps KV/GDN/MTP aligned!).
    if req.needs_thinking_budget_close() {
        if let Err(e) = req.apply_thinking_budget_close(eng, state, false) {
            let _ = eng.truncate(0);
            req.error = Some(e);
            req.phase = ReqPhase::Done;
        }
        return if matches!(req.phase, ReqPhase::Done) {
            finish_single_request(eng, state, *req);
            Some(SchedMode::Idle)
        } else {
            Some(SchedMode::Single(req))
        };
    }

    let pending_tok = match req.phase {
        ReqPhase::Decoding { pending_tok } => pending_tok,
        _ => {
            finish_single_request(eng, state, *req);
            return Some(SchedMode::Idle);
        }
    };

    if eng.use_mtp && !req.need_ext_sample() {
        // FULL B=1 MTP + B=1..8 Prompt-Lookup fast path — active for unconstrained,
        // constrained `<think>...</think>` (static thinking mask + 0 H2D), AND dynamic
        // JSON/JSON-Schema/tool_choice (masks built overlapped behind GPU verify_graph)!
        let mut rem = (req.max_tokens - req.completion_tokens) as i32;
        if req.in_thinking && req.thinking_budget > 0 {
            let budget_rem = req
                .thinking_budget
                .saturating_sub(req.reason_tokens)
                .max(1) as i32;
            rem = rem.min(budget_rem);
        }
        let step_res = if req.is_unconstrained() {
            eng.spec_step(pending_tok, &req.sampling, rem)
        } else if req.is_constraint_in_thinking() {
            let sampling = req.sampling;
            let (mask_slice, mask_id) = req
                .allowed_mask_with_id()
                .expect("in_thinking constraint must provide thinking mask");
            eng.spec_step_masked_static(
                pending_tok,
                &sampling,
                rem,
                &STOP_AND_THINK_END_IDS,
                mask_slice,
                mask_id,
            )
        } else {
            let sampling = req.sampling;
            let constraint = req.constraint.as_mut().unwrap();
            eng.spec_step_masked_dynamic(pending_tok, &sampling, rem, &STOP_TOKEN_IDS, constraint)
        };
        match step_res {
            Ok(step_out) => {
                let batch = step_out.as_slice();
                let coalesce = batch.len() > 1 && req.sse.is_some();
                let mut stopped = batch.is_empty();
                let mut last_tok = pending_tok;
                for &tid in batch {
                    if is_stop_tok(tid) {
                        req.finish_reason = "stop";
                        stopped = true;
                        break;
                    }
                    req.process_token_ex(tid, state, coalesce);
                    last_tok = tid;
                    if req.is_stopped_after_token() {
                        stopped = true;
                        break;
                    }
                }
                if coalesce {
                    req.flush_sse_coalesce();
                }
                if stopped {
                    finish_single_request(eng, state, *req);
                    Some(SchedMode::Idle)
                } else {
                    req.phase = ReqPhase::Decoding {
                        pending_tok: last_tok,
                    };
                    Some(SchedMode::Single(req))
                }
            }
            Err(e) => {
                let _ = eng.truncate(0);
                req.error = Some(e);
                finish_single_request(eng, state, *req);
                Some(SchedMode::Idle)
            }
        }
    } else {
        // B=1 single-token decode (used when MTP disabled OR logprobs/penalties/logit_bias active).
        let sampling = req.sampling;
        let need_ext = req.need_ext_sample();
        let top_lp = req.logprobs_top_k;
        let step_res: Result<(i32, Option<QwTokenLogprobs>), String> = (|| {
            eng.decode(pending_tok)?;
            if need_ext {
                let ext = req.sampling_ext.clone();
                let mask = req.allowed_mask_with_id();
                eng.sample_ext_cached(&sampling, Some(&ext), mask, top_lp)
            } else {
                let mask = req.allowed_mask_with_id();
                eng.sample_masked_cached(&sampling, mask).map(|t| (t, None))
            }
        })();
        match step_res {
            Ok((tid, lp)) => {
                if is_stop_tok(tid) {
                    req.finish_reason = "stop";
                    finish_single_request(eng, state, *req);
                    Some(SchedMode::Idle)
                } else {
                    req.process_token_with_lp(tid, lp, state, false);
                    if req.is_stopped_after_token() {
                        finish_single_request(eng, state, *req);
                        Some(SchedMode::Idle)
                    } else {
                        req.phase = ReqPhase::Decoding { pending_tok: tid };
                        Some(SchedMode::Single(req))
                    }
                }
            }
            Err(e) => {
                let _ = eng.truncate(0);
                req.error = Some(e);
                finish_single_request(eng, state, *req);
                Some(SchedMode::Idle)
            }
        }
    }
}
