mod file_log;
mod request;
mod runner_b1;
mod runner_batch;
mod swap;
mod turn_log;

#[cfg(test)]
mod tests;

pub use file_log::{FileLogger, StartupEvent};

use hyper::StatusCode;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicI32, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::{mpsc, oneshot};

use crate::config::{EngineOpenConfig, ModelSpec};
use crate::ffi::{
    read_host_rss_bytes, EngineTelemetry, MemInfo, QwSampling, QwenEngine, RadixStats, SamplingExt,
    SlotDetail, QW_MAX_BATCH, STOP_TOKEN_IDS,
};
use crate::grammar::ConstrainedDecoder;
use crate::http::ParsedChatInput;
use crate::streaming::{SseStreamSink, TokenLogprobRecord};
use crate::tokenizer::Qwen4Tokenizer;

use file_log::TurnEvent;
use request::ActiveReq;
use runner_b1::{start_single_request, step_single_mode};
use runner_batch::step_batched_mode;
use swap::{maybe_hot_swap, SwapOutcome};
use turn_log::fmt_dur;

/// Chunk size when interleaving a long prefill alongside active decoding streams.
const BATCH_PREFILL_CHUNK_INTERLEAVED: usize = 512;
/// Chunk size when no active request is decoding yet in batched mode.
const BATCH_PREFILL_CHUNK_SOLO: usize = 1024;
/// Short-prompt fast-admission threshold: prompts <= this prefill immediately before stepping B=2..4.
const BATCH_SHORT_PREFILL_FAST_ADMIT: usize = 256;

/// Lock-free snapshot of server-wide cumulative turn and token counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CumulativeTokens {
    pub total_turns: u64,
    pub total_prompt_tokens: u64,
    pub total_cached_tokens: u64,
    pub total_prefilled_tokens: u64,
    pub total_thinking_tokens: u64,
    pub total_completion_tokens: u64,
    pub total_tokens: u64,
}

pub struct RecordedToolCall {
    pub id: String,
    pub name: String,
    pub arguments_json: String,
}

impl RecordedToolCall {
    pub fn into_value(self) -> Value {
        json!({
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": self.arguments_json
            }
        })
    }
}

pub struct GenOutcome {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<RecordedToolCall>,
    pub completion_tokens: usize,
    pub reason_tokens: usize,
    pub finish_reason: &'static str,
    pub stop_sequence: Option<String>,
    pub cached_tokens: usize,
    pub logprobs: Vec<TokenLogprobRecord>,
}

pub struct LiveMemSnapshot {
    pub vram_used: AtomicU64,
    pub vram_total: AtomicU64,
    pub pos: AtomicU64,
    pub n_snapshots: AtomicU64,
}

impl LiveMemSnapshot {
    pub fn new(vram_used: usize, vram_total: usize) -> Self {
        Self {
            vram_used: AtomicU64::new(vram_used as u64),
            vram_total: AtomicU64::new(vram_total as u64),
            pos: AtomicU64::new(0),
            n_snapshots: AtomicU64::new(0),
        }
    }

    fn update_from_engine(
        &self,
        eng: &QwenEngine,
        tel: &EngineTelemetry,
    ) -> Option<MemInfo> {
        if let Ok(m) = eng.mem_info(tel) {
            self.vram_used
                .store(m.vram_used_bytes as u64, Ordering::Relaxed);
            self.vram_total
                .store(m.vram_total_bytes as u64, Ordering::Relaxed);
            self.pos.store(m.pos.max(0) as u64, Ordering::Relaxed);
            self.n_snapshots
                .store(m.n_snapshots.max(0) as u64, Ordering::Relaxed);
            tel.pos.store(m.pos.max(0) as u64, Ordering::Relaxed);
            tel.n_snapshots
                .store(m.n_snapshots.max(0) as u64, Ordering::Relaxed);
            return Some(m);
        }
        None
    }
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct SlotsSnapshot {
    pub active_model: String,
    pub active_slot: usize,
    pub n_slots: usize,
    pub slot_ram_used_bytes: usize,
    pub slot_ram_budget_bytes: usize,
    pub slots: Vec<SlotDetail>,
    pub radix: RadixStats,
}

pub struct ClearSlotReq {
    pub slot_id: Option<usize>, // None => clear all slots + radix cache
    pub reply: oneshot::Sender<Result<Value, (StatusCode, String)>>,
}

pub struct SchedJob {
    pub api_kind: &'static str,
    pub req_id: String,
    pub parsed: ParsedChatInput,
    pub constraint: Option<ConstrainedDecoder>,
    pub sampling: QwSampling,
    pub sampling_ext: SamplingExt,
    pub logprobs_top_k: Option<i32>,
    pub echo_offset: usize,
    pub target_model_idx: Option<usize>,
    pub max_tokens_req: usize,
    pub thinking_budget: usize,
    pub stop_strs: Vec<String>,
    pub stream_sink: Option<SseStreamSink>,
    pub ready_tx: Option<oneshot::Sender<Result<(), String>>>,
    pub done_tx: Option<oneshot::Sender<Result<GenOutcome, String>>>,
    pub cancel_flag: Arc<AtomicI32>,
    pub req_start: Instant,
    pub prep_s: f64,
    pub enqueue_time: Instant,
}

pub enum SchedMsg {
    Job(Box<SchedJob>),
    GetSlots(oneshot::Sender<SlotsSnapshot>),
    ClearSlot(ClearSlotReq),
    Shutdown,
}

pub struct AppState {
    pub sched_tx: mpsc::UnboundedSender<SchedMsg>,
    pub telemetry: EngineTelemetry,
    pub mem_snap: LiveMemSnapshot,
    pub tokenizer: Qwen4Tokenizer,
    pub nl_token_id: Option<i32>,
    pub models: Vec<ModelSpec>,
    pub active_model_idx: AtomicUsize,
    pub engine_cfg: EngineOpenConfig,
    pub allowed_media_dir: Option<String>,
    pub max_context: i32,
    pub max_batch: usize,
    pub max_thinking_tokens: usize,
    pub use_mtp: bool,
    pub mtp_draft_steps: i32,
    pub vision_enabled: bool,
    pub loop_guard: bool,
    pub log_turns: bool,
    pub file_log: FileLogger,
    pub turn_counter: AtomicU64,
    pub rng_counter: AtomicU64,
}

impl AppState {
    pub fn active_model_id(&self) -> &str {
        let idx = self
            .active_model_idx
            .load(Ordering::Acquire)
            .min(self.models.len().saturating_sub(1));
        self.models
            .get(idx)
            .map(|m| m.id.as_str())
            .unwrap_or("qwen4-35b-a3b")
    }

    pub fn resolve_target_model_idx(&self, req_model: Option<&str>) -> Option<usize> {
        let req = req_model?.trim();
        if req.is_empty() {
            return None;
        }
        if let Some(pos) = self
            .models
            .iter()
            .position(|m| m.id.eq_ignore_ascii_case(req))
        {
            return Some(pos);
        }
        if req.eq_ignore_ascii_case("standard") {
            return self
                .models
                .iter()
                .position(|m| m.id.eq_ignore_ascii_case("qwen4-35b-a3b"));
        }
        if req.eq_ignore_ascii_case("uncensored") {
            return self
                .models
                .iter()
                .position(|m| m.id.eq_ignore_ascii_case("qwen4-35b-a3b-uncensored"));
        }
        None
    }
}

enum SchedMode {
    Idle,
    Single(Box<ActiveReq>),
    Batched(Vec<Box<ActiveReq>>),
}

#[inline]
fn is_stop_tok(tok: i32) -> bool {
    STOP_TOKEN_IDS.contains(&tok)
}

fn job_is_cancelled(job: &SchedJob) -> bool {
    if job.cancel_flag.load(Ordering::Acquire) != 0 {
        return true;
    }
    if let Some(ref sink) = job.stream_sink {
        if sink.tx.is_closed() {
            return true;
        }
    }
    false
}

fn reject_job_early(job: SchedJob, state: &AppState, err_opt: Option<String>) {
    let turn_id = state.turn_counter.fetch_add(1, Ordering::Relaxed) + 1;
    let cum = state.telemetry.record_turn_tokens(0, 0, 0, 0, 0);
    let is_stream = job.stream_sink.is_some();
    let mode = if is_stream { "stream" } else { "sync" };
    let total_s = job.req_start.elapsed().as_secs_f64();
    let wait_s = job.enqueue_time.elapsed().as_secs_f64();
    let prompt_len = job.parsed.prompt_tokens.len();
    let effort = job.parsed.effective_effort;
    let n_images = job.parsed.images_meta.len();
    let model = job
        .target_model_idx
        .and_then(|idx| state.models.get(idx))
        .map(|m| m.id.as_str())
        .unwrap_or_else(|| state.active_model_id());
    let vram_used = state.mem_snap.vram_used.load(Ordering::Relaxed);
    let host_rss = read_host_rss_bytes() as u64;
    let ctx_pos = state.mem_snap.pos.load(Ordering::Relaxed) as i32;
    let status = if err_opt.is_some() { "error" } else { "aborted" };
    state.file_log.log_turn(&TurnEvent {
        turn: turn_id,
        req_id: &job.req_id,
        api: job.api_kind,
        stream: is_stream,
        status,
        model,
        effort,
        slot: None,
        switched_from: None,
        seq: None,
        peak_batch: 0,
        tools: 0,
        imgs: n_images,
        prompt_tok: prompt_len,
        cached_tok: 0,
        prefill_tok: 0,
        prefill_s: 0.0,
        think_tok: 0,
        budget_hit: false,
        out_tok: 0,
        prep_s: job.prep_s,
        wait_s,
        ttft_s: None,
        decode_s: 0.0,
        total_s,
        mtp_accepted: 0,
        mtp_drafted: 0,
        lookup_accepted: 0,
        lookup_drafted: 0,
        ctx_pos,
        vram_used_bytes: vram_used,
        host_rss_bytes: host_rss,
        cum,
        err: err_opt.as_deref(),
    });
    match err_opt {
        Some(err) => {
            if state.log_turns {
                eprintln!(
                    "[server-rs] turn #{turn_id} [{mode}/error] | effort={effort} | prompt={prompt_len} | err={err} | total={}",
                    fmt_dur(total_s)
                );
            }
            if let Some(rtx) = job.ready_tx {
                let _ = rtx.send(Err(err.clone()));
            }
            if let Some(dtx) = job.done_tx {
                let _ = dtx.send(Err(err));
            }
        }
        None => {
            if state.log_turns {
                eprintln!(
                    "[server-rs] turn #{turn_id} [{mode}/aborted] | effort={effort} | prompt={prompt_len} | wait={} | disconnected before prefill | total={}",
                    fmt_dur(wait_s),
                    fmt_dur(total_s)
                );
            }
            if let Some(rtx) = job.ready_tx {
                let _ = rtx.send(Err("client disconnected".to_string()));
            }
            if let Some(dtx) = job.done_tx {
                let _ = dtx.send(Err("client disconnected".to_string()));
            }
        }
    }
}

#[inline]
fn job_matches_active_model(job: &SchedJob, cur_idx: usize) -> bool {
    job.target_model_idx.map_or(true, |t| t == cur_idx)
}

fn build_slots_snapshot(eng: &QwenEngine, state: &AppState) -> SlotsSnapshot {
    let (ram_used, ram_budget) = eng.slot_ram_info();
    let radix = eng.radix_stats();
    state.telemetry.store_radix_stats(&radix);
    SlotsSnapshot {
        active_model: state.active_model_id().to_string(),
        active_slot: eng.slot_active(),
        n_slots: eng.slot_count(),
        slot_ram_used_bytes: ram_used,
        slot_ram_budget_bytes: ram_budget,
        slots: eng.slot_info_all(),
        radix,
    }
}

fn exec_clear_slot_idle(eng: &mut QwenEngine, state: &AppState, req: ClearSlotReq) {
    let res = match req.slot_id {
        None => {
            let n = eng.slot_count();
            let mut cleared = 0usize;
            for s in 0..n {
                if eng.slot_clear(s).is_ok() {
                    cleared += 1;
                }
            }
            let _ = eng.truncate(0);
            let radix_ok = eng.radix_clear().is_ok();
            eng.sync_slot_telemetry(&state.telemetry);
            state.mem_snap.update_from_engine(eng, &state.telemetry);
            state
                .file_log
                .log_slot_clear("all", cleared, radix_ok, None);
            Ok(json!({
                "cleared": "all",
                "slots_cleared": cleared,
                "radix_cleared": radix_ok
            }))
        }
        Some(sid) => {
            let n = eng.slot_count();
            let target = sid.to_string();
            if sid >= n {
                let msg = format!("Slot {sid} out of range (0..{n})");
                state
                    .file_log
                    .log_slot_clear(&target, 0, false, Some(&msg));
                Err((StatusCode::NOT_FOUND, msg))
            } else {
                let is_active = sid == eng.slot_active();
                match eng.slot_clear(sid) {
                    Ok(()) => {
                        if is_active {
                            let _ = eng.truncate(0);
                        }
                        eng.sync_slot_telemetry(&state.telemetry);
                        state.mem_snap.update_from_engine(eng, &state.telemetry);
                        state.file_log.log_slot_clear(&target, 1, false, None);
                        Ok(json!({
                            "cleared": sid,
                            "active_slot": eng.slot_active()
                        }))
                    }
                    Err(e) => {
                        state
                            .file_log
                            .log_slot_clear(&target, 0, false, Some(&e));
                        Err((StatusCode::INTERNAL_SERVER_ERROR, e))
                    }
                }
            }
        }
    };
    let _ = req.reply.send(res);
}

/// Drains incoming scheduler messages. Returns `true` if `SchedMsg::Shutdown` was received
/// or the channel was closed.
fn drain_incoming(
    rx: &mut mpsc::UnboundedReceiver<SchedMsg>,
    waiting: &mut VecDeque<SchedJob>,
    pending_clears: &mut VecDeque<ClearSlotReq>,
    eng: &QwenEngine,
    state: &AppState,
) -> bool {
    loop {
        match rx.try_recv() {
            Ok(SchedMsg::Job(job)) => {
                if job_is_cancelled(&job) {
                    reject_job_early(*job, state, None);
                } else {
                    waiting.push_back(*job);
                }
            }
            Ok(SchedMsg::GetSlots(reply)) => {
                let _ = reply.send(build_slots_snapshot(eng, state));
            }
            Ok(SchedMsg::ClearSlot(req)) => {
                pending_clears.push_back(req);
            }
            Ok(SchedMsg::Shutdown) => {
                state
                    .telemetry
                    .queued_requests
                    .store(waiting.len() as u64, Ordering::Relaxed);
                return true;
            }
            Err(mpsc::error::TryRecvError::Empty) => break,
            Err(mpsc::error::TryRecvError::Disconnected) => {
                state
                    .telemetry
                    .queued_requests
                    .store(waiting.len() as u64, Ordering::Relaxed);
                return true;
            }
        }
    }
    state
        .telemetry
        .queued_requests
        .store(waiting.len() as u64, Ordering::Relaxed);
    false
}

pub fn scheduler_loop(
    eng: QwenEngine,
    state: Arc<AppState>,
    mut rx: mpsc::UnboundedReceiver<SchedMsg>,
) {
    let mut eng_opt: Option<QwenEngine> = Some(eng);
    let mut max_batch_eff = state
        .max_batch
        .min(eng_opt.as_ref().unwrap().batch_max())
        .clamp(1, QW_MAX_BATCH);
    state
        .telemetry
        .max_batch_size
        .store(max_batch_eff as u64, Ordering::Relaxed);

    let mut waiting: VecDeque<SchedJob> = VecDeque::new();
    let mut pending_clears: VecDeque<ClearSlotReq> = VecDeque::new();
    let mut mode = SchedMode::Idle;
    let mut prefill_rr: usize = 0;

    loop {
        match mode {
            SchedMode::Idle => {
                if waiting.is_empty() && pending_clears.is_empty() {
                    match rx.blocking_recv() {
                        Some(SchedMsg::Job(job)) => {
                            if job_is_cancelled(&job) {
                                reject_job_early(*job, &state, None);
                            } else {
                                waiting.push_back(*job);
                            }
                        }
                        Some(SchedMsg::GetSlots(reply)) => {
                            let _ =
                                reply.send(build_slots_snapshot(eng_opt.as_ref().unwrap(), &state));
                            continue;
                        }
                        Some(SchedMsg::ClearSlot(clr)) => {
                            pending_clears.push_back(clr);
                        }
                        Some(SchedMsg::Shutdown) | None => break,
                    }
                }
                if drain_incoming(
                    &mut rx,
                    &mut waiting,
                    &mut pending_clears,
                    eng_opt.as_ref().unwrap(),
                    &state,
                ) {
                    break;
                }
                while let Some(clr) = pending_clears.pop_front() {
                    exec_clear_slot_idle(eng_opt.as_mut().unwrap(), &state, clr);
                }

                // Drop any already-disconnected jobs at the head before inspecting swap/burst.
                while let Some(front) = waiting.front() {
                    if job_is_cancelled(front) {
                        let dead = waiting.pop_front().unwrap();
                        reject_job_early(dead, &state, None);
                    } else {
                        break;
                    }
                }
                state
                    .telemetry
                    .queued_requests
                    .store(waiting.len() as u64, Ordering::Relaxed);

                // Hot model swap if the front job requests another discovered model in the catalog.
                let cur_idx = match maybe_hot_swap(
                    &mut eng_opt,
                    &mut waiting,
                    &state,
                    &mut max_batch_eff,
                ) {
                    SwapOutcome::Proceed(idx) => idx,
                    SwapOutcome::RetryIdle => continue,
                    SwapOutcome::Fatal => break,
                };

                let eng = eng_opt.as_mut().unwrap();
                let same_model_burst = waiting
                    .iter()
                    .take_while(|j| job_matches_active_model(j, cur_idx))
                    .count();

                // Route idle multi-request bursts (for the active model) directly into chunked Batched mode.
                if same_model_burst >= 2 && max_batch_eff > 1 && eng.slot_count() >= 2 {
                    if eng.pos() > 0 {
                        if let Err(e) = eng.park_active_slot_for_batch(&state.telemetry) {
                            eprintln!(
                                "[server-rs] warning: park_active_slot_for_batch failed ({e}); resetting"
                            );
                            let _ = eng.truncate(0);
                        }
                    }
                    mode = SchedMode::Batched(Vec::new());
                    continue;
                }

                while let Some(front) = waiting.front() {
                    if !job_matches_active_model(front, cur_idx) {
                        break;
                    }
                    let job = waiting.pop_front().unwrap();
                    state
                        .telemetry
                        .queued_requests
                        .store(waiting.len() as u64, Ordering::Relaxed);
                    if job_is_cancelled(&job) {
                        reject_job_early(job, &state, None);
                        continue;
                    }
                    if let Some(req) = start_single_request(eng, &state, job) {
                        mode = SchedMode::Single(req);
                        break;
                    }
                }
            }

            SchedMode::Single(req) => {
                let eng = eng_opt.as_mut().unwrap();
                match step_single_mode(
                    eng,
                    &state,
                    &mut rx,
                    &mut waiting,
                    &mut pending_clears,
                    max_batch_eff,
                    req,
                ) {
                    Some(next_mode) => mode = next_mode,
                    None => break,
                }
            }

            SchedMode::Batched(active) => {
                let eng = eng_opt.as_mut().unwrap();
                match step_batched_mode(
                    eng,
                    &state,
                    &mut rx,
                    &mut waiting,
                    &mut pending_clears,
                    max_batch_eff,
                    &mut prefill_rr,
                    active,
                ) {
                    Some(next_mode) => mode = next_mode,
                    None => break,
                }
            }
        }
    }
}
