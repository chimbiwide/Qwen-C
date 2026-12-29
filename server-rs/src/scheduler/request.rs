use serde_json::Value;
use std::ffi::c_int;
use std::ptr;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::oneshot;

use super::turn_log::{emit_turn_log, fmt_dur, TurnLog};
use super::{is_stop_tok, AppState, GenOutcome, RecordedToolCall, SchedJob};
use crate::ffi::{
    read_host_rss_bytes, CachedImageSpan, MemInfo, QwSampling, QwSpecStats, QwTokenLogprobs,
    QwenEngine, SamplingExt,
};
use crate::grammar::ConstrainedDecoder;
use crate::http::next_call_id;
use crate::streaming::{
    build_token_logprob_record, RepetitionLoopGuard, SseEmitter, StopStringFilter,
    TokenLogprobRecord,
};
use crate::tokenizer::{
    Utf8StreamDecoder, THINK_END_ID, THINK_START_ID, TOOL_CALL_CLOSE_ID, TOOL_CALL_OPEN_ID,
};
use crate::tools::StreamingToolCallParser;

pub(super) enum ReqPhase {
    Prefilling {
        suffix_start: usize,
        cursor: usize,
        vis_cursor: usize,
        vis_embeds: Option<Vec<u16>>,
        pos3d: Option<Vec<i32>>,
        next_rope_delta: i32,
        suffix_images: Vec<CachedImageSpan>,
    },
    Decoding {
        pending_tok: i32,
    },
    Done,
}

pub(super) struct ActiveReq {
    pub turn_id: u64,
    pub is_stream: bool,
    pub need_acc: bool,
    pub effort: &'static str,
    pub prompt_tokens: Vec<i32>,
    pub system_prefix_len: usize,
    pub n_images: usize,
    pub tools_active: Option<Vec<Value>>,
    pub sampling: QwSampling,
    pub sampling_ext: SamplingExt,
    pub logprobs_top_k: Option<i32>,
    pub echo_offset: usize,
    pub emitted_content_bytes: usize,
    pub max_tokens: usize,
    pub thinking_budget: usize,
    pub seq_id: c_int,
    pub slot_id: usize,
    pub switched_from: Option<usize>,
    pub cached_tokens: usize,
    pub prefilled_tokens: usize,
    pub prefill_s: f64,
    pub phase: ReqPhase,
    pub in_thinking: bool,
    pub budget_hit: bool,
    pub tools_enabled: bool,
    pub in_tool_call: bool,
    pub tool_parser: Option<StreamingToolCallParser>,
    pub constraint: Option<ConstrainedDecoder>,
    pub dec_reason: Utf8StreamDecoder,
    pub dec_content: Utf8StreamDecoder,
    pub dec_tool: Utf8StreamDecoder,
    pub utf8_scratch: String,
    pub stop_scratch: String,
    pub stop_filter: StopStringFilter,
    pub loop_guard: RepetitionLoopGuard,
    pub reason_acc: String,
    pub content_acc: String,
    pub logprobs_acc: Vec<TokenLogprobRecord>,
    pub tool_calls: Vec<RecordedToolCall>,
    pub tool_call_count: usize,
    pub promotion_attempted: bool,
    pub completion_tokens: usize,
    pub reason_tokens: usize,
    pub finish_reason: &'static str,
    pub disconnected: bool,
    pub cancelled_in_prefill: bool,
    pub error: Option<String>,
    pub peak_batch: usize,
    pub spec_before: QwSpecStats,
    pub req_start: Instant,
    pub prep_s: f64,
    pub wait_s: f64,
    pub t_first_tok: Option<Instant>,
    pub sse: SseEmitter,
    pub ready_tx: Option<oneshot::Sender<Result<(), String>>>,
    pub done_tx: Option<oneshot::Sender<Result<GenOutcome, String>>>,
    pub cancel_flag: Arc<AtomicI32>,
}

impl ActiveReq {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        job: SchedJob,
        turn_id: u64,
        seq_id: c_int,
        slot_id: usize,
        switched_from: Option<usize>,
        cached_tokens: usize,
        prefilled_tokens: usize,
        max_tokens: usize,
        phase: ReqPhase,
        spec_before: QwSpecStats,
        wait_s: f64,
        loop_guard_enabled: bool,
    ) -> Self {
        let is_stream = job.stream_sink.is_some();
        let need_acc = job.done_tx.is_some();
        let sse_sink = job.stream_sink;
        let in_thinking = !job.parsed.is_raw_completion
            && job.parsed.prompt_tokens.last().copied() == Some(THINK_START_ID);
        let init_cap = if need_acc { max_tokens.min(1024) * 4 } else { 0 };
        let tools_enabled = !job.parsed.is_raw_completion && job.parsed.tools_active.is_some();
        let n_images = job.parsed.images_meta.len();
        Self {
            turn_id,
            is_stream,
            need_acc,
            effort: job.parsed.effective_effort,
            prompt_tokens: job.parsed.prompt_tokens,
            system_prefix_len: job.parsed.system_prefix_len,
            n_images,
            tools_active: job.parsed.tools_active,
            sampling: job.sampling,
            sampling_ext: job.sampling_ext,
            logprobs_top_k: job.logprobs_top_k,
            echo_offset: job.echo_offset,
            emitted_content_bytes: 0,
            max_tokens,
            thinking_budget: job.thinking_budget,
            seq_id,
            slot_id,
            switched_from,
            cached_tokens,
            prefilled_tokens,
            prefill_s: 0.0,
            phase,
            in_thinking,
            budget_hit: false,
            tools_enabled,
            in_tool_call: false,
            tool_parser: None,
            constraint: job.constraint,
            dec_reason: Utf8StreamDecoder::default(),
            dec_content: Utf8StreamDecoder::default(),
            dec_tool: Utf8StreamDecoder::default(),
            utf8_scratch: String::new(),
            stop_scratch: String::new(),
            stop_filter: StopStringFilter::new(job.stop_strs),
            loop_guard: RepetitionLoopGuard::new(loop_guard_enabled, max_tokens),
            reason_acc: if need_acc && in_thinking {
                String::with_capacity(init_cap)
            } else {
                String::new()
            },
            content_acc: if need_acc {
                String::with_capacity(init_cap)
            } else {
                String::new()
            },
            logprobs_acc: Vec::new(),
            tool_calls: Vec::new(),
            tool_call_count: 0,
            promotion_attempted: false,
            completion_tokens: 0,
            reason_tokens: 0,
            finish_reason: "length",
            disconnected: false,
            cancelled_in_prefill: false,
            error: None,
            peak_batch: 1,
            spec_before,
            req_start: job.req_start,
            prep_s: job.prep_s,
            wait_s,
            t_first_tok: None,
            sse: SseEmitter::new(sse_sink),
            ready_tx: job.ready_tx,
            done_tx: job.done_tx,
            cancel_flag: job.cancel_flag,
        }
    }

    #[inline]
    pub(super) fn need_ext_sample(&self) -> bool {
        self.sampling_ext.is_active() || self.logprobs_top_k.is_some()
    }

    #[inline]
    pub(super) fn is_cancelled(&mut self) -> bool {
        if self.disconnected {
            return true;
        }
        if self.cancel_flag.load(Ordering::Acquire) != 0 {
            self.disconnected = true;
            return true;
        }
        if self.sse.is_closed() {
            self.disconnected = true;
            return true;
        }
        false
    }

    #[inline]
    pub(super) fn is_unconstrained(&self) -> bool {
        self.constraint
            .as_ref()
            .map_or(true, |c| c.is_unconstrained())
    }

    #[inline]
    pub(super) fn is_constraint_in_thinking(&self) -> bool {
        self.constraint
            .as_ref()
            .map_or(false, |c| c.is_in_thinking())
    }

    #[inline]
    pub(super) fn needs_mask_rebuild(&self) -> bool {
        self.constraint
            .as_ref()
            .map_or(false, |c| c.needs_mask_rebuild())
    }

    #[inline]
    pub(super) fn allowed_mask_with_id(&mut self) -> Option<(&[u32], u64)> {
        self.constraint
            .as_mut()
            .and_then(|c| c.allowed_mask_with_id())
    }

    #[inline]
    pub(super) fn allowed_mask_ptr_and_id(&mut self) -> (*const u32, u64) {
        self.allowed_mask_with_id()
            .map_or((ptr::null(), 0), |(m, id)| (m.as_ptr(), id))
    }

    #[inline]
    pub(super) fn flush_sse_coalesce(&mut self) {
        self.sse.flush(&mut self.disconnected);
    }

    #[inline]
    fn record_tool_call(&mut self, id: String, name: String, arguments_json: String) {
        self.tool_call_count += 1;
        if self.need_acc {
            self.tool_calls.push(RecordedToolCall {
                id,
                name,
                arguments_json,
            });
        }
    }

    #[inline]
    pub(super) fn needs_thinking_budget_close(&self) -> bool {
        self.in_thinking && self.thinking_budget > 0 && self.reason_tokens >= self.thinking_budget
    }

    #[inline]
    pub(super) fn is_stopped_after_token(&mut self) -> bool {
        self.stop_filter.hit
            || self.loop_guard.triggered()
            || self.completion_tokens >= self.max_tokens
            || self.is_cancelled()
    }

    pub(super) fn process_token_ex(&mut self, tok_id: i32, state: &AppState, coalesce_sse: bool) {
        self.process_token_with_lp(tok_id, None, state, coalesce_sse);
    }

    pub(super) fn process_token_with_lp(
        &mut self,
        tok_id: i32,
        lp: Option<QwTokenLogprobs>,
        state: &AppState,
        coalesce_sse: bool,
    ) {
        self.completion_tokens += 1;
        if let Some(ref mut c) = self.constraint {
            c.advance_token(tok_id);
        }

        if tok_id == THINK_END_ID && self.in_thinking {
            self.reason_tokens += 1;
            let rem = self.dec_reason.flush_into(&mut self.utf8_scratch);
            if !rem.is_empty() {
                if self.need_acc {
                    self.reason_acc.push_str(rem);
                }
                self.sse
                    .emit_reasoning(rem, coalesce_sse, &mut self.disconnected);
            }
            if coalesce_sse {
                self.sse.flush(&mut self.disconnected);
            }
            self.in_thinking = false;
        } else if self.in_thinking {
            self.reason_tokens += 1;
            let raw = state.tokenizer.decode_token_bytes(tok_id);
            let piece = self.dec_reason.push_str(raw, &mut self.utf8_scratch);
            if !piece.is_empty() {
                if self.need_acc {
                    self.reason_acc.push_str(piece);
                }
                self.sse
                    .emit_reasoning(piece, coalesce_sse, &mut self.disconnected);
            }
        } else if tok_id == TOOL_CALL_OPEN_ID && self.tools_enabled && !self.in_tool_call {
            let rem_c = self.dec_content.flush_into(&mut self.utf8_scratch);
            self.stop_scratch.clear();
            self.stop_filter.push_into(rem_c, &mut self.stop_scratch);
            self.stop_filter.flush_into(&mut self.stop_scratch);
            if !self.stop_scratch.is_empty() {
                if self.need_acc {
                    self.content_acc.push_str(&self.stop_scratch);
                }
                self.sse
                    .emit_content(&self.stop_scratch, coalesce_sse, &mut self.disconnected);
            }
            if coalesce_sse {
                self.sse.flush(&mut self.disconnected);
            }
            if self.stop_filter.hit {
                self.finish_reason = "stop";
            } else {
                self.in_tool_call = true;
                let idx = self.tool_call_count;
                let cid = next_call_id(&state.rng_counter);
                self.tool_parser = Some(StreamingToolCallParser::new(
                    idx,
                    cid,
                    self.tools_active.as_deref(),
                ));
                self.dec_tool = Utf8StreamDecoder::default();
            }
        } else if self.in_tool_call {
            if tok_id == TOOL_CALL_CLOSE_ID {
                let rem_t = self.dec_tool.flush_into(&mut self.utf8_scratch);
                if let Some(mut parser) = self.tool_parser.take() {
                    if !rem_t.is_empty() {
                        let deltas = parser.push(rem_t);
                        self.sse
                            .emit_tool_deltas(&deltas, coalesce_sse, &mut self.disconnected);
                    }
                    let raw_len = parser.raw_len();
                    if let Some(finished) = parser.finish() {
                        self.sse.emit_tool_deltas(
                            &finished.final_deltas,
                            coalesce_sse,
                            &mut self.disconnected,
                        );
                        self.record_tool_call(
                            finished.id,
                            finished.name,
                            finished.arguments_json,
                        );
                    } else {
                        eprintln!(
                            "[server-rs] turn #{} warning: dropped unparseable <tool_call> ({} bytes)",
                            self.turn_id, raw_len
                        );
                    }
                }
                if coalesce_sse {
                    self.sse.flush(&mut self.disconnected);
                }
                self.in_tool_call = false;
            } else if tok_id == TOOL_CALL_OPEN_ID {
                let prev_len = self.tool_parser.as_ref().map_or(0, |p| p.raw_len());
                eprintln!(
                    "[server-rs] turn #{} warning: nested <tool_call> after {} buffered bytes; resetting parser",
                    self.turn_id, prev_len
                );
                if let Some(mut prev_parser) = self.tool_parser.take() {
                    if prev_parser.started() {
                        if let Some(finished) = prev_parser.finish() {
                            self.sse.emit_tool_deltas(
                                &finished.final_deltas,
                                coalesce_sse,
                                &mut self.disconnected,
                            );
                            self.record_tool_call(
                                finished.id,
                                finished.name,
                                finished.arguments_json,
                            );
                        }
                    }
                }
                if coalesce_sse {
                    self.sse.flush(&mut self.disconnected);
                }
                let idx = self.tool_call_count;
                let cid = next_call_id(&state.rng_counter);
                self.tool_parser = Some(StreamingToolCallParser::new(
                    idx,
                    cid,
                    self.tools_active.as_deref(),
                ));
                self.dec_tool = Utf8StreamDecoder::default();
            } else {
                let raw = state.tokenizer.decode_token_bytes(tok_id);
                let piece = self.dec_tool.push_str(raw, &mut self.utf8_scratch);
                if !piece.is_empty() {
                    if let Some(ref mut parser) = self.tool_parser {
                        let deltas = parser.push(piece);
                        if !deltas.is_empty() {
                            self.sse
                                .emit_tool_deltas(&deltas, coalesce_sse, &mut self.disconnected);
                        }
                    }
                }
            }
        } else {
            let raw = state.tokenizer.decode_token_bytes(tok_id);
            let piece = self.dec_content.push_str(raw, &mut self.utf8_scratch);
            let lp_rec = lp.map(|l| {
                build_token_logprob_record(
                    &state.tokenizer,
                    &l,
                    self.echo_offset + self.emitted_content_bytes,
                )
            });
            if self.stop_filter.is_passthrough() {
                if !piece.is_empty() {
                    self.emitted_content_bytes += piece.len();
                    if self.need_acc {
                        self.content_acc.push_str(piece);
                    }
                    self.sse.emit_content_with_lp(
                        piece,
                        lp_rec.as_ref(),
                        coalesce_sse && lp_rec.is_none(),
                        &mut self.disconnected,
                    );
                }
                if self.need_acc {
                    if let Some(rec) = lp_rec {
                        self.logprobs_acc.push(rec);
                    }
                }
            } else {
                self.stop_scratch.clear();
                self.stop_filter.push_into(piece, &mut self.stop_scratch);
                if !self.stop_scratch.is_empty() {
                    self.emitted_content_bytes += self.stop_scratch.len();
                    if self.need_acc {
                        self.content_acc.push_str(&self.stop_scratch);
                    }
                    self.sse.emit_content_with_lp(
                        &self.stop_scratch,
                        lp_rec.as_ref(),
                        coalesce_sse && lp_rec.is_none(),
                        &mut self.disconnected,
                    );
                }
                if self.stop_filter.hit {
                    self.finish_reason = "stop";
                } else if self.need_acc {
                    if let Some(rec) = lp_rec {
                        self.logprobs_acc.push(rec);
                    }
                }
            }
        }
        if !self.stop_filter.hit && self.loop_guard.push(tok_id).is_some() {
            self.finish_reason = "length";
        }
    }

    /// Forces `</think>\n` cleanly when `reason_tokens >= thinking_budget`, updating KV/GDN/MTP
    /// state via `qw_batch_force_tokens` (works for both B=1 seq 0 and B=2..4!) and sampling the
    /// next post-thinking token so the model continues directly into its answer or tool call.
    pub(super) fn apply_thinking_budget_close(
        &mut self,
        eng: &mut QwenEngine,
        state: &AppState,
        is_batched: bool,
    ) -> Result<(), String> {
        let pending_tok = match self.phase {
            ReqPhase::Decoding { pending_tok } => pending_tok,
            _ => return Ok(()),
        };

        // Flush any buffered UTF-8 bytes in reasoning before closing </think>.
        self.flush_sse_coalesce();
        let rem = self.dec_reason.flush_into(&mut self.utf8_scratch);
        if !rem.is_empty() {
            if self.need_acc {
                self.reason_acc.push_str(rem);
            }
            self.sse.emit_reasoning(rem, false, &mut self.disconnected);
        }
        self.in_thinking = false;
        self.budget_hit = true;

        let mut force_toks = [0i32; 3];
        let mut n_force = 0usize;
        force_toks[n_force] = pending_tok;
        n_force += 1;

        if self.completion_tokens < self.max_tokens {
            force_toks[n_force] = THINK_END_ID;
            n_force += 1;
            self.completion_tokens += 1;
            if let Some(ref mut c) = self.constraint {
                c.advance_token(THINK_END_ID);
            }
        }
        if self.completion_tokens < self.max_tokens {
            if let Some(nl_id) = state.nl_token_id {
                let nl_allowed = self
                    .constraint
                    .as_mut()
                    .map_or(true, |c| c.allows_token(nl_id));
                if nl_allowed {
                    force_toks[n_force] = nl_id;
                    n_force += 1;
                    self.completion_tokens += 1;
                    if let Some(ref mut c) = self.constraint {
                        c.advance_token(nl_id);
                    }
                }
            }
        }

        let seq = if is_batched { self.seq_id } else { 0 };
        eng.batch_force_tokens(seq, &force_toks[..n_force])?;

        if self.completion_tokens >= self.max_tokens || self.is_cancelled() {
            self.phase = ReqPhase::Done;
            return Ok(());
        }

        let sampling = self.sampling;
        let seq_id = self.seq_id;
        let need_ext = self.need_ext_sample();
        let top_lp = self.logprobs_top_k;
        let (tok_after, lp_after) = if need_ext {
            let ext = self.sampling_ext.clone();
            let mask = self.allowed_mask_with_id();
            if is_batched {
                eng.batch_sample_seq_ext_cached(seq_id, &sampling, Some(&ext), mask, top_lp)?
            } else {
                eng.sample_ext_cached(&sampling, Some(&ext), mask, top_lp)?
            }
        } else if is_batched {
            let mask = self.allowed_mask_with_id();
            (eng.batch_sample_seq_cached(seq_id, &sampling, mask)?, None)
        } else {
            let mask = self.allowed_mask_with_id();
            (eng.sample_masked_cached(&sampling, mask)?, None)
        };
        if is_stop_tok(tok_after) {
            self.finish_reason = "stop";
            self.phase = ReqPhase::Done;
            return Ok(());
        }
        self.process_token_with_lp(tok_after, lp_after, state, false);
        if self.is_stopped_after_token() {
            self.phase = ReqPhase::Done;
        } else {
            self.phase = ReqPhase::Decoding {
                pending_tok: tok_after,
            };
        }
        Ok(())
    }

    /// Finalizes output (flushing decoders, sending SSE final + `[DONE]` or returning sync outcome)
    /// and emits per-turn telemetry. Call AFTER telemetry/slot state is refreshed so `GET /v1/memory`
    /// immediately reflects the completed turn.
    pub(super) fn finalize_and_log(
        mut self,
        state: &AppState,
        mem_info: Option<MemInfo>,
        spec_after: QwSpecStats,
        n_slots: usize,
        seq_pos: i32,
        t_decode_end: Instant,
    ) {
        if let Some(hit) = self.loop_guard.hit {
            eprintln!(
                "[server-rs] turn #{} loop guard triggered at gen={} tok (period={}, repeats={}, in_thinking={}, in_tool_call={})",
                self.turn_id,
                self.completion_tokens,
                hit.period,
                hit.repeats,
                self.in_thinking,
                self.in_tool_call
            );
        }
        if self.in_tool_call && !self.disconnected && self.error.is_none() {
            let raw_len = self.tool_parser.as_ref().map_or(0, |p| p.raw_len());
            eprintln!(
                "[server-rs] turn #{} warning: ended inside unclosed <tool_call> ({} bytes buffered, finish_reason={})",
                self.turn_id, raw_len, self.finish_reason
            );
        }

        if let Some(err) = self.error.take() {
            let _cum = if self.t_first_tok.is_some() || self.completion_tokens > 0 {
                state.telemetry.record_turn_tokens(
                    self.prompt_tokens.len() as u64,
                    self.cached_tokens as u64,
                    self.prefilled_tokens as u64,
                    self.reason_tokens as u64,
                    self.completion_tokens as u64,
                )
            } else {
                state.telemetry.record_turn_tokens(0, 0, 0, 0, 0)
            };
            if let Some(rtx) = self.ready_tx.take() {
                let _ = rtx.send(Err(err.clone()));
            }
            if let Some(dtx) = self.done_tx.take() {
                let _ = dtx.send(Err(err.clone()));
            }
            if state.log_turns {
                let mode = if self.is_stream { "stream" } else { "sync" };
                eprintln!(
                    "[server-rs] turn #{} [{mode}/error] | effort={} | prompt={} | gen={} tok | err={err} | total={}",
                    self.turn_id,
                    self.effort,
                    self.prompt_tokens.len(),
                    self.completion_tokens,
                    fmt_dur(self.req_start.elapsed().as_secs_f64())
                );
            } else if self.is_stream {
                eprintln!("[server-rs] stream error: {err}");
            }
            return;
        }

        if self.cancelled_in_prefill {
            let _cum = state.telemetry.record_turn_tokens(0, 0, 0, 0, 0);
            if let Some(rtx) = self.ready_tx.take() {
                let _ = rtx.send(Err("client disconnected".to_string()));
            }
            if let Some(dtx) = self.done_tx.take() {
                let _ = dtx.send(Err("client disconnected".to_string()));
            }
            if state.log_turns {
                let mode = if self.is_stream { "stream" } else { "sync" };
                eprintln!(
                    "[server-rs] turn #{} [{mode}/aborted] | effort={} | prompt={} | wait={} | cancelled mid-prefill | total={}",
                    self.turn_id,
                    self.effort,
                    self.prompt_tokens.len(),
                    fmt_dur(self.wait_s),
                    fmt_dur(self.req_start.elapsed().as_secs_f64())
                );
            }
            return;
        }

        if !self.disconnected {
            self.flush_sse_coalesce();
            if self.in_tool_call {
                if let Some(mut parser) = self.tool_parser.take() {
                    if parser.started() {
                        let rem_t = self.dec_tool.flush_into(&mut self.utf8_scratch);
                        if !rem_t.is_empty() {
                            let deltas = parser.push(rem_t);
                            self.sse
                                .emit_tool_deltas(&deltas, false, &mut self.disconnected);
                        }
                        if let Some(finished) = parser.finish() {
                            self.sse.emit_tool_deltas(
                                &finished.final_deltas,
                                false,
                                &mut self.disconnected,
                            );
                            self.record_tool_call(
                                finished.id,
                                finished.name,
                                finished.arguments_json,
                            );
                        }
                    }
                }
                self.in_tool_call = false;
            }
            let rem_r = self.dec_reason.flush_into(&mut self.utf8_scratch);
            if !rem_r.is_empty() {
                if self.need_acc {
                    self.reason_acc.push_str(rem_r);
                }
                self.sse.emit_reasoning(rem_r, false, &mut self.disconnected);
            }
            let rem_c = self.dec_content.flush_into(&mut self.utf8_scratch);
            self.stop_scratch.clear();
            self.stop_filter.push_into(rem_c, &mut self.stop_scratch);
            self.stop_filter.flush_into(&mut self.stop_scratch);
            if self.stop_filter.hit {
                self.finish_reason = "stop";
            }
            if !self.stop_scratch.is_empty() {
                if self.need_acc {
                    self.content_acc.push_str(&self.stop_scratch);
                }
                self.sse
                    .emit_content(&self.stop_scratch, false, &mut self.disconnected);
            }
            if self.tool_call_count > 0 && self.finish_reason == "stop" {
                self.finish_reason = "tool_calls";
            }
        }

        // Record cumulative token accounting BEFORE delivering final SSE / sync response so an
        // immediate GET /v1/memory observes the completed turn's totals.
        let _cum = state.telemetry.record_turn_tokens(
            self.prompt_tokens.len() as u64,
            self.cached_tokens as u64,
            self.prefilled_tokens as u64,
            self.reason_tokens as u64,
            self.completion_tokens as u64,
        );

        if !self.disconnected {
            self.sse.send_start(
                self.prompt_tokens.len(),
                self.cached_tokens,
                &mut self.disconnected,
            );
            self.sse.send_final(
                self.finish_reason,
                self.stop_filter.matched.as_deref(),
                self.prompt_tokens.len(),
                self.completion_tokens,
                self.cached_tokens,
                self.reason_tokens,
                &mut self.disconnected,
            );
        }

        let n_tool_calls = self.tool_call_count;
        if let Some(dtx) = self.done_tx.take() {
            let _ = dtx.send(Ok(GenOutcome {
                reasoning: self.reason_acc,
                content: self.content_acc,
                tool_calls: self.tool_calls,
                completion_tokens: self.completion_tokens,
                reason_tokens: self.reason_tokens,
                finish_reason: self.finish_reason,
                stop_sequence: self.stop_filter.matched,
                cached_tokens: self.cached_tokens,
                logprobs: self.logprobs_acc,
            }));
        }

        if state.log_turns {
            let total_s = self.req_start.elapsed().as_secs_f64();
            let ttft_s = self
                .t_first_tok
                .map(|t| t.duration_since(self.req_start).as_secs_f64());
            let decode_s = self
                .t_first_tok
                .map(|t| t_decode_end.duration_since(t).as_secs_f64())
                .unwrap_or(0.0);
            let status = if self.disconnected {
                "aborted"
            } else {
                self.finish_reason
            };
            let (pos, vram_used, host_rss) = match mem_info {
                Some(m) => (
                    if self.peak_batch > 1 { seq_pos } else { m.pos },
                    m.vram_used_bytes as u64,
                    m.host_rss_bytes as u64,
                ),
                None => (
                    seq_pos,
                    state.mem_snap.vram_used.load(Ordering::Relaxed),
                    read_host_rss_bytes() as u64,
                ),
            };
            let turn_mtp_drafted = spec_after
                .mtp_drafted
                .saturating_sub(self.spec_before.mtp_drafted);
            let turn_mtp_accepted = spec_after
                .mtp_accepted
                .saturating_sub(self.spec_before.mtp_accepted);
            let turn_lookup_drafted = spec_after
                .lookup_drafted
                .saturating_sub(self.spec_before.lookup_drafted);
            let turn_lookup_accepted = spec_after
                .lookup_accepted
                .saturating_sub(self.spec_before.lookup_accepted);
            emit_turn_log(&TurnLog {
                turn: self.turn_id,
                stream: self.is_stream,
                status,
                tool_calls: n_tool_calls,
                effort: self.effort,
                peak_batch: self.peak_batch,
                n_slots,
                slot_id: self.slot_id,
                switched_from: self.switched_from,
                prompt_len: self.prompt_tokens.len(),
                cached_tokens: self.cached_tokens,
                prefilled_tokens: self.prefilled_tokens,
                prefill_s: self.prefill_s,
                n_images: self.n_images,
                prep_s: self.prep_s,
                wait_s: self.wait_s,
                ttft_s,
                completion_tokens: self.completion_tokens,
                reason_tokens: self.reason_tokens,
                budget_hit: self.budget_hit,
                decode_s,
                use_mtp: state.use_mtp,
                mtp_drafted: turn_mtp_drafted,
                mtp_accepted: turn_mtp_accepted,
                lookup_drafted: turn_lookup_drafted,
                lookup_accepted: turn_lookup_accepted,
                pos,
                max_context: state.max_context,
                vram_used_bytes: vram_used,
                host_rss_bytes: host_rss,
                total_s,
            });
        }
    }
}
