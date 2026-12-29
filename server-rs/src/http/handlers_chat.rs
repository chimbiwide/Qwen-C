use bytes::Bytes;
use http_body_util::BodyExt;
use hyper::body::Incoming;
use hyper::{Request, Response, StatusCode};
use serde_json::{json, Value};
use std::sync::atomic::AtomicI32;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::{mpsc, oneshot};

use super::router::{
    anthropic_error_response, json_response, read_json_body, unix_micros, unix_secs, with_cors,
};
use super::sampling::{
    parse_logprobs_request, parse_raw_sampling, parse_thinking_budget, prepare_chat_input,
    request_may_need_constraint, ParsedChatInput,
};
use super::BoxBody;
use crate::anthropic::{build_anthropic_response, translate_anthropic_request};
use crate::grammar::{shared_vocab_index, ConstrainedDecoder};
use crate::responses::{build_responses_json, translate_responses_request};
use crate::scheduler::{AppState, GenOutcome, RecordedToolCall, SchedJob, SchedMsg};
use crate::streaming::{format_chat_logprob_entry, CancelDropGuard, ChannelBody, SseStreamSink};
use crate::tokenizer::THINK_START_ID;
use crate::tools::ParsedToolCall;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ChatApiKind {
    OpenAiChat,
    AnthropicMessages,
    OpenAiResponses,
}

impl ChatApiKind {
    const fn as_log_str(self) -> &'static str {
        match self {
            Self::OpenAiChat => "chat",
            Self::AnthropicMessages => "messages",
            Self::OpenAiResponses => "responses",
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_chat_like_request(
    body: Value,
    body_bytes_len: usize,
    has_image_hint: bool,
    state: Arc<AppState>,
    kind: ChatApiKind,
    req_id: String,
    created: u64,
    model_id: String,
    target_model_idx: Option<usize>,
) -> Response<BoxBody> {
    let anthropic_err = kind == ChatApiKind::AnthropicMessages;
    let mk_err = |status: StatusCode, msg: String| {
        if anthropic_err {
            anthropic_error_response(status, msg)
        } else {
            json_response(status, json!({"error": msg}))
        }
    };

    let max_tokens_raw = match (
        body.get("max_tokens").filter(|v| !v.is_null()),
        body.get("max_completion_tokens").filter(|v| !v.is_null()),
    ) {
        (Some(v), _) | (None, Some(v)) => match v.as_i64() {
            Some(n) => n,
            None => {
                return mk_err(
                    StatusCode::BAD_REQUEST,
                    "'max_tokens' must be an integer".to_string(),
                );
            }
        },
        (None, None) => 512,
    };
    let max_tokens_req = max_tokens_raw.max(1) as usize;

    let thinking_budget = match parse_thinking_budget(&body, state.max_thinking_tokens) {
        Ok(b) => b,
        Err(e) => return mk_err(StatusCode::BAD_REQUEST, e),
    };

    let stream = body
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let include_usage = body
        .get("stream_options")
        .and_then(|v| v.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let stop_strs = match body.get("stop") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(arr)) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let Some(s) = item.as_str() else {
                    return mk_err(
                        StatusCode::BAD_REQUEST,
                        "'stop' must be a string or list of strings".to_string(),
                    );
                };
                out.push(s.to_string());
            }
            out
        }
        _ => {
            return mk_err(
                StatusCode::BAD_REQUEST,
                "'stop' must be a string or list of strings".to_string(),
            );
        }
    };

    let raw_sampling = match parse_raw_sampling(&body, &state.rng_counter) {
        Ok(s) => s,
        Err(e) => return mk_err(StatusCode::BAD_REQUEST, e),
    };
    let logprobs_top_k = match parse_logprobs_request(&body, false) {
        Ok(v) => v,
        Err(e) => return mk_err(StatusCode::BAD_REQUEST, e),
    };

    let req_start = Instant::now();
    let may_need_constraint =
        request_may_need_constraint(body.get("response_format"), body.get("tool_choice"));
    let inline_fast = body_bytes_len <= 4096 && !may_need_constraint && !has_image_hint;

    let (parsed, constraint) = if inline_fast {
        match prepare_chat_input(
            &state.tokenizer,
            body,
            state.vision_enabled,
            state.allowed_media_dir.as_deref(),
        ) {
            Ok(p) => (p, None),
            Err(e) => return mk_err(StatusCode::BAD_REQUEST, e),
        }
    } else {
        let st_tok = state.clone();
        match tokio::task::spawn_blocking(move || {
            let parsed = prepare_chat_input(
                &st_tok.tokenizer,
                body,
                st_tok.vision_enabled,
                st_tok.allowed_media_dir.as_deref(),
            )?;
            let constraint = if request_may_need_constraint(
                parsed.response_format.as_ref(),
                parsed.tool_choice.as_ref(),
            ) {
                let vocab = shared_vocab_index(&st_tok.tokenizer);
                let in_thinking = parsed.prompt_tokens.last().copied() == Some(THINK_START_ID);
                let allow_thinking = parsed.effective_effort != "off";
                ConstrainedDecoder::from_request(
                    vocab,
                    parsed.response_format.as_ref(),
                    parsed.tool_choice.as_ref(),
                    parsed.tools_active.as_deref(),
                    in_thinking,
                    allow_thinking,
                )?
            } else {
                None
            };
            Ok::<(ParsedChatInput, Option<ConstrainedDecoder>), String>((parsed, constraint))
        })
        .await
        {
            Ok(Ok(v)) => v,
            Ok(Err(e)) => return mk_err(StatusCode::BAD_REQUEST, e),
            Err(e) => {
                return mk_err(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("tokenizer task panic: {e}"),
                );
            }
        }
    };
    let prep_s = req_start.elapsed().as_secs_f64();
    let sampling = raw_sampling.resolve(parsed.effective_effort);
    let sampling_ext = raw_sampling.into_ext();

    if parsed.prompt_tokens.len() >= state.max_context as usize {
        return mk_err(
            StatusCode::BAD_REQUEST,
            format!(
                "Prompt length {} exceeds max_context {}",
                parsed.prompt_tokens.len(),
                state.max_context
            ),
        );
    }

    let cancel_flag = Arc::new(AtomicI32::new(0));
    let mut cancel_guard = CancelDropGuard::new(cancel_flag.clone());

    if stream {
        let (tx, rx) = mpsc::unbounded_channel::<Bytes>();
        let (ready_tx, ready_rx) = oneshot::channel::<Result<(), String>>();
        let sink = match kind {
            ChatApiKind::OpenAiChat => {
                SseStreamSink::new(tx, &req_id, created, &model_id, include_usage)
            }
            ChatApiKind::AnthropicMessages => {
                SseStreamSink::new_anthropic(tx, req_id.clone(), model_id)
            }
            ChatApiKind::OpenAiResponses => {
                SseStreamSink::new_responses(tx, req_id.clone(), created, model_id)
            }
        };
        let job = SchedJob {
            api_kind: kind.as_log_str(),
            req_id,
            parsed,
            constraint,
            sampling,
            sampling_ext,
            logprobs_top_k,
            echo_offset: 0,
            target_model_idx,
            max_tokens_req,
            thinking_budget,
            stop_strs,
            stream_sink: Some(sink),
            ready_tx: Some(ready_tx),
            done_tx: None,
            cancel_flag,
            req_start,
            prep_s,
            enqueue_time: Instant::now(),
        };
        if state.sched_tx.send(SchedMsg::Job(Box::new(job))).is_err() {
            cancel_guard.disarm();
            return mk_err(
                StatusCode::SERVICE_UNAVAILABLE,
                "GPU scheduler unavailable".to_string(),
            );
        }
        match ready_rx.await {
            Ok(Ok(())) => {
                let body_stream = ChannelBody {
                    rx,
                    cancel: cancel_guard,
                }
                .boxed();
                with_cors(Response::builder())
                    .status(StatusCode::OK)
                    .header("Content-Type", "text/event-stream")
                    .header("Cache-Control", "no-cache")
                    .body(body_stream)
                    .unwrap()
            }
            Ok(Err(e)) => {
                cancel_guard.disarm();
                mk_err(StatusCode::INTERNAL_SERVER_ERROR, e)
            }
            Err(_) => {
                cancel_guard.disarm();
                mk_err(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "generation task aborted".to_string(),
                )
            }
        }
    } else {
        let prompt_len = parsed.prompt_tokens.len();
        let (done_tx, done_rx) = oneshot::channel::<Result<GenOutcome, String>>();
        let job = SchedJob {
            api_kind: kind.as_log_str(),
            req_id: req_id.clone(),
            parsed,
            constraint,
            sampling,
            sampling_ext,
            logprobs_top_k,
            echo_offset: 0,
            target_model_idx,
            max_tokens_req,
            thinking_budget,
            stop_strs,
            stream_sink: None,
            ready_tx: None,
            done_tx: Some(done_tx),
            cancel_flag,
            req_start,
            prep_s,
            enqueue_time: Instant::now(),
        };
        if state.sched_tx.send(SchedMsg::Job(Box::new(job))).is_err() {
            cancel_guard.disarm();
            return mk_err(
                StatusCode::SERVICE_UNAVAILABLE,
                "GPU scheduler unavailable".to_string(),
            );
        }
        match done_rx.await {
            Ok(Ok(out)) => {
                cancel_guard.disarm();
                match kind {
                    ChatApiKind::OpenAiChat => {
                        let mut msg = serde_json::Map::new();
                        msg.insert("role".to_string(), Value::String("assistant".to_string()));
                        if !out.content.is_empty() {
                            msg.insert("content".to_string(), Value::String(out.content));
                        } else if out.tool_calls.is_empty() {
                            msg.insert("content".to_string(), Value::String(String::new()));
                        } else {
                            msg.insert("content".to_string(), Value::Null);
                        }
                        if !out.reasoning.is_empty() {
                            msg.insert(
                                "reasoning_content".to_string(),
                                Value::String(out.reasoning),
                            );
                        }
                        if !out.tool_calls.is_empty() {
                            let tc_vals: Vec<Value> = out
                                .tool_calls
                                .into_iter()
                                .map(RecordedToolCall::into_value)
                                .collect();
                            msg.insert("tool_calls".to_string(), Value::Array(tc_vals));
                        }
                        let mut choice = serde_json::Map::new();
                        choice.insert("index".to_string(), json!(0));
                        choice.insert("message".to_string(), Value::Object(msg));
                        if logprobs_top_k.is_some() {
                            let lp_entries: Vec<Value> = out
                                .logprobs
                                .iter()
                                .map(format_chat_logprob_entry)
                                .collect();
                            choice.insert(
                                "logprobs".to_string(),
                                json!({"content": lp_entries}),
                            );
                        }
                        choice.insert("finish_reason".to_string(), json!(out.finish_reason));
                        json_response(
                            StatusCode::OK,
                            json!({
                                "id": req_id,
                                "object": "chat.completion",
                                "created": created,
                                "model": model_id,
                                "choices": [Value::Object(choice)],
                                "usage": {
                                    "prompt_tokens": prompt_len,
                                    "completion_tokens": out.completion_tokens,
                                    "total_tokens": prompt_len + out.completion_tokens,
                                    "prompt_tokens_details": {"cached_tokens": out.cached_tokens}
                                }
                            }),
                        )
                    }
                    ChatApiKind::AnthropicMessages => {
                        let parsed_tcs: Vec<ParsedToolCall> = out
                            .tool_calls
                            .iter()
                            .map(|tc| ParsedToolCall {
                                name: tc.name.clone(),
                                arguments_json: tc.arguments_json.clone(),
                            })
                            .collect();
                        let tool_ids: Vec<String> =
                            out.tool_calls.iter().map(|tc| tc.id.clone()).collect();
                        let reason_opt = if out.reasoning.is_empty() {
                            None
                        } else {
                            Some(out.reasoning.as_str())
                        };
                        let resp_val = build_anthropic_response(
                            &req_id,
                            &model_id,
                            reason_opt,
                            &out.content,
                            &parsed_tcs,
                            &tool_ids,
                            out.finish_reason,
                            out.stop_sequence.as_deref(),
                            prompt_len,
                            out.completion_tokens,
                            out.cached_tokens,
                        );
                        json_response(StatusCode::OK, resp_val)
                    }
                    ChatApiKind::OpenAiResponses => {
                        let parsed_tcs: Vec<ParsedToolCall> = out
                            .tool_calls
                            .iter()
                            .map(|tc| ParsedToolCall {
                                name: tc.name.clone(),
                                arguments_json: tc.arguments_json.clone(),
                            })
                            .collect();
                        let tool_ids: Vec<String> =
                            out.tool_calls.iter().map(|tc| tc.id.clone()).collect();
                        let reason_opt = if out.reasoning.is_empty() {
                            None
                        } else {
                            Some(out.reasoning.as_str())
                        };
                        let resp_val = build_responses_json(
                            &req_id,
                            created,
                            &model_id,
                            reason_opt,
                            &out.content,
                            &parsed_tcs,
                            &tool_ids,
                            out.finish_reason,
                            prompt_len,
                            out.completion_tokens,
                            out.cached_tokens,
                            out.reason_tokens,
                        );
                        json_response(StatusCode::OK, resp_val)
                    }
                }
            }
            Ok(Err(e)) => {
                cancel_guard.disarm();
                mk_err(StatusCode::INTERNAL_SERVER_ERROR, e)
            }
            Err(_) => {
                cancel_guard.disarm();
                mk_err(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "generation task aborted".to_string(),
                )
            }
        }
    }
}

pub(super) async fn handle_anthropic_messages(
    req: Request<Incoming>,
    state: Arc<AppState>,
) -> Response<BoxBody> {
    let (body, body_bytes) = match read_json_body(req, true).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let default_model = state.active_model_id().to_string();
    let raw_model_opt = body
        .get("model")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    let target_model_idx = state.resolve_target_model_idx(raw_model_opt.as_deref());
    let (oai_body, meta) = match translate_anthropic_request(body, &default_model) {
        Ok(v) => v,
        Err(e) => return anthropic_error_response(StatusCode::BAD_REQUEST, e),
    };
    let has_image_hint = body_bytes.windows(5).any(|w| w == b"image");
    let msg_id = format!("msg_{}", unix_micros());
    run_chat_like_request(
        oai_body,
        body_bytes.len(),
        has_image_hint,
        state,
        ChatApiKind::AnthropicMessages,
        msg_id,
        unix_secs(),
        meta.model,
        target_model_idx,
    )
    .await
}

pub(super) async fn handle_responses(
    req: Request<Incoming>,
    state: Arc<AppState>,
) -> Response<BoxBody> {
    let (body, body_bytes) = match read_json_body(req, false).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let default_model = state.active_model_id().to_string();
    let raw_model_opt = body
        .get("model")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    let target_model_idx = state.resolve_target_model_idx(raw_model_opt.as_deref());
    let (oai_body, meta) = match translate_responses_request(body, &default_model) {
        Ok(v) => v,
        Err(e) => return json_response(StatusCode::BAD_REQUEST, json!({"error": e})),
    };
    let has_image_hint = body_bytes.windows(5).any(|w| w == b"image");
    let resp_id = format!("resp_{}", unix_micros());
    run_chat_like_request(
        oai_body,
        body_bytes.len(),
        has_image_hint,
        state,
        ChatApiKind::OpenAiResponses,
        resp_id,
        unix_secs(),
        meta.model,
        target_model_idx,
    )
    .await
}

pub(super) async fn handle_chat_completions(
    req: Request<Incoming>,
    state: Arc<AppState>,
) -> Response<BoxBody> {
    let (body, body_bytes) = match read_json_body(req, false).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let raw_model_opt = body
        .get("model")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string());
    let target_model_idx = state.resolve_target_model_idx(raw_model_opt.as_deref());
    let model_id = raw_model_opt.unwrap_or_else(|| state.active_model_id().to_string());
    let has_image_hint = body_bytes.windows(5).any(|w| w == b"image");
    let req_id = format!("chatcmpl-{}", unix_micros());
    run_chat_like_request(
        body,
        body_bytes.len(),
        has_image_hint,
        state,
        ChatApiKind::OpenAiChat,
        req_id,
        unix_secs(),
        model_id,
        target_model_idx,
    )
    .await
}
