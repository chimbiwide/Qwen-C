use bytes::Bytes;
use http_body_util::BodyExt;
use hyper::body::Incoming;
use hyper::{Request, Response, StatusCode};
use serde_json::{json, Value};
use std::sync::atomic::AtomicI32;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::{mpsc, oneshot};

use super::router::{json_response, read_json_body, unix_micros, unix_secs, with_cors};
use super::sampling::{parse_logprobs_request, parse_raw_sampling, ParsedChatInput};
use super::BoxBody;
use crate::scheduler::{AppState, GenOutcome, SchedJob, SchedMsg};
use crate::streaming::{format_completion_logprobs, CancelDropGuard, ChannelBody, SseStreamSink};
use crate::tokenizer::{FIM_MIDDLE_ID, FIM_PREFIX_ID, FIM_SUFFIX_ID, VOCAB_SIZE};

pub(super) async fn handle_completions(
    req: Request<Incoming>,
    state: Arc<AppState>,
) -> Response<BoxBody> {
    let (body, _) = match read_json_body(req, false).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let req_start = Instant::now();
    let raw_model_opt = body
        .get("model")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string());
    let target_model_idx = state.resolve_target_model_idx(raw_model_opt.as_deref());
    let model_id = raw_model_opt.unwrap_or_else(|| state.active_model_id().to_string());

    let max_tokens_req = match body.get("max_tokens").filter(|v| !v.is_null()) {
        Some(v) => match v.as_i64() {
            Some(n) => n.max(1) as usize,
            None => {
                return json_response(
                    StatusCode::BAD_REQUEST,
                    json!({"error": "'max_tokens' must be an integer"}),
                );
            }
        },
        None => 256,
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
    let echo = body.get("echo").and_then(|v| v.as_bool()).unwrap_or(false);
    let suffix = match body.get("suffix") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                json!({"error": "'suffix' must be a string"}),
            );
        }
    };
    let stop_strs = match body.get("stop") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(arr)) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let Some(s) = item.as_str() else {
                    return json_response(
                        StatusCode::BAD_REQUEST,
                        json!({"error": "'stop' must be a string or list of strings"}),
                    );
                };
                out.push(s.to_string());
            }
            out
        }
        _ => {
            return json_response(
                StatusCode::BAD_REQUEST,
                json!({"error": "'stop' must be a string or list of strings"}),
            );
        }
    };
    let raw_sampling = match parse_raw_sampling(&body, &state.rng_counter) {
        Ok(s) => s,
        Err(e) => return json_response(StatusCode::BAD_REQUEST, json!({"error": e})),
    };
    let logprobs_top_k = match parse_logprobs_request(&body, true) {
        Ok(v) => v,
        Err(e) => return json_response(StatusCode::BAD_REQUEST, json!({"error": e})),
    };

    let (prompt_tokens, echo_text) = match body.get("prompt") {
        Some(Value::String(s)) => {
            let mut ids = Vec::new();
            if let Some(ref suf) = suffix {
                ids.push(FIM_PREFIX_ID);
                if let Err(e) = state.tokenizer.tokenize_segment(s, true, &mut ids) {
                    return json_response(StatusCode::BAD_REQUEST, json!({"error": e}));
                }
                ids.push(FIM_SUFFIX_ID);
                if let Err(e) = state.tokenizer.tokenize_segment(suf, true, &mut ids) {
                    return json_response(StatusCode::BAD_REQUEST, json!({"error": e}));
                }
                ids.push(FIM_MIDDLE_ID);
            } else if let Err(e) = state.tokenizer.tokenize_segment(s, true, &mut ids) {
                return json_response(StatusCode::BAD_REQUEST, json!({"error": e}));
            }
            (ids, s.clone())
        }
        Some(Value::Array(arr)) if !arr.is_empty() => {
            if arr.iter().all(|v| v.is_i64()) {
                let mut ids = Vec::with_capacity(arr.len());
                for item in arr {
                    let n = item.as_i64().unwrap();
                    if n < 0 || (n as usize) >= VOCAB_SIZE {
                        return json_response(
                            StatusCode::BAD_REQUEST,
                            json!({"error": format!("Token ID {n} out of range")}),
                        );
                    }
                    ids.push(n as i32);
                }
                let txt = if echo {
                    state.tokenizer.decode_tokens_lossy(&ids)
                } else {
                    String::new()
                };
                (ids, txt)
            } else if arr.len() == 1 && arr[0].is_string() {
                let s = arr[0].as_str().unwrap();
                let mut ids = Vec::new();
                if let Some(ref suf) = suffix {
                    ids.push(FIM_PREFIX_ID);
                    if let Err(e) = state.tokenizer.tokenize_segment(s, true, &mut ids) {
                        return json_response(StatusCode::BAD_REQUEST, json!({"error": e}));
                    }
                    ids.push(FIM_SUFFIX_ID);
                    if let Err(e) = state.tokenizer.tokenize_segment(suf, true, &mut ids) {
                        return json_response(StatusCode::BAD_REQUEST, json!({"error": e}));
                    }
                    ids.push(FIM_MIDDLE_ID);
                } else if let Err(e) = state.tokenizer.tokenize_segment(s, true, &mut ids) {
                    return json_response(StatusCode::BAD_REQUEST, json!({"error": e}));
                }
                (ids, s.to_string())
            } else {
                return json_response(
                    StatusCode::BAD_REQUEST,
                    json!({"error": "'prompt' array must be a token-ID array or single-element string array"}),
                );
            }
        }
        _ => {
            return json_response(
                StatusCode::BAD_REQUEST,
                json!({"error": "'prompt' is required (string or token ID list)"}),
            );
        }
    };

    if prompt_tokens.is_empty() {
        return json_response(
            StatusCode::BAD_REQUEST,
            json!({"error": "'prompt' produced 0 tokens"}),
        );
    }
    if prompt_tokens.len() >= state.max_context as usize {
        return json_response(
            StatusCode::BAD_REQUEST,
            json!({"error": format!(
                "Prompt length {} exceeds max_context {}",
                prompt_tokens.len(),
                state.max_context
            )}),
        );
    }

    let prep_s = req_start.elapsed().as_secs_f64();
    let sampling = raw_sampling.resolve("off");
    let sampling_ext = raw_sampling.into_ext();
    let prompt_len = prompt_tokens.len();
    let echo_offset = if echo { echo_text.len() } else { 0 };
    let parsed = ParsedChatInput {
        prompt_tokens,
        system_prefix_len: 0,
        images_meta: Vec::new(),
        tools_active: None,
        effective_effort: "off",
        response_format: None,
        tool_choice: None,
        is_raw_completion: true,
    };

    let req_id = format!("cmpl-{}", unix_micros());
    let created = unix_secs();
    let cancel_flag = Arc::new(AtomicI32::new(0));
    let mut cancel_guard = CancelDropGuard::new(cancel_flag.clone());

    if stream {
        let (tx, rx) = mpsc::unbounded_channel::<Bytes>();
        let (ready_tx, ready_rx) = oneshot::channel::<Result<(), String>>();
        let sink = SseStreamSink::new_completions(
            tx,
            req_id.clone(),
            created,
            model_id,
            include_usage,
            if echo { Some(echo_text) } else { None },
        );
        let job = SchedJob {
            api_kind: "completions",
            req_id,
            parsed,
            constraint: None,
            sampling,
            sampling_ext,
            logprobs_top_k,
            echo_offset,
            target_model_idx,
            max_tokens_req,
            thinking_budget: 0,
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
            return json_response(
                StatusCode::SERVICE_UNAVAILABLE,
                json!({"error": "GPU scheduler unavailable"}),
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
                json_response(StatusCode::INTERNAL_SERVER_ERROR, json!({"error": e}))
            }
            Err(_) => {
                cancel_guard.disarm();
                json_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    json!({"error": "generation task aborted"}),
                )
            }
        }
    } else {
        let (done_tx, done_rx) = oneshot::channel::<Result<GenOutcome, String>>();
        let job = SchedJob {
            api_kind: "completions",
            req_id: req_id.clone(),
            parsed,
            constraint: None,
            sampling,
            sampling_ext,
            logprobs_top_k,
            echo_offset,
            target_model_idx,
            max_tokens_req,
            thinking_budget: 0,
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
            return json_response(
                StatusCode::SERVICE_UNAVAILABLE,
                json!({"error": "GPU scheduler unavailable"}),
            );
        }
        match done_rx.await {
            Ok(Ok(out)) => {
                cancel_guard.disarm();
                let final_text = if echo {
                    format!("{echo_text}{}", out.content)
                } else {
                    out.content
                };
                let lp_val = if logprobs_top_k.is_some() {
                    format_completion_logprobs(&out.logprobs)
                } else {
                    Value::Null
                };
                json_response(
                    StatusCode::OK,
                    json!({
                        "id": req_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_id,
                        "choices": [{
                            "text": final_text,
                            "index": 0,
                            "logprobs": lp_val,
                            "finish_reason": out.finish_reason
                        }],
                        "usage": {
                            "prompt_tokens": prompt_len,
                            "completion_tokens": out.completion_tokens,
                            "total_tokens": prompt_len + out.completion_tokens,
                            "prompt_tokens_details": {"cached_tokens": out.cached_tokens}
                        }
                    }),
                )
            }
            Ok(Err(e)) => {
                cancel_guard.disarm();
                json_response(StatusCode::INTERNAL_SERVER_ERROR, json!({"error": e}))
            }
            Err(_) => {
                cancel_guard.disarm();
                json_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    json!({"error": "generation task aborted"}),
                )
            }
        }
    }
}
