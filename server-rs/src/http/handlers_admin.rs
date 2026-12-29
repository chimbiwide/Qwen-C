use hyper::body::Incoming;
use hyper::{Request, Response, StatusCode};
use serde_json::{json, Value};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use tokio::sync::oneshot;

use super::router::{anthropic_error_response, json_response, read_json_body, unix_secs};
use super::sampling::prepare_chat_input;
use super::BoxBody;
use crate::anthropic::translate_count_tokens_request;
use crate::ffi::live_mem_info;
use crate::scheduler::{AppState, ClearSlotReq, SchedMsg, SlotsSnapshot};
use crate::tokenizer::VOCAB_SIZE;

pub(super) fn handle_models(state: Arc<AppState>) -> Response<BoxBody> {
    let active_idx = state.active_model_idx.load(Ordering::Acquire);
    let now = unix_secs();
    let data: Vec<Value> = state
        .models
        .iter()
        .enumerate()
        .map(|(i, m)| {
            json!({
                "id": m.id,
                "object": "model",
                "created": now,
                "owned_by": "qwen-c",
                "active": i == active_idx
            })
        })
        .collect();
    json_response(
        StatusCode::OK,
        json!({
            "object": "list",
            "data": data
        }),
    )
}

pub(super) async fn handle_memory(state: Arc<AppState>) -> Response<BoxBody> {
    // 100% lock-free: reads cudaMemGetInfo + /proc/self/status + EngineTelemetry atomics.
    let st_mem = state.clone();
    let payload = tokio::task::spawn_blocking(move || {
        let mut info = live_mem_info(
            st_mem.max_context,
            st_mem.use_mtp,
            st_mem.mtp_draft_steps,
            st_mem.vision_enabled,
            &st_mem.telemetry,
        );
        if info.vram_used_bytes == 0 {
            info.vram_used_bytes = st_mem.mem_snap.vram_used.load(Ordering::Relaxed) as usize;
        }
        if info.vram_total_bytes == 0 {
            info.vram_total_bytes = st_mem.mem_snap.vram_total.load(Ordering::Relaxed) as usize;
        }
        let mut val = serde_json::to_value(info).unwrap_or_else(|_| json!({}));
        if let Some(m) = val.as_object_mut() {
            m.insert(
                "active_model".to_string(),
                Value::String(st_mem.active_model_id().to_string()),
            );
            m.insert(
                "log_file".to_string(),
                match st_mem.file_log.path() {
                    Some(p) => Value::String(p.to_string()),
                    None => Value::Null,
                },
            );
        }
        val
    })
    .await
    .unwrap_or_else(|e| json!({"error": format!("memory query task failed: {e}")}));
    json_response(StatusCode::OK, payload)
}

pub(super) async fn handle_get_slots(state: Arc<AppState>) -> Response<BoxBody> {
    let (tx, rx) = oneshot::channel::<SlotsSnapshot>();
    if state.sched_tx.send(SchedMsg::GetSlots(tx)).is_err() {
        return json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            json!({"error": "GPU scheduler unavailable"}),
        );
    }
    match rx.await {
        Ok(snap) => json_response(
            StatusCode::OK,
            serde_json::to_value(snap).unwrap_or_else(|_| json!({})),
        ),
        Err(_) => json_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            json!({"error": "slots query aborted"}),
        ),
    }
}

pub(super) async fn handle_delete_slot(id_str: &str, state: Arc<AppState>) -> Response<BoxBody> {
    let slot_id = if id_str == "all" {
        None
    } else {
        match id_str.parse::<usize>() {
            Ok(n) => Some(n),
            Err(_) => {
                return json_response(
                    StatusCode::BAD_REQUEST,
                    json!({"error": format!("Invalid slot id: {id_str:?} (expected 0..N or 'all')")}),
                );
            }
        }
    };
    let (tx, rx) = oneshot::channel();
    if state
        .sched_tx
        .send(SchedMsg::ClearSlot(ClearSlotReq { slot_id, reply: tx }))
        .is_err()
    {
        return json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            json!({"error": "GPU scheduler unavailable"}),
        );
    }
    match rx.await {
        Ok(Ok(val)) => json_response(StatusCode::OK, val),
        Ok(Err((st, msg))) => json_response(st, json!({"error": msg})),
        Err(_) => json_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            json!({"error": "slot clear aborted"}),
        ),
    }
}

pub(super) async fn handle_tokenize(
    req: Request<Incoming>,
    state: Arc<AppState>,
) -> Response<BoxBody> {
    let (body, _) = match read_json_body(req, false).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let text = match body
        .get("text")
        .or_else(|| body.get("content"))
        .and_then(|v| v.as_str())
    {
        Some(s) => s.to_string(),
        None => {
            return json_response(
                StatusCode::BAD_REQUEST,
                json!({"error": "'text' (or 'content') string is required"}),
            );
        }
    };
    let allow_special = body
        .get("add_special_tokens")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let mut tokens = Vec::with_capacity(text.len() / 3 + 4);
    if let Err(e) = state
        .tokenizer
        .tokenize_segment(&text, allow_special, &mut tokens)
    {
        return json_response(StatusCode::BAD_REQUEST, json!({"error": e}));
    }
    let count = tokens.len();
    json_response(
        StatusCode::OK,
        json!({
            "tokens": tokens,
            "count": count
        }),
    )
}

pub(super) async fn handle_detokenize(
    req: Request<Incoming>,
    state: Arc<AppState>,
) -> Response<BoxBody> {
    let (body, _) = match read_json_body(req, false).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let arr = match body.get("tokens").and_then(|v| v.as_array()) {
        Some(a) => a,
        None => {
            return json_response(
                StatusCode::BAD_REQUEST,
                json!({"error": "'tokens' must be a list of integers"}),
            );
        }
    };
    let mut ids = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(n) = item.as_i64() else {
            return json_response(
                StatusCode::BAD_REQUEST,
                json!({"error": "Every entry in 'tokens' must be an integer"}),
            );
        };
        if n < 0 || (n as usize) >= VOCAB_SIZE {
            return json_response(
                StatusCode::BAD_REQUEST,
                json!({"error": format!("Token ID {n} out of range [0, {VOCAB_SIZE})")}),
            );
        }
        ids.push(n as i32);
    }
    let text = state.tokenizer.decode_tokens_lossy(&ids);
    json_response(StatusCode::OK, json!({"text": text}))
}

pub(super) async fn handle_anthropic_count_tokens(
    req: Request<Incoming>,
    state: Arc<AppState>,
) -> Response<BoxBody> {
    let (body, _) = match read_json_body(req, true).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let default_model = state.active_model_id().to_string();
    let oai_req = match translate_count_tokens_request(body, &default_model) {
        Ok(v) => v,
        Err(e) => return anthropic_error_response(StatusCode::BAD_REQUEST, e),
    };
    let st_tok = state.clone();
    match tokio::task::spawn_blocking(move || {
        prepare_chat_input(
            &st_tok.tokenizer,
            oai_req,
            st_tok.vision_enabled,
            st_tok.allowed_media_dir.as_deref(),
        )
    })
    .await
    {
        Ok(Ok(parsed)) => json_response(
            StatusCode::OK,
            json!({"input_tokens": parsed.prompt_tokens.len()}),
        ),
        Ok(Err(e)) => anthropic_error_response(StatusCode::BAD_REQUEST, e),
        Err(e) => anthropic_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("tokenizer task panic: {e}"),
        ),
    }
}
