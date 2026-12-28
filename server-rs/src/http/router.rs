use bytes::Bytes;
use http_body_util::{BodyExt, Full, LengthLimitError, Limited};
use hyper::body::Incoming;
use hyper::header::CONTENT_LENGTH;
use hyper::{Method, Request, Response, StatusCode};
use serde_json::{json, Value};
use std::borrow::Cow;
use std::convert::Infallible;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use super::handlers_admin::{
    handle_anthropic_count_tokens, handle_delete_slot, handle_detokenize, handle_get_slots,
    handle_memory, handle_models, handle_tokenize,
};
use super::handlers_chat::{handle_anthropic_messages, handle_chat_completions, handle_responses};
use super::handlers_completions::handle_completions;
use super::BoxBody;
use crate::scheduler::AppState;

const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;

pub(super) fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub(super) fn unix_micros() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_micros())
        .unwrap_or(0)
}

pub(super) fn with_cors(
    builder: hyper::http::response::Builder,
) -> hyper::http::response::Builder {
    builder
        .header("Access-Control-Allow-Origin", "*")
        .header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        .header(
            "Access-Control-Allow-Headers",
            "Content-Type, Authorization, x-api-key, anthropic-version",
        )
}

pub(super) fn json_response(status: StatusCode, val: Value) -> Response<BoxBody> {
    let raw = serde_json::to_vec(&val).unwrap_or_else(|_| b"{}".to_vec());
    with_cors(Response::builder())
        .status(status)
        .header("Content-Type", "application/json")
        .header("Content-Length", raw.len())
        .body(Full::new(Bytes::from(raw)).boxed())
        .unwrap()
}

pub(super) fn anthropic_error_response(
    status: StatusCode,
    msg: impl Into<String>,
) -> Response<BoxBody> {
    let err_type = match status {
        StatusCode::BAD_REQUEST | StatusCode::PAYLOAD_TOO_LARGE => "invalid_request_error",
        StatusCode::NOT_FOUND => "not_found_error",
        StatusCode::SERVICE_UNAVAILABLE => "overloaded_error",
        _ => "api_error",
    };
    json_response(
        status,
        json!({
            "type": "error",
            "error": {
                "type": err_type,
                "message": msg.into()
            }
        }),
    )
}

pub(super) async fn read_json_body(
    req: Request<Incoming>,
    anthropic_errors: bool,
) -> Result<(Value, Bytes), Response<BoxBody>> {
    let mk_err = |status: StatusCode, msg: String| {
        if anthropic_errors {
            anthropic_error_response(status, msg)
        } else {
            json_response(status, json!({"error": msg}))
        }
    };
    if let Some(cl) = req
        .headers()
        .get(CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<usize>().ok())
    {
        if cl > MAX_BODY_BYTES {
            return Err(mk_err(
                StatusCode::PAYLOAD_TOO_LARGE,
                "Request body exceeds 64 MiB limit".to_string(),
            ));
        }
    }
    let body_bytes = match Limited::new(req.into_body(), MAX_BODY_BYTES)
        .collect()
        .await
    {
        Ok(collected) => collected.to_bytes(),
        Err(e) => {
            if e.is::<LengthLimitError>() {
                return Err(mk_err(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "Request body exceeds 64 MiB limit".to_string(),
                ));
            }
            return Err(mk_err(
                StatusCode::BAD_REQUEST,
                format!("Failed to read body: {e}"),
            ));
        }
    };
    let body: Value = if body_bytes.is_empty() {
        json!({})
    } else {
        match serde_json::from_slice::<Value>(&body_bytes) {
            Ok(v) if v.is_object() => v,
            Ok(_) => {
                return Err(mk_err(
                    StatusCode::BAD_REQUEST,
                    "Request body must be a JSON object".to_string(),
                ));
            }
            Err(e) => {
                return Err(mk_err(
                    StatusCode::BAD_REQUEST,
                    format!("Invalid JSON: {e}"),
                ));
            }
        }
    };
    Ok((body, body_bytes))
}

pub async fn handle_request(
    req: Request<Incoming>,
    state: Arc<AppState>,
) -> Result<Response<BoxBody>, Infallible> {
    let raw_path = req.uri().path();
    let path: Cow<'_, str> = if !raw_path.contains("//") {
        Cow::Borrowed(raw_path)
    } else {
        let mut s = String::with_capacity(raw_path.len());
        let mut prev_slash = false;
        for ch in raw_path.chars() {
            if ch == '/' {
                if !prev_slash {
                    s.push('/');
                }
                prev_slash = true;
            } else {
                s.push(ch);
                prev_slash = false;
            }
        }
        Cow::Owned(s)
    };
    let method = req.method().clone();

    let resp = match (method, path.as_ref()) {
        (Method::OPTIONS, _) => with_cors(Response::builder())
            .status(StatusCode::NO_CONTENT)
            .header("Content-Length", 0)
            .body(Full::new(Bytes::new()).boxed())
            .unwrap(),
        (Method::GET, "/health") => json_response(StatusCode::OK, json!({"status": "ok"})),
        (Method::GET, "/v1/models") => handle_models(state),
        (Method::GET, "/v1/memory") => handle_memory(state).await,
        (Method::GET, "/v1/slots") => handle_get_slots(state).await,
        (Method::DELETE, p) if p.starts_with("/v1/slots/") => {
            handle_delete_slot(p.trim_start_matches("/v1/slots/"), state).await
        }
        (Method::POST, "/v1/tokenize") => handle_tokenize(req, state).await,
        (Method::POST, "/v1/detokenize") => handle_detokenize(req, state).await,
        (Method::POST, "/v1/messages/count_tokens") => {
            handle_anthropic_count_tokens(req, state).await
        }
        (Method::POST, "/v1/messages") => handle_anthropic_messages(req, state).await,
        (Method::POST, "/v1/responses") => handle_responses(req, state).await,
        (Method::POST, "/v1/chat/completions") => handle_chat_completions(req, state).await,
        (Method::POST, "/v1/completions") => handle_completions(req, state).await,
        _ => json_response(
            StatusCode::NOT_FOUND,
            json!({"error": format!("Unknown path {path}")}),
        ),
    };
    Ok(resp)
}
