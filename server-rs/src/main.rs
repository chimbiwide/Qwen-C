mod anthropic;
mod chat;
mod ffi;
mod grammar;
mod responses;
mod tokenizer;
mod tools;
mod vision;

use bytes::{BufMut, Bytes, BytesMut};
use http_body_util::{BodyExt, Full, LengthLimitError, Limited};
use hyper::body::{Frame, Incoming};
use hyper::header::CONTENT_LENGTH;
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::{TokioIo, TokioTimer};
use serde_json::{json, Value};
use std::borrow::Cow;
use std::collections::VecDeque;
use std::convert::Infallible;
use std::env;
use std::ffi::c_int;
use std::fmt::Write as _;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::ptr;
use std::sync::atomic::{AtomicI32, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot, Semaphore};

use crate::anthropic::{
    build_anthropic_response, translate_anthropic_request, translate_count_tokens_request,
    AnthropicSseTranslator,
};
use crate::chat::{
    encode_chat_tokens_with_sys_prefix, extract_image_parts_in_order, normalize_messages,
    normalize_thinking_controls,
};
use crate::ffi::{
    live_mem_info, read_host_rss_bytes, CachedImageSpan, EngineErr, EngineTelemetry, MemInfo,
    PreppedImage, QwBatchStepItem, QwSampling, QwSpecStats, QwTokenLogprobs, QwenEngine,
    RadixStats, SamplingExt, SlotDetail, QW_KV_BF16, QW_KV_INT8, QW_MAX_BATCH, QW_MAX_LOGIT_BIAS,
    QW_MAX_SLOTS, QW_MAX_TOP_LOGPROBS, STOP_AND_THINK_END_IDS, STOP_TOKEN_IDS,
};
use crate::grammar::{shared_vocab_index, ConstrainedDecoder};
use crate::responses::{
    build_responses_json, translate_responses_request, ResponsesSseTranslator,
};
use crate::tokenizer::{
    Qwen4Tokenizer, Utf8StreamDecoder, FIM_MIDDLE_ID, FIM_PREFIX_ID, FIM_SUFFIX_ID, IMAGE_TOKEN_ID,
    THINK_END_ID, THINK_START_ID, TOOL_CALL_CLOSE_ID, TOOL_CALL_OPEN_ID, VOCAB_SIZE,
};
use crate::tools::{ParsedToolCall, StreamingToolCallParser, ToolCallDelta};
use crate::vision::{load_image_bytes, preprocess_images_parallel, VISION_MAX_IMAGES_PER_REQ};

type BoxBody = http_body_util::combinators::BoxBody<Bytes, Infallible>;

const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;
const MAX_CONCURRENT_CONNS: usize = 64;
const SSE_SLAB_BYTES: usize = 8192;
/// Chunk size when interleaving a long prefill alongside active decoding streams.
const BATCH_PREFILL_CHUNK_INTERLEAVED: usize = 512;
/// Chunk size when no active request is decoding yet in batched mode.
const BATCH_PREFILL_CHUNK_SOLO: usize = 1024;
/// Short-prompt fast-admission threshold: prompts <= this prefill immediately before stepping B=2..4.
const BATCH_SHORT_PREFILL_FAST_ADMIT: usize = 256;

/// Drop guard that immediately signals mid-prefill / mid-stream cancellation when Hyper drops an
/// aborted request future or streaming response body on client TCP disconnect.
struct CancelDropGuard {
    flag: Arc<AtomicI32>,
    armed: bool,
}

impl CancelDropGuard {
    fn new(flag: Arc<AtomicI32>) -> Self {
        Self { flag, armed: true }
    }

    #[inline]
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for CancelDropGuard {
    fn drop(&mut self) {
        if self.armed {
            self.flag.store(1, Ordering::Release);
        }
    }
}

struct ChannelBody {
    rx: mpsc::UnboundedReceiver<Bytes>,
    cancel: CancelDropGuard,
}

impl hyper::body::Body for ChannelBody {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        match self.rx.poll_recv(cx) {
            Poll::Ready(Some(b)) => Poll::Ready(Some(Ok(Frame::data(b)))),
            Poll::Ready(None) => {
                self.cancel.disarm();
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

/// Fast byte-exact JSON string encoder directly into `BytesMut` (100% parity with `serde_json::to_writer`).
#[inline]
fn write_json_str_bytes(buf: &mut BytesMut, s: &str) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    buf.put_u8(b'"');
    let bytes = s.as_bytes();
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if b >= 0x20 && b != b'"' && b != b'\\' {
            continue;
        }
        if i > start {
            buf.extend_from_slice(&bytes[start..i]);
        }
        match b {
            b'"' => buf.extend_from_slice(b"\\\""),
            b'\\' => buf.extend_from_slice(b"\\\\"),
            0x08 => buf.extend_from_slice(b"\\b"),
            0x0C => buf.extend_from_slice(b"\\f"),
            b'\n' => buf.extend_from_slice(b"\\n"),
            b'\r' => buf.extend_from_slice(b"\\r"),
            b'\t' => buf.extend_from_slice(b"\\t"),
            c => {
                buf.extend_from_slice(&[
                    b'\\',
                    b'u',
                    b'0',
                    b'0',
                    HEX[(c >> 4) as usize],
                    HEX[(c & 0x0F) as usize],
                ]);
            }
        }
        start = i + 1;
    }
    if start < bytes.len() {
        buf.extend_from_slice(&bytes[start..]);
    }
    buf.put_u8(b'"');
}

/// Fast zero-alloc unsigned decimal formatter directly into `BytesMut`.
#[inline]
fn write_usize_bytes(buf: &mut BytesMut, mut n: usize) {
    let mut tmp = [0u8; 20];
    let mut i = tmp.len();
    loop {
        i -= 1;
        tmp[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    buf.extend_from_slice(&tmp[i..]);
}

/// Zero-Value-allocation SSE chunk formatter backed by a reusable `BytesMut` slab.
/// Pre-encodes the invariant request header once per stream and writes per-token JSON deltas directly.
struct SseFrameBuilder {
    buf: BytesMut,
    /// `data: {"id":"...","object":"chat.completion.chunk","created":123,"model":"...","choices":[`
    base_head: Vec<u8>,
    /// `base_head` + `{"index":0,"delta":{`
    chunk_head: Vec<u8>,
}

impl SseFrameBuilder {
    fn new(req_id: &str, created: u64, model_id: &str) -> Self {
        use std::io::Write as _;
        let mut base_head = Vec::with_capacity(160);
        base_head.extend_from_slice(b"data: {\"id\":");
        serde_json::to_writer(&mut base_head, req_id).unwrap();
        let _ = write!(
            base_head,
            ",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":"
        );
        serde_json::to_writer(&mut base_head, model_id).unwrap();
        base_head.extend_from_slice(b",\"choices\":[");

        let mut chunk_head = Vec::with_capacity(base_head.len() + 24);
        chunk_head.extend_from_slice(&base_head);
        chunk_head.extend_from_slice(b"{\"index\":0,\"delta\":{");

        Self {
            buf: BytesMut::with_capacity(SSE_SLAB_BYTES),
            base_head,
            chunk_head,
        }
    }

    #[inline]
    fn ensure_cap(&mut self, needed: usize) {
        if self.buf.capacity() - self.buf.len() < needed {
            self.buf.reserve(needed.max(SSE_SLAB_BYTES));
        }
    }

    #[inline]
    fn encode_text_delta(&mut self, field_prefix: &[u8], text: &str) -> Bytes {
        self.ensure_cap(self.chunk_head.len() + field_prefix.len() + text.len() * 6 + 48);
        self.buf.extend_from_slice(&self.chunk_head);
        self.buf.extend_from_slice(field_prefix);
        write_json_str_bytes(&mut self.buf, text);
        self.buf
            .extend_from_slice(b"},\"finish_reason\":null}]}\n\n");
        self.buf.split().freeze()
    }

    #[inline]
    fn encode_content(&mut self, text: &str) -> Bytes {
        self.encode_text_delta(b"\"content\":", text)
    }

    #[inline]
    fn encode_reasoning(&mut self, text: &str) -> Bytes {
        self.encode_text_delta(b"\"reasoning_content\":", text)
    }

    /// OpenAI streaming tool-call initial chunk (`index`, `id`, `type:"function"`, `function:{name, arguments:""}`).
    fn encode_tool_call_start(&mut self, index: usize, id: &str, name: &str) -> Bytes {
        self.ensure_cap(self.chunk_head.len() + id.len() * 6 + name.len() * 6 + 128);
        self.buf.extend_from_slice(&self.chunk_head);
        self.buf.extend_from_slice(b"\"tool_calls\":[{\"index\":");
        write_usize_bytes(&mut self.buf, index);
        self.buf.extend_from_slice(b",\"id\":");
        write_json_str_bytes(&mut self.buf, id);
        self.buf
            .extend_from_slice(b",\"type\":\"function\",\"function\":{\"name\":");
        write_json_str_bytes(&mut self.buf, name);
        self.buf
            .extend_from_slice(b",\"arguments\":\"\"}}]},\"finish_reason\":null}]}\n\n");
        self.buf.split().freeze()
    }

    /// OpenAI streaming tool-call incremental argument delta (`index`, `function:{arguments}`).
    fn encode_tool_call_args(&mut self, index: usize, arguments_delta: &str) -> Bytes {
        self.ensure_cap(self.chunk_head.len() + arguments_delta.len() * 6 + 96);
        self.buf.extend_from_slice(&self.chunk_head);
        self.buf.extend_from_slice(b"\"tool_calls\":[{\"index\":");
        write_usize_bytes(&mut self.buf, index);
        self.buf
            .extend_from_slice(b",\"function\":{\"arguments\":");
        write_json_str_bytes(&mut self.buf, arguments_delta);
        self.buf
            .extend_from_slice(b"}}]},\"finish_reason\":null}]}\n\n");
        self.buf.split().freeze()
    }

    #[cfg(test)]
    fn encode_tool_call(
        &mut self,
        index: usize,
        id: &str,
        name: &str,
        arguments_json: &str,
    ) -> Bytes {
        self.ensure_cap(
            self.chunk_head.len() + id.len() * 6 + name.len() * 6 + arguments_json.len() * 6 + 128,
        );
        self.buf.extend_from_slice(&self.chunk_head);
        self.buf.extend_from_slice(b"\"tool_calls\":[{\"index\":");
        write_usize_bytes(&mut self.buf, index);
        self.buf.extend_from_slice(b",\"id\":");
        write_json_str_bytes(&mut self.buf, id);
        self.buf
            .extend_from_slice(b",\"type\":\"function\",\"function\":{\"name\":");
        write_json_str_bytes(&mut self.buf, name);
        self.buf.extend_from_slice(b",\"arguments\":");
        write_json_str_bytes(&mut self.buf, arguments_json);
        self.buf
            .extend_from_slice(b"}}]},\"finish_reason\":null}]}\n\n");
        self.buf.split().freeze()
    }

    fn encode_finish(&mut self, finish_reason: &str) -> Bytes {
        self.ensure_cap(self.chunk_head.len() + finish_reason.len() * 6 + 32);
        self.buf.extend_from_slice(&self.chunk_head);
        self.buf.extend_from_slice(b"},\"finish_reason\":");
        write_json_str_bytes(&mut self.buf, finish_reason);
        self.buf.extend_from_slice(b"}]}\n\n");
        self.buf.split().freeze()
    }

    fn encode_usage(
        &mut self,
        prompt_tokens: usize,
        completion_tokens: usize,
        cached_tokens: usize,
    ) -> Bytes {
        self.ensure_cap(self.base_head.len() + 192);
        self.buf.extend_from_slice(&self.base_head);
        let total_tokens = prompt_tokens + completion_tokens;
        self.buf
            .extend_from_slice(b"],\"usage\":{\"prompt_tokens\":");
        write_usize_bytes(&mut self.buf, prompt_tokens);
        self.buf.extend_from_slice(b",\"completion_tokens\":");
        write_usize_bytes(&mut self.buf, completion_tokens);
        self.buf.extend_from_slice(b",\"total_tokens\":");
        write_usize_bytes(&mut self.buf, total_tokens);
        self.buf
            .extend_from_slice(b",\"prompt_tokens_details\":{\"cached_tokens\":");
        write_usize_bytes(&mut self.buf, cached_tokens);
        self.buf.extend_from_slice(b"}}}\n\n");
        self.buf.split().freeze()
    }
}

#[derive(Debug, Clone)]
struct TokenLogprobRecord {
    token: String,
    bytes: Vec<u8>,
    logprob: f32,
    top_logprobs: Vec<(String, Vec<u8>, f32)>,
    text_offset: usize,
}

fn build_token_logprob_record(
    tok: &Qwen4Tokenizer,
    lp: &QwTokenLogprobs,
    text_offset: usize,
) -> TokenLogprobRecord {
    let raw = tok.decode_token_bytes(lp.token_id);
    let token = String::from_utf8_lossy(raw).into_owned();
    let bytes = raw.to_vec();
    let n_top = (lp.n_top.max(0) as usize).min(QW_MAX_TOP_LOGPROBS);
    let mut tops = Vec::with_capacity(n_top);
    for k in 0..n_top {
        let e = lp.top[k];
        let eraw = tok.decode_token_bytes(e.token_id);
        tops.push((
            String::from_utf8_lossy(eraw).into_owned(),
            eraw.to_vec(),
            e.logprob,
        ));
    }
    TokenLogprobRecord {
        token,
        bytes,
        logprob: lp.logprob,
        top_logprobs: tops,
        text_offset,
    }
}

fn format_chat_logprob_entry(rec: &TokenLogprobRecord) -> Value {
    let tops: Vec<Value> = rec
        .top_logprobs
        .iter()
        .map(|(t, b, lp)| {
            json!({
                "token": t,
                "logprob": lp,
                "bytes": b,
            })
        })
        .collect();
    json!({
        "token": rec.token,
        "logprob": rec.logprob,
        "bytes": rec.bytes,
        "top_logprobs": tops,
    })
}

fn format_completion_logprobs(records: &[TokenLogprobRecord]) -> Value {
    let mut tokens = Vec::with_capacity(records.len());
    let mut token_logprobs = Vec::with_capacity(records.len());
    let mut top_logprobs = Vec::with_capacity(records.len());
    let mut text_offset = Vec::with_capacity(records.len());
    for rec in records {
        tokens.push(Value::String(rec.token.clone()));
        token_logprobs.push(json!(rec.logprob));
        let mut m = serde_json::Map::new();
        if rec.top_logprobs.is_empty() {
            m.insert(rec.token.clone(), json!(rec.logprob));
        } else {
            for (t, _, lp) in &rec.top_logprobs {
                m.insert(t.clone(), json!(lp));
            }
        }
        top_logprobs.push(Value::Object(m));
        text_offset.push(json!(rec.text_offset));
    }
    json!({
        "tokens": tokens,
        "token_logprobs": token_logprobs,
        "top_logprobs": top_logprobs,
        "text_offset": text_offset,
    })
}

enum StreamProtocol {
    OpenAiChat {
        frames: SseFrameBuilder,
        req_id: String,
        created: u64,
        model_id: String,
        include_usage: bool,
    },
    OpenAiCompletions {
        req_id: String,
        created: u64,
        model_id: String,
        include_usage: bool,
        echo_prefix: Option<String>,
        started: bool,
    },
    Anthropic {
        translator: AnthropicSseTranslator,
        msg_id: String,
        model_id: String,
        started: bool,
    },
    Responses {
        translator: ResponsesSseTranslator,
        started: bool,
    },
}

struct SseStreamSink {
    tx: mpsc::UnboundedSender<Bytes>,
    proto: StreamProtocol,
}

impl SseStreamSink {
    fn new(
        tx: mpsc::UnboundedSender<Bytes>,
        req_id: &str,
        created: u64,
        model_id: &str,
        include_usage: bool,
    ) -> Self {
        Self {
            tx,
            proto: StreamProtocol::OpenAiChat {
                frames: SseFrameBuilder::new(req_id, created, model_id),
                req_id: req_id.to_string(),
                created,
                model_id: model_id.to_string(),
                include_usage,
            },
        }
    }

    fn new_completions(
        tx: mpsc::UnboundedSender<Bytes>,
        req_id: String,
        created: u64,
        model_id: String,
        include_usage: bool,
        echo_prefix: Option<String>,
    ) -> Self {
        Self {
            tx,
            proto: StreamProtocol::OpenAiCompletions {
                req_id,
                created,
                model_id,
                include_usage,
                echo_prefix,
                started: false,
            },
        }
    }

    fn new_anthropic(tx: mpsc::UnboundedSender<Bytes>, msg_id: String, model_id: String) -> Self {
        Self {
            tx,
            proto: StreamProtocol::Anthropic {
                translator: AnthropicSseTranslator::new(),
                msg_id,
                model_id,
                started: false,
            },
        }
    }

    fn new_responses(
        tx: mpsc::UnboundedSender<Bytes>,
        resp_id: String,
        created: u64,
        model_id: String,
    ) -> Self {
        Self {
            tx,
            proto: StreamProtocol::Responses {
                translator: ResponsesSseTranslator::new(resp_id, created, model_id),
                started: false,
            },
        }
    }

    /// Non-blocking send so one slow SSE client can never stall other concurrent batch streams.
    #[inline]
    fn send_bytes(&self, chunk: Bytes, disconnected: &mut bool) {
        if self.tx.send(chunk).is_err() {
            *disconnected = true;
        }
    }

    fn send_start(&mut self, prompt_tokens: usize, cached_tokens: usize, disconnected: &mut bool) {
        if *disconnected {
            return;
        }
        match &mut self.proto {
            StreamProtocol::OpenAiChat { .. } => {}
            StreamProtocol::OpenAiCompletions {
                req_id,
                created,
                model_id,
                echo_prefix,
                started,
                ..
            } => {
                if !*started {
                    *started = true;
                    if let Some(ref p) = echo_prefix {
                        if !p.is_empty() {
                            let payload = json!({
                                "id": req_id,
                                "object": "text_completion",
                                "created": *created,
                                "model": model_id,
                                "choices": [{
                                    "text": p,
                                    "index": 0,
                                    "logprobs": null,
                                    "finish_reason": null
                                }]
                            });
                            let frame = format!("data: {payload}\n\n");
                            self.send_bytes(Bytes::from(frame), disconnected);
                        }
                    }
                }
            }
            StreamProtocol::Anthropic {
                translator,
                msg_id,
                model_id,
                started,
            } => {
                if !*started {
                    *started = true;
                    let s = translator.emit_message_start(
                        msg_id,
                        model_id,
                        prompt_tokens,
                        cached_tokens,
                    );
                    if !s.is_empty() {
                        self.send_bytes(Bytes::from(s), disconnected);
                    }
                }
            }
            StreamProtocol::Responses {
                translator,
                started,
            } => {
                if !*started {
                    *started = true;
                    let s = translator.emit_created();
                    if !s.is_empty() {
                        self.send_bytes(Bytes::from(s), disconnected);
                    }
                }
            }
        }
    }

    #[inline]
    fn send_content(
        &mut self,
        text: &str,
        lp: Option<&TokenLogprobRecord>,
        disconnected: &mut bool,
    ) {
        if text.is_empty() || *disconnected {
            return;
        }
        match &mut self.proto {
            StreamProtocol::OpenAiChat {
                frames,
                req_id,
                created,
                model_id,
                ..
            } => {
                if let Some(rec) = lp {
                    let payload = json!({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": *created,
                        "model": model_id,
                        "choices": [{
                            "index": 0,
                            "delta": {"content": text},
                            "logprobs": {"content": [format_chat_logprob_entry(rec)]},
                            "finish_reason": null
                        }]
                    });
                    let frame = format!("data: {payload}\n\n");
                    self.send_bytes(Bytes::from(frame), disconnected);
                } else {
                    let b = frames.encode_content(text);
                    self.send_bytes(b, disconnected);
                }
            }
            StreamProtocol::OpenAiCompletions {
                req_id,
                created,
                model_id,
                ..
            } => {
                let lp_val = lp
                    .map(|r| format_completion_logprobs(std::slice::from_ref(r)))
                    .unwrap_or(Value::Null);
                let payload = json!({
                    "id": req_id,
                    "object": "text_completion",
                    "created": *created,
                    "model": model_id,
                    "choices": [{
                        "text": text,
                        "index": 0,
                        "logprobs": lp_val,
                        "finish_reason": null
                    }]
                });
                let frame = format!("data: {payload}\n\n");
                self.send_bytes(Bytes::from(frame), disconnected);
            }
            StreamProtocol::Anthropic { translator, .. } => {
                let s = translator.push_text(text);
                if !s.is_empty() {
                    self.send_bytes(Bytes::from(s), disconnected);
                }
            }
            StreamProtocol::Responses { translator, .. } => {
                let s = translator.push_text(text);
                if !s.is_empty() {
                    self.send_bytes(Bytes::from(s), disconnected);
                }
            }
        }
    }

    #[inline]
    fn send_reasoning(&mut self, text: &str, disconnected: &mut bool) {
        if text.is_empty() || *disconnected {
            return;
        }
        match &mut self.proto {
            StreamProtocol::OpenAiChat { frames, .. } => {
                let b = frames.encode_reasoning(text);
                self.send_bytes(b, disconnected);
            }
            StreamProtocol::OpenAiCompletions { .. } => {}
            StreamProtocol::Anthropic { translator, .. } => {
                let s = translator.push_thinking(text);
                if !s.is_empty() {
                    self.send_bytes(Bytes::from(s), disconnected);
                }
            }
            StreamProtocol::Responses { translator, .. } => {
                let s = translator.push_reasoning(text);
                if !s.is_empty() {
                    self.send_bytes(Bytes::from(s), disconnected);
                }
            }
        }
    }

    fn send_tool_deltas(&mut self, deltas: &[ToolCallDelta], disconnected: &mut bool) {
        for d in deltas {
            if *disconnected {
                break;
            }
            match &mut self.proto {
                StreamProtocol::OpenAiChat { frames, .. } => match d {
                    ToolCallDelta::Start { index, id, name } => {
                        let b = frames.encode_tool_call_start(*index, id, name);
                        self.send_bytes(b, disconnected);
                    }
                    ToolCallDelta::Arguments { index, arguments } => {
                        if !arguments.is_empty() {
                            let b = frames.encode_tool_call_args(*index, arguments);
                            self.send_bytes(b, disconnected);
                        }
                    }
                },
                StreamProtocol::OpenAiCompletions { .. } => {}
                StreamProtocol::Anthropic { translator, .. } => {
                    let s = translator.push_tool_delta(d);
                    if !s.is_empty() {
                        self.send_bytes(Bytes::from(s), disconnected);
                    }
                }
                StreamProtocol::Responses { translator, .. } => {
                    let s = translator.push_tool_delta(d);
                    if !s.is_empty() {
                        self.send_bytes(Bytes::from(s), disconnected);
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn send_final(
        &mut self,
        finish_reason: &str,
        stop_sequence: Option<&str>,
        prompt_tokens: usize,
        completion_tokens: usize,
        cached_tokens: usize,
        reasoning_tokens: usize,
        disconnected: &mut bool,
    ) {
        if *disconnected {
            return;
        }
        match &mut self.proto {
            StreamProtocol::OpenAiChat {
                frames,
                include_usage,
                ..
            } => {
                let b = frames.encode_finish(finish_reason);
                if self.tx.send(b).is_err() {
                    *disconnected = true;
                }
                if *include_usage && !*disconnected {
                    let b = frames.encode_usage(prompt_tokens, completion_tokens, cached_tokens);
                    if self.tx.send(b).is_err() {
                        *disconnected = true;
                    }
                }
                if !*disconnected {
                    let _ = self.tx.send(Bytes::from_static(b"data: [DONE]\n\n"));
                }
            }
            StreamProtocol::OpenAiCompletions {
                req_id,
                created,
                model_id,
                include_usage,
                ..
            } => {
                let payload = json!({
                    "id": req_id,
                    "object": "text_completion",
                    "created": *created,
                    "model": model_id,
                    "choices": [{
                        "text": "",
                        "index": 0,
                        "logprobs": null,
                        "finish_reason": finish_reason
                    }]
                });
                let frame = format!("data: {payload}\n\n");
                if self.tx.send(Bytes::from(frame)).is_err() {
                    *disconnected = true;
                }
                if *include_usage && !*disconnected {
                    let usage_payload = json!({
                        "id": req_id,
                        "object": "text_completion",
                        "created": *created,
                        "model": model_id,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens,
                            "prompt_tokens_details": {"cached_tokens": cached_tokens}
                        }
                    });
                    let uframe = format!("data: {usage_payload}\n\n");
                    if self.tx.send(Bytes::from(uframe)).is_err() {
                        *disconnected = true;
                    }
                }
                if !*disconnected {
                    let _ = self.tx.send(Bytes::from_static(b"data: [DONE]\n\n"));
                }
            }
            StreamProtocol::Anthropic { translator, .. } => {
                let s = translator.finish(finish_reason, stop_sequence, completion_tokens);
                if !s.is_empty() {
                    self.send_bytes(Bytes::from(s), disconnected);
                }
            }
            StreamProtocol::Responses { translator, .. } => {
                let s = translator.finish(
                    finish_reason,
                    prompt_tokens,
                    completion_tokens,
                    cached_tokens,
                    reasoning_tokens,
                );
                if !s.is_empty() {
                    self.send_bytes(Bytes::from(s), disconnected);
                }
            }
        }
    }
}

struct StopStringFilter {
    stops: Vec<String>,
    hold_bytes: usize,
    pending: String,
    hit: bool,
    matched: Option<String>,
}

impl StopStringFilter {
    fn new(stops: Vec<String>) -> Self {
        let stops: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        let max_len = stops.iter().map(|s| s.len()).max().unwrap_or(0);
        Self {
            stops,
            hold_bytes: max_len.saturating_sub(1),
            pending: String::new(),
            hit: false,
            matched: None,
        }
    }

    #[inline]
    fn is_passthrough(&self) -> bool {
        self.stops.is_empty()
    }

    fn push_into(&mut self, text: &str, out: &mut String) {
        if self.hit || text.is_empty() {
            return;
        }
        if self.stops.is_empty() {
            out.push_str(text);
            return;
        }
        self.pending.push_str(text);
        if let Some((best, stop_idx)) = self.find_earliest() {
            self.hit = true;
            self.matched = Some(self.stops[stop_idx].clone());
            out.push_str(&self.pending[..best]);
            self.pending.clear();
            return;
        }
        if self.hold_bytes == 0 {
            out.push_str(&self.pending);
            self.pending.clear();
            return;
        }
        if self.pending.len() > self.hold_bytes {
            let mut cut = self.pending.len() - self.hold_bytes;
            while cut > 0 && !self.pending.is_char_boundary(cut) {
                cut -= 1;
            }
            if cut > 0 {
                out.push_str(&self.pending[..cut]);
                self.pending.drain(..cut);
            }
        }
    }

    fn flush_into(&mut self, out: &mut String) {
        if self.hit || self.pending.is_empty() {
            self.pending.clear();
            return;
        }
        if let Some((best, stop_idx)) = self.find_earliest() {
            self.hit = true;
            self.matched = Some(self.stops[stop_idx].clone());
            out.push_str(&self.pending[..best]);
        } else {
            out.push_str(&self.pending);
        }
        self.pending.clear();
    }

    fn find_earliest(&self) -> Option<(usize, usize)> {
        let mut best: Option<(usize, usize)> = None;
        for (si, s) in self.stops.iter().enumerate() {
            if let Some(idx) = self.pending.find(s.as_str()) {
                best = Some(match best {
                    Some((b, _)) if idx < b => (idx, si),
                    Some(prev) => prev,
                    None => (idx, si),
                });
            }
        }
        best
    }
}

const LOOP_GUARD_MIN_TOKENS: usize = 256;
const LOOP_GUARD_MIN_REPEATS: usize = 6;
const LOOP_GUARD_MAX_PERIOD: usize = 512;
const LOOP_GUARD_CHECK_STRIDE: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LoopHit {
    period: usize,
    repeats: usize,
}

/// Conservative exact-cycle token-ID loop breaker (zero false positives on normal coding/tool output).
/// Triggers only when a repeating token cycle of period `P in 1..=512` repeats at least 6 consecutive
/// times AND spans at least 256 consecutive repeated tokens at the tail of generation.
struct RepetitionLoopGuard {
    enabled: bool,
    tokens: Vec<i32>,
    hit: Option<LoopHit>,
}

impl RepetitionLoopGuard {
    fn new(enabled: bool, cap_hint: usize) -> Self {
        Self {
            enabled,
            tokens: if enabled {
                Vec::with_capacity(cap_hint.min(256))
            } else {
                Vec::new()
            },
            hit: None,
        }
    }

    #[inline]
    fn triggered(&self) -> bool {
        self.hit.is_some()
    }

    #[inline]
    fn push(&mut self, tok_id: i32) -> Option<LoopHit> {
        if !self.enabled || self.hit.is_some() {
            return self.hit;
        }
        self.tokens.push(tok_id);
        let n = self.tokens.len();
        if n >= LOOP_GUARD_MIN_TOKENS && (n & (LOOP_GUARD_CHECK_STRIDE - 1)) == 0 {
            self.hit = detect_tail_cycle(&self.tokens);
        }
        self.hit
    }
}

fn detect_tail_cycle(toks: &[i32]) -> Option<LoopHit> {
    let n = toks.len();
    if n < LOOP_GUARD_MIN_TOKENS {
        return None;
    }
    let last = toks[n - 1];
    let prev = toks[n - 2];
    let max_p = LOOP_GUARD_MAX_PERIOD.min(n / LOOP_GUARD_MIN_REPEATS);
    for p in 1..=max_p {
        if toks[n - 1 - p] != last {
            continue;
        }
        if p > 1 && toks[n - 2 - p] != prev {
            continue;
        }
        let need_matches = LOOP_GUARD_MIN_TOKENS
            .saturating_sub(p)
            .max((LOOP_GUARD_MIN_REPEATS - 1) * p);
        let avail = n - p;
        if avail < need_matches {
            continue;
        }
        let mut matched = 0usize;
        let mut idx = n - 1;
        while matched < avail && toks[idx] == toks[idx - p] {
            matched += 1;
            if idx == p {
                break;
            }
            idx -= 1;
        }
        if matched >= need_matches {
            let repeats = 1 + matched / p;
            return Some(LoopHit { period: p, repeats });
        }
    }
    None
}

struct LiveMemSnapshot {
    vram_used: AtomicU64,
    vram_total: AtomicU64,
    pos: AtomicU64,
    n_snapshots: AtomicU64,
}

impl LiveMemSnapshot {
    fn new(vram_used: usize, vram_total: usize) -> Self {
        Self {
            vram_used: AtomicU64::new(vram_used as u64),
            vram_total: AtomicU64::new(vram_total as u64),
            pos: AtomicU64::new(0),
            n_snapshots: AtomicU64::new(0),
        }
    }

    fn update_from_engine(&self, eng: &QwenEngine, tel: &EngineTelemetry) -> Option<MemInfo> {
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

#[derive(Debug, Clone)]
struct ModelSpec {
    id: String,
    weights_dir: String,
}

#[derive(Debug, Clone)]
struct EngineOpenConfig {
    max_context: i32,
    kv_code: c_int,
    use_mtp: bool,
    mtp_draft_steps: i32,
    mtp_override: Option<(i32, f32)>,
    mtp_shortlist: Option<i32>,
    prompt_lookup: Option<bool>,
    enable_vision: bool,
    slot_ram_budget: Option<usize>,
}

#[derive(Debug, Clone, serde::Serialize)]
struct SlotsSnapshot {
    active_model: String,
    active_slot: usize,
    n_slots: usize,
    slot_ram_used_bytes: usize,
    slot_ram_budget_bytes: usize,
    slots: Vec<SlotDetail>,
    radix: RadixStats,
}

struct ClearSlotReq {
    slot_id: Option<usize>, // None => clear all slots + radix cache
    reply: oneshot::Sender<Result<Value, (StatusCode, String)>>,
}

struct SchedJob {
    parsed: ParsedChatInput,
    constraint: Option<ConstrainedDecoder>,
    sampling: QwSampling,
    sampling_ext: SamplingExt,
    logprobs_top_k: Option<i32>,
    echo_offset: usize,
    target_model_idx: Option<usize>,
    max_tokens_req: usize,
    thinking_budget: usize,
    stop_strs: Vec<String>,
    stream_sink: Option<SseStreamSink>,
    ready_tx: Option<oneshot::Sender<Result<(), String>>>,
    done_tx: Option<oneshot::Sender<Result<GenOutcome, String>>>,
    cancel_flag: Arc<AtomicI32>,
    req_start: Instant,
    prep_s: f64,
    enqueue_time: Instant,
}

enum SchedMsg {
    Job(Box<SchedJob>),
    GetSlots(oneshot::Sender<SlotsSnapshot>),
    ClearSlot(ClearSlotReq),
    Shutdown,
}

struct AppState {
    sched_tx: mpsc::UnboundedSender<SchedMsg>,
    telemetry: EngineTelemetry,
    mem_snap: LiveMemSnapshot,
    tokenizer: Qwen4Tokenizer,
    nl_token_id: Option<i32>,
    models: Vec<ModelSpec>,
    active_model_idx: AtomicUsize,
    engine_cfg: EngineOpenConfig,
    allowed_media_dir: Option<String>,
    max_context: i32,
    max_batch: usize,
    max_thinking_tokens: usize,
    use_mtp: bool,
    mtp_draft_steps: i32,
    vision_enabled: bool,
    loop_guard: bool,
    log_turns: bool,
    turn_counter: AtomicU64,
    rng_counter: AtomicU64,
}

impl AppState {
    fn active_model_id(&self) -> &str {
        let idx = self
            .active_model_idx
            .load(Ordering::Acquire)
            .min(self.models.len().saturating_sub(1));
        self.models
            .get(idx)
            .map(|m| m.id.as_str())
            .unwrap_or("qwen4-35b-a3b")
    }

    fn resolve_target_model_idx(&self, req_model: Option<&str>) -> Option<usize> {
        let req = req_model?.trim();
        if req.is_empty() {
            return None;
        }
        if let Some(pos) = self.models.iter().position(|m| m.id.eq_ignore_ascii_case(req)) {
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

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn unix_micros() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_micros())
        .unwrap_or(0)
}

fn next_random_seed(counter: &AtomicU64) -> u64 {
    let mut z = (unix_micros() as u64)
        ^ counter
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    let out = z ^ (z >> 31);
    if out == 0 {
        1
    } else {
        out
    }
}

fn next_call_id(counter: &AtomicU64) -> String {
    let a = next_random_seed(counter);
    let b = next_random_seed(counter);
    format!("call_{a:016x}{:08x}", b & 0xFFFF_FFFF)
}

fn with_cors(builder: hyper::http::response::Builder) -> hyper::http::response::Builder {
    builder
        .header("Access-Control-Allow-Origin", "*")
        .header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        .header(
            "Access-Control-Allow-Headers",
            "Content-Type, Authorization, x-api-key, anthropic-version",
        )
}

fn json_response(status: StatusCode, val: Value) -> Response<BoxBody> {
    let raw = serde_json::to_vec(&val).unwrap_or_else(|_| b"{}".to_vec());
    with_cors(Response::builder())
        .status(status)
        .header("Content-Type", "application/json")
        .header("Content-Length", raw.len())
        .body(Full::new(Bytes::from(raw)).boxed())
        .unwrap()
}

fn anthropic_error_response(status: StatusCode, msg: impl Into<String>) -> Response<BoxBody> {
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

#[derive(Debug, Clone, Copy, PartialEq)]
enum OptField<T> {
    Missing,
    Null,
    Value(T),
}

#[derive(Debug, Clone)]
struct RawSampling {
    temperature: OptField<f32>,
    top_p: OptField<f32>,
    top_k: OptField<i32>,
    min_p: OptField<f32>,
    presence_penalty: OptField<f32>,
    frequency_penalty: f32,
    repetition_penalty: f32,
    bias_ids: Vec<i32>,
    bias_vals: Vec<f32>,
    seed: u64,
}

impl RawSampling {
    /// Resolves omitted sampling parameters using official Qwen4-35B-A3B mode-aware defaults:
    /// - Non-thinking (`off`): `temperature=0.7, top_p=0.80, top_k=20, min_p=0.0, presence_penalty=1.5`
    /// - Thinking (`low`/`high`/`xhigh`): `temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.5`
    /// Explicit caller values (including `presence_penalty=0.0`) always win; when `temperature <= 0.0`
    /// (greedy decoding), omitted `presence_penalty` stays `0.0` so greedy argmax is never perturbed.
    fn resolve(&self, effective_effort: &str) -> QwSampling {
        let is_off = effective_effort == "off";
        let temperature = match self.temperature {
            OptField::Value(v) => v,
            OptField::Missing | OptField::Null => {
                if is_off {
                    0.7
                } else {
                    1.0
                }
            }
        };
        let top_p = match self.top_p {
            OptField::Value(v) => v,
            OptField::Missing => {
                if is_off {
                    0.80
                } else {
                    0.95
                }
            }
            OptField::Null => 1.0,
        };
        let top_k = match self.top_k {
            OptField::Value(v) => v,
            OptField::Missing => 20,
            OptField::Null => 0,
        };
        let min_p = match self.min_p {
            OptField::Value(v) => v,
            OptField::Missing | OptField::Null => 0.0,
        };
        let presence_penalty = match self.presence_penalty {
            OptField::Value(v) => v,
            OptField::Null => 0.0,
            OptField::Missing => {
                if temperature > 0.0 {
                    if is_off {
                        1.5
                    } else {
                        0.5
                    }
                } else {
                    0.0
                }
            }
        };
        QwSampling {
            temperature,
            top_p,
            top_k,
            min_p,
            presence_penalty,
            seed: self.seed,
        }
    }

    fn into_ext(self) -> SamplingExt {
        SamplingExt {
            frequency_penalty: self.frequency_penalty,
            repetition_penalty: self.repetition_penalty,
            bias_ids: self.bias_ids,
            bias_vals: self.bias_vals,
        }
    }
}

fn parse_raw_sampling(body: &Value, rng_counter: &AtomicU64) -> Result<RawSampling, String> {
    let get_f32 = |k: &str| -> Result<OptField<f32>, String> {
        match body.get(k) {
            None => Ok(OptField::Missing),
            Some(Value::Null) => Ok(OptField::Null),
            Some(v) => {
                let x = v
                    .as_f64()
                    .ok_or_else(|| format!("'{k}' must be a number"))? as f32;
                if !x.is_finite() {
                    return Err(format!("'{k}' must be a finite number"));
                }
                Ok(OptField::Value(x))
            }
        }
    };
    let temperature = get_f32("temperature")?;
    let top_p = get_f32("top_p")?;
    let min_p = get_f32("min_p")?;
    let presence_penalty = get_f32("presence_penalty")?;
    let frequency_penalty = match get_f32("frequency_penalty")? {
        OptField::Value(v) => v,
        OptField::Missing | OptField::Null => 0.0,
    };
    let repetition_penalty = match get_f32("repetition_penalty")? {
        OptField::Value(v) => {
            if v < 0.0 {
                return Err("'repetition_penalty' must be >= 0".to_string());
            }
            v
        }
        OptField::Missing | OptField::Null => 1.0,
    };
    let mut bias_ids = Vec::new();
    let mut bias_vals = Vec::new();
    if let Some(lb_val) = body.get("logit_bias").filter(|v| !v.is_null()) {
        let lb_obj = lb_val
            .as_object()
            .ok_or_else(|| "'logit_bias' must be a JSON object mapping token_id -> float".to_string())?;
        if lb_obj.len() > QW_MAX_LOGIT_BIAS {
            return Err(format!(
                "'logit_bias' supports at most {QW_MAX_LOGIT_BIAS} entries, got {}",
                lb_obj.len()
            ));
        }
        for (k, v) in lb_obj {
            let tid: i32 = k
                .parse()
                .map_err(|_| format!("invalid token ID in 'logit_bias': {k:?}"))?;
            if tid < 0 || (tid as usize) >= VOCAB_SIZE {
                return Err(format!(
                    "'logit_bias' token ID {tid} out of range [0, {VOCAB_SIZE})"
                ));
            }
            let bv = v
                .as_f64()
                .ok_or_else(|| format!("'logit_bias[{k}]' must be a finite number"))?
                as f32;
            if !bv.is_finite() {
                return Err(format!("'logit_bias[{k}]' must be finite"));
            }
            bias_ids.push(tid);
            bias_vals.push(bv.clamp(-100.0, 100.0));
        }
    }
    let top_k = match body.get("top_k") {
        None => OptField::Missing,
        Some(Value::Null) => OptField::Null,
        Some(v) => {
            let x = v
                .as_i64()
                .ok_or_else(|| "'top_k' must be an integer".to_string())?;
            let k =
                i32::try_from(x).map_err(|_| "'top_k' out of 32-bit integer range".to_string())?;
            OptField::Value(k)
        }
    };
    let seed = match body.get("seed") {
        None | Some(Value::Null) => next_random_seed(rng_counter),
        Some(v) => {
            let s = v
                .as_i64()
                .map(|x| x as u64)
                .or_else(|| v.as_u64())
                .ok_or_else(|| "'seed' must be an integer".to_string())?;
            if s == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                s
            }
        }
    };
    Ok(RawSampling {
        temperature,
        top_p,
        top_k,
        min_p,
        presence_penalty,
        frequency_penalty,
        repetition_penalty,
        bias_ids,
        bias_vals,
        seed,
    })
}

fn parse_logprobs_request(body: &Value, legacy_completions: bool) -> Result<Option<i32>, String> {
    if legacy_completions {
        return match body.get("logprobs") {
            None | Some(Value::Null) | Some(Value::Bool(false)) => Ok(None),
            Some(Value::Bool(true)) => Ok(Some(1)),
            Some(v) => {
                let n = v
                    .as_i64()
                    .ok_or_else(|| "'logprobs' must be an integer in 0..=20 or null".to_string())?;
                if n < 0 || n > QW_MAX_TOP_LOGPROBS as i64 {
                    return Err(format!(
                        "'logprobs' must be in 0..={QW_MAX_TOP_LOGPROBS}, got {n}"
                    ));
                }
                Ok(Some(n as i32))
            }
        };
    }

    let top_lp: Option<i32> = match body.get("top_logprobs") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let n = v
                .as_i64()
                .ok_or_else(|| "'top_logprobs' must be an integer in 0..=20".to_string())?;
            if n < 0 || n > QW_MAX_TOP_LOGPROBS as i64 {
                return Err(format!(
                    "'top_logprobs' must be in 0..={QW_MAX_TOP_LOGPROBS}, got {n}"
                ));
            }
            Some(n as i32)
        }
    };
    match body.get("logprobs") {
        None | Some(Value::Null) => Ok(top_lp),
        Some(Value::Bool(false)) => Ok(None),
        Some(Value::Bool(true)) => Ok(Some(top_lp.unwrap_or(0))),
        Some(_) => Err("'logprobs' must be a boolean".to_string()),
    }
}

/// Resolves per-request thinking token budget from (in priority order):
/// 1. `thinking_budget`
/// 2. `reasoning.max_tokens`
/// 3. `chat_template_kwargs.thinking_budget`
/// 4. `thinking.budget_tokens`
/// 5. CLI default `--max-thinking-tokens` (`0` = unlimited).
fn parse_thinking_budget(body: &Value, default_budget: usize) -> Result<usize, String> {
    let parse_non_neg = |v: &Value, field: &str| -> Result<usize, String> {
        let n = v
            .as_i64()
            .ok_or_else(|| format!("'{field}' must be an integer"))?;
        if n < 0 {
            return Err(format!("'{field}' must be >= 0"));
        }
        Ok(n as usize)
    };

    if let Some(v) = body.get("thinking_budget").filter(|v| !v.is_null()) {
        return parse_non_neg(v, "thinking_budget");
    }
    if let Some(v) = body
        .get("reasoning")
        .and_then(|r| r.as_object())
        .and_then(|m| m.get("max_tokens"))
        .filter(|v| !v.is_null())
    {
        return parse_non_neg(v, "reasoning.max_tokens");
    }
    if let Some(v) = body
        .get("chat_template_kwargs")
        .and_then(|r| r.as_object())
        .and_then(|m| m.get("thinking_budget"))
        .filter(|v| !v.is_null())
    {
        return parse_non_neg(v, "chat_template_kwargs.thinking_budget");
    }
    if let Some(v) = body
        .get("thinking")
        .and_then(|r| r.as_object())
        .and_then(|m| m.get("budget_tokens"))
        .filter(|v| !v.is_null())
    {
        return parse_non_neg(v, "thinking.budget_tokens");
    }
    Ok(default_budget)
}

fn request_may_need_constraint(
    response_format: Option<&Value>,
    tool_choice: Option<&Value>,
) -> bool {
    let rf_active = match response_format {
        None | Some(Value::Null) => false,
        Some(Value::Object(m)) if m.get("type").and_then(|v| v.as_str()) == Some("text") => false,
        Some(_) => true,
    };
    let tc_active = match tool_choice {
        None | Some(Value::Null) => false,
        Some(Value::String(s)) if s == "auto" || s == "none" => false,
        Some(_) => true,
    };
    rf_active || tc_active
}

struct ParsedChatInput {
    prompt_tokens: Vec<i32>,
    system_prefix_len: usize,
    images_meta: Vec<PreppedImage>,
    tools_active: Option<Vec<Value>>,
    effective_effort: &'static str,
    response_format: Option<Value>,
    tool_choice: Option<Value>,
    is_raw_completion: bool,
}

fn prepare_chat_input(
    tok: &Qwen4Tokenizer,
    mut body: Value,
    vision_enabled: bool,
    allowed_media_dir: Option<&str>,
) -> Result<ParsedChatInput, String> {
    let messages = match body.as_object_mut().and_then(|m| m.remove("messages")) {
        Some(Value::Array(arr)) if !arr.is_empty() => arr,
        _ => return Err("'messages' must be a non-empty list".to_string()),
    };

    let raw_tools: Option<Vec<Value>> = match body.as_object_mut().and_then(|m| m.remove("tools")) {
        None | Some(Value::Null) => None,
        Some(Value::Array(arr)) if arr.is_empty() => None,
        Some(Value::Array(arr)) => Some(arr),
        Some(_) => return Err("'tools' must be a list".to_string()),
    };

    let response_format = body
        .get("response_format")
        .filter(|v| !v.is_null())
        .cloned();
    let tool_choice = body.get("tool_choice").filter(|v| !v.is_null()).cloned();

    let ctk = body.get("chat_template_kwargs").and_then(|v| v.as_object());

    let mut enable_thinking: Option<bool> = ctk
        .and_then(|m| m.get("enable_thinking"))
        .filter(|v| !v.is_null())
        .or_else(|| body.get("enable_thinking").filter(|v| !v.is_null()))
        .and_then(|v| v.as_bool());

    // Support Anthropic/ZAI/DeepSeek-style `thinking: {"type": "enabled" | "disabled"}` if sent.
    if enable_thinking.is_none() {
        if let Some(t) = body.get("thinking").and_then(|v| v.as_object()) {
            match t.get("type").and_then(|v| v.as_str()) {
                Some("enabled") => enable_thinking = Some(true),
                Some("disabled") => enable_thinking = Some(false),
                _ => {}
            }
        }
    }

    let raw_effort = ctk
        .and_then(|m| m.get("reasoning_effort"))
        .filter(|v| !v.is_null())
        .or_else(|| body.get("reasoning_effort").filter(|v| !v.is_null()))
        .or_else(|| {
            body.get("reasoning")
                .and_then(|r| r.get("effort"))
                .filter(|v| !v.is_null())
        });
    let reasoning_effort: Option<&str> = match raw_effort {
        None => None,
        Some(Value::String(s)) => Some(s.as_str()),
        Some(other) => {
            return Err(format!("Unsupported reasoning_effort: {other}"));
        }
    };

    let preserve_thinking = ctk
        .and_then(|m| m.get("preserve_thinking"))
        .filter(|v| !v.is_null())
        .or_else(|| body.get("preserve_thinking").filter(|v| !v.is_null()))
        .and_then(|v| v.as_bool())
        .unwrap_or(true);

    let effective_effort = normalize_thinking_controls(enable_thinking, reasoning_effort)?;

    // Resolve tools & tool_choice ("none", "auto", "required", or {"type":"function","function":{"name":...}}).
    let tools_active: Option<Vec<Value>> = match tool_choice.as_ref() {
        Some(Value::String(s)) if s == "none" => None,
        Some(Value::Object(obj)) => {
            let forced_name = obj
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(|v| v.as_str());
            match (raw_tools, forced_name) {
                (Some(list), Some(fname)) if !fname.is_empty() => {
                    let filtered: Vec<Value> = list
                        .iter()
                        .filter(|t| {
                            t.get("function")
                                .and_then(|f| f.get("name"))
                                .or_else(|| t.get("name"))
                                .and_then(|v| v.as_str())
                                == Some(fname)
                        })
                        .cloned()
                        .collect();
                    if filtered.is_empty() {
                        Some(list)
                    } else {
                        Some(filtered)
                    }
                }
                (other, _) => other,
            }
        }
        _ => raw_tools,
    };

    let norm_msgs = normalize_messages(messages, preserve_thinking)?;
    let img_parts = extract_image_parts_in_order(&norm_msgs);
    if !img_parts.is_empty() && !vision_enabled {
        return Err(
            "Image input received, but server was started without --enable-vision".to_string(),
        );
    }
    if img_parts.len() > VISION_MAX_IMAGES_PER_REQ {
        return Err(format!(
            "Too many images in request ({} > {VISION_MAX_IMAGES_PER_REQ})",
            img_parts.len()
        ));
    }

    let mut raw_images = Vec::with_capacity(img_parts.len());
    for p in &img_parts {
        raw_images.push(load_image_bytes(p, allowed_media_dir)?);
    }

    let (base_ids, system_prefix_len) = encode_chat_tokens_with_sys_prefix(
        tok,
        &norm_msgs,
        tools_active.as_deref(),
        true,
        effective_effort,
    )?;

    if raw_images.is_empty() {
        return Ok(ParsedChatInput {
            prompt_tokens: base_ids,
            system_prefix_len,
            images_meta: Vec::new(),
            tools_active,
            effective_effort,
            response_format,
            tool_choice,
            is_raw_completion: false,
        });
    }

    // Parallel multi-image decode/resize/BF16-pack across CPU cores.
    let prepped = preprocess_images_parallel(&raw_images)?;

    let n_expected_imgs = prepped.len();
    let mut expanded = Vec::with_capacity(base_ids.len() + n_expected_imgs * 256);
    let mut images_meta = Vec::with_capacity(n_expected_imgs);
    let mut prepped_iter = prepped.into_iter();
    for tok_id in base_ids {
        if tok_id == IMAGE_TOKEN_ID {
            let (patches, gh, gw, digest) = prepped_iter
                .next()
                .ok_or_else(|| "More <|image_pad|> tokens than extracted images".to_string())?;
            let n_vis = ((gh as usize) * (gw as usize)) / 4;
            let start = expanded.len();
            expanded.resize(start + n_vis, IMAGE_TOKEN_ID);
            images_meta.push(PreppedImage {
                start,
                end: start + n_vis,
                grid_h: gh,
                grid_w: gw,
                patches,
                hash: digest,
            });
        } else {
            expanded.push(tok_id);
        }
    }
    if prepped_iter.next().is_some() {
        return Err(format!(
            "Expected {n_expected_imgs} <|image_pad|> placeholders, found {}",
            images_meta.len()
        ));
    }
    Ok(ParsedChatInput {
        prompt_tokens: expanded,
        system_prefix_len: 0,
        images_meta,
        tools_active,
        effective_effort,
        response_format,
        tool_choice,
        is_raw_completion: false,
    })
}

struct RecordedToolCall {
    id: String,
    name: String,
    arguments_json: String,
}

impl RecordedToolCall {
    fn into_value(self) -> Value {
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

struct GenOutcome {
    reasoning: String,
    content: String,
    tool_calls: Vec<RecordedToolCall>,
    completion_tokens: usize,
    reason_tokens: usize,
    finish_reason: &'static str,
    stop_sequence: Option<String>,
    cached_tokens: usize,
    logprobs: Vec<TokenLogprobRecord>,
}

fn fmt_dur(secs: f64) -> String {
    let ms = secs * 1000.0;
    if ms < 10.0 {
        format!("{ms:.1}ms")
    } else if ms < 1000.0 {
        format!("{ms:.0}ms")
    } else {
        format!("{secs:.2}s")
    }
}

struct TurnLog<'a> {
    turn: u64,
    stream: bool,
    status: &'a str,
    tool_calls: usize,
    effort: &'a str,
    peak_batch: usize,
    n_slots: usize,
    slot_id: usize,
    switched_from: Option<usize>,
    prompt_len: usize,
    cached_tokens: usize,
    prefilled_tokens: usize,
    prefill_s: f64,
    n_images: usize,
    prep_s: f64,
    wait_s: f64,
    ttft_s: Option<f64>,
    completion_tokens: usize,
    reason_tokens: usize,
    budget_hit: bool,
    decode_s: f64,
    use_mtp: bool,
    mtp_drafted: u64,
    mtp_accepted: u64,
    lookup_drafted: u64,
    lookup_accepted: u64,
    pos: i32,
    max_context: i32,
    vram_used_bytes: u64,
    host_rss_bytes: u64,
    total_s: f64,
}

fn format_turn_log(t: &TurnLog<'_>) -> String {
    let mut out = String::with_capacity(288);
    let mode = if t.stream { "stream" } else { "sync" };
    if t.tool_calls > 0 && t.status == "tool_calls" {
        let _ = write!(
            out,
            "[server-rs] turn #{} [{}/tool_calls({})]",
            t.turn, mode, t.tool_calls
        );
    } else if t.tool_calls > 0 {
        let _ = write!(
            out,
            "[server-rs] turn #{} [{}/{} tools={}]",
            t.turn, mode, t.status, t.tool_calls
        );
    } else {
        let _ = write!(out, "[server-rs] turn #{} [{}/{}]", t.turn, mode, t.status);
    }

    let _ = write!(out, " | effort={}", t.effort);
    if t.peak_batch > 1 {
        let _ = write!(out, " | batch={}", t.peak_batch);
    }

    let cache_pct = if t.prompt_len == 0 {
        0
    } else if t.cached_tokens >= t.prompt_len {
        100
    } else {
        ((t.cached_tokens * 100) / t.prompt_len).min(99)
    };
    let _ = write!(out, " | prompt={} (", t.prompt_len);
    if t.n_slots > 1 {
        if let Some(prev) = t.switched_from {
            let _ = write!(out, "slot={prev}->{}, ", t.slot_id);
        } else {
            let _ = write!(out, "slot={}, ", t.slot_id);
        }
    }
    let _ = write!(
        out,
        "cached={} {}%, new={}",
        t.cached_tokens, cache_pct, t.prefilled_tokens
    );
    if t.prefilled_tokens > 0 && t.prefill_s > 0.0 {
        let _ = write!(
            out,
            " @ {:.0} tok/s",
            t.prefilled_tokens as f64 / t.prefill_s
        );
    }
    if t.n_images > 0 {
        let _ = write!(out, ", img={}", t.n_images);
    }
    out.push(')');

    if t.prep_s >= 0.005 {
        let _ = write!(out, " | prep={}", fmt_dur(t.prep_s));
    }
    if t.wait_s >= 0.005 {
        let _ = write!(out, " | wait={}", fmt_dur(t.wait_s));
    }
    if let Some(ttft) = t.ttft_s {
        let _ = write!(out, " | ttft={}", fmt_dur(ttft));
    }

    let _ = write!(out, " | gen={} tok", t.completion_tokens);
    if t.reason_tokens > 0 {
        if t.budget_hit {
            let _ = write!(out, " (think={}, budget_hit)", t.reason_tokens);
        } else {
            let _ = write!(out, " (think={})", t.reason_tokens);
        }
    } else if t.budget_hit {
        out.push_str(" (budget_hit)");
    }
    if t.completion_tokens >= 2 && t.decode_s > 0.0 {
        let _ = write!(
            out,
            " @ {:.1} tok/s",
            (t.completion_tokens - 1) as f64 / t.decode_s
        );
    }

    if t.use_mtp && t.mtp_drafted > 0 {
        let acc_pct = 100.0 * (t.mtp_accepted as f64) / (t.mtp_drafted as f64);
        let _ = write!(
            out,
            " | mtp={}/{} ({:.1}%)",
            t.mtp_accepted, t.mtp_drafted, acc_pct
        );
    }
    if t.use_mtp && t.lookup_drafted > 0 {
        let acc_pct = 100.0 * (t.lookup_accepted as f64) / (t.lookup_drafted as f64);
        let _ = write!(
            out,
            " | lookup={}/{} ({:.1}%)",
            t.lookup_accepted, t.lookup_drafted, acc_pct
        );
    }

    let ctx_pct = if t.max_context > 0 {
        100.0 * (t.pos.max(0) as f64) / (t.max_context as f64)
    } else {
        0.0
    };
    let _ = write!(
        out,
        " | ctx={}/{} ({:.1}%) | VRAM {:.2}G RSS {:.2}G | total={}",
        t.pos.max(0),
        t.max_context,
        ctx_pct,
        t.vram_used_bytes as f64 / 1073741824.0,
        t.host_rss_bytes as f64 / 1073741824.0,
        fmt_dur(t.total_s),
    );
    out
}

fn emit_turn_log(t: &TurnLog<'_>) {
    eprintln!("{}", format_turn_log(t));
}

#[inline]
fn is_stop_tok(tok: i32) -> bool {
    STOP_TOKEN_IDS.contains(&tok)
}

/* ============================================================================
 * Dedicated Continuous-Batching GPU Scheduler (B=1 Fast Path + B=1..4 Batch)
 * ========================================================================== */

enum ReqPhase {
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum SseCoalesceKind {
    None,
    Reasoning,
    Content,
    ToolArgs(usize),
}

/// Separate SSE sink + multi-token burst coalescer so `ActiveReq` can borrow `dec_*` / `utf8_scratch`
/// and `&mut self.sse` disjointly without ever copying or shadowing zero-copy `&str` slices!
struct SseEmitter {
    sink: Option<SseStreamSink>,
    coalesce_kind: SseCoalesceKind,
    coalesce_buf: String,
}

impl SseEmitter {
    fn new(sink: Option<SseStreamSink>) -> Self {
        Self {
            sink,
            coalesce_kind: SseCoalesceKind::None,
            coalesce_buf: String::new(),
        }
    }

    #[inline]
    fn is_some(&self) -> bool {
        self.sink.is_some()
    }

    #[inline]
    fn is_closed(&self) -> bool {
        self.sink.as_ref().map_or(false, |s| s.tx.is_closed())
    }

    #[inline]
    fn send_start(&mut self, prompt_tokens: usize, cached_tokens: usize, disconnected: &mut bool) {
        if let Some(ref mut s) = self.sink {
            s.send_start(prompt_tokens, cached_tokens, disconnected);
        }
    }

    #[inline]
    fn flush(&mut self, disconnected: &mut bool) {
        let kind = std::mem::replace(&mut self.coalesce_kind, SseCoalesceKind::None);
        if self.coalesce_buf.is_empty() {
            return;
        }
        if let Some(ref mut s) = self.sink {
            match kind {
                SseCoalesceKind::None => {}
                SseCoalesceKind::Reasoning => {
                    s.send_reasoning(&self.coalesce_buf, disconnected);
                }
                SseCoalesceKind::Content => {
                    s.send_content(&self.coalesce_buf, None, disconnected);
                }
                SseCoalesceKind::ToolArgs(index) => {
                    if !*disconnected {
                        let args = std::mem::take(&mut self.coalesce_buf);
                        s.send_tool_deltas(
                            &[ToolCallDelta::Arguments {
                                index,
                                arguments: args,
                            }],
                            disconnected,
                        );
                    }
                }
            }
        }
        self.coalesce_buf.clear();
    }

    #[inline]
    fn emit_reasoning(&mut self, text: &str, coalesce: bool, disconnected: &mut bool) {
        if text.is_empty() || self.sink.is_none() || *disconnected {
            return;
        }
        if !coalesce {
            if let Some(ref mut s) = self.sink {
                s.send_reasoning(text, disconnected);
            }
            return;
        }
        if self.coalesce_kind != SseCoalesceKind::Reasoning {
            self.flush(disconnected);
            self.coalesce_kind = SseCoalesceKind::Reasoning;
        }
        self.coalesce_buf.push_str(text);
    }

    #[inline]
    fn emit_content(&mut self, text: &str, coalesce: bool, disconnected: &mut bool) {
        self.emit_content_with_lp(text, None, coalesce, disconnected);
    }

    #[inline]
    fn emit_content_with_lp(
        &mut self,
        text: &str,
        lp: Option<&TokenLogprobRecord>,
        coalesce: bool,
        disconnected: &mut bool,
    ) {
        if text.is_empty() || self.sink.is_none() || *disconnected {
            return;
        }
        if !coalesce || lp.is_some() {
            if self.coalesce_kind != SseCoalesceKind::None {
                self.flush(disconnected);
            }
            if let Some(ref mut s) = self.sink {
                s.send_content(text, lp, disconnected);
            }
            return;
        }
        if self.coalesce_kind != SseCoalesceKind::Content {
            self.flush(disconnected);
            self.coalesce_kind = SseCoalesceKind::Content;
        }
        self.coalesce_buf.push_str(text);
    }

    fn emit_tool_deltas(
        &mut self,
        deltas: &[ToolCallDelta],
        coalesce: bool,
        disconnected: &mut bool,
    ) {
        if deltas.is_empty() || self.sink.is_none() || *disconnected {
            return;
        }
        if !coalesce {
            if let Some(ref mut s) = self.sink {
                s.send_tool_deltas(deltas, disconnected);
            }
            return;
        }
        for d in deltas {
            if *disconnected {
                break;
            }
            match d {
                ToolCallDelta::Start { .. } => {
                    self.flush(disconnected);
                    if let Some(ref mut s) = self.sink {
                        s.send_tool_deltas(std::slice::from_ref(d), disconnected);
                    }
                }
                ToolCallDelta::Arguments { index, arguments } => {
                    if !arguments.is_empty() {
                        if self.coalesce_kind != SseCoalesceKind::ToolArgs(*index) {
                            self.flush(disconnected);
                            self.coalesce_kind = SseCoalesceKind::ToolArgs(*index);
                        }
                        self.coalesce_buf.push_str(arguments);
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn send_final(
        &mut self,
        finish_reason: &str,
        stop_sequence: Option<&str>,
        prompt_tokens: usize,
        completion_tokens: usize,
        cached_tokens: usize,
        reasoning_tokens: usize,
        disconnected: &mut bool,
    ) {
        if let Some(ref mut s) = self.sink {
            s.send_final(
                finish_reason,
                stop_sequence,
                prompt_tokens,
                completion_tokens,
                cached_tokens,
                reasoning_tokens,
                disconnected,
            );
        }
    }
}

struct ActiveReq {
    turn_id: u64,
    is_stream: bool,
    need_acc: bool,
    effort: &'static str,
    prompt_tokens: Vec<i32>,
    system_prefix_len: usize,
    n_images: usize,
    tools_active: Option<Vec<Value>>,
    sampling: QwSampling,
    sampling_ext: SamplingExt,
    logprobs_top_k: Option<i32>,
    echo_offset: usize,
    emitted_content_bytes: usize,
    max_tokens: usize,
    thinking_budget: usize,
    seq_id: c_int,
    slot_id: usize,
    switched_from: Option<usize>,
    cached_tokens: usize,
    prefilled_tokens: usize,
    prefill_s: f64,
    phase: ReqPhase,
    in_thinking: bool,
    budget_hit: bool,
    tools_enabled: bool,
    in_tool_call: bool,
    tool_parser: Option<StreamingToolCallParser>,
    constraint: Option<ConstrainedDecoder>,
    dec_reason: Utf8StreamDecoder,
    dec_content: Utf8StreamDecoder,
    dec_tool: Utf8StreamDecoder,
    utf8_scratch: String,
    stop_scratch: String,
    stop_filter: StopStringFilter,
    loop_guard: RepetitionLoopGuard,
    reason_acc: String,
    content_acc: String,
    logprobs_acc: Vec<TokenLogprobRecord>,
    tool_calls: Vec<RecordedToolCall>,
    tool_call_count: usize,
    promotion_attempted: bool,
    completion_tokens: usize,
    reason_tokens: usize,
    finish_reason: &'static str,
    disconnected: bool,
    cancelled_in_prefill: bool,
    error: Option<String>,
    peak_batch: usize,
    spec_before: QwSpecStats,
    req_start: Instant,
    prep_s: f64,
    wait_s: f64,
    t_first_tok: Option<Instant>,
    sse: SseEmitter,
    ready_tx: Option<oneshot::Sender<Result<(), String>>>,
    done_tx: Option<oneshot::Sender<Result<GenOutcome, String>>>,
    cancel_flag: Arc<AtomicI32>,
}

impl ActiveReq {
    #[allow(clippy::too_many_arguments)]
    fn new(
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
    fn need_ext_sample(&self) -> bool {
        self.sampling_ext.is_active() || self.logprobs_top_k.is_some()
    }

    #[inline]
    fn is_cancelled(&mut self) -> bool {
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
    fn is_unconstrained(&self) -> bool {
        self.constraint
            .as_ref()
            .map_or(true, |c| c.is_unconstrained())
    }

    #[inline]
    fn is_constraint_in_thinking(&self) -> bool {
        self.constraint
            .as_ref()
            .map_or(false, |c| c.is_in_thinking())
    }

    #[inline]
    fn needs_mask_rebuild(&self) -> bool {
        self.constraint
            .as_ref()
            .map_or(false, |c| c.needs_mask_rebuild())
    }

    #[inline]
    fn allowed_mask_with_id(&mut self) -> Option<(&[u32], u64)> {
        self.constraint
            .as_mut()
            .and_then(|c| c.allowed_mask_with_id())
    }

    #[inline]
    fn allowed_mask_ptr_and_id(&mut self) -> (*const u32, u64) {
        self.allowed_mask_with_id()
            .map_or((ptr::null(), 0), |(m, id)| (m.as_ptr(), id))
    }

    #[inline]
    fn flush_sse_coalesce(&mut self) {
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
    fn needs_thinking_budget_close(&self) -> bool {
        self.in_thinking && self.thinking_budget > 0 && self.reason_tokens >= self.thinking_budget
    }

    #[inline]
    fn is_stopped_after_token(&mut self) -> bool {
        self.stop_filter.hit
            || self.loop_guard.triggered()
            || self.completion_tokens >= self.max_tokens
            || self.is_cancelled()
    }

    fn process_token_ex(&mut self, tok_id: i32, state: &AppState, coalesce_sse: bool) {
        self.process_token_with_lp(tok_id, None, state, coalesce_sse);
    }

    fn process_token_with_lp(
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
    fn apply_thinking_budget_close(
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
    fn finalize_and_log(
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

            self.sse
                .send_start(self.prompt_tokens.len(), self.cached_tokens, &mut self.disconnected);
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
            let turn_mtp_drafted = if self.peak_batch == 1 {
                spec_after
                    .mtp_drafted
                    .saturating_sub(self.spec_before.mtp_drafted)
            } else {
                0
            };
            let turn_mtp_accepted = if self.peak_batch == 1 {
                spec_after
                    .mtp_accepted
                    .saturating_sub(self.spec_before.mtp_accepted)
            } else {
                0
            };
            let turn_lookup_drafted = if self.peak_batch == 1 {
                spec_after
                    .lookup_drafted
                    .saturating_sub(self.spec_before.lookup_drafted)
            } else {
                0
            };
            let turn_lookup_accepted = if self.peak_batch == 1 {
                spec_after
                    .lookup_accepted
                    .saturating_sub(self.spec_before.lookup_accepted)
            } else {
                0
            };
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

enum SchedMode {
    Idle,
    Single(Box<ActiveReq>),
    Batched(Vec<Box<ActiveReq>>),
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
    let is_stream = job.stream_sink.is_some();
    let mode = if is_stream { "stream" } else { "sync" };
    let wait_s = job.enqueue_time.elapsed().as_secs_f64();
    let prompt_len = job.parsed.prompt_tokens.len();
    let effort = job.parsed.effective_effort;
    match err_opt {
        Some(err) => {
            if state.log_turns {
                eprintln!(
                    "[server-rs] turn #{turn_id} [{mode}/error] | effort={effort} | prompt={prompt_len} | err={err} | total={}",
                    fmt_dur(job.req_start.elapsed().as_secs_f64())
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
                    fmt_dur(job.req_start.elapsed().as_secs_f64())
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
            Ok(json!({
                "cleared": "all",
                "slots_cleared": cleared,
                "radix_cleared": radix_ok
            }))
        }
        Some(sid) => {
            let n = eng.slot_count();
            if sid >= n {
                Err((
                    StatusCode::NOT_FOUND,
                    format!("Slot {sid} out of range (0..{n})"),
                ))
            } else {
                let is_active = sid == eng.slot_active();
                match eng.slot_clear(sid) {
                    Ok(()) => {
                        if is_active {
                            let _ = eng.truncate(0);
                        }
                        eng.sync_slot_telemetry(&state.telemetry);
                        state.mem_snap.update_from_engine(eng, &state.telemetry);
                        Ok(json!({
                            "cleared": sid,
                            "active_slot": eng.slot_active()
                        }))
                    }
                    Err(e) => Err((StatusCode::INTERNAL_SERVER_ERROR, e)),
                }
            }
        }
    };
    let _ = req.reply.send(res);
}

fn open_engine_for_spec(weights_dir: &str, cfg: &EngineOpenConfig) -> Result<QwenEngine, String> {
    QwenEngine::open(
        weights_dir,
        cfg.max_context,
        cfg.kv_code,
        cfg.use_mtp,
        cfg.mtp_draft_steps,
        cfg.mtp_override,
        cfg.mtp_shortlist,
        cfg.prompt_lookup,
        cfg.enable_vision,
        cfg.slot_ram_budget,
    )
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

fn start_single_request(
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

    if let Err(e) = eng.reset_presence() {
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
        finish_single_request(eng, state, *req);
        return None;
    }

    req.sse
        .send_start(req.prompt_tokens.len(), req.cached_tokens, &mut req.disconnected);

    // Sample first token immediately after prefill (keeps TTFT minimal and maintains uniform pending_tok invariant).
    let sampling = req.sampling;
    let need_ext = req.need_ext_sample();
    let top_lp = req.logprobs_top_k;
    let sample_res = if need_ext {
        let ext = req.sampling_ext.clone();
        let mask = req.allowed_mask_with_id();
        eng.sample_ext_cached(&sampling, Some(&ext), mask, top_lp)
    } else {
        let mask = req.allowed_mask_with_id();
        eng.sample_masked_cached(&sampling, mask).map(|t| (t, None))
    };
    match sample_res {
        Ok((tok_0, lp_0)) => {
            req.t_first_tok = Some(Instant::now());
            if is_stop_tok(tok_0) {
                req.finish_reason = "stop";
                finish_single_request(eng, state, *req);
                return None;
            }
            req.process_token_with_lp(tok_0, lp_0, state, false);
            if req.is_stopped_after_token() {
                finish_single_request(eng, state, *req);
                return None;
            }
            req.phase = ReqPhase::Decoding { pending_tok: tok_0 };
            Some(req)
        }
        Err(e) => {
            let _ = eng.truncate(0);
            req.error = Some(e);
            finish_single_request(eng, state, *req);
            None
        }
    }
}

fn finish_single_request(eng: &mut QwenEngine, state: &AppState, req: ActiveReq) {
    let t_decode_end = Instant::now();
    let spec_after = eng.spec_stats();
    state.telemetry.store_spec_stats(&spec_after);
    let n_slots = eng.slot_count();
    let pos = eng.pos();
    state
        .telemetry
        .active_batch_size
        .store(0, Ordering::Relaxed);
    let mem_info = state.mem_snap.update_from_engine(eng, &state.telemetry);
    req.finalize_and_log(state, mem_info, spec_after, n_slots, pos, t_decode_end);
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
        // Exact 100% cache hit in batch mode: logits restored by qw_batch_load_slot.
        state
            .telemetry
            .last_prefix_reused
            .store(suffix_start as u64, Ordering::Relaxed);
        state
            .telemetry
            .last_prefilled
            .store(0, Ordering::Relaxed);
        if let Some(rtx) = req.ready_tx.take() {
            let _ = rtx.send(Ok(()));
        }
        if req.is_cancelled() {
            let _ = eng.batch_free_seq(seq_id);
            let spec_after = eng.spec_stats();
            req.finalize_and_log(state, None, spec_after, eng.slot_count(), 0, Instant::now());
            return;
        }
        req.sse
            .send_start(req.prompt_tokens.len(), req.cached_tokens, &mut req.disconnected);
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
                (
                    Some((v0, v1)),
                    *vis_cursor + n_vis_in_chunk,
                    Some((p0, p1)),
                )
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
            let vis_slice = if v1 > v0 { Some(&vis_all[v0..v1]) } else { None };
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

    req.sse
        .send_start(req.prompt_tokens.len(), req.cached_tokens, &mut req.disconnected);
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

fn run_gpu_scheduler(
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
                let mut cur_idx = state.active_model_idx.load(Ordering::Acquire);
                if let Some(target_idx) = waiting.front().and_then(|j| j.target_model_idx) {
                    if target_idx != cur_idx && target_idx < state.models.len() {
                        let from_name = state.models[cur_idx].id.clone();
                        let to_spec = state.models[target_idx].clone();
                        let t_swap = Instant::now();
                        eprintln!(
                            "[server-rs] hot-swapping model {from_name} -> {} ({})...",
                            to_spec.id, to_spec.weights_dir
                        );
                        // Drop old engine FIRST to release all GPU VRAM before loading target model.
                        drop(eng_opt.take());
                        match open_engine_for_spec(&to_spec.weights_dir, &state.engine_cfg) {
                            Ok(new_eng) => {
                                state.active_model_idx.store(target_idx, Ordering::Release);
                                cur_idx = target_idx;
                                max_batch_eff = state
                                    .max_batch
                                    .min(new_eng.batch_max())
                                    .clamp(1, QW_MAX_BATCH);
                                state
                                    .telemetry
                                    .max_batch_size
                                    .store(max_batch_eff as u64, Ordering::Relaxed);
                                state
                                    .mem_snap
                                    .update_from_engine(&new_eng, &state.telemetry);
                                eprintln!(
                                    "[server-rs] hot-swapped {from_name} -> {} in {:.2}s",
                                    to_spec.id,
                                    t_swap.elapsed().as_secs_f64()
                                );
                                eng_opt = Some(new_eng);
                            }
                            Err(e) => {
                                let msg = format!("Failed to hot-swap to {}: {e}", to_spec.id);
                                eprintln!("[server-rs] {msg}; restoring {from_name}");
                                while waiting.front().and_then(|j| j.target_model_idx)
                                    == Some(target_idx)
                                {
                                    if let Some(bad_job) = waiting.pop_front() {
                                        reject_job_early(bad_job, &state, Some(msg.clone()));
                                    }
                                }
                                let prev_dir = &state.models[cur_idx].weights_dir;
                                match open_engine_for_spec(prev_dir, &state.engine_cfg) {
                                    Ok(prev_eng) => {
                                        state
                                            .mem_snap
                                            .update_from_engine(&prev_eng, &state.telemetry);
                                        eng_opt = Some(prev_eng);
                                    }
                                    Err(e2) => {
                                        eprintln!(
                                            "[server-rs] FATAL: failed to restore {from_name}: {e2}"
                                        );
                                        break;
                                    }
                                }
                                continue;
                            }
                        }
                    }
                }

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

            SchedMode::Single(mut req) => {
                let eng = eng_opt.as_mut().unwrap();
                if drain_incoming(&mut rx, &mut waiting, &mut pending_clears, eng, &state) {
                    req.disconnected = true;
                    finish_single_request(eng, &state, *req);
                    break;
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
                            mode = SchedMode::Batched(vec![req]);
                            continue;
                        }
                        Err(e) => {
                            eprintln!(
                                "[server-rs] warning: qw_batch_adopt_active failed ({e}); continuing in B=1"
                            );
                        }
                    }
                }

                if req.is_cancelled() {
                    finish_single_request(eng, &state, *req);
                    mode = SchedMode::Idle;
                    continue;
                }

                // Thinking-budget cap injection in B=1 mode (keeps KV/GDN/MTP aligned!).
                if req.needs_thinking_budget_close() {
                    if let Err(e) = req.apply_thinking_budget_close(eng, &state, false) {
                        let _ = eng.truncate(0);
                        req.error = Some(e);
                        req.phase = ReqPhase::Done;
                    }
                    if matches!(req.phase, ReqPhase::Done) {
                        finish_single_request(eng, &state, *req);
                        mode = SchedMode::Idle;
                    } else {
                        mode = SchedMode::Single(req);
                    }
                    continue;
                }

                let pending_tok = match req.phase {
                    ReqPhase::Decoding { pending_tok } => pending_tok,
                    _ => {
                        finish_single_request(eng, &state, *req);
                        mode = SchedMode::Idle;
                        continue;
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
                        eng.spec_step_masked_dynamic(
                            pending_tok,
                            &sampling,
                            rem,
                            &STOP_TOKEN_IDS,
                            constraint,
                        )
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
                                req.process_token_ex(tid, &state, coalesce);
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
                                finish_single_request(eng, &state, *req);
                                mode = SchedMode::Idle;
                            } else {
                                req.phase = ReqPhase::Decoding {
                                    pending_tok: last_tok,
                                };
                                mode = SchedMode::Single(req);
                            }
                        }
                        Err(e) => {
                            let _ = eng.truncate(0);
                            req.error = Some(e);
                            finish_single_request(eng, &state, *req);
                            mode = SchedMode::Idle;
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
                                finish_single_request(eng, &state, *req);
                                mode = SchedMode::Idle;
                            } else {
                                req.process_token_with_lp(tid, lp, &state, false);
                                if req.is_stopped_after_token() {
                                    finish_single_request(eng, &state, *req);
                                    mode = SchedMode::Idle;
                                } else {
                                    req.phase = ReqPhase::Decoding { pending_tok: tid };
                                    mode = SchedMode::Single(req);
                                }
                            }
                        }
                        Err(e) => {
                            let _ = eng.truncate(0);
                            req.error = Some(e);
                            finish_single_request(eng, &state, *req);
                            mode = SchedMode::Idle;
                        }
                    }
                }
            }

            SchedMode::Batched(mut active) => {
                let eng = eng_opt.as_mut().unwrap();
                if drain_incoming(&mut rx, &mut waiting, &mut pending_clears, eng, &state) {
                    for r in active.drain(..) {
                        let _ = eng.batch_free_seq(r.seq_id);
                    }
                    break;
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
                        admit_batch_request(eng, &state, &mut active, job);
                    }
                }

                // 2. Retire any requests cancelled before stepping.
                retire_done_batch_requests(eng, &state, &mut active);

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
                        step_batch_prefill_chunk(
                            eng,
                            &state,
                            &mut active[idx],
                            BATCH_SHORT_PREFILL_FAST_ADMIT,
                        );
                        ran_any_prefill = true;
                    }
                }

                // Then advance ONE long prefilling request by 1 chunk (round-robin, zero heap alloc).
                if !active.is_empty() {
                    let mut prefill_idxs = [0usize; QW_MAX_BATCH];
                    let mut n_prefill = 0usize;
                    for (i, r) in active.iter().enumerate() {
                        if matches!(r.phase, ReqPhase::Prefilling { .. }) && n_prefill < QW_MAX_BATCH
                        {
                            prefill_idxs[n_prefill] = i;
                            n_prefill += 1;
                        }
                    }
                    if n_prefill > 0 {
                        let pick = prefill_idxs[prefill_rr % n_prefill];
                        prefill_rr = prefill_rr.wrapping_add(1);
                        let chunk_sz = if n_decoding_before > 0 {
                            BATCH_PREFILL_CHUNK_INTERLEAVED
                        } else {
                            BATCH_PREFILL_CHUNK_SOLO
                        };
                        step_batch_prefill_chunk(eng, &state, &mut active[pick], chunk_sz);
                        ran_any_prefill = true;
                    }
                }

                if ran_any_prefill {
                    retire_done_batch_requests(eng, &state, &mut active);
                }

                // 4. Thinking-budget cap check for all Decoding requests.
                let mut ran_budget_close = false;
                for r in active.iter_mut() {
                    if matches!(r.phase, ReqPhase::Decoding { .. })
                        && r.needs_thinking_budget_close()
                    {
                        if let Err(e) = r.apply_thinking_budget_close(eng, &state, true) {
                            r.error = Some(e);
                            r.phase = ReqPhase::Done;
                        }
                        ran_budget_close = true;
                    }
                }
                if ran_budget_close {
                    retire_done_batch_requests(eng, &state, &mut active);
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
                                if matches!(r.phase, ReqPhase::Decoding { .. })
                                    && r.needs_mask_rebuild()
                                {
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
                                            req.process_token_with_lp(tid, lp, &state, false);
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
                retire_done_batch_requests(eng, &state, &mut active);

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
                    mode = SchedMode::Idle;
                } else if active.len() == 1
                    && no_same_model_waiting
                    && matches!(active[0].phase, ReqPhase::Decoding { .. })
                {
                    let seq_id = active[0].seq_id;
                    let slot_id = active[0].slot_id;
                    if seq_id == 0 && eng.batch_can_use_b1_fast(0) {
                        if eng.batch_release_to_b1_fast(slot_id).is_ok() {
                            let req0 = active.pop().unwrap();
                            mode = SchedMode::Single(req0);
                        } else {
                            mode = SchedMode::Batched(active);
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
                                mode = SchedMode::Single(req0);
                            }
                            Err(e) => {
                                if eng.batch_seq_is_active(seq_id) {
                                    mode = SchedMode::Batched(active);
                                } else {
                                    active[0].error = Some(e);
                                    active[0].phase = ReqPhase::Done;
                                    retire_done_batch_requests(eng, &state, &mut active);
                                    state
                                        .telemetry
                                        .active_batch_size
                                        .store(0, Ordering::Relaxed);
                                    mode = SchedMode::Idle;
                                }
                            }
                        }
                    } else {
                        mode = SchedMode::Batched(active);
                    }
                } else {
                    mode = SchedMode::Batched(active);
                }
            }
        }
    }
}

/* ============================================================================
 * Hyper Async HTTP/SSE Request Handler
 * ========================================================================== */

async fn read_json_body(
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
    let body_bytes = match Limited::new(req.into_body(), MAX_BODY_BYTES).collect().await {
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum ChatApiKind {
    OpenAiChat,
    AnthropicMessages,
    OpenAiResponses,
}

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
            ChatApiKind::AnthropicMessages => SseStreamSink::new_anthropic(tx, req_id, model_id),
            ChatApiKind::OpenAiResponses => {
                SseStreamSink::new_responses(tx, req_id, created, model_id)
            }
        };
        let job = SchedJob {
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

async fn handle_request(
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

    match (method, path.as_ref()) {
        (Method::OPTIONS, _) => Ok(with_cors(Response::builder())
            .status(StatusCode::NO_CONTENT)
            .header("Content-Length", 0)
            .body(Full::new(Bytes::new()).boxed())
            .unwrap()),
        (Method::GET, "/health") => Ok(json_response(StatusCode::OK, json!({"status": "ok"}))),
        (Method::GET, "/v1/models") => {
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
            Ok(json_response(
                StatusCode::OK,
                json!({
                    "object": "list",
                    "data": data
                }),
            ))
        }
        (Method::GET, "/v1/memory") => {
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
                    info.vram_used_bytes =
                        st_mem.mem_snap.vram_used.load(Ordering::Relaxed) as usize;
                }
                if info.vram_total_bytes == 0 {
                    info.vram_total_bytes =
                        st_mem.mem_snap.vram_total.load(Ordering::Relaxed) as usize;
                }
                let mut val = serde_json::to_value(info).unwrap_or_else(|_| json!({}));
                if let Some(m) = val.as_object_mut() {
                    m.insert(
                        "active_model".to_string(),
                        Value::String(st_mem.active_model_id().to_string()),
                    );
                }
                val
            })
            .await
            .unwrap_or_else(|e| json!({"error": format!("memory query task failed: {e}")}));
            Ok(json_response(StatusCode::OK, payload))
        }
        (Method::GET, "/v1/slots") => {
            let (tx, rx) = oneshot::channel::<SlotsSnapshot>();
            if state.sched_tx.send(SchedMsg::GetSlots(tx)).is_err() {
                return Ok(json_response(
                    StatusCode::SERVICE_UNAVAILABLE,
                    json!({"error": "GPU scheduler unavailable"}),
                ));
            }
            match rx.await {
                Ok(snap) => Ok(json_response(
                    StatusCode::OK,
                    serde_json::to_value(snap).unwrap_or_else(|_| json!({})),
                )),
                Err(_) => Ok(json_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    json!({"error": "slots query aborted"}),
                )),
            }
        }
        (Method::DELETE, p) if p.starts_with("/v1/slots/") => {
            let id_str = p.trim_start_matches("/v1/slots/");
            let slot_id = if id_str == "all" {
                None
            } else {
                match id_str.parse::<usize>() {
                    Ok(n) => Some(n),
                    Err(_) => {
                        return Ok(json_response(
                            StatusCode::BAD_REQUEST,
                            json!({"error": format!("Invalid slot id: {id_str:?} (expected 0..N or 'all')")}),
                        ));
                    }
                }
            };
            let (tx, rx) = oneshot::channel();
            if state
                .sched_tx
                .send(SchedMsg::ClearSlot(ClearSlotReq { slot_id, reply: tx }))
                .is_err()
            {
                return Ok(json_response(
                    StatusCode::SERVICE_UNAVAILABLE,
                    json!({"error": "GPU scheduler unavailable"}),
                ));
            }
            match rx.await {
                Ok(Ok(val)) => Ok(json_response(StatusCode::OK, val)),
                Ok(Err((st, msg))) => Ok(json_response(st, json!({"error": msg}))),
                Err(_) => Ok(json_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    json!({"error": "slot clear aborted"}),
                )),
            }
        }
        (Method::POST, "/v1/tokenize") => {
            let (body, _) = match read_json_body(req, false).await {
                Ok(v) => v,
                Err(resp) => return Ok(resp),
            };
            let text = match body
                .get("text")
                .or_else(|| body.get("content"))
                .and_then(|v| v.as_str())
            {
                Some(s) => s.to_string(),
                None => {
                    return Ok(json_response(
                        StatusCode::BAD_REQUEST,
                        json!({"error": "'text' (or 'content') string is required"}),
                    ));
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
                return Ok(json_response(
                    StatusCode::BAD_REQUEST,
                    json!({"error": e}),
                ));
            }
            let count = tokens.len();
            Ok(json_response(
                StatusCode::OK,
                json!({
                    "tokens": tokens,
                    "count": count
                }),
            ))
        }
        (Method::POST, "/v1/detokenize") => {
            let (body, _) = match read_json_body(req, false).await {
                Ok(v) => v,
                Err(resp) => return Ok(resp),
            };
            let arr = match body.get("tokens").and_then(|v| v.as_array()) {
                Some(a) => a,
                None => {
                    return Ok(json_response(
                        StatusCode::BAD_REQUEST,
                        json!({"error": "'tokens' must be a list of integers"}),
                    ));
                }
            };
            let mut ids = Vec::with_capacity(arr.len());
            for item in arr {
                let Some(n) = item.as_i64() else {
                    return Ok(json_response(
                        StatusCode::BAD_REQUEST,
                        json!({"error": "Every entry in 'tokens' must be an integer"}),
                    ));
                };
                if n < 0 || (n as usize) >= VOCAB_SIZE {
                    return Ok(json_response(
                        StatusCode::BAD_REQUEST,
                        json!({"error": format!("Token ID {n} out of range [0, {VOCAB_SIZE})")}),
                    ));
                }
                ids.push(n as i32);
            }
            let text = state.tokenizer.decode_tokens_lossy(&ids);
            Ok(json_response(StatusCode::OK, json!({"text": text})))
        }
        (Method::POST, "/v1/messages/count_tokens") => {
            let (body, _) = match read_json_body(req, true).await {
                Ok(v) => v,
                Err(resp) => return Ok(resp),
            };
            let default_model = state.active_model_id().to_string();
            let oai_req = match translate_count_tokens_request(body, &default_model) {
                Ok(v) => v,
                Err(e) => return Ok(anthropic_error_response(StatusCode::BAD_REQUEST, e)),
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
                Ok(Ok(parsed)) => Ok(json_response(
                    StatusCode::OK,
                    json!({"input_tokens": parsed.prompt_tokens.len()}),
                )),
                Ok(Err(e)) => Ok(anthropic_error_response(StatusCode::BAD_REQUEST, e)),
                Err(e) => Ok(anthropic_error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("tokenizer task panic: {e}"),
                )),
            }
        }
        (Method::POST, "/v1/messages") => {
            let (body, body_bytes) = match read_json_body(req, true).await {
                Ok(v) => v,
                Err(resp) => return Ok(resp),
            };
            let default_model = state.active_model_id().to_string();
            let raw_model_opt = body
                .get("model")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());
            let target_model_idx = state.resolve_target_model_idx(raw_model_opt.as_deref());
            let (oai_body, meta) = match translate_anthropic_request(body, &default_model) {
                Ok(v) => v,
                Err(e) => return Ok(anthropic_error_response(StatusCode::BAD_REQUEST, e)),
            };
            let has_image_hint = body_bytes.windows(5).any(|w| w == b"image");
            let msg_id = format!("msg_{}", unix_micros());
            Ok(run_chat_like_request(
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
            .await)
        }
        (Method::POST, "/v1/responses") => {
            let (body, body_bytes) = match read_json_body(req, false).await {
                Ok(v) => v,
                Err(resp) => return Ok(resp),
            };
            let default_model = state.active_model_id().to_string();
            let raw_model_opt = body
                .get("model")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());
            let target_model_idx = state.resolve_target_model_idx(raw_model_opt.as_deref());
            let (oai_body, meta) = match translate_responses_request(body, &default_model) {
                Ok(v) => v,
                Err(e) => return Ok(json_response(StatusCode::BAD_REQUEST, json!({"error": e}))),
            };
            let has_image_hint = body_bytes.windows(5).any(|w| w == b"image");
            let resp_id = format!("resp_{}", unix_micros());
            Ok(run_chat_like_request(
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
            .await)
        }
        (Method::POST, "/v1/chat/completions") => {
            let (body, body_bytes) = match read_json_body(req, false).await {
                Ok(v) => v,
                Err(resp) => return Ok(resp),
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
            Ok(run_chat_like_request(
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
            .await)
        }
        (Method::POST, "/v1/completions") => {
            let (body, _) = match read_json_body(req, false).await {
                Ok(v) => v,
                Err(resp) => return Ok(resp),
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
                        return Ok(json_response(
                            StatusCode::BAD_REQUEST,
                            json!({"error": "'max_tokens' must be an integer"}),
                        ));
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
                    return Ok(json_response(
                        StatusCode::BAD_REQUEST,
                        json!({"error": "'suffix' must be a string"}),
                    ));
                }
            };
            let stop_strs = match body.get("stop") {
                None | Some(Value::Null) => Vec::new(),
                Some(Value::String(s)) => vec![s.clone()],
                Some(Value::Array(arr)) => {
                    let mut out = Vec::with_capacity(arr.len());
                    for item in arr {
                        let Some(s) = item.as_str() else {
                            return Ok(json_response(
                                StatusCode::BAD_REQUEST,
                                json!({"error": "'stop' must be a string or list of strings"}),
                            ));
                        };
                        out.push(s.to_string());
                    }
                    out
                }
                _ => {
                    return Ok(json_response(
                        StatusCode::BAD_REQUEST,
                        json!({"error": "'stop' must be a string or list of strings"}),
                    ));
                }
            };
            let raw_sampling = match parse_raw_sampling(&body, &state.rng_counter) {
                Ok(s) => s,
                Err(e) => return Ok(json_response(StatusCode::BAD_REQUEST, json!({"error": e}))),
            };
            let logprobs_top_k = match parse_logprobs_request(&body, true) {
                Ok(v) => v,
                Err(e) => return Ok(json_response(StatusCode::BAD_REQUEST, json!({"error": e}))),
            };

            let (prompt_tokens, echo_text) = match body.get("prompt") {
                Some(Value::String(s)) => {
                    let mut ids = Vec::new();
                    if let Some(ref suf) = suffix {
                        ids.push(FIM_PREFIX_ID);
                        if let Err(e) = state.tokenizer.tokenize_segment(s, true, &mut ids) {
                            return Ok(json_response(
                                StatusCode::BAD_REQUEST,
                                json!({"error": e}),
                            ));
                        }
                        ids.push(FIM_SUFFIX_ID);
                        if let Err(e) = state.tokenizer.tokenize_segment(suf, true, &mut ids) {
                            return Ok(json_response(
                                StatusCode::BAD_REQUEST,
                                json!({"error": e}),
                            ));
                        }
                        ids.push(FIM_MIDDLE_ID);
                    } else if let Err(e) = state.tokenizer.tokenize_segment(s, true, &mut ids) {
                        return Ok(json_response(StatusCode::BAD_REQUEST, json!({"error": e})));
                    }
                    (ids, s.clone())
                }
                Some(Value::Array(arr)) if !arr.is_empty() => {
                    if arr.iter().all(|v| v.is_i64()) {
                        let mut ids = Vec::with_capacity(arr.len());
                        for item in arr {
                            let n = item.as_i64().unwrap();
                            if n < 0 || (n as usize) >= VOCAB_SIZE {
                                return Ok(json_response(
                                    StatusCode::BAD_REQUEST,
                                    json!({"error": format!("Token ID {n} out of range")}),
                                ));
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
                                return Ok(json_response(
                                    StatusCode::BAD_REQUEST,
                                    json!({"error": e}),
                                ));
                            }
                            ids.push(FIM_SUFFIX_ID);
                            if let Err(e) = state.tokenizer.tokenize_segment(suf, true, &mut ids) {
                                return Ok(json_response(
                                    StatusCode::BAD_REQUEST,
                                    json!({"error": e}),
                                ));
                            }
                            ids.push(FIM_MIDDLE_ID);
                        } else if let Err(e) = state.tokenizer.tokenize_segment(s, true, &mut ids)
                        {
                            return Ok(json_response(
                                StatusCode::BAD_REQUEST,
                                json!({"error": e}),
                            ));
                        }
                        (ids, s.to_string())
                    } else {
                        return Ok(json_response(
                            StatusCode::BAD_REQUEST,
                            json!({"error": "'prompt' array must be a token-ID array or single-element string array"}),
                        ));
                    }
                }
                _ => {
                    return Ok(json_response(
                        StatusCode::BAD_REQUEST,
                        json!({"error": "'prompt' is required (string or token ID list)"}),
                    ));
                }
            };

            if prompt_tokens.is_empty() {
                return Ok(json_response(
                    StatusCode::BAD_REQUEST,
                    json!({"error": "'prompt' produced 0 tokens"}),
                ));
            }
            if prompt_tokens.len() >= state.max_context as usize {
                return Ok(json_response(
                    StatusCode::BAD_REQUEST,
                    json!({"error": format!(
                        "Prompt length {} exceeds max_context {}",
                        prompt_tokens.len(),
                        state.max_context
                    )}),
                ));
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
                    req_id,
                    created,
                    model_id,
                    include_usage,
                    if echo { Some(echo_text) } else { None },
                );
                let job = SchedJob {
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
                    return Ok(json_response(
                        StatusCode::SERVICE_UNAVAILABLE,
                        json!({"error": "GPU scheduler unavailable"}),
                    ));
                }
                match ready_rx.await {
                    Ok(Ok(())) => {
                        let body_stream = ChannelBody {
                            rx,
                            cancel: cancel_guard,
                        }
                        .boxed();
                        Ok(with_cors(Response::builder())
                            .status(StatusCode::OK)
                            .header("Content-Type", "text/event-stream")
                            .header("Cache-Control", "no-cache")
                            .body(body_stream)
                            .unwrap())
                    }
                    Ok(Err(e)) => {
                        cancel_guard.disarm();
                        Ok(json_response(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            json!({"error": e}),
                        ))
                    }
                    Err(_) => {
                        cancel_guard.disarm();
                        Ok(json_response(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            json!({"error": "generation task aborted"}),
                        ))
                    }
                }
            } else {
                let (done_tx, done_rx) = oneshot::channel::<Result<GenOutcome, String>>();
                let job = SchedJob {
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
                    return Ok(json_response(
                        StatusCode::SERVICE_UNAVAILABLE,
                        json!({"error": "GPU scheduler unavailable"}),
                    ));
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
                        Ok(json_response(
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
                        ))
                    }
                    Ok(Err(e)) => {
                        cancel_guard.disarm();
                        Ok(json_response(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            json!({"error": e}),
                        ))
                    }
                    Err(_) => {
                        cancel_guard.disarm();
                        Ok(json_response(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            json!({"error": "generation task aborted"}),
                        ))
                    }
                }
            }
        }
        _ => Ok(json_response(
            StatusCode::NOT_FOUND,
            json!({"error": format!("Unknown path {path}")}),
        )),
    }
}

fn discover_model_catalog(cfg: &CliArgs) -> Vec<ModelSpec> {
    let mut catalog = vec![ModelSpec {
        id: cfg.model.clone(),
        weights_dir: cfg.weights.clone(),
    }];
    let wpath = Path::new(&cfg.weights);
    if !cfg.uncensored {
        let unc_dir = wpath.join("uncensored");
        if unc_dir.join("manifest_int8.json").is_file()
            && !catalog
                .iter()
                .any(|m| m.id.eq_ignore_ascii_case("qwen4-35b-a3b-uncensored"))
        {
            catalog.push(ModelSpec {
                id: "qwen4-35b-a3b-uncensored".to_string(),
                weights_dir: unc_dir.to_string_lossy().into_owned(),
            });
        }
    } else if let Some(parent) = wpath.parent() {
        if parent.join("manifest_int8.json").is_file()
            && !catalog
                .iter()
                .any(|m| m.id.eq_ignore_ascii_case("qwen4-35b-a3b"))
        {
            catalog.push(ModelSpec {
                id: "qwen4-35b-a3b".to_string(),
                weights_dir: parent.to_string_lossy().into_owned(),
            });
        }
    }
    catalog
}

struct CliArgs {
    weights: String,
    tokenizer: String,
    uncensored: bool,
    host: String,
    port: u16,
    max_context: i32,
    max_batch: usize,
    max_thinking_tokens: usize,
    slot_ram_mib: Option<usize>,
    kv_dtype: String,
    use_mtp: bool,
    mtp_draft_steps: i32,
    mtp_adaptive: f32,
    mtp_cli_explicit: bool,
    mtp_shortlist: Option<i32>,
    prompt_lookup: Option<bool>,
    enable_vision: bool,
    loop_guard: bool,
    allowed_media_dir: Option<String>,
    model: String,
    log_turns: bool,
    bench_tokenizer: bool,
    dump_chat_tokens: bool,
}

fn default_repo_weights() -> String {
    let exe = env::current_exe().ok();
    if let Some(p) = exe {
        // server-rs/target/release/qwen-server -> repo/weights
        for anc in p.ancestors().skip(1) {
            let cand = anc.join("weights");
            if cand.is_dir() {
                return cand.to_string_lossy().into_owned();
            }
        }
    }
    "weights".to_string()
}

fn default_uncensored_weights(base_weights: &str) -> String {
    PathBuf::from(base_weights)
        .join("uncensored")
        .to_string_lossy()
        .into_owned()
}

fn default_tokenizer_dir(weights_dir: &str, uncensored: bool) -> String {
    let in_weights = std::path::Path::new(weights_dir);
    if in_weights.join("tiktoken.model").is_file()
        && in_weights.join("tokenizer_config.json").is_file()
    {
        return weights_dir.to_string();
    }
    let home = env::var("HOME").unwrap_or_else(|_| "/home/user".to_string());
    if uncensored {
        let unc_dir = PathBuf::from(&home)
            .join("models")
            .join("Qwen4-35B-Uncensored");
        if unc_dir.join("tiktoken.model").is_file()
            && unc_dir.join("tokenizer_config.json").is_file()
        {
            return unc_dir.to_string_lossy().into_owned();
        }
    }
    PathBuf::from(home)
        .join("models")
        .join("Qwen4-35B")
        .to_string_lossy()
        .into_owned()
}

const CLI_HELP: &str =
    "qwen-server: Pure-Rust OpenAI-compatible Continuous-Batching HTTP/SSE server statically linked to libqwen.a\n\
     Defaults: --host 100.68.32.19 --port 8089 --max-context 1048576 --max-batch 4 --max-thinking-tokens 0 --kv-dtype int8 --use-mtp --mtp-draft-steps 2 --mtp-adaptive 0.85 --mtp-shortlist 65536 --prompt-lookup --enable-vision --loop-guard --turn-log\n\
     Flags: --uncensored|--no-uncensored --weights DIR --tokenizer DIR --host IP --port N --max-context N --max-batch 1..4 --max-thinking-tokens N --slot-ram-mib N \
     --kv-dtype int8|bf16 --use-mtp|--no-mtp --mtp-draft-steps 1|2|3 --mtp-adaptive F --mtp-shortlist N \
     --prompt-lookup|--no-prompt-lookup --enable-vision|--no-vision --loop-guard|--no-loop-guard --allowed-media-dir DIR --model NAME --turn-log|--no-turn-log|--quiet [--bench-tokenizer] [--dump-chat-tokens]";

fn parse_cli() -> Result<CliArgs, String> {
    let weights_default = default_repo_weights();
    let env_d = env::var("QWEN_MTP_DRAFT_STEPS")
        .ok()
        .and_then(|s| s.parse::<i32>().ok())
        .filter(|d| (1..=3).contains(d))
        .unwrap_or(2);
    let env_ap = env::var("QWEN_MTP_ADAPTIVE")
        .ok()
        .and_then(|s| s.parse::<f32>().ok())
        .filter(|a| a.is_finite() && *a >= 0.0 && *a < 1.0)
        .unwrap_or(0.85);
    let env_lg = env::var("QWEN_LOOP_GUARD")
        .ok()
        .and_then(|s| s.parse::<i32>().ok())
        .map(|v| v != 0)
        .unwrap_or(true);
    let env_max_batch = env::var("QWEN_MAX_BATCH")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&b| (1..=QW_MAX_BATCH).contains(&b))
        .unwrap_or(QW_MAX_BATCH);
    let env_think_cap = env::var("QWEN_MAX_THINKING_TOKENS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    let env_uncensored = env::var("QWEN_UNCENSORED")
        .ok()
        .and_then(|s| s.parse::<i32>().ok())
        .map(|v| v != 0)
        .unwrap_or(false);

    let args: Vec<String> = env::args().skip(1).collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{CLI_HELP}");
        std::process::exit(0);
    }
    parse_cli_from(
        &args,
        &weights_default,
        env_d,
        env_ap,
        env_lg,
        env_max_batch,
        env_think_cap,
        env_uncensored,
    )
}

#[allow(clippy::too_many_arguments)]
fn parse_cli_from(
    args: &[String],
    weights_default: &str,
    env_d: i32,
    env_ap: f32,
    env_lg: bool,
    env_max_batch: usize,
    env_think_cap: usize,
    env_uncensored: bool,
) -> Result<CliArgs, String> {
    let mut weights_explicit = false;
    let mut tokenizer_explicit = false;
    let mut model_explicit = false;
    let mut cfg = CliArgs {
        weights: weights_default.to_string(),
        tokenizer: String::new(),
        uncensored: env_uncensored,
        host: "100.68.32.19".to_string(),
        port: 8089,
        max_context: 1_048_576,
        max_batch: env_max_batch,
        max_thinking_tokens: env_think_cap,
        slot_ram_mib: None,
        kv_dtype: "int8".to_string(),
        use_mtp: true,
        mtp_draft_steps: env_d,
        mtp_adaptive: env_ap,
        mtp_cli_explicit: false,
        mtp_shortlist: None,
        prompt_lookup: None,
        enable_vision: true,
        loop_guard: env_lg,
        allowed_media_dir: None,
        model: "qwen4-35b-a3b".to_string(),
        log_turns: true,
        bench_tokenizer: false,
        dump_chat_tokens: false,
    };

    let mut i = 0;
    while i < args.len() {
        let next_val = |idx: &mut usize, flag: &str| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match args[i].as_str() {
            "--uncensored" => cfg.uncensored = true,
            "--no-uncensored" => cfg.uncensored = false,
            "--weights" => {
                cfg.weights = next_val(&mut i, "--weights")?;
                weights_explicit = true;
            }
            "--tokenizer" => {
                cfg.tokenizer = next_val(&mut i, "--tokenizer")?;
                tokenizer_explicit = true;
            }
            "--host" => cfg.host = next_val(&mut i, "--host")?,
            "--port" => {
                cfg.port = next_val(&mut i, "--port")?
                    .parse()
                    .map_err(|_| "invalid --port".to_string())?
            }
            "--max-context" => {
                cfg.max_context = next_val(&mut i, "--max-context")?
                    .parse()
                    .map_err(|_| "invalid --max-context".to_string())?
            }
            "--max-batch" => {
                cfg.max_batch = next_val(&mut i, "--max-batch")?
                    .parse()
                    .map_err(|_| "invalid --max-batch".to_string())?;
            }
            "--max-thinking-tokens" => {
                cfg.max_thinking_tokens = next_val(&mut i, "--max-thinking-tokens")?
                    .parse()
                    .map_err(|_| "invalid --max-thinking-tokens".to_string())?;
            }
            "--slot-ram-mib" => {
                let mib: usize = next_val(&mut i, "--slot-ram-mib")?
                    .parse()
                    .map_err(|_| "invalid --slot-ram-mib".to_string())?;
                cfg.slot_ram_mib = Some(mib);
            }
            "--kv-dtype" => cfg.kv_dtype = next_val(&mut i, "--kv-dtype")?,
            "--use-mtp" => cfg.use_mtp = true,
            "--no-mtp" => cfg.use_mtp = false,
            "--mtp-draft-steps" => {
                cfg.mtp_draft_steps = next_val(&mut i, "--mtp-draft-steps")?
                    .parse()
                    .map_err(|_| "invalid --mtp-draft-steps".to_string())?;
                cfg.mtp_cli_explicit = true;
            }
            "--mtp-adaptive" => {
                cfg.mtp_adaptive = next_val(&mut i, "--mtp-adaptive")?
                    .parse()
                    .map_err(|_| "invalid --mtp-adaptive".to_string())?;
                cfg.mtp_cli_explicit = true;
            }
            "--mtp-shortlist" => {
                let v: i32 = next_val(&mut i, "--mtp-shortlist")?
                    .parse()
                    .map_err(|_| "invalid --mtp-shortlist".to_string())?;
                if v < 0 {
                    return Err("--mtp-shortlist must be >= 0".to_string());
                }
                cfg.mtp_shortlist = Some(v);
            }
            "--prompt-lookup" => cfg.prompt_lookup = Some(true),
            "--no-prompt-lookup" => cfg.prompt_lookup = Some(false),
            "--enable-vision" => cfg.enable_vision = true,
            "--no-vision" => cfg.enable_vision = false,
            "--loop-guard" => cfg.loop_guard = true,
            "--no-loop-guard" => cfg.loop_guard = false,
            "--allowed-media-dir" => {
                cfg.allowed_media_dir = Some(next_val(&mut i, "--allowed-media-dir")?)
            }
            "--model" => {
                cfg.model = next_val(&mut i, "--model")?;
                model_explicit = true;
            }
            "--turn-log" => cfg.log_turns = true,
            "--no-turn-log" | "--quiet" => cfg.log_turns = false,
            "--bench-tokenizer" => cfg.bench_tokenizer = true,
            "--dump-chat-tokens" => cfg.dump_chat_tokens = true,
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }
    if cfg.uncensored {
        if !weights_explicit {
            cfg.weights = default_uncensored_weights(weights_default);
        }
        if !model_explicit {
            cfg.model = "qwen4-35b-a3b-uncensored".to_string();
        }
    }
    if !tokenizer_explicit {
        cfg.tokenizer = default_tokenizer_dir(&cfg.weights, cfg.uncensored);
    }
    if cfg.max_context <= 0 {
        return Err(format!(
            "--max-context must be > 0, got {}",
            cfg.max_context
        ));
    }
    if !(1..=QW_MAX_BATCH).contains(&cfg.max_batch) {
        return Err(format!(
            "--max-batch must be in 1..={QW_MAX_BATCH}, got {}",
            cfg.max_batch
        ));
    }
    if cfg.kv_dtype != "bf16" && cfg.kv_dtype != "int8" {
        return Err(format!("invalid --kv-dtype: {}", cfg.kv_dtype));
    }
    if !(1..=3).contains(&cfg.mtp_draft_steps) {
        return Err("--mtp-draft-steps must be 1, 2, or 3".to_string());
    }
    if !cfg.mtp_adaptive.is_finite() || cfg.mtp_adaptive < 0.0 || cfg.mtp_adaptive >= 1.0 {
        return Err(format!(
            "--mtp-adaptive must be finite in [0.0, 1.0), got {}",
            cfg.mtp_adaptive
        ));
    }
    Ok(cfg)
}

#[tokio::main]
async fn main() {
    let cfg = match parse_cli() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("[server-rs] argument error: {e}");
            std::process::exit(2);
        }
    };

    let t0 = Instant::now();

    if cfg.bench_tokenizer || cfg.dump_chat_tokens {
        let tok = match Qwen4Tokenizer::load(&cfg.tokenizer) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("[server-rs] failed to load tokenizer: {e}");
                std::process::exit(1);
            }
        };
        let tok_ms = t0.elapsed().as_secs_f64() * 1000.0;

        if cfg.bench_tokenizer {
            let rss_mib = read_host_rss_bytes() as f64 / (1024.0 * 1024.0);
            println!(
                "Rust tokenizer load: {:.1} ms | vocab={} | Rust+Tok VmRSS: {:.1} MiB",
                tok_ms,
                tok.vocab_size(),
                rss_mib
            );
            return;
        }

        use std::io::Read;
        let mut stdin_buf = String::new();
        std::io::stdin().read_to_string(&mut stdin_buf).unwrap();
        let body: Value = serde_json::from_str(&stdin_buf).expect("invalid JSON on stdin");
        let parsed = prepare_chat_input(&tok, body, true, cfg.allowed_media_dir.as_deref())
            .expect("prepare_chat_input failed");
        println!("{}", serde_json::to_string(&parsed.prompt_tokens).unwrap());
        return;
    }

    let addr: SocketAddr = match format!("{}:{}", cfg.host, cfg.port).parse() {
        Ok(a) => a,
        Err(e) => {
            eprintln!(
                "[server-rs] invalid host:port ({}:{}): {e}",
                cfg.host, cfg.port
            );
            std::process::exit(2);
        }
    };

    let listener = match TcpListener::bind(addr).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("[server-rs] failed to bind {addr}: {e}");
            std::process::exit(1);
        }
    };

    // Overlap CPU tokenizer loading (~25 ms) behind GPU weight loading + KV prep (~2.3 s)!
    let tok_dir = cfg.tokenizer.clone();
    let tok_handle = std::thread::Builder::new()
        .name("qwen-tok-load".to_string())
        .spawn(move || {
            let tt = Instant::now();
            let res = Qwen4Tokenizer::load(&tok_dir);
            (res, tt.elapsed().as_secs_f64() * 1000.0)
        })
        .expect("failed to spawn tokenizer loader thread");

    let kv_code = if cfg.kv_dtype == "int8" || cfg.use_mtp || cfg.enable_vision {
        QW_KV_INT8
    } else {
        QW_KV_BF16
    };
    let kv_base = if kv_code == QW_KV_INT8 {
        "int8"
    } else {
        "bf16"
    };

    let mtp_override = if cfg.mtp_cli_explicit {
        Some((cfg.mtp_draft_steps, cfg.mtp_adaptive))
    } else {
        None
    };

    let slot_ram_budget = cfg
        .slot_ram_mib
        .map(|mib| mib.saturating_mul(1024 * 1024));

    if cfg.uncensored && !std::path::Path::new(&cfg.weights).is_dir() {
        eprintln!(
            "[server-rs] uncensored weights directory not found: {} (pack with tools/pack_weights.py --pack-runtime-int8 --src ~/models/Qwen4-35B-Uncensored --out weights/uncensored --reuse-from weights --base-src ~/models/Qwen4-35B)",
            cfg.weights
        );
        std::process::exit(1);
    }

    let eng = match QwenEngine::open(
        &cfg.weights,
        cfg.max_context,
        kv_code,
        cfg.use_mtp,
        cfg.mtp_draft_steps,
        mtp_override,
        cfg.mtp_shortlist,
        cfg.prompt_lookup,
        cfg.enable_vision,
        slot_ram_budget,
    ) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[server-rs] failed to open engine: {e}");
            std::process::exit(1);
        }
    };

    let (tok_res, tok_ms) = match tok_handle.join() {
        Ok(v) => v,
        Err(_) => {
            eprintln!("[server-rs] tokenizer loader thread panicked");
            std::process::exit(1);
        }
    };
    let tok = match tok_res {
        Ok(t) => t,
        Err(e) => {
            eprintln!("[server-rs] failed to load tokenizer: {e}");
            std::process::exit(1);
        }
    };

    let eff_max_batch = cfg.max_batch.min(eng.batch_max()).clamp(1, QW_MAX_BATCH);
    let (_, slot_budget_bytes) = eng.slot_ram_info();
    let kv_str = format!(
        "{kv_base}(slots={},ram={}MiB)",
        eng.slot_count(),
        slot_budget_bytes / (1024 * 1024)
    );

    let tel = EngineTelemetry::default();
    tel.max_batch_size
        .store(eff_max_batch as u64, Ordering::Relaxed);
    let mi = eng.mem_info(&tel).expect("qw_mem_info failed");
    let mem_snap = LiveMemSnapshot::new(mi.vram_used_bytes, mi.vram_total_bytes);
    let eff_pl = cfg.prompt_lookup.unwrap_or_else(|| {
        env::var("QWEN_PROMPT_LOOKUP")
            .ok()
            .and_then(|s| s.parse::<i32>().ok())
            .map(|v| v != 0)
            .unwrap_or(true)
    });
    let eff_sl = cfg.mtp_shortlist.unwrap_or_else(|| {
        env::var("QWEN_MTP_SHORTLIST")
            .ok()
            .and_then(|s| s.parse::<i32>().ok())
            .unwrap_or(65_536)
    });
    let mtp_str = if cfg.use_mtp {
        let pl_tag = if eff_pl { "pl=on" } else { "pl=off" };
        if cfg.mtp_adaptive > 0.0 && cfg.mtp_draft_steps > 1 {
            format!(
                "mtp=on(D={},adapt={:.2},sl={},{})",
                cfg.mtp_draft_steps, cfg.mtp_adaptive, eff_sl, pl_tag
            )
        } else {
            format!(
                "mtp=on(D={},sl={},{})",
                cfg.mtp_draft_steps, eff_sl, pl_tag
            )
        }
    } else {
        "mtp=off".to_string()
    };
    let vis_str = if cfg.enable_vision {
        "vision=on"
    } else {
        "vision=off"
    };
    let lg_str = if cfg.loop_guard {
        "loop_guard=on"
    } else {
        "loop_guard=off"
    };
    let log_str = if cfg.log_turns { "log=on" } else { "log=off" };
    let total_s = t0.elapsed().as_secs_f64();

    // Pre-resolve exact single-token ID for "\n" used during thinking-budget </think>\n injection.
    let mut nl_ids = Vec::new();
    let _ = tok.tokenize_segment("\n", false, &mut nl_ids);
    let nl_token_id = if nl_ids.len() == 1 {
        Some(nl_ids[0])
    } else {
        None
    };

    let model_catalog = discover_model_catalog(&cfg);
    let catalog_names: Vec<&str> = model_catalog.iter().map(|m| m.id.as_str()).collect();
    let engine_cfg = EngineOpenConfig {
        max_context: cfg.max_context,
        kv_code,
        use_mtp: cfg.use_mtp,
        mtp_draft_steps: cfg.mtp_draft_steps,
        mtp_override,
        mtp_shortlist: cfg.mtp_shortlist,
        prompt_lookup: cfg.prompt_lookup,
        enable_vision: cfg.enable_vision,
        slot_ram_budget,
    };

    eprintln!(
        "[server-rs] loaded in {:.2}s (tok {:.1}ms) | model={} (catalog=[{}]) | max_context={} | max_batch={} | kv={} | {} | {} | {} | {} | VRAM {:.2}/{:.2} GiB | VmRSS {:.2} GiB | listening on http://{}",
        total_s,
        tok_ms,
        cfg.model,
        catalog_names.join(", "),
        cfg.max_context,
        eff_max_batch,
        kv_str,
        mtp_str,
        vis_str,
        lg_str,
        log_str,
        mi.vram_used_bytes as f64 / 1073741824.0,
        mi.vram_total_bytes as f64 / 1073741824.0,
        mi.host_rss_bytes as f64 / 1073741824.0,
        addr
    );

    let (sched_tx, sched_rx) = mpsc::unbounded_channel::<SchedMsg>();
    let state = Arc::new(AppState {
        sched_tx,
        telemetry: tel,
        mem_snap,
        tokenizer: tok,
        nl_token_id,
        models: model_catalog,
        active_model_idx: AtomicUsize::new(0),
        engine_cfg,
        allowed_media_dir: cfg.allowed_media_dir,
        max_context: cfg.max_context,
        max_batch: eff_max_batch,
        max_thinking_tokens: cfg.max_thinking_tokens,
        use_mtp: cfg.use_mtp,
        mtp_draft_steps: cfg.mtp_draft_steps,
        vision_enabled: cfg.enable_vision,
        loop_guard: cfg.loop_guard,
        log_turns: cfg.log_turns,
        turn_counter: AtomicU64::new(0),
        rng_counter: AtomicU64::new(1),
    });

    let sched_state = state.clone();
    let sched_handle = std::thread::Builder::new()
        .name("qwen-gpu-sched".to_string())
        .spawn(move || run_gpu_scheduler(eng, sched_state, sched_rx))
        .expect("failed to spawn GPU scheduler thread");

    let conn_sem = Arc::new(Semaphore::new(MAX_CONCURRENT_CONNS));
    let mut conn_tasks: tokio::task::JoinSet<()> = tokio::task::JoinSet::new();
    let mut sigterm =
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();

    loop {
        tokio::select! {
            accept_res = listener.accept() => {
                while conn_tasks.try_join_next().is_some() {}
                let (stream, _peer) = match accept_res {
                    Ok(v) => v,
                    Err(e) => {
                        eprintln!("[server-rs] accept error: {e}");
                        continue;
                    }
                };
                let permit = match conn_sem.clone().try_acquire_owned() {
                    Ok(p) => p,
                    Err(_) => {
                        drop(stream);
                        continue;
                    }
                };
                let _ = stream.set_nodelay(true);
                let io = TokioIo::new(stream);
                let st = state.clone();
                conn_tasks.spawn(async move {
                    let _permit = permit;
                    let svc = service_fn(move |req| handle_request(req, st.clone()));
                    if let Err(e) = http1::Builder::new()
                        .timer(TokioTimer::new())
                        .header_read_timeout(Duration::from_secs(30))
                        .serve_connection(io, svc)
                        .await
                    {
                        if !e.is_incomplete_message() {
                            eprintln!("[server-rs] http error: {e}");
                        }
                    }
                });
            }
            _ = tokio::signal::ctrl_c() => {
                eprintln!("[server-rs] shutting down...");
                break;
            }
            _ = async {
                if let Some(ref mut s) = sigterm {
                    let _ = s.recv().await;
                } else {
                    std::future::pending::<()>().await;
                }
            } => {
                eprintln!("[server-rs] received SIGTERM, shutting down...");
                break;
            }
        }
    }

    drop(listener);
    conn_tasks.abort_all();
    let _ = state.sched_tx.send(SchedMsg::Shutdown);
    drop(state);
    let _ = sched_handle.join();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fmt_dur() {
        assert_eq!(fmt_dur(0.0012), "1.2ms");
        assert_eq!(fmt_dur(0.0564), "56ms");
        assert_eq!(fmt_dur(1.234), "1.23s");
    }

    #[test]
    fn test_sse_frame_builder_byte_exact_json_parity() {
        let req_id = "chatcmpl-12345";
        let created = 1_700_000_000u64;
        let model = "qwen4-35b-\"custom\"";
        let mut fb = SseFrameBuilder::new(req_id, created, model);

        let ref_sse = |val: Value| -> Vec<u8> {
            let mut s = String::from("data: ");
            s.push_str(&serde_json::to_string(&val).unwrap());
            s.push_str("\n\n");
            s.into_bytes()
        };

        // 1. Content chunk with quotes, backslashes, newlines, control chars, and emoji.
        let tricky = "line1\n\"quoted\" \\ \t \u{0007} 🚀 你好";
        let got_c = fb.encode_content(tricky);
        let exp_c = ref_sse(json!({
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {"content": tricky}, "finish_reason": Value::Null}]
        }));
        assert_eq!(&got_c[..], &exp_c[..]);

        // 1b. Exhaustive byte-exact JSON string parity across all 128 ASCII bytes + U+2028/2029/UTF-8.
        let mut all_ascii = String::with_capacity(140);
        for b in 0u8..=0x7F {
            all_ascii.push(b as char);
        }
        all_ascii.push_str("\u{00E9}\u{2028}\u{2029}你好🚀");
        let got_all = fb.encode_content(&all_ascii);
        let exp_all = ref_sse(json!({
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {"content": all_ascii}, "finish_reason": Value::Null}]
        }));
        assert_eq!(&got_all[..], &exp_all[..]);

        // 2. Reasoning chunk.
        let got_r = fb.encode_reasoning("step 1 -> step 2");
        let exp_r = ref_sse(json!({
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {"reasoning_content": "step 1 -> step 2"}, "finish_reason": Value::Null}]
        }));
        assert_eq!(&got_r[..], &exp_r[..]);

        // 3. Single-shot tool call chunk.
        let args_json = "{\"command\":\"echo \\\"hi\\\"\"}";
        let got_tc = fb.encode_tool_call(0, "call_abc", "bash", args_json);
        let exp_tc = ref_sse(json!({
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "id": "call_abc",
                        "type": "function",
                        "function": {"name": "bash", "arguments": args_json}
                    }]
                },
                "finish_reason": Value::Null
            }]
        }));
        assert_eq!(&got_tc[..], &exp_tc[..]);

        // 3b. Live streaming tool-call start + incremental argument delta chunks (OpenAI + Pi spec).
        let got_start = fb.encode_tool_call_start(1, "call_xyz", "edit");
        let exp_start = ref_sse(json!({
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "delta": {
                    "tool_calls": [{
                        "index": 1,
                        "id": "call_xyz",
                        "type": "function",
                        "function": {"name": "edit", "arguments": ""}
                    }]
                },
                "finish_reason": Value::Null
            }]
        }));
        assert_eq!(&got_start[..], &exp_start[..]);

        let got_args = fb.encode_tool_call_args(1, "{\"path\":\"foo.c\"");
        let exp_args = ref_sse(json!({
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "delta": {
                    "tool_calls": [{
                        "index": 1,
                        "function": {"arguments": "{\"path\":\"foo.c\""}
                    }]
                },
                "finish_reason": Value::Null
            }]
        }));
        assert_eq!(&got_args[..], &exp_args[..]);

        // 4. Finish chunk.
        let got_fin = fb.encode_finish("tool_calls");
        let exp_fin = ref_sse(json!({
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]
        }));
        assert_eq!(&got_fin[..], &exp_fin[..]);

        // 5. Usage chunk.
        let got_u = fb.encode_usage(1200, 85, 1100);
        let exp_u = ref_sse(json!({
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [],
            "usage": {
                "prompt_tokens": 1200,
                "completion_tokens": 85,
                "total_tokens": 1285,
                "prompt_tokens_details": {"cached_tokens": 1100}
            }
        }));
        assert_eq!(&got_u[..], &exp_u[..]);
    }

    #[test]
    fn test_stop_string_filter_streaming_and_utf8_boundaries() {
        let mut f = StopStringFilter::new(vec!["STOP".to_string(), "🚀END".to_string()]);
        let mut out = String::new();

        f.push_into("hello 🚀", &mut out);
        assert_eq!(out, "hell");
        out.clear();

        f.push_into(" world ST", &mut out);
        assert!(!f.hit);

        f.push_into("OP trailing", &mut out);
        assert!(f.hit);
        assert_eq!(out, "o 🚀 world ");
    }

    #[test]
    fn test_format_turn_log_cached_tool_mtp_and_effort() {
        let line = format_turn_log(&TurnLog {
            turn: 2,
            stream: true,
            status: "tool_calls",
            tool_calls: 1,
            effort: "xhigh",
            peak_batch: 1,
            n_slots: 2,
            slot_id: 1,
            switched_from: Some(0),
            prompt_len: 2310,
            cached_tokens: 2154,
            prefilled_tokens: 156,
            prefill_s: 0.04,
            n_images: 0,
            prep_s: 0.0005,
            wait_s: 0.0001,
            ttft_s: Some(0.042),
            completion_tokens: 148,
            reason_tokens: 92,
            budget_hit: false,
            decode_s: 0.56,
            use_mtp: true,
            mtp_drafted: 147,
            mtp_accepted: 118,
            lookup_drafted: 37,
            lookup_accepted: 34,
            pos: 2458,
            max_context: 1_048_576,
            vram_used_bytes: (22.99 * 1073741824.0) as u64,
            host_rss_bytes: (0.87 * 1073741824.0) as u64,
            total_s: 0.604,
        });
        assert!(line.starts_with("[server-rs] turn #2 [stream/tool_calls(1)] | effort=xhigh |"));
        assert!(line.contains("prompt=2310 (slot=0->1, cached=2154 93%, new=156 @ 3900 tok/s)"));
        assert!(!line.contains("prep="));
        assert!(!line.contains("wait="));
        assert!(line.contains("ttft=42ms"));
        assert!(line.contains("gen=148 tok (think=92) @ 262.5 tok/s"));
        assert!(line.contains("mtp=118/147 (80.3%)"));
        assert!(line.contains("lookup=34/37 (91.9%)"));
        assert!(line.contains("ctx=2458/1048576 (0.2%)"));
        assert!(line.contains("VRAM 22.99G RSS 0.87G"));
        assert!(line.contains("total=604ms"));
    }

    #[test]
    fn test_format_turn_log_batch_and_budget_hit() {
        let line = format_turn_log(&TurnLog {
            turn: 7,
            stream: true,
            status: "stop",
            tool_calls: 0,
            effort: "xhigh",
            peak_batch: 4,
            n_slots: 8,
            slot_id: 3,
            switched_from: None,
            prompt_len: 500,
            cached_tokens: 0,
            prefilled_tokens: 500,
            prefill_s: 0.1,
            n_images: 0,
            prep_s: 0.001,
            wait_s: 0.002,
            ttft_s: Some(0.11),
            completion_tokens: 120,
            reason_tokens: 64,
            budget_hit: true,
            decode_s: 0.8,
            use_mtp: true,
            mtp_drafted: 0,
            mtp_accepted: 0,
            lookup_drafted: 0,
            lookup_accepted: 0,
            pos: 620,
            max_context: 1_048_576,
            vram_used_bytes: (23.10 * 1073741824.0) as u64,
            host_rss_bytes: (1.50 * 1073741824.0) as u64,
            total_s: 0.91,
        });
        assert!(line.contains("effort=xhigh | batch=4 | prompt=500 (slot=3,"));
        assert!(line.contains("gen=120 tok (think=64, budget_hit)"));
    }

    #[test]
    fn test_format_turn_log_edge_cases() {
        let line = format_turn_log(&TurnLog {
            turn: 4,
            stream: false,
            status: "stop",
            tool_calls: 0,
            effort: "off",
            peak_batch: 1,
            n_slots: 1,
            slot_id: 0,
            switched_from: None,
            prompt_len: 1000,
            cached_tokens: 1000,
            prefilled_tokens: 0,
            prefill_s: 0.0,
            n_images: 2,
            prep_s: 0.015,
            wait_s: 0.25,
            ttft_s: Some(0.266),
            completion_tokens: 1,
            reason_tokens: 0,
            budget_hit: false,
            decode_s: 0.0,
            use_mtp: false,
            mtp_drafted: 0,
            mtp_accepted: 0,
            lookup_drafted: 0,
            lookup_accepted: 0,
            pos: 1001,
            max_context: 1_048_576,
            vram_used_bytes: (23.00 * 1073741824.0) as u64,
            host_rss_bytes: (1.00 * 1073741824.0) as u64,
            total_s: 0.268,
        });
        assert!(line.contains("[sync/stop] | effort=off |"));
        assert!(line.contains("prompt=1000 (cached=1000 100%, new=0, img=2)"));
        assert!(line.contains("prep=15ms | wait=250ms | ttft=266ms"));
        assert!(line.contains("gen=1 tok | ctx="));
        assert!(!line.contains("mtp="));
        assert!(!line.contains("lookup="));
    }

    #[test]
    fn test_parse_thinking_budget_precedence_and_validation() {
        assert_eq!(parse_thinking_budget(&json!({}), 0).unwrap(), 0);
        assert_eq!(parse_thinking_budget(&json!({}), 128).unwrap(), 128);
        assert_eq!(
            parse_thinking_budget(&json!({"thinking_budget": 64}), 128).unwrap(),
            64
        );
        assert_eq!(
            parse_thinking_budget(&json!({"thinking_budget": 0}), 128).unwrap(),
            0
        );
        assert_eq!(
            parse_thinking_budget(&json!({"reasoning": {"max_tokens": 96}}), 0).unwrap(),
            96
        );
        assert_eq!(
            parse_thinking_budget(&json!({"chat_template_kwargs": {"thinking_budget": 48}}), 0)
                .unwrap(),
            48
        );
        assert_eq!(
            parse_thinking_budget(
                &json!({
                    "thinking_budget": 32,
                    "reasoning": {"max_tokens": 96},
                    "chat_template_kwargs": {"thinking_budget": 48}
                }),
                128
            )
            .unwrap(),
            32
        );
        assert!(parse_thinking_budget(&json!({"thinking_budget": -5}), 0).is_err());
        assert!(parse_thinking_budget(&json!({"reasoning": {"max_tokens": "bad"}}), 0).is_err());
    }

    #[test]
    fn test_mode_aware_qwen4_sampling_defaults_and_greedy_safeguard() {
        let ctr = AtomicU64::new(1);

        let raw_empty = parse_raw_sampling(&json!({}), &ctr).unwrap();
        let s_think = raw_empty.resolve("high");
        assert!((s_think.temperature - 1.0).abs() < 1e-6);
        assert!((s_think.top_p - 0.95).abs() < 1e-6);
        assert_eq!(s_think.top_k, 20);
        assert!((s_think.min_p - 0.0).abs() < 1e-6);
        assert!((s_think.presence_penalty - 0.5).abs() < 1e-6);

        let s_off = raw_empty.resolve("off");
        assert!((s_off.temperature - 0.7).abs() < 1e-6);
        assert!((s_off.top_p - 0.80).abs() < 1e-6);
        assert_eq!(s_off.top_k, 20);
        assert!((s_off.presence_penalty - 1.5).abs() < 1e-6);

        let raw_greedy = parse_raw_sampling(&json!({"temperature": 0.0}), &ctr).unwrap();
        assert_eq!(raw_greedy.resolve("off").presence_penalty, 0.0);
        assert_eq!(raw_greedy.resolve("xhigh").presence_penalty, 0.0);

        let raw_ov = parse_raw_sampling(
            &json!({"temperature": 0.8, "top_p": 0.9, "top_k": 40, "presence_penalty": 0.0}),
            &ctr,
        )
        .unwrap();
        let s_ov = raw_ov.resolve("off");
        assert!((s_ov.temperature - 0.8).abs() < 1e-6);
        assert!((s_ov.top_p - 0.9).abs() < 1e-6);
        assert_eq!(s_ov.top_k, 40);
        assert_eq!(s_ov.presence_penalty, 0.0);

        let raw_greedy_pp =
            parse_raw_sampling(&json!({"temperature": 0.0, "presence_penalty": 0.8}), &ctr)
                .unwrap();
        assert!((raw_greedy_pp.resolve("off").presence_penalty - 0.8).abs() < 1e-6);

        let raw_nulls = parse_raw_sampling(
            &json!({"top_p": null, "top_k": null, "presence_penalty": null}),
            &ctr,
        )
        .unwrap();
        let s_null = raw_nulls.resolve("off");
        assert!((s_null.top_p - 1.0).abs() < 1e-6);
        assert_eq!(s_null.top_k, 0);
        assert_eq!(s_null.presence_penalty, 0.0);
    }

    #[test]
    fn test_repetition_loop_guard_exact_cycles_and_no_false_positives() {
        let mut g1 = RepetitionLoopGuard::new(true, 512);
        for _ in 0..100 {
            assert!(g1.push(42).is_none());
        }
        for i in 1000..1300 {
            assert!(g1.push(i).is_none());
        }
        let mut hit1 = None;
        for _ in 0..272 {
            if let Some(h) = g1.push(77) {
                hit1 = Some(h);
                break;
            }
        }
        let h1 = hit1.expect("expected 1-token loop trigger");
        assert_eq!(h1.period, 1);
        assert!(h1.repeats >= 256);

        let mut g2 = RepetitionLoopGuard::new(true, 512);
        for i in 0..50 {
            assert!(g2.push(10_000 + i).is_none());
        }
        let mut hit2 = None;
        for _ in 0..20 {
            for k in 0..17 {
                if let Some(h) = g2.push(500 + k) {
                    hit2 = Some(h);
                    break;
                }
            }
            if hit2.is_some() {
                break;
            }
        }
        let h2 = hit2.expect("expected 17-token cycle trigger");
        assert_eq!(h2.period, 17);
        assert!(h2.repeats >= 15);

        let mut g3 = RepetitionLoopGuard::new(true, 1024);
        for _ in 0..5 {
            for k in 0..128 {
                assert!(g3.push(2000 + k).is_none());
            }
        }
        let mut hit3 = None;
        for k in 0..128 {
            if let Some(h) = g3.push(2000 + k) {
                hit3 = Some(h);
                break;
            }
        }
        let h3 = hit3.expect("expected 128-token cycle trigger on 6th copy");
        assert_eq!(h3.period, 128);
        assert_eq!(h3.repeats, 6);

        let mut g4 = RepetitionLoopGuard::new(true, 1024);
        for idx in 0..60 {
            for tok in [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 1000 + idx] {
                assert!(g4.push(tok).is_none());
            }
        }

        let mut g_off = RepetitionLoopGuard::new(false, 512);
        for _ in 0..512 {
            assert!(g_off.push(7).is_none());
        }
    }

    #[tokio::test]
    async fn test_hyper_mid_prefill_disconnect_sets_cancel_flag() {
        use tokio::io::AsyncWriteExt;
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let cancel_flag = Arc::new(AtomicI32::new(0));
        let flag_srv = cancel_flag.clone();
        let (entered_tx, entered_rx) = oneshot::channel::<()>();
        let entered_tx = Arc::new(std::sync::Mutex::new(Some(entered_tx)));

        let srv_task = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let io = TokioIo::new(stream);
            let svc = service_fn(move |_req: Request<Incoming>| {
                let flag = flag_srv.clone();
                let etx = entered_tx.clone();
                async move {
                    let _guard = CancelDropGuard::new(flag);
                    if let Some(tx) = etx.lock().unwrap().take() {
                        let _ = tx.send(());
                    }
                    // Simulate long prefill awaiting ready_rx.
                    std::future::pending::<()>().await;
                    Ok::<Response<BoxBody>, Infallible>(json_response(StatusCode::OK, json!({})))
                }
            });
            let _ = http1::Builder::new().serve_connection(io, svc).await;
        });

        let mut client = tokio::net::TcpStream::connect(addr).await.unwrap();
        client
            .write_all(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}")
            .await
            .unwrap();
        entered_rx.await.unwrap();
        assert_eq!(cancel_flag.load(Ordering::Acquire), 0);

        // Client aborts connection mid-prefill.
        drop(client);
        let t0 = Instant::now();
        while cancel_flag.load(Ordering::Acquire) == 0 && t0.elapsed() < Duration::from_secs(1) {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(
            cancel_flag.load(Ordering::Acquire),
            1,
            "Hyper disconnect must immediately set cancel_flag via CancelDropGuard"
        );
        let _ = srv_task.await;
    }

    #[test]
    fn test_sched_shutdown_msg_wakes_blocked_thread_with_live_senders() {
        let (tx, mut rx) = mpsc::unbounded_channel::<SchedMsg>();
        // Simulate idle keep-alive HTTP connection tasks holding cloned senders.
        let _keepalive_clone_1 = tx.clone();
        let _keepalive_clone_2 = tx.clone();

        let t0 = Instant::now();
        let handle = std::thread::spawn(move || loop {
            match rx.blocking_recv() {
                Some(SchedMsg::Shutdown) | None => break,
                Some(SchedMsg::Job(_))
                | Some(SchedMsg::GetSlots(_))
                | Some(SchedMsg::ClearSlot(_)) => {}
            }
        });

        tx.send(SchedMsg::Shutdown).unwrap();
        handle.join().expect("scheduler thread panicked");
        assert!(
            t0.elapsed() < Duration::from_millis(250),
            "shutdown took too long: {:?}",
            t0.elapsed()
        );
    }

    #[test]
    fn test_sse_emitter_coalesces_zero_copy_utf8_and_split_multibyte_bursts() {
        let (tx, mut rx) = mpsc::unbounded_channel::<Bytes>();
        let mut sse = SseEmitter::new(Some(SseStreamSink::new(
            tx,
            "chatcmpl-test",
            1_700_000_000,
            "qwen4",
            false,
        )));
        let mut dec = Utf8StreamDecoder::default();
        let mut scratch = String::new();
        let mut disc = false;

        // Zero-copy valid ASCII + split 4-byte emoji "🚀" across 2 tokens in one coalesced burst!
        let emoji = "🚀".as_bytes();
        let chunks: [&[u8]; 4] = [b"42", b" ", &emoji[..2], &emoji[2..]];
        let mut acc = String::new();
        for raw in chunks {
            let piece = dec.push_str(raw, &mut scratch);
            if !piece.is_empty() {
                acc.push_str(piece);
                sse.emit_content(piece, true, &mut disc);
            }
        }
        sse.flush(&mut disc);
        assert_eq!(acc, "42 🚀");
        assert!(!disc);

        // Must have produced EXACTLY ONE coalesced SSE frame containing "42 🚀"!
        let frame = rx.try_recv().expect("expected coalesced SSE frame");
        assert!(rx.try_recv().is_err(), "expected exactly 1 coalesced frame");
        let s = std::str::from_utf8(&frame).unwrap();
        let ev: Value = serde_json::from_str(s.strip_prefix("data: ").unwrap().trim()).unwrap();
        assert_eq!(ev["choices"][0]["delta"]["content"], "42 🚀");
    }

    #[test]
    fn test_cli_uncensored_flag_defaults_and_overrides() {
        let parse = |args: &[&str], env_unc: bool| -> CliArgs {
            let owned: Vec<String> = args.iter().map(|s| (*s).to_string()).collect();
            parse_cli_from(&owned, "/repo/weights", 2, 0.85, true, 4, 0, env_unc).unwrap()
        };

        let base = parse(&[], false);
        assert!(!base.uncensored);
        assert_eq!(base.weights, "/repo/weights");
        assert_eq!(base.model, "qwen4-35b-a3b");

        let unc = parse(&["--uncensored"], false);
        assert!(unc.uncensored);
        assert_eq!(unc.weights, "/repo/weights/uncensored");
        assert_eq!(unc.model, "qwen4-35b-a3b-uncensored");

        let custom = parse(
            &["--uncensored", "--weights", "/custom/w", "--model", "npc-v1"],
            false,
        );
        assert!(custom.uncensored);
        assert_eq!(custom.weights, "/custom/w");
        assert_eq!(custom.model, "npc-v1");

        let env_on = parse(&[], true);
        assert!(env_on.uncensored);
        assert_eq!(env_on.weights, "/repo/weights/uncensored");
        assert_eq!(env_on.model, "qwen4-35b-a3b-uncensored");

        let env_overridden = parse(&["--no-uncensored"], true);
        assert!(!env_overridden.uncensored);
        assert_eq!(env_overridden.weights, "/repo/weights");
        assert_eq!(env_overridden.model, "qwen4-35b-a3b");
    }

    #[test]
    fn test_extended_sampling_logprobs_stop_matched_and_cors() {
        let ctr = AtomicU64::new(1);
        let rs = parse_raw_sampling(
            &json!({
                "temperature": 0.5,
                "frequency_penalty": 0.75,
                "repetition_penalty": 1.25,
                "logit_bias": {"42": 150.0, "99": -120.0}
            }),
            &ctr,
        )
        .unwrap();
        let ext = rs.into_ext();
        assert!(ext.is_active());
        assert!((ext.frequency_penalty - 0.75).abs() < 1e-6);
        assert!((ext.repetition_penalty - 1.25).abs() < 1e-6);
        assert_eq!(ext.bias_ids.len(), 2);
        // Verify clamping to [-100.0, 100.0]
        for (&id, &val) in ext.bias_ids.iter().zip(ext.bias_vals.iter()) {
            if id == 42 {
                assert!((val - 100.0).abs() < 1e-6);
            } else {
                assert_eq!(id, 99);
                assert!((val + 100.0).abs() < 1e-6);
            }
        }
        // Invalid token ID rejected
        assert!(parse_raw_sampling(&json!({"logit_bias": {"999999": 1.0}}), &ctr).is_err());
        assert!(parse_raw_sampling(&json!({"repetition_penalty": -0.5}), &ctr).is_err());

        // Logprobs parsing (chat & legacy completions)
        assert_eq!(parse_logprobs_request(&json!({}), false).unwrap(), None);
        assert_eq!(
            parse_logprobs_request(&json!({"logprobs": true}), false).unwrap(),
            Some(0)
        );
        assert_eq!(
            parse_logprobs_request(&json!({"logprobs": true, "top_logprobs": 5}), false).unwrap(),
            Some(5)
        );
        assert_eq!(
            parse_logprobs_request(&json!({"logprobs": false, "top_logprobs": 5}), false).unwrap(),
            None
        );
        assert!(parse_logprobs_request(&json!({"logprobs": true, "top_logprobs": 25}), false).is_err());
        assert_eq!(
            parse_logprobs_request(&json!({"logprobs": 3}), true).unwrap(),
            Some(3)
        );
        assert!(parse_logprobs_request(&json!({"logprobs": 21}), true).is_err());

        // StopStringFilter captures exact matched stop sequence
        let mut sf = StopStringFilter::new(vec!["END".to_string(), "STOP".to_string()]);
        let mut out = String::new();
        sf.push_into("hello STOP world", &mut out);
        assert!(sf.hit);
        assert_eq!(out, "hello ");
        assert_eq!(sf.matched.as_deref(), Some("STOP"));

        // Logprobs formatting
        let rec = TokenLogprobRecord {
            token: "Paris".to_string(),
            bytes: b"Paris".to_vec(),
            logprob: -0.05,
            top_logprobs: vec![
                ("Paris".to_string(), b"Paris".to_vec(), -0.05),
                ("Lyon".to_string(), b"Lyon".to_vec(), -3.2),
            ],
            text_offset: 12,
        };
        let chat_lp = format_chat_logprob_entry(&rec);
        assert_eq!(chat_lp["token"], "Paris");
        assert_eq!(chat_lp["top_logprobs"].as_array().unwrap().len(), 2);
        let cmpl_lp = format_completion_logprobs(&[rec]);
        assert_eq!(cmpl_lp["tokens"], json!(["Paris"]));
        assert_eq!(cmpl_lp["text_offset"], json!([12]));
        assert!(cmpl_lp["top_logprobs"][0]["Paris"].as_f64().unwrap() < 0.0);

        // CORS headers present on json_response
        let resp = json_response(StatusCode::OK, json!({"ok": true}));
        assert_eq!(
            resp.headers()
                .get("Access-Control-Allow-Origin")
                .unwrap()
                .to_str()
                .unwrap(),
            "*"
        );
        assert!(resp
            .headers()
            .get("Access-Control-Allow-Headers")
            .unwrap()
            .to_str()
            .unwrap()
            .contains("anthropic-version"));
    }
}
