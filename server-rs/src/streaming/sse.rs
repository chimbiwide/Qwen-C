use bytes::{BufMut, Bytes, BytesMut};
use hyper::body::Frame;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::pin::Pin;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};
use tokio::sync::mpsc;

use crate::anthropic::AnthropicSseTranslator;
use crate::ffi::{QwTokenLogprobs, QW_MAX_TOP_LOGPROBS};
use crate::responses::ResponsesSseTranslator;
use crate::tokenizer::Qwen4Tokenizer;
use crate::tools::ToolCallDelta;

const SSE_SLAB_BYTES: usize = 8192;

/// Drop guard that immediately signals mid-prefill / mid-stream cancellation when Hyper drops an
/// aborted request future or streaming response body on client TCP disconnect.
pub struct CancelDropGuard {
    flag: Arc<AtomicI32>,
    armed: bool,
}

impl CancelDropGuard {
    pub fn new(flag: Arc<AtomicI32>) -> Self {
        Self { flag, armed: true }
    }

    #[inline]
    pub fn disarm(&mut self) {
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

pub struct ChannelBody {
    pub rx: mpsc::UnboundedReceiver<Bytes>,
    pub cancel: CancelDropGuard,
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
pub(super) struct SseFrameBuilder {
    buf: BytesMut,
    /// `data: {"id":"...","object":"chat.completion.chunk","created":123,"model":"...","choices":[`
    base_head: Vec<u8>,
    /// `base_head` + `{"index":0,"delta":{`
    chunk_head: Vec<u8>,
}

impl SseFrameBuilder {
    pub(super) fn new(req_id: &str, created: u64, model_id: &str) -> Self {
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
    pub(super) fn encode_content(&mut self, text: &str) -> Bytes {
        self.encode_text_delta(b"\"content\":", text)
    }

    #[inline]
    pub(super) fn encode_reasoning(&mut self, text: &str) -> Bytes {
        self.encode_text_delta(b"\"reasoning_content\":", text)
    }

    /// OpenAI streaming tool-call initial chunk (`index`, `id`, `type:"function"`, `function:{name, arguments:""}`).
    pub(super) fn encode_tool_call_start(&mut self, index: usize, id: &str, name: &str) -> Bytes {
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
    pub(super) fn encode_tool_call_args(&mut self, index: usize, arguments_delta: &str) -> Bytes {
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
    pub(super) fn encode_tool_call(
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

    pub(super) fn encode_finish(&mut self, finish_reason: &str) -> Bytes {
        self.ensure_cap(self.chunk_head.len() + finish_reason.len() * 6 + 32);
        self.buf.extend_from_slice(&self.chunk_head);
        self.buf.extend_from_slice(b"},\"finish_reason\":");
        write_json_str_bytes(&mut self.buf, finish_reason);
        self.buf.extend_from_slice(b"}]}\n\n");
        self.buf.split().freeze()
    }

    pub(super) fn encode_usage(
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
pub struct TokenLogprobRecord {
    pub token: String,
    pub bytes: Vec<u8>,
    pub logprob: f32,
    pub top_logprobs: Vec<(String, Vec<u8>, f32)>,
    pub text_offset: usize,
}

pub fn build_token_logprob_record(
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

pub fn format_chat_logprob_entry(rec: &TokenLogprobRecord) -> Value {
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

pub fn format_completion_logprobs(records: &[TokenLogprobRecord]) -> Value {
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

pub struct SseStreamSink {
    pub(crate) tx: mpsc::UnboundedSender<Bytes>,
    proto: StreamProtocol,
}

impl SseStreamSink {
    pub fn new(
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

    pub fn new_completions(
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

    pub fn new_anthropic(tx: mpsc::UnboundedSender<Bytes>, msg_id: String, model_id: String) -> Self {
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

    pub fn new_responses(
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

    pub(super) fn send_start(
        &mut self,
        prompt_tokens: usize,
        cached_tokens: usize,
        disconnected: &mut bool,
    ) {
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
    pub(super) fn send_content(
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
    pub(super) fn send_reasoning(&mut self, text: &str, disconnected: &mut bool) {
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

    pub(super) fn send_tool_deltas(&mut self, deltas: &[ToolCallDelta], disconnected: &mut bool) {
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
    pub(super) fn send_final(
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
