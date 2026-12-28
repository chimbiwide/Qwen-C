use super::sse::{SseStreamSink, TokenLogprobRecord};
use crate::tools::ToolCallDelta;

#[derive(Clone, Copy, PartialEq, Eq)]
enum SseCoalesceKind {
    None,
    Reasoning,
    Content,
    ToolArgs(usize),
}

/// Separate SSE sink + multi-token burst coalescer so `ActiveReq` can borrow `dec_*` / `utf8_scratch`
/// and `&mut self.sse` disjointly without ever copying or shadowing zero-copy `&str` slices!
pub struct SseEmitter {
    sink: Option<SseStreamSink>,
    coalesce_kind: SseCoalesceKind,
    coalesce_buf: String,
}

impl SseEmitter {
    pub fn new(sink: Option<SseStreamSink>) -> Self {
        Self {
            sink,
            coalesce_kind: SseCoalesceKind::None,
            coalesce_buf: String::new(),
        }
    }

    #[inline]
    pub fn is_some(&self) -> bool {
        self.sink.is_some()
    }

    #[inline]
    pub fn is_closed(&self) -> bool {
        self.sink.as_ref().map_or(false, |s| s.tx.is_closed())
    }

    #[inline]
    pub fn send_start(
        &mut self,
        prompt_tokens: usize,
        cached_tokens: usize,
        disconnected: &mut bool,
    ) {
        if let Some(ref mut s) = self.sink {
            s.send_start(prompt_tokens, cached_tokens, disconnected);
        }
    }

    #[inline]
    pub fn flush(&mut self, disconnected: &mut bool) {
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
    pub fn emit_reasoning(&mut self, text: &str, coalesce: bool, disconnected: &mut bool) {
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
    pub fn emit_content(&mut self, text: &str, coalesce: bool, disconnected: &mut bool) {
        self.emit_content_with_lp(text, None, coalesce, disconnected);
    }

    #[inline]
    pub fn emit_content_with_lp(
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

    pub fn emit_tool_deltas(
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
    pub fn send_final(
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
