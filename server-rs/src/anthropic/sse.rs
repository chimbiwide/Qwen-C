use serde_json::{json, Value};
use std::fmt::Write as _;

use super::translate::map_anthropic_stop_reason;
use crate::tools::ToolCallDelta;

fn push_sse_event(out: &mut String, event: &str, payload: &Value) {
    let data = serde_json::to_string(payload).unwrap_or_else(|_| "{}".to_string());
    let _ = write!(out, "event: {event}\ndata: {data}\n\n");
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveBlock {
    Thinking { index: usize },
    Text { index: usize },
    ToolUse { index: usize, tool_index: usize },
}

impl ActiveBlock {
    fn index(self) -> usize {
        match self {
            Self::Thinking { index } | Self::Text { index } | Self::ToolUse { index, .. } => index,
        }
    }
}

#[derive(Debug, Default)]
pub struct AnthropicSseTranslator {
    next_block_index: usize,
    active_block: Option<ActiveBlock>,
    finished: bool,
}

impl AnthropicSseTranslator {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn emit_message_start(
        &self,
        msg_id: &str,
        model: &str,
        prompt_tokens: usize,
        cached_tokens: usize,
    ) -> String {
        let mut out = String::with_capacity(384);
        push_sse_event(
            &mut out,
            "message_start",
            &json!({
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": [],
                    "stop_reason": null,
                    "stop_sequence": null,
                    "usage": {
                        "input_tokens": prompt_tokens.saturating_sub(cached_tokens),
                        "cache_read_input_tokens": cached_tokens,
                        "cache_creation_input_tokens": 0,
                        "output_tokens": 0
                    }
                }
            }),
        );
        push_sse_event(&mut out, "ping", &json!({"type": "ping"}));
        out
    }

    fn close_active_block(&mut self, out: &mut String) {
        if let Some(block) = self.active_block.take() {
            push_sse_event(
                out,
                "content_block_stop",
                &json!({
                    "type": "content_block_stop",
                    "index": block.index()
                }),
            );
        }
    }

    pub fn push_thinking(&mut self, delta: &str) -> String {
        if delta.is_empty() || self.finished {
            return String::new();
        }
        let mut out = String::with_capacity(delta.len() + 192);
        let index = match self.active_block {
            Some(ActiveBlock::Thinking { index }) => index,
            _ => {
                self.close_active_block(&mut out);
                let idx = self.next_block_index;
                self.next_block_index += 1;
                self.active_block = Some(ActiveBlock::Thinking { index: idx });
                push_sse_event(
                    &mut out,
                    "content_block_start",
                    &json!({
                        "type": "content_block_start",
                        "index": idx,
                        "content_block": {
                            "type": "thinking",
                            "thinking": ""
                        }
                    }),
                );
                idx
            }
        };
        push_sse_event(
            &mut out,
            "content_block_delta",
            &json!({
                "type": "content_block_delta",
                "index": index,
                "delta": {
                    "type": "thinking_delta",
                    "thinking": delta
                }
            }),
        );
        out
    }

    pub fn push_text(&mut self, delta: &str) -> String {
        if delta.is_empty() || self.finished {
            return String::new();
        }
        let mut out = String::with_capacity(delta.len() + 192);
        let index = match self.active_block {
            Some(ActiveBlock::Text { index }) => index,
            _ => {
                self.close_active_block(&mut out);
                let idx = self.next_block_index;
                self.next_block_index += 1;
                self.active_block = Some(ActiveBlock::Text { index: idx });
                push_sse_event(
                    &mut out,
                    "content_block_start",
                    &json!({
                        "type": "content_block_start",
                        "index": idx,
                        "content_block": {
                            "type": "text",
                            "text": ""
                        }
                    }),
                );
                idx
            }
        };
        push_sse_event(
            &mut out,
            "content_block_delta",
            &json!({
                "type": "content_block_delta",
                "index": index,
                "delta": {
                    "type": "text_delta",
                    "text": delta
                }
            }),
        );
        out
    }

    pub fn push_tool_delta(&mut self, td: &ToolCallDelta) -> String {
        if self.finished {
            return String::new();
        }
        let mut out = String::with_capacity(256);
        match td {
            ToolCallDelta::Start { index, id, name } => {
                self.close_active_block(&mut out);
                let block_idx = self.next_block_index;
                self.next_block_index += 1;
                self.active_block = Some(ActiveBlock::ToolUse {
                    index: block_idx,
                    tool_index: *index,
                });
                push_sse_event(
                    &mut out,
                    "content_block_start",
                    &json!({
                        "type": "content_block_start",
                        "index": block_idx,
                        "content_block": {
                            "type": "tool_use",
                            "id": id,
                            "name": name,
                            "input": {}
                        }
                    }),
                );
            }
            ToolCallDelta::Arguments { index, arguments } => {
                if arguments.is_empty() {
                    return String::new();
                }
                if let Some(ActiveBlock::ToolUse {
                    index: block_idx,
                    tool_index,
                }) = self.active_block
                {
                    if tool_index == *index {
                        push_sse_event(
                            &mut out,
                            "content_block_delta",
                            &json!({
                                "type": "content_block_delta",
                                "index": block_idx,
                                "delta": {
                                    "type": "input_json_delta",
                                    "partial_json": arguments
                                }
                            }),
                        );
                    }
                }
            }
        }
        out
    }

    pub fn finish(
        &mut self,
        finish_reason: &str,
        stop_sequence: Option<&str>,
        output_tokens: usize,
    ) -> String {
        if self.finished {
            return String::new();
        }
        self.finished = true;
        let mut out = String::with_capacity(256);
        self.close_active_block(&mut out);

        let stop_reason = map_anthropic_stop_reason(finish_reason, stop_sequence.is_some());
        let stop_seq_val = match stop_sequence {
            Some(s) => Value::String(s.to_string()),
            None => Value::Null,
        };
        push_sse_event(
            &mut out,
            "message_delta",
            &json!({
                "type": "message_delta",
                "delta": {
                    "stop_reason": stop_reason,
                    "stop_sequence": stop_seq_val
                },
                "usage": {
                    "output_tokens": output_tokens
                }
            }),
        );
        push_sse_event(&mut out, "message_stop", &json!({"type": "message_stop"}));
        out
    }
}
