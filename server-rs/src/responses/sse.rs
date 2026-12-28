use serde_json::{json, Value};
use std::fmt::Write as _;

use super::translate::id_suffix;
use crate::tools::ToolCallDelta;

fn push_sse_event(out: &mut String, event: &str, payload: &Value) {
    let data = serde_json::to_string(payload).unwrap_or_else(|_| "{}".to_string());
    let _ = write!(out, "event: {event}\ndata: {data}\n\n");
}

enum ActiveItem {
    Reasoning {
        item_id: String,
        output_index: usize,
        text: String,
    },
    Message {
        item_id: String,
        output_index: usize,
        text: String,
    },
    FunctionCall {
        item_id: String,
        output_index: usize,
        tool_index: usize,
        call_id: String,
        name: String,
        arguments: String,
    },
}

pub struct ResponsesSseTranslator {
    resp_id: String,
    created_at: u64,
    model: String,
    sequence_number: u64,
    active_item: Option<ActiveItem>,
    completed_outputs: Vec<Value>,
    accumulated_output_text: String,
    reasoning_count: usize,
    message_count: usize,
    finished: bool,
}

impl ResponsesSseTranslator {
    pub fn new(resp_id: impl Into<String>, created_at: u64, model: impl Into<String>) -> Self {
        Self {
            resp_id: resp_id.into(),
            created_at,
            model: model.into(),
            sequence_number: 0,
            active_item: None,
            completed_outputs: Vec::new(),
            accumulated_output_text: String::new(),
            reasoning_count: 0,
            message_count: 0,
            finished: false,
        }
    }

    fn next_seq(&mut self) -> u64 {
        let s = self.sequence_number;
        self.sequence_number += 1;
        s
    }

    fn in_progress_response(&self) -> Value {
        json!({
            "id": self.resp_id,
            "object": "response",
            "created_at": self.created_at,
            "status": "in_progress",
            "error": null,
            "incomplete_details": null,
            "model": self.model,
            "output": [],
            "output_text": "",
            "usage": null
        })
    }

    pub fn emit_created(&mut self) -> String {
        let mut out = String::with_capacity(512);
        let base = self.in_progress_response();

        let seq0 = self.next_seq();
        push_sse_event(
            &mut out,
            "response.created",
            &json!({
                "type": "response.created",
                "sequence_number": seq0,
                "response": base
            }),
        );

        let seq1 = self.next_seq();
        push_sse_event(
            &mut out,
            "response.in_progress",
            &json!({
                "type": "response.in_progress",
                "sequence_number": seq1,
                "response": base
            }),
        );
        out
    }

    fn close_active_item(&mut self, out: &mut String) {
        let Some(active) = self.active_item.take() else {
            return;
        };
        match active {
            ActiveItem::Reasoning {
                item_id,
                output_index,
                text,
            } => {
                let seq_done = self.next_seq();
                push_sse_event(
                    out,
                    "response.reasoning_summary_text.done",
                    &json!({
                        "type": "response.reasoning_summary_text.done",
                        "sequence_number": seq_done,
                        "item_id": item_id,
                        "output_index": output_index,
                        "summary_index": 0,
                        "text": text
                    }),
                );
                let completed_item = json!({
                    "id": item_id,
                    "type": "reasoning",
                    "status": "completed",
                    "summary": [{
                        "type": "summary_text",
                        "text": text
                    }]
                });
                let seq_item = self.next_seq();
                push_sse_event(
                    out,
                    "response.output_item.done",
                    &json!({
                        "type": "response.output_item.done",
                        "sequence_number": seq_item,
                        "output_index": output_index,
                        "item": completed_item
                    }),
                );
                self.completed_outputs.push(completed_item);
            }
            ActiveItem::Message {
                item_id,
                output_index,
                text,
            } => {
                let seq_txt = self.next_seq();
                push_sse_event(
                    out,
                    "response.output_text.done",
                    &json!({
                        "type": "response.output_text.done",
                        "sequence_number": seq_txt,
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "text": text
                    }),
                );
                let part = json!({
                    "type": "output_text",
                    "text": text,
                    "annotations": []
                });
                let seq_part = self.next_seq();
                push_sse_event(
                    out,
                    "response.content_part.done",
                    &json!({
                        "type": "response.content_part.done",
                        "sequence_number": seq_part,
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "part": part
                    }),
                );
                let completed_item = json!({
                    "id": item_id,
                    "type": "message",
                    "status": "completed",
                    "role": "assistant",
                    "content": [part]
                });
                let seq_item = self.next_seq();
                push_sse_event(
                    out,
                    "response.output_item.done",
                    &json!({
                        "type": "response.output_item.done",
                        "sequence_number": seq_item,
                        "output_index": output_index,
                        "item": completed_item
                    }),
                );
                self.completed_outputs.push(completed_item);
            }
            ActiveItem::FunctionCall {
                item_id,
                output_index,
                tool_index: _,
                call_id,
                name,
                arguments,
            } => {
                let seq_args = self.next_seq();
                push_sse_event(
                    out,
                    "response.function_call_arguments.done",
                    &json!({
                        "type": "response.function_call_arguments.done",
                        "sequence_number": seq_args,
                        "item_id": item_id,
                        "output_index": output_index,
                        "arguments": arguments
                    }),
                );
                let completed_item = json!({
                    "id": item_id,
                    "type": "function_call",
                    "status": "completed",
                    "call_id": call_id,
                    "name": name,
                    "arguments": arguments
                });
                let seq_item = self.next_seq();
                push_sse_event(
                    out,
                    "response.output_item.done",
                    &json!({
                        "type": "response.output_item.done",
                        "sequence_number": seq_item,
                        "output_index": output_index,
                        "item": completed_item
                    }),
                );
                self.completed_outputs.push(completed_item);
            }
        }
    }

    pub fn push_reasoning(&mut self, delta: &str) -> String {
        if delta.is_empty() || self.finished {
            return String::new();
        }
        let mut out = String::with_capacity(delta.len() + 256);
        if !matches!(self.active_item, Some(ActiveItem::Reasoning { .. })) {
            self.close_active_item(&mut out);
            let output_index = self.completed_outputs.len();
            let suffix = id_suffix(&self.resp_id);
            let item_id = if self.reasoning_count == 0 {
                format!("rs_{suffix}")
            } else {
                format!("rs_{suffix}_{}", self.reasoning_count)
            };
            self.reasoning_count += 1;

            let seq_add = self.next_seq();
            push_sse_event(
                &mut out,
                "response.output_item.added",
                &json!({
                    "type": "response.output_item.added",
                    "sequence_number": seq_add,
                    "output_index": output_index,
                    "item": {
                        "id": item_id,
                        "type": "reasoning",
                        "status": "in_progress",
                        "summary": []
                    }
                }),
            );
            self.active_item = Some(ActiveItem::Reasoning {
                item_id,
                output_index,
                text: String::new(),
            });
        }

        let seq_delta = self.next_seq();
        if let Some(ActiveItem::Reasoning {
            ref item_id,
            output_index,
            ref mut text,
        }) = self.active_item
        {
            text.push_str(delta);
            push_sse_event(
                &mut out,
                "response.reasoning_summary_text.delta",
                &json!({
                    "type": "response.reasoning_summary_text.delta",
                    "sequence_number": seq_delta,
                    "item_id": item_id,
                    "output_index": output_index,
                    "summary_index": 0,
                    "delta": delta
                }),
            );
        }
        out
    }

    pub fn push_text(&mut self, delta: &str) -> String {
        if delta.is_empty() || self.finished {
            return String::new();
        }
        let mut out = String::with_capacity(delta.len() + 384);
        if !matches!(self.active_item, Some(ActiveItem::Message { .. })) {
            self.close_active_item(&mut out);
            let output_index = self.completed_outputs.len();
            let suffix = id_suffix(&self.resp_id);
            let item_id = if self.message_count == 0 {
                format!("msg_{suffix}")
            } else {
                format!("msg_{suffix}_{}", self.message_count)
            };
            self.message_count += 1;

            let seq_add = self.next_seq();
            push_sse_event(
                &mut out,
                "response.output_item.added",
                &json!({
                    "type": "response.output_item.added",
                    "sequence_number": seq_add,
                    "output_index": output_index,
                    "item": {
                        "id": item_id,
                        "type": "message",
                        "status": "in_progress",
                        "role": "assistant",
                        "content": []
                    }
                }),
            );
            let seq_part = self.next_seq();
            push_sse_event(
                &mut out,
                "response.content_part.added",
                &json!({
                    "type": "response.content_part.added",
                    "sequence_number": seq_part,
                    "item_id": item_id,
                    "output_index": output_index,
                    "content_index": 0,
                    "part": {
                        "type": "output_text",
                        "text": "",
                        "annotations": []
                    }
                }),
            );
            self.active_item = Some(ActiveItem::Message {
                item_id,
                output_index,
                text: String::new(),
            });
        }

        self.accumulated_output_text.push_str(delta);
        let seq_delta = self.next_seq();
        if let Some(ActiveItem::Message {
            ref item_id,
            output_index,
            ref mut text,
        }) = self.active_item
        {
            text.push_str(delta);
            push_sse_event(
                &mut out,
                "response.output_text.delta",
                &json!({
                    "type": "response.output_text.delta",
                    "sequence_number": seq_delta,
                    "item_id": item_id,
                    "output_index": output_index,
                    "content_index": 0,
                    "delta": delta
                }),
            );
        }
        out
    }

    pub fn push_tool_delta(&mut self, td: &ToolCallDelta) -> String {
        if self.finished {
            return String::new();
        }
        let mut out = String::with_capacity(256);
        match td {
            ToolCallDelta::Start { index, id, name } => {
                self.close_active_item(&mut out);
                let output_index = self.completed_outputs.len();
                let item_id = format!("fc_{}_{}", id_suffix(&self.resp_id), index);
                let seq_add = self.next_seq();
                push_sse_event(
                    &mut out,
                    "response.output_item.added",
                    &json!({
                        "type": "response.output_item.added",
                        "sequence_number": seq_add,
                        "output_index": output_index,
                        "item": {
                            "id": item_id,
                            "type": "function_call",
                            "status": "in_progress",
                            "call_id": id,
                            "name": name,
                            "arguments": ""
                        }
                    }),
                );
                self.active_item = Some(ActiveItem::FunctionCall {
                    item_id,
                    output_index,
                    tool_index: *index,
                    call_id: id.clone(),
                    name: name.clone(),
                    arguments: String::new(),
                });
            }
            ToolCallDelta::Arguments { index, arguments } => {
                if arguments.is_empty() {
                    return String::new();
                }
                let matches_active = matches!(
                    self.active_item,
                    Some(ActiveItem::FunctionCall { tool_index, .. }) if tool_index == *index
                );
                if matches_active {
                    let seq_delta = self.next_seq();
                    if let Some(ActiveItem::FunctionCall {
                        ref item_id,
                        output_index,
                        arguments: ref mut acc,
                        ..
                    }) = self.active_item
                    {
                        acc.push_str(arguments);
                        push_sse_event(
                            &mut out,
                            "response.function_call_arguments.delta",
                            &json!({
                                "type": "response.function_call_arguments.delta",
                                "sequence_number": seq_delta,
                                "item_id": item_id,
                                "output_index": output_index,
                                "delta": arguments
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
        prompt_tokens: usize,
        completion_tokens: usize,
        cached_tokens: usize,
        reasoning_tokens: usize,
    ) -> String {
        if self.finished {
            return String::new();
        }
        self.finished = true;
        let mut out = String::with_capacity(512);
        self.close_active_item(&mut out);

        let (event_type, status, incomplete_details) = if finish_reason == "length" {
            (
                "response.incomplete",
                "incomplete",
                json!({"reason": "max_output_tokens"}),
            )
        } else {
            ("response.completed", "completed", Value::Null)
        };

        let final_response = json!({
            "id": self.resp_id,
            "object": "response",
            "created_at": self.created_at,
            "status": status,
            "error": null,
            "incomplete_details": incomplete_details,
            "model": self.model,
            "output": self.completed_outputs,
            "output_text": self.accumulated_output_text,
            "usage": {
                "input_tokens": prompt_tokens,
                "input_tokens_details": {
                    "cached_tokens": cached_tokens
                },
                "output_tokens": completion_tokens,
                "output_tokens_details": {
                    "reasoning_tokens": reasoning_tokens
                },
                "total_tokens": prompt_tokens + completion_tokens
            }
        });

        let seq_fin = self.next_seq();
        push_sse_event(
            &mut out,
            event_type,
            &json!({
                "type": event_type,
                "sequence_number": seq_fin,
                "response": final_response
            }),
        );
        out
    }
}
