use serde_json::{json, Map, Value};
use std::fmt::Write as _;

use crate::tools::{ParsedToolCall, ToolCallDelta};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnthropicReqMeta {
    pub model: String,
    pub stream: bool,
    pub thinking_enabled: bool,
    pub stop_sequences: Vec<String>,
}

fn convert_anthropic_image(block: &Map<String, Value>) -> Result<Value, String> {
    let source = block
        .get("source")
        .and_then(|v| v.as_object())
        .ok_or_else(|| "Anthropic 'image' block requires a 'source' object".to_string())?;
    let src_type = source
        .get("type")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "Anthropic image 'source.type' must be a string".to_string())?;
    match src_type {
        "base64" => {
            let media_type = source
                .get("media_type")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    "Anthropic base64 image source requires non-empty 'media_type'".to_string()
                })?;
            let data = source
                .get("data")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    "Anthropic base64 image source requires non-empty 'data'".to_string()
                })?;
            Ok(json!({
                "type": "image_url",
                "image_url": {
                    "url": format!("data:{media_type};base64,{data}")
                }
            }))
        }
        "url" => {
            let url = source
                .get("url")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    "Anthropic url image source requires non-empty 'url'".to_string()
                })?;
            Ok(json!({
                "type": "image_url",
                "image_url": {
                    "url": url
                }
            }))
        }
        other => Err(format!("Unsupported Anthropic image source.type: {other:?}")),
    }
}

fn starts_with_error_ci(s: &str) -> bool {
    matches!(s.as_bytes().get(..5), Some(b) if b.eq_ignore_ascii_case(b"error"))
}

fn apply_tool_error_prefix(text: String) -> String {
    if text.is_empty() {
        "Error".to_string()
    } else if starts_with_error_ci(&text) {
        text
    } else {
        format!("Error: {text}")
    }
}

fn convert_tool_result_block(block: &Map<String, Value>) -> Result<Value, String> {
    let tool_use_id = block
        .get("tool_use_id")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "Anthropic 'tool_result' block requires non-empty 'tool_use_id'".to_string())?;
    let is_error = block
        .get("is_error")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let content_val: Value = match block.get("content") {
        None | Some(Value::Null) => {
            let s = if is_error {
                "Error".to_string()
            } else {
                String::new()
            };
            Value::String(s)
        }
        Some(Value::String(s)) => {
            if is_error {
                Value::String(apply_tool_error_prefix(s.clone()))
            } else {
                Value::String(s.clone())
            }
        }
        Some(Value::Array(items)) => {
            let mut parts: Vec<Value> = Vec::with_capacity(items.len());
            let mut text_only = true;
            let mut text_chunks: Vec<String> = Vec::new();

            for item in items {
                let item_obj = item.as_object().ok_or_else(|| {
                    "Each block in 'tool_result.content' must be a JSON object".to_string()
                })?;
                let btype = item_obj
                    .get("type")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| {
                        "Block in 'tool_result.content' missing string 'type'".to_string()
                    })?;
                match btype {
                    "text" => {
                        let txt = item_obj
                            .get("text")
                            .and_then(|v| v.as_str())
                            .ok_or_else(|| {
                                "Anthropic 'text' block in 'tool_result' requires string 'text'"
                                    .to_string()
                            })?;
                        text_chunks.push(txt.to_string());
                        parts.push(json!({"type": "text", "text": txt}));
                    }
                    "image" => {
                        text_only = false;
                        parts.push(convert_anthropic_image(item_obj)?);
                    }
                    other => {
                        return Err(format!(
                            "Unsupported block type in Anthropic 'tool_result.content': {other:?}"
                        ));
                    }
                }
            }

            if text_only {
                let joined = text_chunks.join("\n");
                if is_error {
                    Value::String(apply_tool_error_prefix(joined))
                } else {
                    Value::String(joined)
                }
            } else {
                if is_error {
                    let already_prefixed = parts
                        .iter()
                        .find(|p| p.get("type").and_then(|v| v.as_str()) == Some("text"))
                        .and_then(|p| p.get("text").and_then(|v| v.as_str()))
                        .map_or(false, starts_with_error_ci);
                    if !already_prefixed {
                        parts.insert(0, json!({"type": "text", "text": "Error: "}));
                    }
                }
                Value::Array(parts)
            }
        }
        Some(_) => {
            return Err("'tool_result.content' must be a string or list of content blocks".to_string());
        }
    };

    Ok(json!({
        "role": "tool",
        "tool_call_id": tool_use_id,
        "content": content_val
    }))
}

fn collapse_content_parts(parts: Vec<Value>) -> Value {
    if parts.is_empty() {
        return Value::String(String::new());
    }
    if parts.len() == 1 {
        if parts[0].get("type").and_then(|v| v.as_str()) == Some("text") {
            if let Some(s) = parts[0].get("text").and_then(|v| v.as_str()) {
                return Value::String(s.to_string());
            }
        }
    }
    Value::Array(parts)
}

fn translate_system(system: &Value) -> Result<Option<String>, String> {
    match system {
        Value::Null => Ok(None),
        Value::String(s) => {
            if s.is_empty() {
                Ok(None)
            } else {
                Ok(Some(s.clone()))
            }
        }
        Value::Array(blocks) => {
            let mut texts = Vec::with_capacity(blocks.len());
            for block in blocks {
                if let Some(s) = block.as_str() {
                    if !s.is_empty() {
                        texts.push(s.to_string());
                    }
                    continue;
                }
                let obj = block.as_object().ok_or_else(|| {
                    "Each entry in 'system' list must be a JSON object or string".to_string()
                })?;
                let btype = obj.get("type").and_then(|v| v.as_str()).unwrap_or("text");
                if btype != "text" {
                    return Err(format!("Unsupported Anthropic 'system' block type: {btype:?}"));
                }
                let txt = obj
                    .get("text")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| "Anthropic 'system' text block requires string 'text'".to_string())?;
                if !txt.is_empty() {
                    texts.push(txt.to_string());
                }
            }
            if texts.is_empty() {
                Ok(None)
            } else {
                Ok(Some(texts.join("\n\n")))
            }
        }
        _ => Err("'system' must be a string or list of text blocks".to_string()),
    }
}

fn translate_anthropic_inner(
    body: Value,
    default_model: &str,
    for_count_tokens: bool,
) -> Result<(Value, AnthropicReqMeta), String> {
    let obj = body
        .as_object()
        .ok_or_else(|| "Request body must be a JSON object".to_string())?;

    let raw_messages = match obj.get("messages") {
        Some(Value::Array(arr)) if !arr.is_empty() => arr,
        _ => return Err("'messages' must be a non-empty list".to_string()),
    };

    let model = obj
        .get("model")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(default_model)
        .to_string();

    let max_tokens: i64 = match obj.get("max_tokens") {
        None | Some(Value::Null) => {
            if for_count_tokens {
                1
            } else {
                return Err("'max_tokens' is required and must be a positive integer".to_string());
            }
        }
        Some(v) => {
            let n = v
                .as_i64()
                .ok_or_else(|| "'max_tokens' must be a positive integer".to_string())?;
            if n <= 0 {
                return Err("'max_tokens' must be a positive integer".to_string());
            }
            n
        }
    };

    let stream = match obj.get("stream") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err("'stream' must be a boolean".to_string()),
    };

    let stop_sequences: Vec<String> = match obj.get("stop_sequences") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(arr)) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let s = item
                    .as_str()
                    .ok_or_else(|| "'stop_sequences' must be a list of strings".to_string())?;
                out.push(s.to_string());
            }
            out
        }
        Some(_) => return Err("'stop_sequences' must be a list of strings".to_string()),
    };

    let mut oai_messages: Vec<Value> = Vec::with_capacity(raw_messages.len() + 2);

    if let Some(sys_val) = obj.get("system") {
        if let Some(sys_text) = translate_system(sys_val)? {
            oai_messages.push(json!({
                "role": "system",
                "content": sys_text
            }));
        }
    }

    for msg in raw_messages {
        let m_obj = msg
            .as_object()
            .ok_or_else(|| "Each message in 'messages' must be a JSON object".to_string())?;
        let role = m_obj
            .get("role")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "Message missing string 'role'".to_string())?;
        if role != "user" && role != "assistant" {
            return Err(format!("Unsupported Anthropic message role: {role:?}"));
        }

        let content = m_obj
            .get("content")
            .ok_or_else(|| "Message missing 'content'".to_string())?;

        match content {
            Value::String(s) => {
                oai_messages.push(json!({
                    "role": role,
                    "content": s
                }));
            }
            Value::Array(blocks) => {
                if role == "user" {
                    let mut tool_msgs: Vec<Value> = Vec::new();
                    let mut user_parts: Vec<Value> = Vec::new();

                    for block in blocks {
                        let b_obj = block.as_object().ok_or_else(|| {
                            "Each content block must be a JSON object".to_string()
                        })?;
                        let btype = b_obj
                            .get("type")
                            .and_then(|v| v.as_str())
                            .ok_or_else(|| "Content block missing string 'type'".to_string())?;
                        match btype {
                            "tool_result" => {
                                tool_msgs.push(convert_tool_result_block(b_obj)?);
                            }
                            "text" => {
                                let txt = b_obj
                                    .get("text")
                                    .and_then(|v| v.as_str())
                                    .ok_or_else(|| {
                                        "Anthropic 'text' block requires string 'text'".to_string()
                                    })?;
                                user_parts.push(json!({"type": "text", "text": txt}));
                            }
                            "image" => {
                                user_parts.push(convert_anthropic_image(b_obj)?);
                            }
                            other => {
                                return Err(format!(
                                    "Unsupported Anthropic user content block type: {other:?}"
                                ));
                            }
                        }
                    }

                    let had_tools = !tool_msgs.is_empty();
                    oai_messages.extend(tool_msgs);
                    if !user_parts.is_empty() || !had_tools {
                        oai_messages.push(json!({
                            "role": "user",
                            "content": collapse_content_parts(user_parts)
                        }));
                    }
                } else {
                    // role == "assistant"
                    let mut reasoning_parts: Vec<String> = Vec::new();
                    let mut content_parts: Vec<Value> = Vec::new();
                    let mut tool_calls: Vec<Value> = Vec::new();

                    for block in blocks {
                        let b_obj = block.as_object().ok_or_else(|| {
                            "Each content block must be a JSON object".to_string()
                        })?;
                        let btype = b_obj
                            .get("type")
                            .and_then(|v| v.as_str())
                            .ok_or_else(|| "Content block missing string 'type'".to_string())?;
                        match btype {
                            "thinking" => {
                                let t = b_obj
                                    .get("thinking")
                                    .and_then(|v| v.as_str())
                                    .ok_or_else(|| {
                                        "Anthropic 'thinking' block requires string 'thinking'"
                                            .to_string()
                                    })?;
                                if !t.is_empty() {
                                    reasoning_parts.push(t.to_string());
                                }
                            }
                            "redacted_thinking" => {}
                            "text" => {
                                let txt = b_obj
                                    .get("text")
                                    .and_then(|v| v.as_str())
                                    .ok_or_else(|| {
                                        "Anthropic 'text' block requires string 'text'".to_string()
                                    })?;
                                content_parts.push(json!({"type": "text", "text": txt}));
                            }
                            "image" => {
                                content_parts.push(convert_anthropic_image(b_obj)?);
                            }
                            "tool_use" => {
                                let id = b_obj
                                    .get("id")
                                    .and_then(|v| v.as_str())
                                    .filter(|s| !s.is_empty())
                                    .ok_or_else(|| {
                                        "Anthropic 'tool_use' block requires non-empty 'id'"
                                            .to_string()
                                    })?;
                                let name = b_obj
                                    .get("name")
                                    .and_then(|v| v.as_str())
                                    .filter(|s| !s.is_empty())
                                    .ok_or_else(|| {
                                        "Anthropic 'tool_use' block requires non-empty 'name'"
                                            .to_string()
                                    })?;
                                let input_val = b_obj
                                    .get("input")
                                    .filter(|v| !v.is_null())
                                    .cloned()
                                    .unwrap_or_else(|| json!({}));
                                let args_json = serde_json::to_string(&input_val)
                                    .map_err(|e| format!("Failed to serialize tool_use input: {e}"))?;
                                tool_calls.push(json!({
                                    "id": id,
                                    "type": "function",
                                    "function": {
                                        "name": name,
                                        "arguments": args_json
                                    }
                                }));
                            }
                            other => {
                                return Err(format!(
                                    "Unsupported Anthropic assistant content block type: {other:?}"
                                ));
                            }
                        }
                    }

                    let mut out_msg = Map::new();
                    out_msg.insert("role".to_string(), Value::String("assistant".to_string()));
                    out_msg.insert("content".to_string(), collapse_content_parts(content_parts));
                    if !reasoning_parts.is_empty() {
                        out_msg.insert(
                            "reasoning_content".to_string(),
                            Value::String(reasoning_parts.join("\n\n")),
                        );
                    }
                    if !tool_calls.is_empty() {
                        out_msg.insert("tool_calls".to_string(), Value::Array(tool_calls));
                    }
                    oai_messages.push(Value::Object(out_msg));
                }
            }
            _ => {
                return Err("'messages[].content' must be a string or list of blocks".to_string());
            }
        }
    }

    let mut out = Map::new();
    out.insert("model".to_string(), Value::String(model.clone()));
    out.insert("messages".to_string(), Value::Array(oai_messages));
    out.insert("max_tokens".to_string(), json!(max_tokens));
    out.insert("stream".to_string(), Value::Bool(stream));

    // Tools translation: [{"name", "description", "input_schema"}] -> OpenAI function tools
    if let Some(tools_val) = obj.get("tools").filter(|v| !v.is_null()) {
        let arr = tools_val
            .as_array()
            .ok_or_else(|| "'tools' must be a list".to_string())?;
        if !arr.is_empty() {
            let mut oai_tools = Vec::with_capacity(arr.len());
            for t in arr {
                let t_obj = t
                    .as_object()
                    .ok_or_else(|| "Each entry in 'tools' must be a JSON object".to_string())?;
                let name = t_obj
                    .get("name")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| "Anthropic tool requires non-empty string 'name'".to_string())?;
                let mut fn_obj = Map::new();
                fn_obj.insert("name".to_string(), Value::String(name.to_string()));
                if let Some(desc) = t_obj.get("description").filter(|v| !v.is_null()) {
                    let s = desc
                        .as_str()
                        .ok_or_else(|| "Anthropic tool 'description' must be a string".to_string())?;
                    fn_obj.insert("description".to_string(), Value::String(s.to_string()));
                }
                let params = t_obj
                    .get("input_schema")
                    .filter(|v| !v.is_null())
                    .cloned()
                    .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
                fn_obj.insert("parameters".to_string(), params);
                oai_tools.push(json!({
                    "type": "function",
                    "function": Value::Object(fn_obj)
                }));
            }
            out.insert("tools".to_string(), Value::Array(oai_tools));
        }
    }

    // tool_choice translation
    if let Some(tc_val) = obj.get("tool_choice").filter(|v| !v.is_null()) {
        let tc_obj = tc_val
            .as_object()
            .ok_or_else(|| "'tool_choice' must be a JSON object".to_string())?;
        let tc_type = tc_obj
            .get("type")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "'tool_choice.type' must be a string".to_string())?;
        let mapped = match tc_type {
            "auto" => Value::String("auto".to_string()),
            "any" => Value::String("required".to_string()),
            "none" => Value::String("none".to_string()),
            "tool" => {
                let name = tc_obj
                    .get("name")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        "'tool_choice' with type='tool' requires non-empty string 'name'"
                            .to_string()
                    })?;
                json!({
                    "type": "function",
                    "function": {"name": name}
                })
            }
            other => {
                return Err(format!("Unsupported Anthropic tool_choice.type: {other:?}"));
            }
        };
        out.insert("tool_choice".to_string(), mapped);
    }

    // thinking translation
    let thinking_enabled = match obj.get("thinking") {
        None | Some(Value::Null) => {
            out.insert(
                "chat_template_kwargs".to_string(),
                json!({"enable_thinking": false}),
            );
            false
        }
        Some(Value::Object(t_obj)) => {
            let t_type = t_obj
                .get("type")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "'thinking.type' must be a string".to_string())?;
            match t_type {
                "enabled" | "adaptive" => {
                    out.insert(
                        "chat_template_kwargs".to_string(),
                        json!({"enable_thinking": true, "reasoning_effort": "high"}),
                    );
                    if let Some(b_val) = t_obj.get("budget_tokens").filter(|v| !v.is_null()) {
                        let budget = b_val.as_i64().ok_or_else(|| {
                            "'thinking.budget_tokens' must be a non-negative integer".to_string()
                        })?;
                        if budget < 0 {
                            return Err(
                                "'thinking.budget_tokens' must be a non-negative integer"
                                    .to_string(),
                            );
                        }
                        out.insert("thinking_budget".to_string(), json!(budget));
                    }
                    true
                }
                "disabled" => {
                    out.insert(
                        "chat_template_kwargs".to_string(),
                        json!({"enable_thinking": false}),
                    );
                    false
                }
                other => {
                    return Err(format!("Unsupported Anthropic thinking.type: {other:?}"));
                }
            }
        }
        Some(_) => return Err("'thinking' must be a JSON object".to_string()),
    };

    // Sampling & stop parameters
    for key in ["temperature", "top_p", "top_k"] {
        if let Some(v) = obj.get(key).filter(|v| !v.is_null()) {
            out.insert(key.to_string(), v.clone());
        }
    }
    if !stop_sequences.is_empty() {
        out.insert(
            "stop".to_string(),
            Value::Array(stop_sequences.iter().cloned().map(Value::String).collect()),
        );
    }

    let meta = AnthropicReqMeta {
        model,
        stream,
        thinking_enabled,
        stop_sequences,
    };
    Ok((Value::Object(out), meta))
}

pub fn translate_anthropic_request(
    body: Value,
    default_model: &str,
) -> Result<(Value, AnthropicReqMeta), String> {
    translate_anthropic_inner(body, default_model, false)
}

pub fn translate_count_tokens_request(
    body: Value,
    default_model: &str,
) -> Result<Value, String> {
    let (oai_req, _) = translate_anthropic_inner(body, default_model, true)?;
    Ok(oai_req)
}

pub fn map_anthropic_stop_reason(finish_reason: &str, hit_stop_seq: bool) -> &'static str {
    match finish_reason {
        "tool_calls" => "tool_use",
        "length" => "max_tokens",
        "stop" => {
            if hit_stop_seq {
                "stop_sequence"
            } else {
                "end_turn"
            }
        }
        _ => "end_turn",
    }
}

#[allow(clippy::too_many_arguments)]
pub fn build_anthropic_response(
    msg_id: &str,
    model: &str,
    reasoning: Option<&str>,
    content: &str,
    tool_calls: &[ParsedToolCall],
    tool_ids: &[String],
    finish_reason: &str,
    stop_sequence: Option<&str>,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_tokens: usize,
) -> Value {
    let mut blocks: Vec<Value> = Vec::with_capacity(tool_calls.len() + 2);

    let has_thinking = match reasoning {
        Some(r) if !r.is_empty() => {
            blocks.push(json!({
                "type": "thinking",
                "thinking": r
            }));
            true
        }
        _ => false,
    };

    if !content.is_empty() || (!has_thinking && tool_calls.is_empty()) {
        blocks.push(json!({
            "type": "text",
            "text": content
        }));
    }

    for (idx, tc) in tool_calls.iter().enumerate() {
        let id = tool_ids
            .get(idx)
            .filter(|s| !s.is_empty())
            .cloned()
            .unwrap_or_else(|| format!("toolu_{idx}"));
        let input = match serde_json::from_str::<Value>(&tc.arguments_json) {
            Ok(v @ Value::Object(_)) => v,
            _ => json!({}),
        };
        blocks.push(json!({
            "type": "tool_use",
            "id": id,
            "name": tc.name,
            "input": input
        }));
    }

    let stop_reason = map_anthropic_stop_reason(finish_reason, stop_sequence.is_some());
    let stop_seq_val = match stop_sequence {
        Some(s) => Value::String(s.to_string()),
        None => Value::Null,
    };

    json!({
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": blocks,
        "stop_reason": stop_reason,
        "stop_sequence": stop_seq_val,
        "usage": {
            "input_tokens": prompt_tokens.saturating_sub(cached_tokens),
            "cache_read_input_tokens": cached_tokens,
            "cache_creation_input_tokens": 0,
            "output_tokens": completion_tokens
        }
    })
}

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
            Self::Thinking { index }
            | Self::Text { index }
            | Self::ToolUse { index, .. } => index,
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

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_sse_events(raw: &str) -> Vec<(String, Value)> {
        let mut events = Vec::new();
        for frame in raw.split("\n\n") {
            let trimmed = frame.trim();
            if trimmed.is_empty() {
                continue;
            }
            let mut ev_name = String::new();
            let mut data_str = String::new();
            for line in trimmed.lines() {
                if let Some(rest) = line.strip_prefix("event: ") {
                    ev_name = rest.to_string();
                } else if let Some(rest) = line.strip_prefix("data: ") {
                    data_str = rest.to_string();
                }
            }
            let data: Value = serde_json::from_str(&data_str).expect("valid SSE JSON");
            events.push((ev_name, data));
        }
        events
    }

    #[test]
    fn translate_basic_string_system_and_defaults() {
        let req = json!({
            "model": "qwen4-35b",
            "max_tokens": 256,
            "system": "You are concise.",
            "messages": [
                {"role": "user", "content": "Hello"}
            ],
            "temperature": 0.4,
            "top_p": 0.9,
            "top_k": 40,
            "stop_sequences": ["STOP", "END"]
        });
        let (oai, meta) = translate_anthropic_request(req, "default-model").unwrap();
        assert_eq!(meta.model, "qwen4-35b");
        assert!(!meta.stream);
        assert!(!meta.thinking_enabled);
        assert_eq!(meta.stop_sequences, vec!["STOP", "END"]);

        assert_eq!(oai["model"], "qwen4-35b");
        assert_eq!(oai["max_tokens"], 256);
        assert_eq!(oai["temperature"], 0.4);
        assert_eq!(oai["top_p"], 0.9);
        assert_eq!(oai["top_k"], 40);
        assert_eq!(oai["stop"], json!(["STOP", "END"]));
        assert_eq!(oai["chat_template_kwargs"]["enable_thinking"], false);

        let msgs = oai["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0], json!({"role": "system", "content": "You are concise."}));
        assert_eq!(msgs[1], json!({"role": "user", "content": "Hello"}));
    }

    #[test]
    fn translate_system_block_array_and_thinking_enabled() {
        let req = json!({
            "max_tokens": 1024,
            "stream": true,
            "system": [
                {"type": "text", "text": "Rule 1.", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "Rule 2."}
            ],
            "thinking": {"type": "enabled", "budget_tokens": 512},
            "messages": [
                {"role": "user", "content": "Solve 2+2"}
            ]
        });
        let (oai, meta) = translate_anthropic_request(req, "fallback-model").unwrap();
        assert_eq!(meta.model, "fallback-model");
        assert!(meta.stream);
        assert!(meta.thinking_enabled);

        assert_eq!(oai["messages"][0]["role"], "system");
        assert_eq!(oai["messages"][0]["content"], "Rule 1.\n\nRule 2.");
        assert_eq!(oai["chat_template_kwargs"]["enable_thinking"], true);
        assert_eq!(oai["chat_template_kwargs"]["reasoning_effort"], "high");
        assert_eq!(oai["thinking_budget"], 512);
    }

    #[test]
    fn translate_requires_positive_max_tokens_except_count_tokens() {
        let missing = json!({
            "messages": [{"role": "user", "content": "hi"}]
        });
        assert!(translate_anthropic_request(missing.clone(), "m").is_err());

        let zero = json!({
            "max_tokens": 0,
            "messages": [{"role": "user", "content": "hi"}]
        });
        assert!(translate_anthropic_request(zero, "m").is_err());

        let count_oai = translate_count_tokens_request(missing, "m").unwrap();
        assert_eq!(count_oai["max_tokens"], 1);
        assert_eq!(count_oai["model"], "m");
    }

    #[test]
    fn translate_images_base64_and_url() {
        let req = json!({
            "max_tokens": 100,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Compare these:"},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": "QUJD"
                            }
                        },
                        {
                            "type": "image",
                            "source": {
                                "type": "url",
                                "url": "https://example.com/a.jpg"
                            }
                        }
                    ]
                }
            ]
        });
        let (oai, _) = translate_anthropic_request(req, "m").unwrap();
        let parts = oai["messages"][0]["content"].as_array().unwrap();
        assert_eq!(parts.len(), 3);
        assert_eq!(parts[0], json!({"type": "text", "text": "Compare these:"}));
        assert_eq!(
            parts[1],
            json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}})
        );
        assert_eq!(
            parts[2],
            json!({"type": "image_url", "image_url": {"url": "https://example.com/a.jpg"}})
        );
    }

    #[test]
    fn translate_multi_turn_thinking_tools_and_tool_results_order() {
        let req = json!({
            "max_tokens": 512,
            "tools": [
                {
                    "name": "get_weather",
                    "description": "Fetch weather",
                    "input_schema": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"]
                    }
                }
            ],
            "tool_choice": {"type": "tool", "name": "get_weather"},
            "messages": [
                {"role": "user", "content": "Weather in NYC and LA?"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "Need to call get_weather twice."},
                        {"type": "text", "text": "Checking both cities."},
                        {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": "get_weather",
                            "input": {"city": "NYC"}
                        },
                        {
                            "type": "tool_use",
                            "id": "toolu_2",
                            "name": "get_weather",
                            "input": {"city": "LA"}
                        }
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Also compare humidity."},
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_1",
                            "content": "72F sunny"
                        },
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_2",
                            "is_error": true,
                            "content": [
                                {"type": "text", "text": "timeout"}
                            ]
                        }
                    ]
                }
            ]
        });

        let (oai, _) = translate_anthropic_request(req, "m").unwrap();
        assert_eq!(
            oai["tools"],
            json!([{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Fetch weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"]
                    }
                }
            }])
        );
        assert_eq!(
            oai["tool_choice"],
            json!({"type": "function", "function": {"name": "get_weather"}})
        );

        let msgs = oai["messages"].as_array().unwrap();
        // user, assistant, tool(toolu_1), tool(toolu_2), user("Also compare humidity.")
        assert_eq!(msgs.len(), 5);
        assert_eq!(msgs[1]["role"], "assistant");
        assert_eq!(msgs[1]["reasoning_content"], "Need to call get_weather twice.");
        assert_eq!(msgs[1]["content"], "Checking both cities.");
        let tcs = msgs[1]["tool_calls"].as_array().unwrap();
        assert_eq!(tcs.len(), 2);
        assert_eq!(tcs[0]["id"], "toolu_1");
        assert_eq!(tcs[0]["function"]["name"], "get_weather");
        assert_eq!(tcs[0]["function"]["arguments"], "{\"city\":\"NYC\"}");
        assert_eq!(tcs[1]["id"], "toolu_2");

        // Tool results emitted BEFORE remaining user text in exact order
        assert_eq!(msgs[2], json!({"role": "tool", "tool_call_id": "toolu_1", "content": "72F sunny"}));
        assert_eq!(msgs[3], json!({"role": "tool", "tool_call_id": "toolu_2", "content": "Error: timeout"}));
        assert_eq!(msgs[4], json!({"role": "user", "content": "Also compare humidity."}));
    }

    #[test]
    fn translate_tool_choice_variants() {
        for (input, expected) in [
            (json!({"type": "auto"}), json!("auto")),
            (json!({"type": "any"}), json!("required")),
            (json!({"type": "none"}), json!("none")),
        ] {
            let req = json!({
                "max_tokens": 16,
                "tool_choice": input,
                "messages": [{"role": "user", "content": "hi"}]
            });
            let (oai, _) = translate_anthropic_request(req, "m").unwrap();
            assert_eq!(oai["tool_choice"], expected);
        }
    }

    #[test]
    fn map_stop_reasons_and_build_non_streaming_response() {
        assert_eq!(map_anthropic_stop_reason("tool_calls", false), "tool_use");
        assert_eq!(map_anthropic_stop_reason("length", false), "max_tokens");
        assert_eq!(map_anthropic_stop_reason("stop", true), "stop_sequence");
        assert_eq!(map_anthropic_stop_reason("stop", false), "end_turn");
        assert_eq!(map_anthropic_stop_reason("unknown", false), "end_turn");

        let tcs = vec![ParsedToolCall {
            name: "search".to_string(),
            arguments_json: "{\"q\":\"rust\"}".to_string(),
        }];
        let tids = vec!["toolu_abc".to_string()];

        let resp = build_anthropic_response(
            "msg_01",
            "qwen4",
            Some("Let me search."),
            "Looking that up.",
            &tcs,
            &tids,
            "tool_calls",
            None,
            100,
            25,
            40,
        );
        assert_eq!(resp["id"], "msg_01");
        assert_eq!(resp["type"], "message");
        assert_eq!(resp["role"], "assistant");
        assert_eq!(resp["stop_reason"], "tool_use");
        assert_eq!(resp["stop_sequence"], Value::Null);
        assert_eq!(
            resp["usage"],
            json!({
                "input_tokens": 60,
                "cache_read_input_tokens": 40,
                "cache_creation_input_tokens": 0,
                "output_tokens": 25
            })
        );
        let content = resp["content"].as_array().unwrap();
        assert_eq!(content.len(), 3);
        assert_eq!(content[0], json!({"type": "thinking", "thinking": "Let me search."}));
        assert_eq!(content[1], json!({"type": "text", "text": "Looking that up."}));
        assert_eq!(
            content[2],
            json!({"type": "tool_use", "id": "toolu_abc", "name": "search", "input": {"q": "rust"}})
        );
    }

    #[test]
    fn sse_translator_full_thinking_text_tool_sequence() {
        let mut tr = AnthropicSseTranslator::new();
        let mut raw = String::new();
        raw.push_str(&tr.emit_message_start("msg_42", "qwen4", 120, 20));
        raw.push_str(&tr.push_thinking("Step 1. "));
        raw.push_str(&tr.push_thinking("Step 2."));
        raw.push_str(&tr.push_text("Calling tool."));
        raw.push_str(&tr.push_tool_delta(&ToolCallDelta::Start {
            index: 0,
            id: "toolu_0".to_string(),
            name: "calc".to_string(),
        }));
        raw.push_str(&tr.push_tool_delta(&ToolCallDelta::Arguments {
            index: 0,
            arguments: "{\"x\":".to_string(),
        }));
        raw.push_str(&tr.push_tool_delta(&ToolCallDelta::Arguments {
            index: 0,
            arguments: "1}".to_string(),
        }));
        raw.push_str(&tr.finish("tool_calls", None, 19));

        let events = parse_sse_events(&raw);
        let names: Vec<&str> = events.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "message_start",
                "ping",
                "content_block_start", // 0: thinking
                "content_block_delta", // thinking 1
                "content_block_delta", // thinking 2
                "content_block_stop",  // stop 0
                "content_block_start", // 1: text
                "content_block_delta", // text
                "content_block_stop",  // stop 1
                "content_block_start", // 2: tool_use
                "content_block_delta", // input_json 1
                "content_block_delta", // input_json 2
                "content_block_stop",  // stop 2
                "message_delta",
                "message_stop",
            ]
        );

        assert_eq!(events[0].1["message"]["usage"]["input_tokens"], 100);
        assert_eq!(events[0].1["message"]["usage"]["cache_read_input_tokens"], 20);
        assert_eq!(events[2].1["index"], 0);
        assert_eq!(events[2].1["content_block"]["type"], "thinking");
        assert_eq!(events[3].1["delta"]["type"], "thinking_delta");
        assert_eq!(events[6].1["index"], 1);
        assert_eq!(events[6].1["content_block"]["type"], "text");
        assert_eq!(events[7].1["delta"]["text"], "Calling tool.");
        assert_eq!(events[9].1["index"], 2);
        assert_eq!(events[9].1["content_block"]["id"], "toolu_0");
        assert_eq!(events[10].1["delta"]["type"], "input_json_delta");
        assert_eq!(events[10].1["delta"]["partial_json"], "{\"x\":");
        assert_eq!(events[11].1["delta"]["partial_json"], "1}");
        assert_eq!(events[13].1["delta"]["stop_reason"], "tool_use");
        assert_eq!(events[13].1["usage"]["output_tokens"], 19);
    }

    #[test]
    fn tool_result_with_image_and_utf8_error_and_stop_sequence_sse() {
        let req = json!({
            "max_tokens": 64,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_utf8",
                            "is_error": true,
                            "content": "失败了"
                        },
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_img",
                            "content": [
                                {"type": "text", "text": "Captured:"},
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": "image/jpeg",
                                        "data": "AA=="
                                    }
                                }
                            ]
                        }
                    ]
                }
            ]
        });
        let (oai, _) = translate_anthropic_request(req, "m").unwrap();
        let msgs = oai["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0]["role"], "tool");
        assert_eq!(msgs[0]["content"], "Error: 失败了");
        assert_eq!(msgs[1]["role"], "tool");
        let img_parts = msgs[1]["content"].as_array().unwrap();
        assert_eq!(img_parts.len(), 2);
        assert_eq!(
            img_parts[1],
            json!({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AA=="}})
        );

        let mut tr = AnthropicSseTranslator::new();
        let mut raw = String::new();
        raw.push_str(&tr.emit_message_start("msg_s", "qwen4", 10, 0));
        raw.push_str(&tr.push_tool_delta(&ToolCallDelta::Start {
            index: 0,
            id: "t0".to_string(),
            name: "a".to_string(),
        }));
        raw.push_str(&tr.push_tool_delta(&ToolCallDelta::Arguments {
            index: 0,
            arguments: "{}".to_string(),
        }));
        raw.push_str(&tr.push_tool_delta(&ToolCallDelta::Start {
            index: 1,
            id: "t1".to_string(),
            name: "b".to_string(),
        }));
        raw.push_str(&tr.push_tool_delta(&ToolCallDelta::Arguments {
            index: 1,
            arguments: "{}".to_string(),
        }));
        raw.push_str(&tr.finish("stop", Some("END"), 7));

        let events = parse_sse_events(&raw);
        let delta_ev = events.iter().find(|(n, _)| n == "message_delta").unwrap();
        assert_eq!(delta_ev.1["delta"]["stop_reason"], "stop_sequence");
        assert_eq!(delta_ev.1["delta"]["stop_sequence"], "END");
        assert_eq!(delta_ev.1["usage"]["output_tokens"], 7);
    }
}
