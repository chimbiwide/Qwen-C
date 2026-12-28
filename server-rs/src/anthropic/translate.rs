use serde_json::{json, Map, Value};

use crate::tools::ParsedToolCall;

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
        .ok_or_else(|| {
            "Anthropic 'tool_result' block requires non-empty 'tool_use_id'".to_string()
        })?;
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
            return Err(
                "'tool_result.content' must be a string or list of content blocks".to_string(),
            );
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
                    return Err(format!(
                        "Unsupported Anthropic 'system' block type: {btype:?}"
                    ));
                }
                let txt = obj
                    .get("text")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| {
                        "Anthropic 'system' text block requires string 'text'".to_string()
                    })?;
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
                                let args_json = serde_json::to_string(&input_val).map_err(|e| {
                                    format!("Failed to serialize tool_use input: {e}")
                                })?;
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
                    .ok_or_else(|| {
                        "Anthropic tool requires non-empty string 'name'".to_string()
                    })?;
                let mut fn_obj = Map::new();
                fn_obj.insert("name".to_string(), Value::String(name.to_string()));
                if let Some(desc) = t_obj.get("description").filter(|v| !v.is_null()) {
                    let s = desc.as_str().ok_or_else(|| {
                        "Anthropic tool 'description' must be a string".to_string()
                    })?;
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
