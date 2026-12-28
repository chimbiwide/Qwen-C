use serde_json::{json, Map, Value};
use std::fmt::Write as _;

use crate::tools::{ParsedToolCall, ToolCallDelta};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResponsesReqMeta {
    pub model: String,
    pub stream: bool,
    pub instructions: Option<String>,
}

fn convert_responses_image_part(part: &Map<String, Value>) -> Result<Value, String> {
    let url = match part.get("image_url") {
        Some(Value::String(s)) if !s.is_empty() => s.as_str(),
        Some(Value::Object(obj)) => obj
            .get("url")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "Responses 'input_image' requires non-empty 'image_url.url'".to_string())?,
        _ => {
            return Err("Responses 'input_image' requires non-empty 'image_url'".to_string());
        }
    };
    Ok(json!({
        "type": "image_url",
        "image_url": {
            "url": url
        }
    }))
}

fn convert_responses_content_parts(parts: &[Value]) -> Result<Value, String> {
    let mut oai_parts = Vec::with_capacity(parts.len());
    for part in parts {
        if let Some(s) = part.as_str() {
            oai_parts.push(json!({"type": "text", "text": s}));
            continue;
        }
        let p_obj = part
            .as_object()
            .ok_or_else(|| "Each content part must be a JSON object".to_string())?;
        let ptype = p_obj
            .get("type")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "Content part missing string 'type'".to_string())?;
        match ptype {
            "input_text" | "output_text" | "text" => {
                let txt = p_obj
                    .get("text")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| format!("Responses '{ptype}' part requires string 'text'"))?;
                oai_parts.push(json!({"type": "text", "text": txt}));
            }
            "refusal" => {
                let txt = p_obj
                    .get("refusal")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                oai_parts.push(json!({"type": "text", "text": txt}));
            }
            "input_image" | "image_url" => {
                oai_parts.push(convert_responses_image_part(p_obj)?);
            }
            other => {
                return Err(format!("Unsupported Responses content part type: {other:?}"));
            }
        }
    }

    if oai_parts.is_empty() {
        return Ok(Value::String(String::new()));
    }
    if oai_parts.len() == 1
        && oai_parts[0].get("type").and_then(|v| v.as_str()) == Some("text")
    {
        if let Some(s) = oai_parts[0].get("text").and_then(|v| v.as_str()) {
            return Ok(Value::String(s.to_string()));
        }
    }
    Ok(Value::Array(oai_parts))
}

fn extract_reasoning_item_text(item: &Map<String, Value>) -> Option<String> {
    if let Some(summary) = item.get("summary").and_then(|v| v.as_array()) {
        let mut parts = Vec::new();
        for s in summary {
            if let Some(txt) = s.get("text").and_then(|v| v.as_str()) {
                if !txt.is_empty() {
                    parts.push(txt);
                }
            }
        }
        if !parts.is_empty() {
            return Some(parts.join("\n\n"));
        }
    }
    if let Some(txt) = item.get("text").and_then(|v| v.as_str()) {
        if !txt.is_empty() {
            return Some(txt.to_string());
        }
    }
    None
}

fn convert_function_call_output(val: Option<&Value>) -> Result<Value, String> {
    match val {
        None | Some(Value::Null) => Ok(Value::String(String::new())),
        Some(Value::String(s)) => Ok(Value::String(s.clone())),
        Some(Value::Array(arr)) => {
            let looks_like_parts = !arr.is_empty()
                && arr.iter().all(|el| {
                    matches!(
                        el.get("type").and_then(|v| v.as_str()),
                        Some("input_text" | "output_text" | "text" | "input_image" | "image_url")
                    )
                });
            if looks_like_parts {
                convert_responses_content_parts(arr)
            } else {
                let s = serde_json::to_string(arr)
                    .map_err(|e| format!("Failed to serialize function_call_output: {e}"))?;
                Ok(Value::String(s))
            }
        }
        Some(other) => {
            let s = serde_json::to_string(other)
                .map_err(|e| format!("Failed to serialize function_call_output: {e}"))?;
            Ok(Value::String(s))
        }
    }
}

pub fn translate_responses_request(
    body: Value,
    default_model: &str,
) -> Result<(Value, ResponsesReqMeta), String> {
    let obj = body
        .as_object()
        .ok_or_else(|| "Request body must be a JSON object".to_string())?;

    let model = obj
        .get("model")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(default_model)
        .to_string();

    let stream = match obj.get("stream") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err("'stream' must be a boolean".to_string()),
    };

    let instructions: Option<String> = match obj.get("instructions") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => return Err("'instructions' must be a string".to_string()),
    };

    let mut oai_messages: Vec<Value> = Vec::new();
    if let Some(ref instr) = instructions {
        if !instr.is_empty() {
            oai_messages.push(json!({
                "role": "system",
                "content": instr
            }));
        }
    }

    let input = obj
        .get("input")
        .filter(|v| !v.is_null())
        .ok_or_else(|| "'input' is required".to_string())?;

    match input {
        Value::String(s) => {
            oai_messages.push(json!({
                "role": "user",
                "content": s
            }));
        }
        Value::Array(items) => {
            if items.is_empty() {
                return Err("'input' list must not be empty".to_string());
            }
            let mut pending_reasoning: Option<String> = None;

            for item in items {
                let item_obj = item.as_object().ok_or_else(|| {
                    "Each item in 'input' must be a JSON object".to_string()
                })?;
                let item_type = item_obj.get("type").and_then(|v| v.as_str());

                match item_type {
                    Some("reasoning") => {
                        if let Some(r) = extract_reasoning_item_text(item_obj) {
                            match &mut pending_reasoning {
                                Some(existing) => {
                                    existing.push_str("\n\n");
                                    existing.push_str(&r);
                                }
                                None => pending_reasoning = Some(r),
                            }
                        }
                    }
                    Some("function_call") => {
                        let call_id = item_obj
                            .get("call_id")
                            .or_else(|| item_obj.get("id"))
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                            .ok_or_else(|| {
                                "Responses 'function_call' item requires non-empty 'call_id'"
                                    .to_string()
                            })?;
                        let name = item_obj
                            .get("name")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                            .ok_or_else(|| {
                                "Responses 'function_call' item requires non-empty 'name'"
                                    .to_string()
                            })?;
                        let arguments = match item_obj.get("arguments") {
                            None | Some(Value::Null) => "{}".to_string(),
                            Some(Value::String(s)) => s.clone(),
                            Some(other) => serde_json::to_string(other).map_err(|e| {
                                format!("Failed to serialize function_call arguments: {e}")
                            })?,
                        };
                        let tc = json!({
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": arguments
                            }
                        });

                        let can_append = oai_messages
                            .last()
                            .and_then(|m| m.get("role"))
                            .and_then(|v| v.as_str())
                            == Some("assistant");
                        if can_append {
                            let last_obj = oai_messages.last_mut().unwrap().as_object_mut().unwrap();
                            if let Some(r) = pending_reasoning.take() {
                                if !last_obj.contains_key("reasoning_content") {
                                    last_obj.insert("reasoning_content".to_string(), Value::String(r));
                                }
                            }
                            match last_obj.get_mut("tool_calls") {
                                Some(Value::Array(arr)) => arr.push(tc),
                                _ => {
                                    last_obj.insert("tool_calls".to_string(), Value::Array(vec![tc]));
                                }
                            }
                        } else {
                            let mut asst = Map::new();
                            asst.insert("role".to_string(), Value::String("assistant".to_string()));
                            asst.insert("content".to_string(), Value::String(String::new()));
                            if let Some(r) = pending_reasoning.take() {
                                asst.insert("reasoning_content".to_string(), Value::String(r));
                            }
                            asst.insert("tool_calls".to_string(), Value::Array(vec![tc]));
                            oai_messages.push(Value::Object(asst));
                        }
                    }
                    Some("function_call_output") => {
                        pending_reasoning = None;
                        let call_id = item_obj
                            .get("call_id")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                            .ok_or_else(|| {
                                "Responses 'function_call_output' item requires non-empty 'call_id'"
                                    .to_string()
                            })?;
                        let content = convert_function_call_output(item_obj.get("output"))?;
                        oai_messages.push(json!({
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": content
                        }));
                    }
                    Some("message") | None => {
                        let raw_role = item_obj
                            .get("role")
                            .and_then(|v| v.as_str())
                            .ok_or_else(|| "Responses message item missing string 'role'".to_string())?;
                        let mapped_role = match raw_role {
                            "developer" | "system" => "system",
                            "user" => "user",
                            "assistant" => "assistant",
                            other => {
                                return Err(format!("Unsupported Responses message role: {other:?}"));
                            }
                        };

                        let content_val = match item_obj.get("content") {
                            None | Some(Value::Null) => Value::String(String::new()),
                            Some(Value::String(s)) => Value::String(s.clone()),
                            Some(Value::Array(parts)) => convert_responses_content_parts(parts)?,
                            Some(_) => {
                                return Err(
                                    "Responses message 'content' must be a string or list of parts"
                                        .to_string(),
                                );
                            }
                        };

                        let mut msg = Map::new();
                        msg.insert("role".to_string(), Value::String(mapped_role.to_string()));
                        msg.insert("content".to_string(), content_val);
                        if mapped_role == "assistant" {
                            if let Some(r) = pending_reasoning.take() {
                                msg.insert("reasoning_content".to_string(), Value::String(r));
                            }
                        } else {
                            pending_reasoning = None;
                        }
                        oai_messages.push(Value::Object(msg));
                    }
                    Some(other) => {
                        return Err(format!("Unsupported Responses input item type: {other:?}"));
                    }
                }
            }
        }
        _ => return Err("'input' must be a string or list of input items".to_string()),
    }

    if oai_messages.is_empty() {
        return Err("'input' produced no messages".to_string());
    }

    let mut out = Map::new();
    out.insert("model".to_string(), Value::String(model.clone()));
    out.insert("messages".to_string(), Value::Array(oai_messages));
    out.insert("stream".to_string(), Value::Bool(stream));

    // Tools translation: flat Responses-style OR nested Chat-style -> Chat-style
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
                if let Some(tt) = t_obj.get("type").and_then(|v| v.as_str()) {
                    if tt != "function" {
                        return Err(format!("Unsupported Responses tool type: {tt:?}"));
                    }
                }
                if let Some(fn_val) = t_obj.get("function") {
                    let fn_obj = fn_val
                        .as_object()
                        .ok_or_else(|| "Tool 'function' must be a JSON object".to_string())?;
                    if fn_obj
                        .get("name")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                        .is_none()
                    {
                        return Err("Tool 'function.name' must be a non-empty string".to_string());
                    }
                    oai_tools.push(json!({
                        "type": "function",
                        "function": Value::Object(fn_obj.clone())
                    }));
                } else {
                    let name = t_obj
                        .get("name")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| {
                            "Responses function tool requires non-empty string 'name'".to_string()
                        })?;
                    let mut fn_map = Map::new();
                    fn_map.insert("name".to_string(), Value::String(name.to_string()));
                    if let Some(desc) = t_obj.get("description").filter(|v| !v.is_null()) {
                        fn_map.insert("description".to_string(), desc.clone());
                    }
                    if let Some(params) = t_obj.get("parameters").filter(|v| !v.is_null()) {
                        fn_map.insert("parameters".to_string(), params.clone());
                    }
                    if let Some(strict) = t_obj.get("strict").filter(|v| !v.is_null()) {
                        fn_map.insert("strict".to_string(), strict.clone());
                    }
                    oai_tools.push(json!({
                        "type": "function",
                        "function": Value::Object(fn_map)
                    }));
                }
            }
            out.insert("tools".to_string(), Value::Array(oai_tools));
        }
    }

    // tool_choice translation
    if let Some(tc_val) = obj.get("tool_choice").filter(|v| !v.is_null()) {
        let mapped = match tc_val {
            Value::String(s) if matches!(s.as_str(), "auto" | "required" | "none") => {
                Value::String(s.clone())
            }
            Value::Object(tc_obj) => {
                if let Some(t) = tc_obj.get("type").and_then(|v| v.as_str()) {
                    if t != "function" {
                        return Err(format!("Unsupported Responses tool_choice.type: {t:?}"));
                    }
                }
                let name = tc_obj
                    .get("name")
                    .or_else(|| tc_obj.get("function").and_then(|f| f.get("name")))
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        "Object 'tool_choice' requires non-empty function 'name'".to_string()
                    })?;
                json!({
                    "type": "function",
                    "function": {"name": name}
                })
            }
            other => return Err(format!("Unsupported Responses tool_choice: {other}")),
        };
        out.insert("tool_choice".to_string(), mapped);
    }

    // text.format -> response_format
    if let Some(text_val) = obj.get("text").filter(|v| !v.is_null()) {
        let text_obj = text_val
            .as_object()
            .ok_or_else(|| "'text' must be a JSON object".to_string())?;
        if let Some(fmt_val) = text_obj.get("format").filter(|v| !v.is_null()) {
            let fmt_obj = fmt_val
                .as_object()
                .ok_or_else(|| "'text.format' must be a JSON object".to_string())?;
            let ftype = fmt_obj
                .get("type")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "'text.format.type' must be a string".to_string())?;
            match ftype {
                "text" => {}
                "json_object" => {
                    out.insert(
                        "response_format".to_string(),
                        json!({"type": "json_object"}),
                    );
                }
                "json_schema" => {
                    let schema = fmt_obj
                        .get("schema")
                        .or_else(|| fmt_obj.get("json_schema").and_then(|j| j.get("schema")))
                        .filter(|v| !v.is_null())
                        .ok_or_else(|| {
                            "'text.format' with type='json_schema' requires 'schema'".to_string()
                        })?;
                    let name = fmt_obj
                        .get("name")
                        .or_else(|| fmt_obj.get("json_schema").and_then(|j| j.get("name")))
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                        .unwrap_or("response");
                    let mut js_map = Map::new();
                    js_map.insert("name".to_string(), Value::String(name.to_string()));
                    js_map.insert("schema".to_string(), schema.clone());
                    if let Some(strict) = fmt_obj
                        .get("strict")
                        .or_else(|| fmt_obj.get("json_schema").and_then(|j| j.get("strict")))
                        .filter(|v| !v.is_null())
                    {
                        js_map.insert("strict".to_string(), strict.clone());
                    }
                    if let Some(desc) = fmt_obj
                        .get("description")
                        .or_else(|| fmt_obj.get("json_schema").and_then(|j| j.get("description")))
                        .filter(|v| !v.is_null())
                    {
                        js_map.insert("description".to_string(), desc.clone());
                    }
                    out.insert(
                        "response_format".to_string(),
                        json!({
                            "type": "json_schema",
                            "json_schema": Value::Object(js_map)
                        }),
                    );
                }
                other => {
                    return Err(format!("Unsupported Responses text.format.type: {other:?}"));
                }
            }
        }
    }

    // reasoning -> chat_template_kwargs (default thinking off unless reasoning effort given)
    match obj.get("reasoning") {
        None | Some(Value::Null) => {
            out.insert(
                "chat_template_kwargs".to_string(),
                json!({"enable_thinking": false}),
            );
        }
        Some(Value::Object(r_obj)) => {
            match r_obj.get("effort") {
                None | Some(Value::Null) => {
                    out.insert(
                        "chat_template_kwargs".to_string(),
                        json!({"enable_thinking": false}),
                    );
                }
                Some(Value::String(eff)) => {
                    let norm = eff.trim().to_ascii_lowercase();
                    match norm.as_str() {
                        "none" | "off" => {
                            out.insert(
                                "chat_template_kwargs".to_string(),
                                json!({"enable_thinking": false, "reasoning_effort": "off"}),
                            );
                        }
                        "low" | "minimal" => {
                            out.insert(
                                "chat_template_kwargs".to_string(),
                                json!({"enable_thinking": true, "reasoning_effort": "low"}),
                            );
                        }
                        "medium" => {
                            out.insert(
                                "chat_template_kwargs".to_string(),
                                json!({"enable_thinking": true, "reasoning_effort": "medium"}),
                            );
                        }
                        "high" => {
                            out.insert(
                                "chat_template_kwargs".to_string(),
                                json!({"enable_thinking": true, "reasoning_effort": "high"}),
                            );
                        }
                        "xhigh" | "max" => {
                            out.insert(
                                "chat_template_kwargs".to_string(),
                                json!({"enable_thinking": true, "reasoning_effort": "xhigh"}),
                            );
                        }
                        _ => {
                            return Err(format!(
                                "Unsupported Responses reasoning.effort: {eff:?}"
                            ));
                        }
                    }
                }
                Some(_) => return Err("'reasoning.effort' must be a string".to_string()),
            }
            if let Some(budget_val) = r_obj.get("max_tokens").filter(|v| !v.is_null()) {
                let budget = budget_val
                    .as_i64()
                    .ok_or_else(|| "'reasoning.max_tokens' must be a non-negative integer".to_string())?;
                if budget < 0 {
                    return Err("'reasoning.max_tokens' must be a non-negative integer".to_string());
                }
                out.insert("thinking_budget".to_string(), json!(budget));
            }
        }
        Some(_) => return Err("'reasoning' must be a JSON object".to_string()),
    }

    // max_output_tokens (or max_tokens) -> max_tokens
    if let Some(mt_val) = obj
        .get("max_output_tokens")
        .filter(|v| !v.is_null())
        .or_else(|| obj.get("max_tokens").filter(|v| !v.is_null()))
    {
        let n = mt_val
            .as_i64()
            .ok_or_else(|| "'max_output_tokens' must be a positive integer".to_string())?;
        if n <= 0 {
            return Err("'max_output_tokens' must be a positive integer".to_string());
        }
        out.insert("max_tokens".to_string(), json!(n));
    }

    // Passthrough sampling & decoding options
    for key in [
        "temperature",
        "top_p",
        "seed",
        "presence_penalty",
        "frequency_penalty",
        "logit_bias",
        "logprobs",
        "top_logprobs",
        "stop",
    ] {
        if let Some(v) = obj.get(key).filter(|v| !v.is_null()) {
            out.insert(key.to_string(), v.clone());
        }
    }

    let meta = ResponsesReqMeta {
        model,
        stream,
        instructions,
    };
    Ok((Value::Object(out), meta))
}

fn id_suffix(resp_id: &str) -> &str {
    resp_id.strip_prefix("resp_").unwrap_or(resp_id)
}

#[allow(clippy::too_many_arguments)]
pub fn build_responses_json(
    resp_id: &str,
    created_at: u64,
    model: &str,
    reasoning: Option<&str>,
    content: &str,
    tool_calls: &[ParsedToolCall],
    tool_ids: &[String],
    finish_reason: &str,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_tokens: usize,
    reasoning_tokens: usize,
) -> Value {
    let suffix = id_suffix(resp_id);
    let mut output: Vec<Value> = Vec::with_capacity(tool_calls.len() + 2);

    if let Some(r) = reasoning {
        if !r.is_empty() {
            output.push(json!({
                "id": format!("rs_{suffix}"),
                "type": "reasoning",
                "status": "completed",
                "summary": [{
                    "type": "summary_text",
                    "text": r
                }]
            }));
        }
    }

    if !content.is_empty() || tool_calls.is_empty() {
        output.push(json!({
            "id": format!("msg_{suffix}"),
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": content,
                "annotations": []
            }]
        }));
    }

    for (idx, tc) in tool_calls.iter().enumerate() {
        let call_id = tool_ids
            .get(idx)
            .filter(|s| !s.is_empty())
            .cloned()
            .unwrap_or_else(|| format!("call_{suffix}_{idx}"));
        output.push(json!({
            "id": format!("fc_{suffix}_{idx}"),
            "type": "function_call",
            "status": "completed",
            "call_id": call_id,
            "name": tc.name,
            "arguments": tc.arguments_json
        }));
    }

    let (status, incomplete_details) = if finish_reason == "length" {
        ("incomplete", json!({"reason": "max_output_tokens"}))
    } else {
        ("completed", Value::Null)
    };

    json!({
        "id": resp_id,
        "object": "response",
        "created_at": created_at,
        "status": status,
        "error": null,
        "incomplete_details": incomplete_details,
        "model": model,
        "output": output,
        "output_text": content,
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
    })
}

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
    fn translate_simple_string_input_and_instructions() {
        let req = json!({
            "model": "qwen4-35b",
            "instructions": "Be brief.",
            "input": "Hello world",
            "max_output_tokens": 128,
            "temperature": 0.5,
            "top_p": 0.9,
            "seed": 42,
            "presence_penalty": 0.2,
            "frequency_penalty": 0.1,
            "stop": ["DONE"]
        });
        let (oai, meta) = translate_responses_request(req, "default-m").unwrap();
        assert_eq!(meta.model, "qwen4-35b");
        assert!(!meta.stream);
        assert_eq!(meta.instructions.as_deref(), Some("Be brief."));

        assert_eq!(oai["max_tokens"], 128);
        assert_eq!(oai["temperature"], 0.5);
        assert_eq!(oai["top_p"], 0.9);
        assert_eq!(oai["seed"], 42);
        assert_eq!(oai["presence_penalty"], 0.2);
        assert_eq!(oai["frequency_penalty"], 0.1);
        assert_eq!(oai["stop"], json!(["DONE"]));
        assert_eq!(oai["chat_template_kwargs"]["enable_thinking"], false);

        let msgs = oai["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0], json!({"role": "system", "content": "Be brief."}));
        assert_eq!(msgs[1], json!({"role": "user", "content": "Hello world"}));
    }

    #[test]
    fn translate_multimodal_developer_role_and_multi_turn_tools() {
        let req = json!({
            "input": [
                {"role": "developer", "content": "Follow JSON rules."},
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "What is in this image?"},
                        {"type": "input_image", "image_url": "data:image/png;base64,QUJD"},
                        {"type": "input_image", "image_url": {"url": "https://example.com/x.png"}}
                    ]
                },
                {
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "Checking object via tool."}]
                },
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "lookup",
                    "arguments": "{\"id\":7}"
                },
                {
                    "type": "function_call",
                    "call_id": "call_2",
                    "name": "extra",
                    "arguments": "{}"
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": {"label": "cat"}
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_2",
                    "output": "ok"
                }
            ],
            "tools": [
                {
                    "type": "function",
                    "name": "lookup",
                    "description": "Lookup item",
                    "parameters": {"type": "object", "properties": {"id": {"type": "integer"}}},
                    "strict": true
                },
                {
                    "type": "function",
                    "function": {
                        "name": "extra",
                        "parameters": {"type": "object"}
                    }
                }
            ],
            "tool_choice": {"type": "function", "name": "lookup"},
            "reasoning": {"effort": "high"}
        });

        let (oai, meta) = translate_responses_request(req, "fallback-m").unwrap();
        assert_eq!(meta.model, "fallback-m");
        assert_eq!(oai["chat_template_kwargs"]["enable_thinking"], true);
        assert_eq!(oai["chat_template_kwargs"]["reasoning_effort"], "high");
        assert_eq!(
            oai["tool_choice"],
            json!({"type": "function", "function": {"name": "lookup"}})
        );

        let tools = oai["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0]["function"]["name"], "lookup");
        assert_eq!(tools[0]["function"]["strict"], true);
        assert_eq!(tools[1]["function"]["name"], "extra");

        let msgs = oai["messages"].as_array().unwrap();
        // system(developer), user(multimodal), assistant(2 tool_calls + reasoning), tool(call_1), tool(call_2)
        assert_eq!(msgs.len(), 5);
        assert_eq!(msgs[0], json!({"role": "system", "content": "Follow JSON rules."}));
        let user_parts = msgs[1]["content"].as_array().unwrap();
        assert_eq!(user_parts.len(), 3);
        assert_eq!(
            user_parts[1],
            json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}})
        );
        assert_eq!(
            user_parts[2],
            json!({"type": "image_url", "image_url": {"url": "https://example.com/x.png"}})
        );

        assert_eq!(msgs[2]["role"], "assistant");
        assert_eq!(msgs[2]["reasoning_content"], "Checking object via tool.");
        assert_eq!(msgs[2]["tool_calls"].as_array().unwrap().len(), 2);
        assert_eq!(msgs[2]["tool_calls"][0]["id"], "call_1");
        assert_eq!(msgs[2]["tool_calls"][1]["id"], "call_2");

        assert_eq!(
            msgs[3],
            json!({"role": "tool", "tool_call_id": "call_1", "content": "{\"label\":\"cat\"}"})
        );
        assert_eq!(
            msgs[4],
            json!({"role": "tool", "tool_call_id": "call_2", "content": "ok"})
        );
    }

    #[test]
    fn translate_text_formats_and_reasoning_efforts() {
        let req_schema = json!({
            "input": "Give JSON",
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "answer",
                    "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}},
                    "strict": true
                }
            },
            "reasoning": {"effort": "none"}
        });
        let (oai, _) = translate_responses_request(req_schema, "m").unwrap();
        assert_eq!(
            oai["response_format"],
            json!({
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}},
                    "strict": true
                }
            })
        );
        assert_eq!(oai["chat_template_kwargs"]["enable_thinking"], false);
        assert_eq!(oai["chat_template_kwargs"]["reasoning_effort"], "off");

        let req_obj = json!({
            "input": "Give JSON object",
            "text": {"format": {"type": "json_object"}}
        });
        let (oai_obj, _) = translate_responses_request(req_obj, "m").unwrap();
        assert_eq!(oai_obj["response_format"], json!({"type": "json_object"}));

        let req_txt = json!({
            "input": "Plain text",
            "text": {"format": {"type": "text"}}
        });
        let (oai_txt, _) = translate_responses_request(req_txt, "m").unwrap();
        assert!(oai_txt.get("response_format").is_none());
    }

    #[test]
    fn build_non_streaming_completed_and_incomplete_responses() {
        let tcs = vec![ParsedToolCall {
            name: "ping".to_string(),
            arguments_json: "{\"host\":\"127.0.0.1\"}".to_string(),
        }];
        let tids = vec!["call_xyz".to_string()];

        let resp = build_responses_json(
            "resp_100",
            1700000000,
            "qwen4",
            Some("Thinking..."),
            "Running ping.",
            &tcs,
            &tids,
            "tool_calls",
            50,
            30,
            10,
            12,
        );
        assert_eq!(resp["id"], "resp_100");
        assert_eq!(resp["object"], "response");
        assert_eq!(resp["created_at"], 1700000000);
        assert_eq!(resp["status"], "completed");
        assert_eq!(resp["incomplete_details"], Value::Null);
        assert_eq!(resp["output_text"], "Running ping.");
        assert_eq!(
            resp["usage"],
            json!({
                "input_tokens": 50,
                "input_tokens_details": {"cached_tokens": 10},
                "output_tokens": 30,
                "output_tokens_details": {"reasoning_tokens": 12},
                "total_tokens": 80
            })
        );

        let output = resp["output"].as_array().unwrap();
        assert_eq!(output.len(), 3);
        assert_eq!(output[0]["type"], "reasoning");
        assert_eq!(output[0]["id"], "rs_100");
        assert_eq!(output[0]["summary"][0]["text"], "Thinking...");
        assert_eq!(output[1]["type"], "message");
        assert_eq!(output[1]["id"], "msg_100");
        assert_eq!(output[1]["content"][0]["text"], "Running ping.");
        assert_eq!(output[2]["type"], "function_call");
        assert_eq!(output[2]["id"], "fc_100_0");
        assert_eq!(output[2]["call_id"], "call_xyz");
        assert_eq!(output[2]["name"], "ping");
        assert_eq!(output[2]["arguments"], "{\"host\":\"127.0.0.1\"}");

        let inc = build_responses_json(
            "resp_101",
            1700000001,
            "qwen4",
            None,
            "Truncated",
            &[],
            &[],
            "length",
            10,
            16,
            0,
            0,
        );
        assert_eq!(inc["status"], "incomplete");
        assert_eq!(inc["incomplete_details"], json!({"reason": "max_output_tokens"}));
    }

    #[test]
    fn sse_translator_full_sequence_and_monotonic_seq_numbers() {
        let mut tr = ResponsesSseTranslator::new("resp_77", 1700000123, "qwen4");
        let mut raw = String::new();
        raw.push_str(&tr.emit_created());
        raw.push_str(&tr.push_reasoning("Think "));
        raw.push_str(&tr.push_reasoning("hard."));
        raw.push_str(&tr.push_text("Hello "));
        raw.push_str(&tr.push_text("world!"));
        raw.push_str(&tr.push_tool_delta(&ToolCallDelta::Start {
            index: 0,
            id: "call_1".to_string(),
            name: "echo".to_string(),
        }));
        raw.push_str(&tr.push_tool_delta(&ToolCallDelta::Arguments {
            index: 0,
            arguments: "{\"msg\":".to_string(),
        }));
        raw.push_str(&tr.push_tool_delta(&ToolCallDelta::Arguments {
            index: 0,
            arguments: "\"hi\"}".to_string(),
        }));
        raw.push_str(&tr.finish("tool_calls", 80, 40, 15, 10));

        let events = parse_sse_events(&raw);
        let names: Vec<&str> = events.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "response.created",
                "response.in_progress",
                "response.output_item.added",            // reasoning
                "response.reasoning_summary_text.delta", // "Think "
                "response.reasoning_summary_text.delta", // "hard."
                "response.reasoning_summary_text.done",
                "response.output_item.done",             // reasoning done
                "response.output_item.added",            // message
                "response.content_part.added",
                "response.output_text.delta",            // "Hello "
                "response.output_text.delta",            // "world!"
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",             // message done
                "response.output_item.added",            // function_call
                "response.function_call_arguments.delta",
                "response.function_call_arguments.delta",
                "response.function_call_arguments.done",
                "response.output_item.done",             // function_call done
                "response.completed",
            ]
        );

        // Verify strictly monotonic 0..N sequence_number on every event
        for (i, (ev_name, payload)) in events.iter().enumerate() {
            assert_eq!(payload["type"], *ev_name);
            assert_eq!(payload["sequence_number"], i as u64);
        }

        // Verify final response.completed payload carries complete accumulated output & usage
        let final_resp = &events.last().unwrap().1["response"];
        assert_eq!(final_resp["id"], "resp_77");
        assert_eq!(final_resp["status"], "completed");
        assert_eq!(final_resp["output_text"], "Hello world!");
        assert_eq!(final_resp["usage"]["input_tokens"], 80);
        assert_eq!(final_resp["usage"]["input_tokens_details"]["cached_tokens"], 15);
        assert_eq!(final_resp["usage"]["output_tokens"], 40);
        assert_eq!(final_resp["usage"]["output_tokens_details"]["reasoning_tokens"], 10);
        assert_eq!(final_resp["usage"]["total_tokens"], 120);

        let out_items = final_resp["output"].as_array().unwrap();
        assert_eq!(out_items.len(), 3);
        assert_eq!(out_items[0]["type"], "reasoning");
        assert_eq!(out_items[0]["summary"][0]["text"], "Think hard.");
        assert_eq!(out_items[1]["type"], "message");
        assert_eq!(out_items[1]["content"][0]["text"], "Hello world!");
        assert_eq!(out_items[2]["type"], "function_call");
        assert_eq!(out_items[2]["call_id"], "call_1");
        assert_eq!(out_items[2]["arguments"], "{\"msg\":\"hi\"}");
    }

    #[test]
    fn sse_translator_incomplete_on_length() {
        let mut tr = ResponsesSseTranslator::new("resp_len", 1700000200, "qwen4");
        let mut raw = String::new();
        raw.push_str(&tr.emit_created());
        raw.push_str(&tr.push_text("Partial"));
        raw.push_str(&tr.finish("length", 10, 5, 0, 0));

        let events = parse_sse_events(&raw);
        let (last_name, last_payload) = events.last().unwrap();
        assert_eq!(last_name, "response.incomplete");
        assert_eq!(last_payload["response"]["status"], "incomplete");
        assert_eq!(
            last_payload["response"]["incomplete_details"],
            json!({"reason": "max_output_tokens"})
        );
        assert_eq!(last_payload["response"]["output_text"], "Partial");
    }

    #[test]
    fn translate_nested_tool_choice_max_tokens_fallback_and_multi_tool_sse() {
        let req = json!({
            "input": "Run",
            "stream": true,
            "max_tokens": 64,
            "tool_choice": {"type": "function", "function": {"name": "f"}},
            "logit_bias": {"100": -2.0},
            "logprobs": true,
            "top_logprobs": 3,
            "reasoning": {"effort": "medium"}
        });
        let (oai, meta) = translate_responses_request(req, "m").unwrap();
        assert!(meta.stream);
        assert_eq!(oai["max_tokens"], 64);
        assert_eq!(
            oai["tool_choice"],
            json!({"type": "function", "function": {"name": "f"}})
        );
        assert_eq!(oai["logit_bias"], json!({"100": -2.0}));
        assert_eq!(oai["logprobs"], true);
        assert_eq!(oai["top_logprobs"], 3);
        assert_eq!(oai["chat_template_kwargs"]["enable_thinking"], true);
        assert_eq!(oai["chat_template_kwargs"]["reasoning_effort"], "medium");

        let mut tr = ResponsesSseTranslator::new("resp_multi", 1700000300, "qwen4");
        let mut raw = String::new();
        raw.push_str(&tr.emit_created());
        raw.push_str(&tr.push_tool_delta(&ToolCallDelta::Start {
            index: 0,
            id: "c0".to_string(),
            name: "first".to_string(),
        }));
        raw.push_str(&tr.push_tool_delta(&ToolCallDelta::Arguments {
            index: 0,
            arguments: "{\"a\":1}".to_string(),
        }));
        raw.push_str(&tr.push_tool_delta(&ToolCallDelta::Start {
            index: 1,
            id: "c1".to_string(),
            name: "second".to_string(),
        }));
        raw.push_str(&tr.push_tool_delta(&ToolCallDelta::Arguments {
            index: 1,
            arguments: "{\"b\":2}".to_string(),
        }));
        raw.push_str(&tr.finish("tool_calls", 20, 12, 5, 0));

        let events = parse_sse_events(&raw);
        for (i, (_, payload)) in events.iter().enumerate() {
            assert_eq!(payload["sequence_number"], i as u64);
        }
        let outputs = events.last().unwrap().1["response"]["output"]
            .as_array()
            .unwrap();
        assert_eq!(outputs.len(), 2);
        assert_eq!(outputs[0]["call_id"], "c0");
        assert_eq!(outputs[0]["arguments"], "{\"a\":1}");
        assert_eq!(outputs[1]["call_id"], "c1");
        assert_eq!(outputs[1]["arguments"], "{\"b\":2}");
    }
}
