use serde_json::{json, Map, Value};

use crate::tools::ParsedToolCall;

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
            .ok_or_else(|| {
                "Responses 'input_image' requires non-empty 'image_url.url'".to_string()
            })?,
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
                let item_obj = item
                    .as_object()
                    .ok_or_else(|| "Each item in 'input' must be a JSON object".to_string())?;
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
                            let last_obj =
                                oai_messages.last_mut().unwrap().as_object_mut().unwrap();
                            if let Some(r) = pending_reasoning.take() {
                                if !last_obj.contains_key("reasoning_content") {
                                    last_obj
                                        .insert("reasoning_content".to_string(), Value::String(r));
                                }
                            }
                            match last_obj.get_mut("tool_calls") {
                                Some(Value::Array(arr)) => arr.push(tc),
                                _ => {
                                    last_obj
                                        .insert("tool_calls".to_string(), Value::Array(vec![tc]));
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
                            .ok_or_else(|| {
                                "Responses message item missing string 'role'".to_string()
                            })?;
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
                        .or_else(|| {
                            fmt_obj
                                .get("json_schema")
                                .and_then(|j| j.get("description"))
                        })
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
                let budget = budget_val.as_i64().ok_or_else(|| {
                    "'reasoning.max_tokens' must be a non-negative integer".to_string()
                })?;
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

pub(super) fn id_suffix(resp_id: &str) -> &str {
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
