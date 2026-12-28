use rustc_hash::{FxHashMap, FxHasher};
use serde_json::{Map, Value};
use std::borrow::Cow;
use std::fmt::Write as _;
use std::hash::Hasher;
use std::sync::{Mutex, OnceLock};

use crate::tokenizer::Qwen4Tokenizer;

pub const IM_END: &str = "<|im_end|>";
pub const TOOL_CALL_C: &str = "</tool_call>";
pub const THINK_O: &str = "<think>";
pub const THINK_C: &str = "</think>";

const IM_START_SYSTEM: &str = "<|im_start|>system\n";
const IM_START_USER: &str = "<|im_start|>user\n";
const IM_START_ASSISTANT: &str = "<|im_start|>assistant\n";
const IM_START_TOOL: &str = "<|im_start|>tool\n";
const IM_END_NL: &str = "<|im_end|>\n";
const NL_IM_END_NL: &str = "\n<|im_end|>\n";
const TOOL_CALL_O_NL: &str = "<tool_call>\n";
const VISION_PLACEHOLDER: &str = "<|vision_start|><|image_pad|><|vision_end|>";

#[derive(Debug, Clone)]
pub struct EncodeSegment<'a> {
    pub text: Cow<'a, str>,
    pub allow_special: bool,
}

/// Formats a serde_json::Value identically to Python's `json.dumps(v, ensure_ascii=False)`
/// (default separators `", "` and `": "`, preserving object key insertion order).
pub fn py_json_dumps(v: &Value) -> String {
    let mut out = String::with_capacity(128);
    write_py_json(v, &mut out);
    out
}

fn write_py_json_str(s: &str, out: &mut String) {
    out.reserve(s.len() + 2);
    out.push('"');
    let bytes = s.as_bytes();
    let mut chunk_start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'"' || b == b'\\' || b < 0x20 {
            if i > chunk_start {
                out.push_str(&s[chunk_start..i]);
            }
            match b {
                b'"' => out.push_str("\\\""),
                b'\\' => out.push_str("\\\\"),
                0x08 => out.push_str("\\b"),
                0x0C => out.push_str("\\f"),
                b'\n' => out.push_str("\\n"),
                b'\r' => out.push_str("\\r"),
                b'\t' => out.push_str("\\t"),
                ctrl => {
                    let _ = write!(out, "\\u{:04x}", ctrl as u32);
                }
            }
            chunk_start = i + 1;
        }
    }
    if chunk_start < bytes.len() {
        out.push_str(&s[chunk_start..]);
    }
    out.push('"');
}

fn write_py_json(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            let _ = write!(out, "{n}");
        }
        Value::String(s) => write_py_json_str(s, out),
        Value::Array(arr) => {
            out.push('[');
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_py_json(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (k, val)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_py_json_str(k, out);
                out.push_str(": ");
                write_py_json(val, out);
            }
            out.push('}');
        }
    }
}

pub fn normalize_thinking_controls(
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
) -> Result<&'static str, String> {
    let mapped_effort: Option<&'static str> = match reasoning_effort.map(|s| s.trim()) {
        None | Some("") => None,
        Some(s) if s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("none") => Some("off"),
        Some(s) if s.eq_ignore_ascii_case("low") || s.eq_ignore_ascii_case("minimal") => Some("low"),
        Some(s) if s.eq_ignore_ascii_case("high") || s.eq_ignore_ascii_case("medium") => Some("high"),
        Some(s) if s.eq_ignore_ascii_case("xhigh") || s.eq_ignore_ascii_case("max") => Some("xhigh"),
        Some(other) => {
            let low = other.to_ascii_lowercase();
            return Err(format!(
                "unsupported reasoning_effort value: {low:?}, expected one of (xhigh, high, low, off)"
            ));
        }
    };

    match (enable_thinking, mapped_effort) {
        (None, None) => Ok("high"),
        (None, Some(e)) => Ok(e),
        (Some(false), _) => Ok("off"),
        (Some(true), None) => Ok("high"),
        (Some(true), Some("off")) => Ok("low"),
        (Some(true), Some(e)) => Ok(e),
    }
}

pub fn normalize_messages(mut msgs: Vec<Value>, preserve_thinking: bool) -> Result<Vec<Value>, String> {
    for m in &mut msgs {
        let obj = m
            .as_object_mut()
            .ok_or_else(|| "each message must be a JSON object".to_string())?;
        let is_developer = match obj.get("role").and_then(|v| v.as_str()) {
            Some("developer") => true,
            Some("system" | "user" | "assistant" | "tool") => false,
            Some(other) => return Err(format!("unsupported message role: {other:?}")),
            None => return Err("message missing string 'role'".to_string()),
        };
        if is_developer {
            obj.insert("role".to_string(), Value::String("system".to_string()));
        }
        if !obj.contains_key("reasoning_content") && obj.contains_key("reasoning") {
            if let Some(r) = obj.remove("reasoning") {
                obj.insert("reasoning_content".to_string(), r);
            }
        }
    }

    if !preserve_thinking {
        let last_user = msgs
            .iter()
            .rposition(|m| m.get("role").and_then(|v| v.as_str()) == Some("user"));
        if let Some(lu) = last_user {
            for m in &mut msgs[..lu] {
                if m.get("role").and_then(|v| v.as_str()) == Some("assistant") {
                    if let Some(obj) = m.as_object_mut() {
                        obj.insert("reasoning_content".to_string(), Value::Array(Vec::new()));
                    }
                }
            }
        }
    }

    Ok(reorder_tool_results(msgs))
}

fn tool_call_id_index(tool_calls: Option<&Value>) -> FxHashMap<String, (usize, Option<String>)> {
    let mut index = FxHashMap::default();
    let Some(arr) = tool_calls.and_then(|v| v.as_array()) else {
        return index;
    };
    for (idx0, tc) in arr.iter().enumerate() {
        let position = idx0 + 1;
        let Some(obj) = tc.as_object() else { continue };
        let Some(cid_val) = obj.get("id") else { continue };
        if cid_val.is_null() {
            continue;
        }
        let key = match cid_val {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        };
        if index.contains_key(&key) {
            continue;
        }
        let name = obj
            .get("function")
            .and_then(|f| f.as_object())
            .and_then(|f| f.get("name"))
            .or_else(|| obj.get("name"))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        index.insert(key, (position, name));
    }
    index
}

fn reorder_tool_results(messages: Vec<Value>) -> Vec<Value> {
    // Fast path: if there are no tool messages, return immediately with zero allocations or moves.
    if !messages
        .iter()
        .any(|m| m.get("role").and_then(|v| v.as_str()) == Some("tool"))
    {
        return messages;
    }

    let mut out = Vec::with_capacity(messages.len());
    let mut id_index: FxHashMap<String, (usize, Option<String>)> = FxHashMap::default();
    let mut iter = messages.into_iter().peekable();

    while let Some(msg) = iter.next() {
        let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("");
        if role == "assistant" {
            id_index = tool_call_id_index(msg.get("tool_calls"));
            out.push(msg);
            continue;
        }
        if role != "tool" {
            out.push(msg);
            continue;
        }
        let mut run: Vec<(Option<usize>, usize, Value, Option<String>)> = Vec::new();
        let mut off = 0usize;
        let mut unresolved = false;

        let mut push_tool_msg = |tm: Value, off: &mut usize, unresolved: &mut bool| {
            let matched = match tm.get("tool_call_id").or_else(|| tm.get("id")) {
                None | Some(Value::Null) => None,
                Some(Value::String(s)) => id_index.get(s.as_str()),
                Some(other) => {
                    let k = other.to_string();
                    id_index.get(k.as_str())
                }
            };
            match matched {
                None => {
                    *unresolved = true;
                    run.push((None, *off, tm, None));
                }
                Some((pos, name)) => {
                    run.push((Some(*pos), *off, tm, name.clone()));
                }
            }
            *off += 1;
        };

        push_tool_msg(msg, &mut off, &mut unresolved);
        while iter
            .peek()
            .and_then(|m| m.get("role"))
            .and_then(|v| v.as_str())
            == Some("tool")
        {
            let tm = iter.next().unwrap();
            push_tool_msg(tm, &mut off, &mut unresolved);
        }

        if unresolved {
            for (_, _, tm, _) in run {
                out.push(tm);
            }
        } else {
            run.sort_by_key(|(pos, o, _, _)| (pos.unwrap_or(usize::MAX), *o));
            for (_, _, mut tm, name) in run {
                if let (Some(n_str), Some(obj)) = (name, tm.as_object_mut()) {
                    obj.insert("tool".to_string(), Value::String(n_str.clone()));
                    if obj.contains_key("name") {
                        obj.insert("name".to_string(), Value::String(n_str));
                    }
                }
                out.push(tm);
            }
        }
    }
    out
}

pub fn extract_image_parts_in_order<'a>(norm_msgs: &'a [Value]) -> Vec<&'a Value> {
    let mut out = Vec::new();
    for m in norm_msgs {
        if let Some(parts) = m.get("content").and_then(|v| v.as_array()) {
            for part in parts {
                if let Some(pt) = part.get("type").and_then(|v| v.as_str()) {
                    if pt == "image" || pt == "image_url" {
                        out.push(part);
                    }
                }
            }
        }
    }
    out
}

#[inline]
fn push_sp<'a>(segs: &mut Vec<EncodeSegment<'a>>, text: impl Into<Cow<'a, str>>) {
    let s = text.into();
    if !s.is_empty() {
        segs.push(EncodeSegment {
            text: s,
            allow_special: true,
        });
    }
}

#[inline]
fn push_dt<'a>(segs: &mut Vec<EncodeSegment<'a>>, text: impl Into<Cow<'a, str>>) {
    let s = text.into();
    if !s.is_empty() {
        segs.push(EncodeSegment {
            text: s,
            allow_special: false,
        });
    }
}

fn as_text<'a>(v: &'a Value) -> Cow<'a, str> {
    match v {
        Value::String(s) => Cow::Borrowed(s.as_str()),
        other => Cow::Owned(py_json_dumps(other)),
    }
}

fn normalize_tools<'a>(tools: Option<&'a [Value]>) -> Result<Vec<Cow<'a, Value>>, String> {
    let Some(list) = tools else { return Ok(Vec::new()) };
    if list.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(list.len());
    for t in list {
        let obj = t
            .as_object()
            .ok_or_else(|| format!("unsupported tool spec: {t}"))?;
        if obj.get("type").and_then(|v| v.as_str()) == Some("function") && obj.contains_key("function") {
            out.push(Cow::Borrowed(t));
        } else if let Some(fn_val) = obj.get("function") {
            let mut m = Map::new();
            m.insert("type".to_string(), Value::String("function".to_string()));
            m.insert("function".to_string(), fn_val.clone());
            out.push(Cow::Owned(Value::Object(m)));
        } else {
            let mut m = Map::new();
            m.insert("type".to_string(), Value::String("function".to_string()));
            m.insert("function".to_string(), t.clone());
            out.push(Cow::Owned(Value::Object(m)));
        }
    }
    Ok(out)
}

fn render_content<'a>(segs: &mut Vec<EncodeSegment<'a>>, content: Option<&'a Value>) -> Result<(), String> {
    let Some(c) = content else { return Ok(()) };
    if c.is_null() {
        return Ok(());
    }
    if let Some(s) = c.as_str() {
        push_dt(segs, s);
        return Ok(());
    }
    if let Some(arr) = c.as_array() {
        for part in arr {
            if let Some(s) = part.as_str() {
                push_dt(segs, s);
                continue;
            }
            let ptype = part.get("type").and_then(|v| v.as_str()).unwrap_or("");
            match ptype {
                "text" => {
                    let txt = part.get("text").and_then(|v| v.as_str()).unwrap_or("");
                    push_dt(segs, txt);
                }
                "image" | "image_url" => {
                    push_sp(segs, VISION_PLACEHOLDER);
                }
                "video" | "video_url" | "audio" | "audio_url" => {
                    return Err(format!("Unsupported media content part type: {ptype:?}"));
                }
                other => return Err(format!("unsupported content part type: {other:?}")),
            }
        }
        return Ok(());
    }
    push_dt(segs, as_text(c));
    Ok(())
}

fn render_tools_block<'a>(segs: &mut Vec<EncodeSegment<'a>>, tools_norm: &[Cow<'_, Value>]) {
    push_sp(
        segs,
        "# Tools\n\n\
         You may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n\
         <tools>\n",
    );
    for t in tools_norm {
        push_dt(segs, Cow::Owned(py_json_dumps(t.as_ref())));
        push_sp(segs, "\n");
    }
    push_sp(
        segs,
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
    );
    push_sp(segs, TOOL_CALL_O_NL);
    push_dt(
        segs,
        "<function={function-name}>\n\
         <parameter={parameter-name}>\n\
         {parameter-value}\n\
         </parameter>\n\
         </function>\n",
    );
    push_sp(segs, TOOL_CALL_C);
}

fn reasoning_to_text<'a>(reasoning: Option<&'a Value>) -> Cow<'a, str> {
    let Some(r) = reasoning else { return Cow::Borrowed("") };
    if r.is_null() {
        return Cow::Borrowed("");
    }
    if let Some(s) = r.as_str() {
        return Cow::Borrowed(s);
    }
    if let Some(arr) = r.as_array() {
        if arr.is_empty() {
            return Cow::Borrowed("");
        }
        let mut out = String::new();
        for part in arr {
            if let Some(s) = part.as_str() {
                out.push_str(s);
            } else if let Some(obj) = part.as_object() {
                let pt = obj.get("type").and_then(|v| v.as_str());
                if pt.is_none() || pt == Some("text") {
                    if let Some(t) = obj.get("text").and_then(|v| v.as_str()) {
                        out.push_str(t);
                    }
                } else {
                    out.push_str(&as_text(part));
                }
            } else {
                out.push_str(&as_text(part));
            }
        }
        return Cow::Owned(out);
    }
    as_text(r)
}

fn trim_cow_str<'a>(c: Cow<'a, str>) -> Cow<'a, str> {
    match c {
        Cow::Borrowed(s) => Cow::Borrowed(s.trim()),
        Cow::Owned(s) => {
            let trimmed = s.trim();
            if trimmed.len() == s.len() {
                Cow::Owned(s)
            } else {
                Cow::Owned(trimmed.to_string())
            }
        }
    }
}

fn trim_start_cow_in_place(c: &mut Cow<'_, str>) {
    match c {
        Cow::Borrowed(s) => *s = s.trim_start(),
        Cow::Owned(s) => {
            let trimmed_len = s.trim_start().len();
            let prefix = s.len() - trimmed_len;
            if prefix > 0 {
                s.drain(..prefix);
            }
        }
    }
}

fn trim_end_cow_in_place(c: &mut Cow<'_, str>) {
    match c {
        Cow::Borrowed(s) => *s = s.trim_end(),
        Cow::Owned(s) => {
            let trimmed_len = s.trim_end().len();
            s.truncate(trimmed_len);
        }
    }
}

fn write_tool_call_arguments(arguments: Option<&Value>, body: &mut String) -> Result<(), String> {
    let Some(arg) = arguments else { return Ok(()) };
    if arg.is_null() {
        return Ok(());
    }
    let parsed_owned: Value;
    let effective = if let Some(s) = arg.as_str() {
        let st = s.trim();
        if st.is_empty() {
            return Ok(());
        }
        parsed_owned = serde_json::from_str(st)
            .map_err(|_| format!("tool arguments not valid JSON: {s:?}"))?;
        &parsed_owned
    } else {
        arg
    };
    let mut emit_pair = |k: &str, v: &Value| {
        body.push_str("<parameter=");
        body.push_str(k);
        body.push_str(">\n");
        match v {
            Value::String(s) => body.push_str(s),
            other => write_py_json(other, body),
        }
        body.push_str("\n</parameter>\n");
    };
    if let Some(map) = effective.as_object() {
        for (k, v) in map {
            emit_pair(k, v);
        }
        return Ok(());
    }
    if let Some(arr) = effective.as_array() {
        for item in arr {
            let map = item
                .as_object()
                .ok_or_else(|| format!("list argument element must be dict, got {item}"))?;
            for (k, v) in map {
                emit_pair(k, v);
            }
        }
        return Ok(());
    }
    Err(format!("unsupported arguments type: {effective}"))
}

fn render_tool_call<'a>(segs: &mut Vec<EncodeSegment<'a>>, tc: &Value) -> Result<(), String> {
    let (name, args_val) = if let Some(fn_obj) = tc.get("function").and_then(|v| v.as_object()) {
        (
            fn_obj.get("name").and_then(|v| v.as_str()).unwrap_or(""),
            fn_obj.get("arguments"),
        )
    } else {
        (
            tc.get("name").and_then(|v| v.as_str()).unwrap_or(""),
            tc.get("arguments"),
        )
    };
    let mut body = String::with_capacity(128);
    body.push_str("<function=");
    body.push_str(name);
    body.push_str(">\n");
    write_tool_call_arguments(args_val, &mut body)?;
    body.push_str("</function>\n");
    push_sp(segs, TOOL_CALL_O_NL);
    push_dt(segs, Cow::Owned(body));
    push_sp(segs, TOOL_CALL_C);
    Ok(())
}

fn render_system<'a>(segs: &mut Vec<EncodeSegment<'a>>, m: &'a Value) -> Result<(), String> {
    push_sp(segs, IM_START_SYSTEM);
    render_content(segs, m.get("content"))?;
    push_sp(segs, IM_END_NL);
    Ok(())
}

fn render_user<'a>(segs: &mut Vec<EncodeSegment<'a>>, m: &'a Value) -> Result<(), String> {
    push_sp(segs, IM_START_USER);
    render_content(segs, m.get("content"))?;
    push_sp(segs, IM_END_NL);
    Ok(())
}

fn render_tool<'a>(segs: &mut Vec<EncodeSegment<'a>>, m: &'a Value) -> Result<(), String> {
    push_sp(segs, IM_START_TOOL);
    render_content(segs, m.get("content"))?;
    push_sp(segs, NL_IM_END_NL);
    Ok(())
}

fn render_assistant<'a>(segs: &mut Vec<EncodeSegment<'a>>, m: &'a Value) -> Result<(), String> {
    push_sp(segs, IM_START_ASSISTANT);
    let mut content_block = Vec::new();
    render_content(&mut content_block, m.get("content"))?;

    // Canonicalize outer whitespace of data segments (matching encoding_qwen4.py lines 410-425).
    for seg in &mut content_block {
        if seg.text.is_empty() {
            continue;
        }
        if seg.allow_special {
            break;
        }
        trim_start_cow_in_place(&mut seg.text);
        if !seg.text.is_empty() {
            break;
        }
    }
    for seg in content_block.iter_mut().rev() {
        if seg.text.is_empty() {
            continue;
        }
        if seg.allow_special {
            break;
        }
        trim_end_cow_in_place(&mut seg.text);
        if !seg.text.is_empty() {
            break;
        }
    }

    let r_text = trim_cow_str(reasoning_to_text(m.get("reasoning_content")));
    push_sp(segs, THINK_O);
    push_dt(segs, r_text);
    push_sp(segs, THINK_C);

    for seg in content_block {
        if !seg.text.is_empty() {
            segs.push(seg);
        }
    }

    if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
        for tc in tcs {
            render_tool_call(segs, tc)?;
        }
    }

    push_sp(segs, IM_END);
    push_sp(segs, "\n");
    Ok(())
}

pub fn encode_chat_segments_with_sys_end<'a>(
    norm_msgs: &'a [Value],
    tools: Option<&'a [Value]>,
    add_generation_prompt: bool,
    effective_effort: &'a str,
) -> Result<(Vec<EncodeSegment<'a>>, usize), String> {
    let tools_norm = normalize_tools(tools)?;
    let mut segs = Vec::with_capacity(norm_msgs.len() * 5 + 8);

    // Leading synthetic effort + tools system block (zero clone of norm_msgs!).
    push_sp(&mut segs, IM_START_SYSTEM);
    let effort_line: Cow<'a, str> = match effective_effort {
        "xhigh" => Cow::Borrowed("Reasoning effort is set to xhigh."),
        "high" => Cow::Borrowed("Reasoning effort is set to high."),
        "low" => Cow::Borrowed("Reasoning effort is set to low."),
        "off" => Cow::Borrowed("Reasoning effort is set to off."),
        other => Cow::Owned(format!("Reasoning effort is set to {other}.")),
    };
    push_dt(&mut segs, effort_line);
    if !tools_norm.is_empty() {
        push_sp(&mut segs, "\n\n");
        render_tools_block(&mut segs, &tools_norm);
    }
    push_sp(&mut segs, IM_END_NL);

    let mut sys_seg_end = segs.len();
    let mut in_leading_sys = true;

    for m in norm_msgs {
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("");
        match role {
            "system" => {
                render_system(&mut segs, m)?;
                if in_leading_sys {
                    sys_seg_end = segs.len();
                }
            }
            "user" => {
                in_leading_sys = false;
                render_user(&mut segs, m)?;
            }
            "assistant" => {
                in_leading_sys = false;
                render_assistant(&mut segs, m)?;
            }
            "tool" => {
                in_leading_sys = false;
                render_tool(&mut segs, m)?;
            }
            other => return Err(format!("unsupported message role: {other:?}")),
        }
    }

    if add_generation_prompt {
        push_sp(&mut segs, IM_START_ASSISTANT);
        push_sp(&mut segs, THINK_O);
        if effective_effort == "off" {
            push_sp(&mut segs, THINK_C);
        }
    }
    Ok((segs, sys_seg_end))
}

#[allow(dead_code)]
pub fn encode_chat_segments<'a>(
    norm_msgs: &'a [Value],
    tools: Option<&'a [Value]>,
    add_generation_prompt: bool,
    effective_effort: &'a str,
) -> Result<Vec<EncodeSegment<'a>>, String> {
    let (segs, _) =
        encode_chat_segments_with_sys_end(norm_msgs, tools, add_generation_prompt, effective_effort)?;
    Ok(segs)
}

const SEG_MEMO_MIN_BYTES: usize = 8;
const SEG_MEMO_MAX_TOKENS: usize = 2 << 20;
const SEG_MEMO_MAX_BYTES: usize = 32 << 20;
const NIL_IDX: u32 = u32::MAX;

type SegKey = (usize, u64, usize, bool);

struct SegNode {
    key: SegKey,
    text: Box<str>,
    toks: Box<[i32]>,
    prev: u32,
    next: u32,
}

/// Zero-alloc-hit O(1) intrusive-LRU memo over `(tokenizer_ptr, fxhash, byte_len, allow_special)`.
struct SegMemo {
    map: FxHashMap<SegKey, u32>,
    nodes: Vec<SegNode>,
    head: u32,
    tail: u32,
    free_head: u32,
    tokens: usize,
    bytes: usize,
}

impl Default for SegMemo {
    fn default() -> Self {
        Self {
            map: FxHashMap::default(),
            nodes: Vec::new(),
            head: NIL_IDX,
            tail: NIL_IDX,
            free_head: NIL_IDX,
            tokens: 0,
            bytes: 0,
        }
    }
}

impl SegMemo {
    #[inline]
    fn unlink(&mut self, idx: u32) {
        let prev = self.nodes[idx as usize].prev;
        let next = self.nodes[idx as usize].next;
        if prev != NIL_IDX {
            self.nodes[prev as usize].next = next;
        } else {
            self.head = next;
        }
        if next != NIL_IDX {
            self.nodes[next as usize].prev = prev;
        } else {
            self.tail = prev;
        }
        self.nodes[idx as usize].prev = NIL_IDX;
        self.nodes[idx as usize].next = NIL_IDX;
    }

    #[inline]
    fn push_back(&mut self, idx: u32) {
        self.nodes[idx as usize].prev = self.tail;
        self.nodes[idx as usize].next = NIL_IDX;
        if self.tail != NIL_IDX {
            self.nodes[self.tail as usize].next = idx;
        } else {
            self.head = idx;
        }
        self.tail = idx;
    }

    #[inline]
    fn extend_if_cached(&mut self, key: &SegKey, text: &str, out: &mut Vec<i32>) -> bool {
        let Some(&idx) = self.map.get(key) else {
            return false;
        };
        if &*self.nodes[idx as usize].text != text {
            return false;
        }
        if self.tail != idx {
            self.unlink(idx);
            self.push_back(idx);
        }
        out.extend_from_slice(&self.nodes[idx as usize].toks);
        true
    }

    fn free_node(&mut self, idx: u32) {
        self.unlink(idx);
        let n = &mut self.nodes[idx as usize];
        self.tokens -= n.toks.len();
        self.bytes -= n.text.len();
        n.text = Box::from("");
        n.toks = Box::new([]);
        n.next = self.free_head;
        self.free_head = idx;
    }

    fn remove(&mut self, key: &SegKey) {
        if let Some(idx) = self.map.remove(key) {
            self.free_node(idx);
        }
    }

    fn insert(&mut self, key: SegKey, text: &str, toks: &[i32]) {
        if toks.len() > SEG_MEMO_MAX_TOKENS / 4 || text.len() > SEG_MEMO_MAX_BYTES / 4 {
            return;
        }
        self.remove(&key);
        while (self.tokens + toks.len() > SEG_MEMO_MAX_TOKENS
            || self.bytes + text.len() > SEG_MEMO_MAX_BYTES)
            && self.head != NIL_IDX
        {
            let old_idx = self.head;
            let old_key = self.nodes[old_idx as usize].key;
            self.map.remove(&old_key);
            self.free_node(old_idx);
        }
        let node = SegNode {
            key,
            text: Box::from(text),
            toks: Box::from(toks),
            prev: NIL_IDX,
            next: NIL_IDX,
        };
        let idx = if self.free_head != NIL_IDX {
            let i = self.free_head;
            self.free_head = self.nodes[i as usize].next;
            self.nodes[i as usize] = node;
            i
        } else {
            let i = self.nodes.len() as u32;
            self.nodes.push(node);
            i
        };
        self.push_back(idx);
        self.map.insert(key, idx);
        self.tokens += toks.len();
        self.bytes += text.len();
    }
}

fn seg_memo() -> Option<&'static Mutex<SegMemo>> {
    static MEMO: OnceLock<Option<Mutex<SegMemo>>> = OnceLock::new();
    MEMO.get_or_init(|| {
        if std::env::var("QWEN_TOK_MEMO").map(|v| v == "0").unwrap_or(false) {
            None
        } else {
            Some(Mutex::new(SegMemo::default()))
        }
    })
    .as_ref()
}

// Exact memo: tokenize_segment is a pure function of (tokenizer, text, allow_special).
fn tokenize_segment_memo(
    tok: &Qwen4Tokenizer,
    text: &str,
    allow_special: bool,
    ids: &mut Vec<i32>,
) -> Result<(), String> {
    let memo = match seg_memo() {
        Some(m) if text.len() >= SEG_MEMO_MIN_BYTES => m,
        _ => return tok.tokenize_segment(text, allow_special, ids),
    };
    let mut h = FxHasher::default();
    h.write(text.as_bytes());
    let key: SegKey = (tok as *const Qwen4Tokenizer as usize, h.finish(), text.len(), allow_special);
    if let Ok(mut g) = memo.lock() {
        if g.extend_if_cached(&key, text, ids) {
            return Ok(());
        }
    }
    let start = ids.len();
    tok.tokenize_segment(text, allow_special, ids)?;
    if let Ok(mut g) = memo.lock() {
        g.insert(key, text, &ids[start..]);
    }
    Ok(())
}

pub fn encode_chat_tokens_with_sys_prefix(
    tok: &Qwen4Tokenizer,
    norm_msgs: &[Value],
    tools: Option<&[Value]>,
    add_generation_prompt: bool,
    effective_effort: &str,
) -> Result<(Vec<i32>, usize), String> {
    let (segs, sys_seg_end) =
        encode_chat_segments_with_sys_end(norm_msgs, tools, add_generation_prompt, effective_effort)?;
    let mut ids = Vec::with_capacity(segs.len() * 16);
    let mut sys_prefix_len = 0usize;
    for (idx, seg) in segs.iter().enumerate() {
        tokenize_segment_memo(tok, &seg.text, seg.allow_special, &mut ids)?;
        if idx + 1 == sys_seg_end {
            sys_prefix_len = ids.len();
        }
    }
    Ok((ids, sys_prefix_len))
}

#[allow(dead_code)]
pub fn encode_chat_tokens(
    tok: &Qwen4Tokenizer,
    norm_msgs: &[Value],
    tools: Option<&[Value]>,
    add_generation_prompt: bool,
    effective_effort: &str,
) -> Result<Vec<i32>, String> {
    let (ids, _) = encode_chat_tokens_with_sys_prefix(
        tok,
        norm_msgs,
        tools,
        add_generation_prompt,
        effective_effort,
    )?;
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_py_json_dumps_escapes_and_unicode() {
        let v = json!({
            "msg": "quote \" backslash \\ newline \n tab \t ctrl \u{0001}\u{0008}\u{000c}\r",
            "cjk": "你好🚀café",
            "nums": [1, -42, 3.5, true, false, null]
        });
        let s = py_json_dumps(&v);
        assert_eq!(
            s,
            "{\"msg\": \"quote \\\" backslash \\\\ newline \\n tab \\t ctrl \\u0001\\b\\f\\r\", \"cjk\": \"你好🚀café\", \"nums\": [1, -42, 3.5, true, false, null]}"
        );
    }

    #[test]
    fn test_seg_memo_intrusive_lru_order_and_collision_safety() {
        let mut memo = SegMemo::default();
        let mut out = Vec::new();
        let k1: SegKey = (1, 100, 8, false);
        let k2: SegKey = (1, 200, 8, false);
        memo.insert(k1, "aaaaaaaa", &[10, 11]);
        memo.insert(k2, "bbbbbbbb", &[20, 21]);

        // Hash collision with different text must return false (exact match safety).
        assert!(!memo.extend_if_cached(&k1, "cccccccc", &mut out));
        assert!(out.is_empty());

        // Exact hit promotes k1 to MRU (tail).
        assert!(memo.extend_if_cached(&k1, "aaaaaaaa", &mut out));
        assert_eq!(out, vec![10, 11]);
        assert_eq!(memo.nodes[memo.tail as usize].key, k1);
        assert_eq!(memo.nodes[memo.head as usize].key, k2);
    }
}
