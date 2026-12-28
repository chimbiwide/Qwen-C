use regex::Regex;
use serde_json::{Map, Value};
use std::borrow::Cow;
use std::fmt::Write as _;
use std::sync::OnceLock;

#[derive(Debug, Clone)]
pub struct ParsedToolCall {
    pub name: String,
    pub arguments_json: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolCallDelta {
    /// Emitted once as soon as `<function=NAME>` is complete.
    /// Caller emits initial SSE chunk: index, id, type="function", function={name, arguments:""}.
    Start {
        index: usize,
        id: String,
        name: String,
    },
    /// Emitted incrementally as valid JSON argument fragments become ready.
    /// Caller emits SSE chunk: index, function={arguments}.
    Arguments {
        index: usize,
        arguments: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FinishedToolCall {
    pub index: usize,
    pub id: String,
    pub name: String,
    /// Exact validated final JSON arguments string (matches concatenation of all emitted
    /// `ToolCallDelta::Arguments` chunks, including `final_deltas`).
    pub arguments_json: String,
    /// Final closing (`"}`, `}`, `{}`) or fallback (`Start` + `Arguments`) deltas to send on SSE.
    pub final_deltas: Vec<ToolCallDelta>,
}

fn fn_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?s)^\s*<function=(?P<name>[^\r\n>]+?)>[ \t]*(?:\r?\n)?(?P<body>.*?)</function>\s*$").unwrap()
    })
}

fn is_valid_param_close_tail(tail: &str) -> bool {
    let trimmed = tail.trim_start();
    trimmed.is_empty() || trimmed.starts_with("<parameter=")
}

fn find_param_open(body: &str, from: usize) -> Option<(&str, usize)> {
    let bytes = body.as_bytes();
    let mut pos = from;
    while pos < bytes.len() {
        if body[pos..].starts_with("<parameter=") {
            let key_start = pos + "<parameter=".len();
            let rest = &body[key_start..];
            let nl = rest.find('\n').unwrap_or(rest.len());
            if let Some(gt_rel) = rest[..nl].find('>') {
                let key = &rest[..gt_rel];
                let after_gt = key_start + gt_rel + 1;
                return Some((key, after_gt));
            }
        }
        match body[pos..].find('\n') {
            Some(off) => pos += off + 1,
            None => break,
        }
    }
    None
}

/// Linear-time scanner over normalized (`\n`-only) `<function=...>` body.
/// Supports canonical `<parameter=k>\nval\n</parameter>`, canonical empty `<parameter=k>\n\n</parameter>`,
/// single/zero-newline empty `<parameter=k>\n</parameter>` and `<parameter=k></parameter>`,
/// and values containing literal `</parameter>` lines/substrings.
fn parse_parameters(body: &str) -> Vec<(&str, &str)> {
    const CLOSE_TAG: &str = "</parameter>";
    const NL_CLOSE_TAG: &str = "\n</parameter>";

    let mut out = Vec::new();
    let mut cursor = 0usize;

    while let Some((key, after_gt)) = find_param_open(body, cursor) {
        let rem = &body[after_gt..];

        // Case 1: zero-newline empty `<parameter=k></parameter>`
        if let Some(after_close) = rem.strip_prefix(CLOSE_TAG) {
            if is_valid_param_close_tail(after_close) {
                out.push((key, ""));
                cursor = after_gt + CLOSE_TAG.len();
                if body[cursor..].starts_with('\n') {
                    cursor += 1;
                }
                continue;
            }
        }

        // Case 2: single-newline empty `<parameter=k>\n</parameter>`
        if let Some(after_close) = rem.strip_prefix(NL_CLOSE_TAG) {
            if is_valid_param_close_tail(after_close) {
                out.push((key, ""));
                cursor = after_gt + NL_CLOSE_TAG.len();
                if body[cursor..].starts_with('\n') {
                    cursor += 1;
                }
                continue;
            }
        }

        // Case 3: canonical `<parameter=k>\n<value>\n</parameter>` (also handles optional spaces before `\n`)
        let after_spaces = rem.trim_start_matches([' ', '\t']);
        let Some(after_open_nl) = after_spaces.strip_prefix('\n') else {
            break;
        };
        let val_start = body.len() - after_open_nl.len();

        let mut search = val_start;
        let mut fallback_end: Option<(usize, usize)> = None;
        let mut chosen: Option<(usize, usize)> = None;

        while let Some(rel) = body[search..].find(NL_CLOSE_TAG) {
            let val_end = search + rel;
            let close_end = val_end + NL_CLOSE_TAG.len();
            let tail = &body[close_end..];
            let line_end_ok = tail.is_empty()
                || tail.starts_with('\n')
                || tail.trim_start_matches([' ', '\t']).starts_with('\n')
                || tail.trim_start_matches([' ', '\t']).is_empty();
            if line_end_ok {
                if is_valid_param_close_tail(tail) {
                    chosen = Some((val_end, close_end));
                    break;
                }
                if fallback_end.is_none() {
                    fallback_end = Some((val_end, close_end));
                }
            }
            search = close_end;
        }

        let Some((val_end, close_end)) = chosen.or(fallback_end) else {
            break;
        };
        out.push((key, &body[val_start..val_end]));
        cursor = close_end;
        if body[cursor..].starts_with('\n') {
            cursor += 1;
        }
    }

    out
}

fn schema_type(schema: Option<&Value>) -> Option<&'static str> {
    let map = schema?.as_object()?;
    if let Some(direct) = map.get("type") {
        if let Some(s) = direct.as_str() {
            return match_schema_type_str(s);
        }
        if let Some(arr) = direct.as_array() {
            for item in arr {
                if let Some(s) = item.as_str() {
                    if !s.eq_ignore_ascii_case("null") {
                        return match_schema_type_str(s);
                    }
                }
            }
            return Some("null");
        }
    }
    for union_key in ["anyOf", "oneOf"] {
        if let Some(arr) = map.get(union_key).and_then(|v| v.as_array()) {
            for choice in arr {
                if let Some(t) = schema_type(Some(choice)) {
                    if t != "null" {
                        return Some(t);
                    }
                }
            }
        }
    }
    if map.contains_key("properties") {
        return Some("object");
    }
    if map.contains_key("items") {
        return Some("array");
    }
    if let Some(en) = map.get("enum").and_then(|v| v.as_array()) {
        let mut saw_non_null = false;
        let mut all_str = true;
        let mut all_bool = true;
        let mut all_int = true;
        let mut all_num = true;
        for v in en {
            if v.is_null() {
                continue;
            }
            saw_non_null = true;
            all_str &= v.is_string();
            all_bool &= v.is_boolean();
            all_int &= v.is_i64() || v.is_u64();
            all_num &= v.is_number();
        }
        if !saw_non_null {
            return Some("null");
        }
        if all_str {
            return Some("string");
        }
        if all_bool {
            return Some("boolean");
        }
        if all_int {
            return Some("integer");
        }
        if all_num {
            return Some("number");
        }
    }
    None
}

fn match_schema_type_str(s: &str) -> Option<&'static str> {
    if s.eq_ignore_ascii_case("string") {
        Some("string")
    } else if s.eq_ignore_ascii_case("boolean") {
        Some("boolean")
    } else if s.eq_ignore_ascii_case("null") {
        Some("null")
    } else if s.eq_ignore_ascii_case("integer") {
        Some("integer")
    } else if s.eq_ignore_ascii_case("number") {
        Some("number")
    } else if s.eq_ignore_ascii_case("object") {
        Some("object")
    } else if s.eq_ignore_ascii_case("array") {
        Some("array")
    } else {
        Some("other")
    }
}

fn decode_value(raw: &str, schema: Option<&Value>) -> Value {
    let kind = schema_type(schema);
    if kind == Some("string") {
        return Value::String(raw.to_string());
    }
    if kind == Some("boolean") {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("true") {
            return Value::Bool(true);
        }
        if trimmed.eq_ignore_ascii_case("false") {
            return Value::Bool(false);
        }
        return Value::String(raw.to_string());
    }
    if kind == Some("null") {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("null") || trimmed.eq_ignore_ascii_case("none") {
            return Value::Null;
        }
        return Value::String(raw.to_string());
    }
    let parsed: Value = match serde_json::from_str(raw) {
        Ok(v) => v,
        Err(_) => return Value::String(raw.to_string()),
    };
    match kind {
        Some("integer") => {
            if parsed.is_i64() || parsed.is_u64() {
                parsed
            } else if let Some(f) = parsed.as_f64() {
                if f.fract() == 0.0 && f >= (i64::MIN as f64) && f < (i64::MAX as f64) {
                    Value::Number((f as i64).into())
                } else {
                    Value::String(raw.to_string())
                }
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("number") => {
            if parsed.is_number() {
                parsed
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("object") => {
            if parsed.is_object() {
                parsed
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("array") => {
            if parsed.is_array() {
                parsed
            } else {
                Value::String(raw.to_string())
            }
        }
        _ => parsed,
    }
}

fn tool_properties<'a>(function_name: &str, tools: Option<&'a [Value]>) -> Option<&'a Map<String, Value>> {
    let list = tools?;
    for tool in list {
        let Some(obj) = tool.as_object() else { continue };
        let fn_obj = if obj.get("type").and_then(|v| v.as_str()) == Some("function") {
            obj.get("function").and_then(|v| v.as_object())
        } else if obj.contains_key("function") {
            obj.get("function").and_then(|v| v.as_object())
        } else {
            Some(obj)
        };
        if let Some(f) = fn_obj {
            if f.get("name").and_then(|v| v.as_str()) == Some(function_name) {
                return f
                    .get("parameters")
                    .and_then(|p| p.get("properties"))
                    .and_then(|p| p.as_object());
            }
        }
    }
    None
}

/// Parses the decoded inner text between Qwen4's <tool_call> (248058) and </tool_call> (248059) control tokens.
pub fn parse_tool_call_inner(inner_text: &str, tools: Option<&[Value]>) -> Option<ParsedToolCall> {
    let caps = fn_re().captures(inner_text.trim_matches('\r'))?;
    let name = caps.name("name")?.as_str().trim();
    if name.is_empty() {
        return None;
    }
    let raw_body = caps.name("body")?.as_str();
    let body: Cow<'_, str> = if raw_body.contains("\r\n") {
        Cow::Owned(raw_body.replace("\r\n", "\n"))
    } else {
        Cow::Borrowed(raw_body)
    };
    let props = tool_properties(name, tools);
    let mut args = Map::new();
    for (key, val) in parse_parameters(&body) {
        let prop_schema = props.and_then(|p| p.get(key));
        args.insert(key.to_string(), decode_value(val, prop_schema));
    }
    let arguments_json = serde_json::to_string(&Value::Object(args)).ok()?;
    Some(ParsedToolCall {
        name: name.to_string(),
        arguments_json,
    })
}

/// Appends JSON-escaped string interior (without surrounding quotes) matching `serde_json::to_string` byte-for-byte.
fn append_json_escaped(s: &str, out: &mut String) {
    let bytes = s.as_bytes();
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'"' || b == b'\\' || b < 0x20 {
            if i > start {
                out.push_str(&s[start..i]);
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
            start = i + 1;
        }
    }
    if start < bytes.len() {
        out.push_str(&s[start..]);
    }
}

fn append_json_quoted(s: &str, out: &mut String) {
    out.push('"');
    append_json_escaped(s, out);
    out.push('"');
}

#[derive(Debug)]
enum StreamState {
    WaitFunction {
        buf: String,
    },
    BetweenParams {
        buf: String,
    },
    AfterParamOpen {
        key: String,
        is_string: bool,
        open_buf: String,
    },
    InValue {
        key: String,
        is_string: bool,
        at_value_start: bool,
        tag_buf: String,
        raw_val: String,
    },
    PendingClose {
        key: String,
        is_string: bool,
        close_text: &'static str,
        after_close: String,
        raw_val: String,
        case1: bool,
    },
    Done,
    Malformed,
}

/// Incremental streaming parser for Qwen4's XML tool-call syntax inside `<tool_call>...</tool_call>`.
///
/// - Emits `ToolCallDelta::Start` immediately when `<function=NAME>` completes.
/// - Streams JSON-escaped fragments incrementally for string-typed parameters (per tool schema)
///   with minimal lookahead (`<= 13` bytes for `\n</parameter>` and `<= 11` bytes for close
///   disambiguation when literal `</parameter>` appears inside code).
/// - Buffers non-string parameters (integer/number/bool/null/object/array/untyped) per value so
///   emitted JSON fragments ALWAYS concatenate into valid typed JSON matching `parse_tool_call_inner`.
/// - On `finish()`, closes any open JSON string/object and validates the final JSON, falling back
///   to `parse_tool_call_inner` if streaming could not recognize `<function=...>`.
pub struct StreamingToolCallParser {
    index: usize,
    id: String,
    tools: Option<Vec<Value>>,
    param_schemas: Option<Map<String, Value>>,
    name: Option<String>,
    raw_buf: String,
    pending_cr: bool,
    started: bool,
    finished: bool,
    opened_obj: bool,
    closed_obj: bool,
    emitted_args: String,
    state: StreamState,
}

impl StreamingToolCallParser {
    pub fn new(index: usize, id: String, tools: Option<&[Value]>) -> Self {
        Self {
            index,
            id,
            tools: tools.map(|t| t.to_vec()),
            param_schemas: None,
            name: None,
            raw_buf: String::new(),
            pending_cr: false,
            started: false,
            finished: false,
            opened_obj: false,
            closed_obj: false,
            emitted_args: String::new(),
            state: StreamState::WaitFunction { buf: String::new() },
        }
    }

    #[inline]
    #[allow(dead_code)]
    pub fn started(&self) -> bool {
        self.started
    }

    #[inline]
    #[allow(dead_code)]
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    #[inline]
    #[allow(dead_code)]
    pub fn raw_len(&self) -> usize {
        self.raw_buf.len()
    }

    /// Consumes the next UTF-8 text chunk from inside `<tool_call>...</tool_call>` and returns
    /// any ready OpenAI streaming deltas (`Start` and/or incremental `Arguments`).
    pub fn push(&mut self, text: &str) -> Vec<ToolCallDelta> {
        if self.finished || text.is_empty() {
            return Vec::new();
        }
        self.raw_buf.push_str(text);

        let mut deltas = Vec::new();
        let mut arg_chunk = String::new();

        // Normalize `\r\n` -> `\n` incrementally across arbitrary chunk boundaries.
        let normalized: Cow<'_, str> = if !self.pending_cr && !text.contains('\r') {
            Cow::Borrowed(text)
        } else {
            let mut s = String::with_capacity(text.len() + 1);
            let mut bytes = text.as_bytes();
            if self.pending_cr {
                self.pending_cr = false;
                if bytes.first() == Some(&b'\n') {
                    s.push('\n');
                    bytes = &bytes[1..];
                } else {
                    s.push('\r');
                }
            }
            let rest = std::str::from_utf8(bytes).unwrap_or("");
            let mut it = rest.chars().peekable();
            while let Some(c) = it.next() {
                if c == '\r' {
                    match it.peek() {
                        Some(&'\n') => {
                            it.next();
                            s.push('\n');
                        }
                        None => {
                            self.pending_cr = true;
                        }
                        Some(_) => {
                            s.push('\r');
                        }
                    }
                } else {
                    s.push(c);
                }
            }
            Cow::Owned(s)
        };

        self.feed_normalized(&normalized, &mut deltas, &mut arg_chunk);

        if !arg_chunk.is_empty() {
            self.emitted_args.push_str(&arg_chunk);
            deltas.push(ToolCallDelta::Arguments {
                index: self.index,
                arguments: arg_chunk,
            });
        }
        deltas
    }

    /// Finalizes the tool call on `</tool_call>` (or end of stream).
    /// Closes any open JSON string/object, validates final JSON, or falls back to
    /// `parse_tool_call_inner` if streaming did not emit `Start`.
    pub fn finish(&mut self) -> Option<FinishedToolCall> {
        if self.finished {
            return None;
        }
        self.finished = true;

        let mut final_deltas = Vec::new();
        let mut arg_chunk = String::new();

        if self.pending_cr {
            self.pending_cr = false;
            // Inside a value, a trailing lone `\r` is literal content; outside it's trimmed whitespace.
            if matches!(self.state, StreamState::InValue { .. }) {
                self.feed_normalized("\r", &mut final_deltas, &mut arg_chunk);
            }
        }

        if !self.started {
            let parsed = parse_tool_call_inner(&self.raw_buf, self.tools.as_deref())?;
            self.started = true;
            self.name = Some(parsed.name.clone());
            self.opened_obj = true;
            self.closed_obj = true;
            self.emitted_args = parsed.arguments_json.clone();
            final_deltas.push(ToolCallDelta::Start {
                index: self.index,
                id: self.id.clone(),
                name: parsed.name.clone(),
            });
            final_deltas.push(ToolCallDelta::Arguments {
                index: self.index,
                arguments: parsed.arguments_json.clone(),
            });
            return Some(FinishedToolCall {
                index: self.index,
                id: self.id.clone(),
                name: parsed.name,
                arguments_json: parsed.arguments_json,
                final_deltas,
            });
        }

        let prev_state = std::mem::replace(&mut self.state, StreamState::Done);
        match prev_state {
            StreamState::Done => {
                if !self.opened_obj {
                    arg_chunk.push_str("{}");
                    self.opened_obj = true;
                    self.closed_obj = true;
                } else if !self.closed_obj {
                    arg_chunk.push('}');
                    self.closed_obj = true;
                }
            }
            StreamState::WaitFunction { .. }
            | StreamState::BetweenParams { .. }
            | StreamState::AfterParamOpen { .. }
            | StreamState::Malformed => {
                if !self.opened_obj {
                    arg_chunk.push_str("{}");
                    self.opened_obj = true;
                    self.closed_obj = true;
                } else if !self.closed_obj {
                    arg_chunk.push('}');
                    self.closed_obj = true;
                }
            }
            StreamState::PendingClose {
                key,
                is_string,
                raw_val,
                case1,
                ..
            } => {
                if case1 {
                    if is_string {
                        self.emit_param_key_prefix(&key, &mut arg_chunk);
                        arg_chunk.push_str("\"\"");
                    } else {
                        self.emit_buffered_param(&key, "", &mut arg_chunk);
                    }
                } else if is_string {
                    arg_chunk.push('"');
                } else {
                    self.emit_buffered_param(&key, &raw_val, &mut arg_chunk);
                }
                if !self.opened_obj {
                    arg_chunk.push_str("{}");
                    self.opened_obj = true;
                } else {
                    arg_chunk.push('}');
                }
                self.closed_obj = true;
            }
            StreamState::InValue {
                key,
                is_string,
                tag_buf,
                mut raw_val,
                ..
            } => {
                if is_string {
                    if !tag_buf.is_empty() {
                        append_json_escaped(&tag_buf, &mut arg_chunk);
                    }
                    arg_chunk.push_str("\"}");
                    self.closed_obj = true;
                } else {
                    raw_val.push_str(&tag_buf);
                    self.emit_buffered_param(&key, &raw_val, &mut arg_chunk);
                    arg_chunk.push('}');
                    self.closed_obj = true;
                }
            }
        }

        if !arg_chunk.is_empty() {
            self.emitted_args.push_str(&arg_chunk);
            final_deltas.push(ToolCallDelta::Arguments {
                index: self.index,
                arguments: arg_chunk,
            });
        }

        // Validate emitted JSON (guaranteed valid by construction; fallback safeguard just in case).
        if serde_json::from_str::<Value>(&self.emitted_args).is_err() {
            return None;
        }

        Some(FinishedToolCall {
            index: self.index,
            id: self.id.clone(),
            name: self.name.clone().unwrap_or_default(),
            arguments_json: self.emitted_args.clone(),
            final_deltas,
        })
    }

    fn emit_param_key_prefix(&mut self, key: &str, out: &mut String) {
        if !self.opened_obj {
            out.push('{');
            self.opened_obj = true;
        } else {
            out.push(',');
        }
        append_json_quoted(key, out);
        out.push(':');
    }

    fn emit_buffered_param(&mut self, key: &str, raw_val: &str, out: &mut String) {
        let prop_schema = self.param_schemas.as_ref().and_then(|m| m.get(key));
        let val = decode_value(raw_val, prop_schema);
        let serialized = serde_json::to_string(&val).unwrap_or_else(|_| "null".to_string());
        self.emit_param_key_prefix(key, out);
        out.push_str(&serialized);
    }

    fn close_object_if_needed(&mut self, out: &mut String) {
        if !self.opened_obj {
            out.push_str("{}");
            self.opened_obj = true;
            self.closed_obj = true;
        } else if !self.closed_obj {
            out.push('}');
            self.closed_obj = true;
        }
    }

    fn feed_normalized(
        &mut self,
        mut rem: &str,
        deltas: &mut Vec<ToolCallDelta>,
        arg_chunk: &mut String,
    ) {
        const FUNC_PREFIX: &str = "<function=";
        const PARAM_PREFIX: &str = "<parameter=";
        const FUNC_CLOSE: &str = "</function>";
        const PARAM_CLOSE: &str = "</parameter>";
        const NL_PARAM_CLOSE: &str = "\n</parameter>";

        while !rem.is_empty() {
            match &mut self.state {
                StreamState::Done | StreamState::Malformed => {
                    return;
                }
                StreamState::WaitFunction { buf } => {
                    let mut chars = rem.char_indices().peekable();
                    if buf.is_empty() {
                        let mut skip = 0usize;
                        while let Some(&(idx, ch)) = chars.peek() {
                            if ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' {
                                chars.next();
                                skip = idx + ch.len_utf8();
                            } else {
                                break;
                            }
                        }
                        rem = &rem[skip..];
                        if rem.is_empty() {
                            return;
                        }
                    }

                    let mut transition_name: Option<String> = None;
                    let mut malformed = false;
                    let mut consumed = rem.len();
                    for (idx, ch) in rem.char_indices() {
                        if ch == '\n' || ch == '\r' {
                            malformed = true;
                            consumed = idx + ch.len_utf8();
                            break;
                        }
                        buf.push(ch);
                        if buf.len() <= FUNC_PREFIX.len() {
                            if !FUNC_PREFIX.starts_with(buf.as_str()) {
                                malformed = true;
                                consumed = idx + ch.len_utf8();
                                break;
                            }
                        } else if ch == '>' {
                            let name = buf[FUNC_PREFIX.len()..buf.len() - 1].trim();
                            if name.is_empty() {
                                malformed = true;
                            } else {
                                transition_name = Some(name.to_string());
                            }
                            consumed = idx + ch.len_utf8();
                            break;
                        }
                    }
                    rem = &rem[consumed..];

                    if malformed {
                        self.state = StreamState::Malformed;
                        return;
                    }
                    if let Some(name) = transition_name {
                        self.param_schemas =
                            tool_properties(&name, self.tools.as_deref()).cloned();
                        self.name = Some(name.clone());
                        self.started = true;
                        deltas.push(ToolCallDelta::Start {
                            index: self.index,
                            id: self.id.clone(),
                            name,
                        });
                        self.state = StreamState::BetweenParams { buf: String::new() };
                    }
                }
                StreamState::BetweenParams { buf } => {
                    if buf.is_empty() {
                        let trimmed = rem.trim_start_matches([' ', '\t', '\n']);
                        rem = trimmed;
                        if rem.is_empty() {
                            return;
                        }
                    }
                    let mut found_param: Option<String> = None;
                    let mut found_func_close = false;
                    let mut consumed = rem.len();

                    for (idx, ch) in rem.char_indices() {
                        if ch == '\n' {
                            buf.clear();
                            consumed = idx + 1;
                            break;
                        }
                        buf.push(ch);
                        if ch == '>' {
                            if buf == FUNC_CLOSE || buf.ends_with(FUNC_CLOSE) {
                                found_func_close = true;
                                consumed = idx + 1;
                                break;
                            }
                            if let Some(rest_key) = buf.strip_prefix(PARAM_PREFIX) {
                                let key = &rest_key[..rest_key.len() - 1];
                                found_param = Some(key.to_string());
                                consumed = idx + 1;
                                break;
                            }
                        }
                    }
                    rem = &rem[consumed..];

                    if found_func_close {
                        self.close_object_if_needed(arg_chunk);
                        self.state = StreamState::Done;
                        return;
                    }
                    if let Some(key) = found_param {
                        let prop_schema = self.param_schemas.as_ref().and_then(|m| m.get(&key));
                        let is_string = schema_type(prop_schema) == Some("string");
                        self.state = StreamState::AfterParamOpen {
                            key,
                            is_string,
                            open_buf: String::new(),
                        };
                    }
                }
                StreamState::AfterParamOpen {
                    key,
                    is_string,
                    open_buf,
                } => {
                    enum OpenOutcome {
                        NeedMore,
                        Case1Close,
                        EnterValue,
                        Malformed,
                    }
                    let mut outcome = OpenOutcome::NeedMore;
                    let mut consumed = rem.len();
                    for (idx, ch) in rem.char_indices() {
                        if open_buf.is_empty() {
                            if ch == '<' {
                                open_buf.push(ch);
                            } else if ch == ' ' || ch == '\t' {
                                open_buf.push(ch);
                            } else if ch == '\n' {
                                outcome = OpenOutcome::EnterValue;
                                consumed = idx + 1;
                                break;
                            } else {
                                outcome = OpenOutcome::Malformed;
                                consumed = idx + ch.len_utf8();
                                break;
                            }
                        } else if open_buf.starts_with('<') {
                            open_buf.push(ch);
                            if open_buf == PARAM_CLOSE {
                                outcome = OpenOutcome::Case1Close;
                                consumed = idx + ch.len_utf8();
                                break;
                            } else if !PARAM_CLOSE.starts_with(open_buf.as_str()) {
                                outcome = OpenOutcome::Malformed;
                                consumed = idx + ch.len_utf8();
                                break;
                            }
                        } else {
                            // open_buf holds only [ \t]+
                            if ch == ' ' || ch == '\t' {
                                open_buf.push(ch);
                            } else if ch == '\n' {
                                outcome = OpenOutcome::EnterValue;
                                consumed = idx + 1;
                                break;
                            } else {
                                outcome = OpenOutcome::Malformed;
                                consumed = idx + ch.len_utf8();
                                break;
                            }
                        }
                    }
                    rem = &rem[consumed..];

                    match outcome {
                        OpenOutcome::NeedMore => {}
                        OpenOutcome::Case1Close => {
                            let key = std::mem::take(key);
                            let is_string = *is_string;
                            self.state = StreamState::PendingClose {
                                key,
                                is_string,
                                close_text: PARAM_CLOSE,
                                after_close: String::new(),
                                raw_val: String::new(),
                                case1: true,
                            };
                        }
                        OpenOutcome::EnterValue => {
                            let key = std::mem::take(key);
                            let is_string = *is_string;
                            if is_string {
                                self.emit_param_key_prefix(&key, arg_chunk);
                                arg_chunk.push('"');
                            }
                            self.state = StreamState::InValue {
                                key,
                                is_string,
                                at_value_start: true,
                                tag_buf: String::new(),
                                raw_val: String::new(),
                            };
                        }
                        OpenOutcome::Malformed => {
                            self.state = StreamState::Malformed;
                            return;
                        }
                    }
                }
                StreamState::InValue {
                    key,
                    is_string,
                    at_value_start,
                    tag_buf,
                    raw_val,
                } => {
                    let is_str = *is_string;
                    let mut matched_close: Option<&'static str> = None;

                    while !rem.is_empty() {
                        if tag_buf.is_empty() {
                            if *at_value_start {
                                if rem.starts_with('<') {
                                    tag_buf.push('<');
                                    rem = &rem[1..];
                                    continue;
                                }
                                if rem.starts_with('\n') {
                                    tag_buf.push('\n');
                                    *at_value_start = false;
                                    rem = &rem[1..];
                                    continue;
                                }
                                *at_value_start = false;
                            }
                            // Fast bulk scan up to the next '\n' (only '\n' can start "\n</parameter>").
                            if let Some(nl_pos) = rem.find('\n') {
                                if nl_pos > 0 {
                                    let safe = &rem[..nl_pos];
                                    if is_str {
                                        append_json_escaped(safe, arg_chunk);
                                    } else {
                                        raw_val.push_str(safe);
                                    }
                                }
                                tag_buf.push('\n');
                                rem = &rem[nl_pos + 1..];
                            } else {
                                if is_str {
                                    append_json_escaped(rem, arg_chunk);
                                } else {
                                    raw_val.push_str(rem);
                                }
                                rem = "";
                                break;
                            }
                        } else {
                            let target = if tag_buf.starts_with('<') {
                                PARAM_CLOSE
                            } else {
                                NL_PARAM_CLOSE
                            };
                            let next_ch = rem.chars().next().unwrap();
                            let ch_len = next_ch.len_utf8();
                            if target[tag_buf.len()..].starts_with(next_ch) {
                                tag_buf.push(next_ch);
                                rem = &rem[ch_len..];
                                if tag_buf == target {
                                    matched_close = Some(target);
                                    break;
                                }
                            } else {
                                // Mismatch: flush held tag_buf into value and re-handle `next_ch`.
                                if is_str {
                                    append_json_escaped(tag_buf, arg_chunk);
                                } else {
                                    raw_val.push_str(tag_buf);
                                }
                                tag_buf.clear();
                                *at_value_start = false;
                                if next_ch == '\n' {
                                    tag_buf.push('\n');
                                    rem = &rem[1..];
                                } else {
                                    let ch_str = &rem[..ch_len];
                                    if is_str {
                                        append_json_escaped(ch_str, arg_chunk);
                                    } else {
                                        raw_val.push_str(ch_str);
                                    }
                                    rem = &rem[ch_len..];
                                }
                            }
                        }
                    }

                    if let Some(close_text) = matched_close {
                        let key = std::mem::take(key);
                        let raw_val = std::mem::take(raw_val);
                        self.state = StreamState::PendingClose {
                            key,
                            is_string: is_str,
                            close_text,
                            after_close: String::new(),
                            raw_val,
                            case1: false,
                        };
                    }
                }
                StreamState::PendingClose {
                    key,
                    is_string,
                    close_text,
                    after_close,
                    raw_val,
                    case1,
                } => {
                    enum CloseDecision {
                        NeedMore,
                        ConfirmParam,
                        ConfirmFuncClose,
                        Reject,
                    }
                    let mut decision = CloseDecision::NeedMore;
                    let mut consumed = rem.len();

                    for (idx, ch) in rem.char_indices() {
                        after_close.push(ch);
                        let trimmed = after_close.trim_start_matches([' ', '\t', '\n']);
                        if trimmed.is_empty() {
                            continue;
                        }
                        if trimmed == PARAM_PREFIX {
                            decision = CloseDecision::ConfirmParam;
                            consumed = idx + ch.len_utf8();
                            break;
                        }
                        if trimmed == FUNC_CLOSE {
                            decision = CloseDecision::ConfirmFuncClose;
                            consumed = idx + ch.len_utf8();
                            break;
                        }
                        if PARAM_PREFIX.starts_with(trimmed) || FUNC_CLOSE.starts_with(trimmed) {
                            continue;
                        }
                        decision = CloseDecision::Reject;
                        consumed = idx + ch.len_utf8();
                        break;
                    }
                    rem = &rem[consumed..];

                    match decision {
                        CloseDecision::NeedMore => {}
                        CloseDecision::ConfirmParam => {
                            let key = std::mem::take(key);
                            let is_str = *is_string;
                            let is_case1 = *case1;
                            let raw_val = std::mem::take(raw_val);
                            if is_case1 {
                                if is_str {
                                    self.emit_param_key_prefix(&key, arg_chunk);
                                    arg_chunk.push_str("\"\"");
                                } else {
                                    self.emit_buffered_param(&key, "", arg_chunk);
                                }
                            } else if is_str {
                                arg_chunk.push('"');
                            } else {
                                self.emit_buffered_param(&key, &raw_val, arg_chunk);
                            }
                            self.state = StreamState::BetweenParams {
                                buf: PARAM_PREFIX.to_string(),
                            };
                        }
                        CloseDecision::ConfirmFuncClose => {
                            let key = std::mem::take(key);
                            let is_str = *is_string;
                            let is_case1 = *case1;
                            let raw_val = std::mem::take(raw_val);
                            if is_case1 {
                                if is_str {
                                    self.emit_param_key_prefix(&key, arg_chunk);
                                    arg_chunk.push_str("\"\"");
                                } else {
                                    self.emit_buffered_param(&key, "", arg_chunk);
                                }
                            } else if is_str {
                                arg_chunk.push('"');
                            } else {
                                self.emit_buffered_param(&key, &raw_val, arg_chunk);
                            }
                            self.close_object_if_needed(arg_chunk);
                            self.state = StreamState::Done;
                            return;
                        }
                        CloseDecision::Reject => {
                            let key = std::mem::take(key);
                            let is_str = *is_string;
                            let is_case1 = *case1;
                            let ctext = *close_text;
                            let replay = std::mem::take(after_close);
                            let mut raw_val = std::mem::take(raw_val);
                            if is_case1 {
                                self.state = StreamState::Malformed;
                                return;
                            }
                            if is_str {
                                append_json_escaped(ctext, arg_chunk);
                            } else {
                                raw_val.push_str(ctext);
                            }
                            self.state = StreamState::InValue {
                                key,
                                is_string: is_str,
                                at_value_start: false,
                                tag_buf: String::new(),
                                raw_val,
                            };
                            self.feed_normalized(&replay, deltas, arg_chunk);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn run_stream_with_chunk_sizes(
        inner: &str,
        tools: Option<&[Value]>,
        chunk_sizes: &[usize],
    ) -> (Vec<ToolCallDelta>, Option<FinishedToolCall>) {
        let mut parser = StreamingToolCallParser::new(0, "call_test".to_string(), tools);
        let mut all_deltas = Vec::new();
        let chars: Vec<char> = inner.chars().collect();
        let mut pos = 0usize;
        let mut ci = 0usize;
        while pos < chars.len() {
            let sz = chunk_sizes[ci % chunk_sizes.len()].max(1);
            let end = (pos + sz).min(chars.len());
            let chunk: String = chars[pos..end].iter().collect();
            all_deltas.extend(parser.push(&chunk));
            pos = end;
            ci += 1;
        }
        let finished = parser.finish();
        if let Some(ref f) = finished {
            all_deltas.extend(f.final_deltas.clone());
        }
        (all_deltas, finished)
    }

    fn assert_stream_matches_batch(inner: &str, tools: Option<&[Value]>) {
        let expected = parse_tool_call_inner(inner, tools).expect("batch parser should succeed");
        let patterns: &[&[usize]] = &[&[1], &[2], &[3], &[5, 1, 7, 2], &[13], &[inner.len().max(1)]];
        for pat in patterns {
            let (deltas, fin) = run_stream_with_chunk_sizes(inner, tools, pat);
            let fin = fin.expect("streaming parser should finish");
            assert_eq!(fin.name, expected.name, "name mismatch for pattern {pat:?}");
            assert_eq!(
                fin.arguments_json, expected.arguments_json,
                "arguments_json mismatch for pattern {pat:?}"
            );

            // Verify exactly one Start delta before any Arguments deltas, and concatenated Arguments == arguments_json.
            let mut starts = 0usize;
            let mut concat_args = String::new();
            for d in &deltas {
                match d {
                    ToolCallDelta::Start { index, id, name } => {
                        assert_eq!(*index, 0);
                        assert_eq!(id, "call_test");
                        assert_eq!(name, &expected.name);
                        assert!(concat_args.is_empty(), "Start must arrive before Arguments");
                        starts += 1;
                    }
                    ToolCallDelta::Arguments { index, arguments } => {
                        assert_eq!(*index, 0);
                        assert_eq!(starts, 1, "Arguments arrived before Start");
                        concat_args.push_str(arguments);
                    }
                }
            }
            assert_eq!(starts, 1, "expected exactly 1 Start delta for pattern {pat:?}");
            assert_eq!(
                concat_args, expected.arguments_json,
                "concatenated deltas mismatch for pattern {pat:?}"
            );
            let parsed_stream: Value = serde_json::from_str(&concat_args).unwrap();
            let parsed_exp: Value = serde_json::from_str(&expected.arguments_json).unwrap();
            assert_eq!(parsed_stream, parsed_exp);
        }
    }

    #[test]
    fn test_parse_tool_call_canonical_and_empty_params() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "edit",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "oldText": {"type": "string"},
                        "newText": {"type": "string"}
                    }
                }
            }
        })];

        // 1. Canonical empty string (`\n\n`)
        let canon = "\n<function=edit>\n<parameter=path>\nfoo.c\n</parameter>\n<parameter=oldText>\nold\n</parameter>\n<parameter=newText>\n\n</parameter>\n</function>\n";
        let tc = parse_tool_call_inner(canon, Some(&tools)).unwrap();
        assert_eq!(tc.name, "edit");
        let v: Value = serde_json::from_str(&tc.arguments_json).unwrap();
        assert_eq!(v, json!({"path": "foo.c", "oldText": "old", "newText": ""}));
        assert_stream_matches_batch(canon, Some(&tools));

        // 2. Single-newline empty string (`\n`) followed by another parameter (must NOT swallow next param!)
        let single_nl = "\n<function=edit> \n<parameter=newText>\n</parameter>\n<parameter=path>\nbar.c\n</parameter>\n<parameter=oldText>\nremove me\n</parameter>\n</function>\n";
        let tc2 = parse_tool_call_inner(single_nl, Some(&tools)).unwrap();
        let v2: Value = serde_json::from_str(&tc2.arguments_json).unwrap();
        assert_eq!(v2, json!({"newText": "", "path": "bar.c", "oldText": "remove me"}));
        assert_stream_matches_batch(single_nl, Some(&tools));

        // 3. Zero-newline empty string (`</parameter>`)
        let zero_nl = "<function=edit>\n<parameter=newText></parameter>\n<parameter=path>\nbaz.c\n</parameter>\n</function>";
        let tc3 = parse_tool_call_inner(zero_nl, Some(&tools)).unwrap();
        let v3: Value = serde_json::from_str(&tc3.arguments_json).unwrap();
        assert_eq!(v3, json!({"newText": "", "path": "baz.c"}));
        assert_stream_matches_batch(zero_nl, Some(&tools));

        // 4. Value containing a literal newline (`\n\n\n`)
        let nl_val = "\n<function=edit>\n<parameter=newText>\n\n\n</parameter>\n</function>\n";
        let tc4 = parse_tool_call_inner(nl_val, Some(&tools)).unwrap();
        let v4: Value = serde_json::from_str(&tc4.arguments_json).unwrap();
        assert_eq!(v4, json!({"newText": "\n"}));
        assert_stream_matches_batch(nl_val, Some(&tools));

        // 5. Value containing mid-line AND standalone `</parameter>` inside edited source code
        let code_val = "\n<function=edit>\n<parameter=oldText>\nlet s = \"</parameter>\";\n</parameter>\nkeep_line();\n</parameter>\n<parameter=newText>\nfixed();\n</parameter>\n</function>\n";
        let tc5 = parse_tool_call_inner(code_val, Some(&tools)).unwrap();
        let v5: Value = serde_json::from_str(&tc5.arguments_json).unwrap();
        assert_eq!(
            v5,
            json!({
                "oldText": "let s = \"</parameter>\";\n</parameter>\nkeep_line();",
                "newText": "fixed();"
            })
        );
        assert_stream_matches_batch(code_val, Some(&tools));

        // 6. Zero-parameter function call
        let no_args = "\n<function=get_time></function>\n";
        let tc6 = parse_tool_call_inner(no_args, None).unwrap();
        assert_eq!(tc6.name, "get_time");
        assert_eq!(tc6.arguments_json, "{}");
        assert_stream_matches_batch(no_args, None);
    }

    #[test]
    fn test_streaming_live_incremental_emission_before_close() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "write_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"}
                    }
                }
            }
        })];

        let mut p = StreamingToolCallParser::new(0, "call_live".to_string(), Some(&tools));

        // Split `<function=write_file>` across multiple tokens -> Start emitted IMMEDIATELY on `>`
        assert!(p.push("\n<func").is_empty());
        assert!(!p.started());
        assert!(p.push("tion=write_").is_empty());
        let d_start = p.push("file>\n");
        assert!(p.started());
        assert_eq!(p.name(), Some("write_file"));
        assert_eq!(
            d_start,
            vec![ToolCallDelta::Start {
                index: 0,
                id: "call_live".to_string(),
                name: "write_file".to_string(),
            }]
        );

        // Stream first parameter live BEFORE `</parameter>` arrives
        let d1 = p.push("<parameter=path>\nsrc/");
        assert_eq!(
            d1,
            vec![ToolCallDelta::Arguments {
                index: 0,
                arguments: "{\"path\":\"src/".to_string(),
            }]
        );
        let d2 = p.push("main.rs");
        assert_eq!(
            d2,
            vec![ToolCallDelta::Arguments {
                index: 0,
                arguments: "main.rs".to_string(),
            }]
        );

        // Stream second parameter with quotes, backslashes, tabs, newlines, emoji, and CJK live!
        let d3 = p.push("\n</parameter>\n<parameter=content>\nfn main() { println!(\"hi \\t 🚀 你好\"); }");
        assert_eq!(
            d3,
            vec![ToolCallDelta::Arguments {
                index: 0,
                arguments: "\",\"content\":\"fn main() { println!(\\\"hi \\\\t 🚀 你好\\\"); }".to_string(),
            }]
        );

        // Close cleanly
        let d4 = p.push("\n</parameter>\n</function>\n");
        assert_eq!(
            d4,
            vec![ToolCallDelta::Arguments {
                index: 0,
                arguments: "\"}".to_string(),
            }]
        );
        let fin = p.finish().unwrap();
        assert!(fin.final_deltas.is_empty());
        let v: Value = serde_json::from_str(&fin.arguments_json).unwrap();
        assert_eq!(
            v,
            json!({
                "path": "src/main.rs",
                "content": "fn main() { println!(\"hi \\t 🚀 你好\"); }"
            })
        );
    }

    #[test]
    fn test_streaming_mixed_typed_parameters_and_unicode_escapes() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "query_db",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "sql": {"type": "string"},
                        "limit": {"type": "integer"},
                        "ratio": {"type": "number"},
                        "dry_run": {"type": "boolean"},
                        "cursor": {"type": "null"},
                        "filters": {"type": "object"},
                        "tags": {"type": "array", "items": {"type": "string"}}
                    }
                }
            }
        })];

        let inner = "\n<function=query_db>\n\
            <parameter=sql>\nSELECT \"a\", '\\n' FROM t\tWHERE x = '🚀'\n</parameter>\n\
            <parameter=limit>\n42\n</parameter>\n\
            <parameter=ratio>\n0.75\n</parameter>\n\
            <parameter=dry_run>\ntrue\n</parameter>\n\
            <parameter=cursor>\nnull\n</parameter>\n\
            <parameter=filters>\n{\"min\": 1, \"nested\": [true, false]}\n</parameter>\n\
            <parameter=tags>\n[\"prod\", \"fast\"]\n</parameter>\n\
            </function>\n";

        assert_stream_matches_batch(inner, Some(&tools));
        // Also test untyped (tools = None) where every value is buffered & decoded identically
        assert_stream_matches_batch(inner, None);
    }

    #[test]
    fn test_streaming_crlf_and_consecutive_literal_param_close() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "edit",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "oldText": {"type": "string"},
                        "newText": {"type": "string"}
                    }
                }
            }
        })];

        // CRLF line endings split across `\r` and `\n`
        let crlf = "\r\n<function=edit>\r\n<parameter=oldText>\r\nline1\r\nline2\r\n</parameter>\r\n<parameter=newText>\r\nreplaced\r\n</parameter>\r\n</function>\r\n";
        assert_stream_matches_batch(crlf, Some(&tools));

        // Consecutive literal `</parameter>` lines + value starting with `</parameter>`
        let tricky = "\n<function=edit>\n<parameter=oldText>\n</parameter>\n</parameter>\nstill_inside();\n</parameter>\n<parameter=newText>\nok\n</parameter>\n</function>\n";
        assert_stream_matches_batch(tricky, Some(&tools));
    }

    #[test]
    fn test_streaming_control_char_escaping_matches_serde_json() {
        let mut all_ctrl = String::new();
        for b in 0u8..=0x7F {
            all_ctrl.push(b as char);
        }
        all_ctrl.push_str("🚀你好世界\u{2028}\u{2029}");
        let mut escaped = String::new();
        append_json_quoted(&all_ctrl, &mut escaped);
        let serde_escaped = serde_json::to_string(&all_ctrl).unwrap();
        assert_eq!(escaped, serde_escaped);
    }

    #[test]
    fn test_streaming_truncated_and_malformed_and_multiple_calls() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "bash",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"}
                    }
                }
            }
        })];

        // Truncated inside string value (e.g. max_tokens hit before </parameter></function>)
        let mut p_trunc = StreamingToolCallParser::new(0, "call_trunc".to_string(), Some(&tools));
        let mut concat = String::new();
        for d in p_trunc.push("\n<function=bash>\n<parameter=command>\necho \"hello") {
            if let ToolCallDelta::Arguments { arguments, .. } = d {
                concat.push_str(&arguments);
            }
        }
        let fin = p_trunc.finish().expect("truncated started call must still close into valid JSON");
        for d in &fin.final_deltas {
            if let ToolCallDelta::Arguments { arguments, .. } = d {
                concat.push_str(arguments);
            }
        }
        assert_eq!(concat, fin.arguments_json);
        let v: Value = serde_json::from_str(&fin.arguments_json).unwrap();
        assert_eq!(v, json!({"command": "echo \"hello"}));

        // Completely malformed XML before <function=...>
        let mut p_bad = StreamingToolCallParser::new(0, "call_bad".to_string(), Some(&tools));
        assert!(p_bad.push("not a valid function xml").is_empty());
        assert!(!p_bad.started());
        assert!(p_bad.finish().is_none());

        // Multiple sequential tool calls with distinct indices (0 and 1)
        let mut p0 = StreamingToolCallParser::new(0, "call_0".to_string(), Some(&tools));
        let mut p1 = StreamingToolCallParser::new(1, "call_1".to_string(), Some(&tools));
        let d0 = p0.push("\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n");
        let f0 = p0.finish().unwrap();
        let d1 = p1.push("\n<function=bash>\n<parameter=command>\npwd\n</parameter>\n</function>\n");
        let f1 = p1.finish().unwrap();
        assert_eq!(f0.index, 0);
        assert_eq!(f1.index, 1);
        assert!(matches!(d0[0], ToolCallDelta::Start { index: 0, .. }));
        assert!(matches!(d1[0], ToolCallDelta::Start { index: 1, .. }));
        assert_eq!(f0.arguments_json, "{\"command\":\"ls\"}");
        assert_eq!(f1.arguments_json, "{\"command\":\"pwd\"}");
    }
}
