use serde_json::{Map, Value};
use std::borrow::Cow;
use std::fmt::Write as _;

use super::parser::{decode_value, parse_tool_call_inner, schema_type, tool_properties};
use super::{FinishedToolCall, ToolCallDelta};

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

pub(super) fn append_json_quoted(s: &str, out: &mut String) {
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
            StreamState::Done
            | StreamState::WaitFunction { .. }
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
                            if ch == '<' || ch == ' ' || ch == '\t' {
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
