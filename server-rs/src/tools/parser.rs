use regex::Regex;
use serde_json::{Map, Value};
use std::borrow::Cow;
use std::sync::OnceLock;

use super::ParsedToolCall;

fn fn_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?s)^\s*<function=(?P<name>[^\r\n>]+?)>[ \t]*(?:\r?\n)?(?P<body>.*?)</function>\s*$",
        )
        .unwrap()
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

pub(super) fn schema_type(schema: Option<&Value>) -> Option<&'static str> {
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

pub(super) fn decode_value(raw: &str, schema: Option<&Value>) -> Value {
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

pub(super) fn tool_properties<'a>(
    function_name: &str,
    tools: Option<&'a [Value]>,
) -> Option<&'a Map<String, Value>> {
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
