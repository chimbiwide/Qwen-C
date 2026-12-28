use serde_json::{json, Value};

use super::parser::parse_tool_call_inner;
use super::stream::{append_json_quoted, StreamingToolCallParser};
use super::{FinishedToolCall, ToolCallDelta};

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
    let patterns: &[&[usize]] = &[
        &[1],
        &[2],
        &[3],
        &[5, 1, 7, 2],
        &[13],
        &[inner.len().max(1)],
    ];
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
    assert_eq!(
        v2,
        json!({"newText": "", "path": "bar.c", "oldText": "remove me"})
    );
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
    let d3 = p.push(
        "\n</parameter>\n<parameter=content>\nfn main() { println!(\"hi \\t 🚀 你好\"); }",
    );
    assert_eq!(
        d3,
        vec![ToolCallDelta::Arguments {
            index: 0,
            arguments:
                "\",\"content\":\"fn main() { println!(\\\"hi \\\\t 🚀 你好\\\"); }".to_string(),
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
    let fin = p_trunc
        .finish()
        .expect("truncated started call must still close into valid JSON");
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
