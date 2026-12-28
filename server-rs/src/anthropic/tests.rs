use serde_json::{json, Value};

use super::sse::AnthropicSseTranslator;
use super::translate::{
    build_anthropic_response, map_anthropic_stop_reason, translate_anthropic_request,
    translate_count_tokens_request,
};
use crate::tools::{ParsedToolCall, ToolCallDelta};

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
    assert_eq!(
        msgs[0],
        json!({"role": "system", "content": "You are concise."})
    );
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
    assert_eq!(
        msgs[1]["reasoning_content"],
        "Need to call get_weather twice."
    );
    assert_eq!(msgs[1]["content"], "Checking both cities.");
    let tcs = msgs[1]["tool_calls"].as_array().unwrap();
    assert_eq!(tcs.len(), 2);
    assert_eq!(tcs[0]["id"], "toolu_1");
    assert_eq!(tcs[0]["function"]["name"], "get_weather");
    assert_eq!(tcs[0]["function"]["arguments"], "{\"city\":\"NYC\"}");
    assert_eq!(tcs[1]["id"], "toolu_2");

    // Tool results emitted BEFORE remaining user text in exact order
    assert_eq!(
        msgs[2],
        json!({"role": "tool", "tool_call_id": "toolu_1", "content": "72F sunny"})
    );
    assert_eq!(
        msgs[3],
        json!({"role": "tool", "tool_call_id": "toolu_2", "content": "Error: timeout"})
    );
    assert_eq!(
        msgs[4],
        json!({"role": "user", "content": "Also compare humidity."})
    );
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
    assert_eq!(
        content[0],
        json!({"type": "thinking", "thinking": "Let me search."})
    );
    assert_eq!(
        content[1],
        json!({"type": "text", "text": "Looking that up."})
    );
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
    assert_eq!(
        events[0].1["message"]["usage"]["cache_read_input_tokens"],
        20
    );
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
