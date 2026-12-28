use serde_json::{json, Value};

use super::sse::ResponsesSseTranslator;
use super::translate::{build_responses_json, translate_responses_request};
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
    assert_eq!(
        msgs[0],
        json!({"role": "system", "content": "Follow JSON rules."})
    );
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
    assert_eq!(
        inc["incomplete_details"],
        json!({"reason": "max_output_tokens"})
    );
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
    assert_eq!(
        final_resp["usage"]["input_tokens_details"]["cached_tokens"],
        15
    );
    assert_eq!(final_resp["usage"]["output_tokens"], 40);
    assert_eq!(
        final_resp["usage"]["output_tokens_details"]["reasoning_tokens"],
        10
    );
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
