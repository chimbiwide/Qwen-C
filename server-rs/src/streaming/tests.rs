use bytes::Bytes;
use serde_json::{json, Value};
use tokio::sync::mpsc;

use super::emitter::SseEmitter;
use super::filters::{RepetitionLoopGuard, StopStringFilter};
use super::sse::{SseFrameBuilder, SseStreamSink};
use crate::tokenizer::Utf8StreamDecoder;

#[test]
fn test_sse_frame_builder_byte_exact_json_parity() {
    let req_id = "chatcmpl-12345";
    let created = 1_700_000_000u64;
    let model = "qwen4-35b-\"custom\"";
    let mut fb = SseFrameBuilder::new(req_id, created, model);

    let ref_sse = |val: Value| -> Vec<u8> {
        let mut s = String::from("data: ");
        s.push_str(&serde_json::to_string(&val).unwrap());
        s.push_str("\n\n");
        s.into_bytes()
    };

    // 1. Content chunk with quotes, backslashes, newlines, control chars, and emoji.
    let tricky = "line1\n\"quoted\" \\ \t \u{0007} 🚀 你好";
    let got_c = fb.encode_content(tricky);
    let exp_c = ref_sse(json!({
        "id": req_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {"content": tricky}, "finish_reason": Value::Null}]
    }));
    assert_eq!(&got_c[..], &exp_c[..]);

    // 1b. Exhaustive byte-exact JSON string parity across all 128 ASCII bytes + U+2028/2029/UTF-8.
    let mut all_ascii = String::with_capacity(140);
    for b in 0u8..=0x7F {
        all_ascii.push(b as char);
    }
    all_ascii.push_str("\u{00E9}\u{2028}\u{2029}你好🚀");
    let got_all = fb.encode_content(&all_ascii);
    let exp_all = ref_sse(json!({
        "id": req_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {"content": all_ascii}, "finish_reason": Value::Null}]
    }));
    assert_eq!(&got_all[..], &exp_all[..]);

    // 2. Reasoning chunk.
    let got_r = fb.encode_reasoning("step 1 -> step 2");
    let exp_r = ref_sse(json!({
        "id": req_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {"reasoning_content": "step 1 -> step 2"}, "finish_reason": Value::Null}]
    }));
    assert_eq!(&got_r[..], &exp_r[..]);

    // 3. Single-shot tool call chunk.
    let args_json = "{\"command\":\"echo \\\"hi\\\"\"}";
    let got_tc = fb.encode_tool_call(0, "call_abc", "bash", args_json);
    let exp_tc = ref_sse(json!({
        "id": req_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": "call_abc",
                    "type": "function",
                    "function": {"name": "bash", "arguments": args_json}
                }]
            },
            "finish_reason": Value::Null
        }]
    }));
    assert_eq!(&got_tc[..], &exp_tc[..]);

    // 3b. Live streaming tool-call start + incremental argument delta chunks (OpenAI + Pi spec).
    let got_start = fb.encode_tool_call_start(1, "call_xyz", "edit");
    let exp_start = ref_sse(json!({
        "id": req_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {
                "tool_calls": [{
                    "index": 1,
                    "id": "call_xyz",
                    "type": "function",
                    "function": {"name": "edit", "arguments": ""}
                }]
            },
            "finish_reason": Value::Null
        }]
    }));
    assert_eq!(&got_start[..], &exp_start[..]);

    let got_args = fb.encode_tool_call_args(1, "{\"path\":\"foo.c\"");
    let exp_args = ref_sse(json!({
        "id": req_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {
                "tool_calls": [{
                    "index": 1,
                    "function": {"arguments": "{\"path\":\"foo.c\""}
                }]
            },
            "finish_reason": Value::Null
        }]
    }));
    assert_eq!(&got_args[..], &exp_args[..]);

    // 4. Finish chunk.
    let got_fin = fb.encode_finish("tool_calls");
    let exp_fin = ref_sse(json!({
        "id": req_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]
    }));
    assert_eq!(&got_fin[..], &exp_fin[..]);

    // 5. Usage chunk.
    let got_u = fb.encode_usage(1200, 85, 1100);
    let exp_u = ref_sse(json!({
        "id": req_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [],
        "usage": {
            "prompt_tokens": 1200,
            "completion_tokens": 85,
            "total_tokens": 1285,
            "prompt_tokens_details": {"cached_tokens": 1100}
        }
    }));
    assert_eq!(&got_u[..], &exp_u[..]);
}

#[test]
fn test_stop_string_filter_streaming_and_utf8_boundaries() {
    let mut f = StopStringFilter::new(vec!["STOP".to_string(), "🚀END".to_string()]);
    let mut out = String::new();

    f.push_into("hello 🚀", &mut out);
    assert_eq!(out, "hell");
    out.clear();

    f.push_into(" world ST", &mut out);
    assert!(!f.hit);

    f.push_into("OP trailing", &mut out);
    assert!(f.hit);
    assert_eq!(out, "o 🚀 world ");
}

#[test]
fn test_repetition_loop_guard_exact_cycles_and_no_false_positives() {
    let mut g1 = RepetitionLoopGuard::new(true, 512);
    for _ in 0..100 {
        assert!(g1.push(42).is_none());
    }
    for i in 1000..1300 {
        assert!(g1.push(i).is_none());
    }
    let mut hit1 = None;
    for _ in 0..272 {
        if let Some(h) = g1.push(77) {
            hit1 = Some(h);
            break;
        }
    }
    let h1 = hit1.expect("expected 1-token loop trigger");
    assert_eq!(h1.period, 1);
    assert!(h1.repeats >= 256);

    let mut g2 = RepetitionLoopGuard::new(true, 512);
    for i in 0..50 {
        assert!(g2.push(10_000 + i).is_none());
    }
    let mut hit2 = None;
    for _ in 0..20 {
        for k in 0..17 {
            if let Some(h) = g2.push(500 + k) {
                hit2 = Some(h);
                break;
            }
        }
        if hit2.is_some() {
            break;
        }
    }
    let h2 = hit2.expect("expected 17-token cycle trigger");
    assert_eq!(h2.period, 17);
    assert!(h2.repeats >= 15);

    let mut g3 = RepetitionLoopGuard::new(true, 1024);
    for _ in 0..5 {
        for k in 0..128 {
            assert!(g3.push(2000 + k).is_none());
        }
    }
    let mut hit3 = None;
    for k in 0..128 {
        if let Some(h) = g3.push(2000 + k) {
            hit3 = Some(h);
            break;
        }
    }
    let h3 = hit3.expect("expected 128-token cycle trigger on 6th copy");
    assert_eq!(h3.period, 128);
    assert_eq!(h3.repeats, 6);

    let mut g4 = RepetitionLoopGuard::new(true, 1024);
    for idx in 0..60 {
        for tok in [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 1000 + idx] {
            assert!(g4.push(tok).is_none());
        }
    }

    let mut g_off = RepetitionLoopGuard::new(false, 512);
    for _ in 0..512 {
        assert!(g_off.push(7).is_none());
    }
}

#[test]
fn test_sse_emitter_coalesces_zero_copy_utf8_and_split_multibyte_bursts() {
    let (tx, mut rx) = mpsc::unbounded_channel::<Bytes>();
    let mut sse = SseEmitter::new(Some(SseStreamSink::new(
        tx,
        "chatcmpl-test",
        1_700_000_000,
        "qwen4",
        false,
    )));
    let mut dec = Utf8StreamDecoder::default();
    let mut scratch = String::new();
    let mut disc = false;

    // Zero-copy valid ASCII + split 4-byte emoji "🚀" across 2 tokens in one coalesced burst!
    let emoji = "🚀".as_bytes();
    let chunks: [&[u8]; 4] = [b"42", b" ", &emoji[..2], &emoji[2..]];
    let mut acc = String::new();
    for raw in chunks {
        let piece = dec.push_str(raw, &mut scratch);
        if !piece.is_empty() {
            acc.push_str(piece);
            sse.emit_content(piece, true, &mut disc);
        }
    }
    sse.flush(&mut disc);
    assert_eq!(acc, "42 🚀");
    assert!(!disc);

    // Must have produced EXACTLY ONE coalesced SSE frame containing "42 🚀"!
    let frame = rx.try_recv().expect("expected coalesced SSE frame");
    assert!(rx.try_recv().is_err(), "expected exactly 1 coalesced frame");
    let s = std::str::from_utf8(&frame).unwrap();
    let ev: Value = serde_json::from_str(s.strip_prefix("data: ").unwrap().trim()).unwrap();
    assert_eq!(ev["choices"][0]["delta"]["content"], "42 🚀");
}
