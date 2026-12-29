use hyper::body::Incoming;
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use serde_json::json;
use std::convert::Infallible;
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::net::TcpListener;
use tokio::sync::oneshot;

use super::router::json_response;
use super::sampling::{parse_logprobs_request, parse_raw_sampling, parse_thinking_budget};
use super::BoxBody;
use crate::streaming::{
    format_chat_logprob_entry, format_completion_logprobs, CancelDropGuard, StopStringFilter,
    TokenLogprobRecord,
};

#[test]
fn test_parse_thinking_budget_precedence_and_validation() {
    assert_eq!(parse_thinking_budget(&json!({}), 0).unwrap(), 0);
    assert_eq!(parse_thinking_budget(&json!({}), 128).unwrap(), 128);
    assert_eq!(
        parse_thinking_budget(&json!({"thinking_budget": 64}), 128).unwrap(),
        64
    );
    assert_eq!(
        parse_thinking_budget(&json!({"thinking_budget": 0}), 128).unwrap(),
        0
    );
    assert_eq!(
        parse_thinking_budget(&json!({"reasoning": {"max_tokens": 96}}), 0).unwrap(),
        96
    );
    assert_eq!(
        parse_thinking_budget(&json!({"chat_template_kwargs": {"thinking_budget": 48}}), 0)
            .unwrap(),
        48
    );
    assert_eq!(
        parse_thinking_budget(
            &json!({
                "thinking_budget": 32,
                "reasoning": {"max_tokens": 96},
                "chat_template_kwargs": {"thinking_budget": 48}
            }),
            128
        )
        .unwrap(),
        32
    );
    assert!(parse_thinking_budget(&json!({"thinking_budget": -5}), 0).is_err());
    assert!(parse_thinking_budget(&json!({"reasoning": {"max_tokens": "bad"}}), 0).is_err());
}

#[test]
fn test_mode_aware_qwen4_sampling_defaults_and_greedy_safeguard() {
    let ctr = AtomicU64::new(1);

    let raw_empty = parse_raw_sampling(&json!({}), &ctr).unwrap();
    let s_think = raw_empty.resolve("high");
    assert!((s_think.temperature - 1.0).abs() < 1e-6);
    assert!((s_think.top_p - 0.95).abs() < 1e-6);
    assert_eq!(s_think.top_k, 20);
    assert!((s_think.min_p - 0.0).abs() < 1e-6);
    assert!((s_think.presence_penalty - 0.5).abs() < 1e-6);

    let s_off = raw_empty.resolve("off");
    assert!((s_off.temperature - 0.7).abs() < 1e-6);
    assert!((s_off.top_p - 0.80).abs() < 1e-6);
    assert_eq!(s_off.top_k, 20);
    assert!((s_off.presence_penalty - 1.5).abs() < 1e-6);

    let raw_greedy = parse_raw_sampling(&json!({"temperature": 0.0}), &ctr).unwrap();
    assert_eq!(raw_greedy.resolve("off").presence_penalty, 0.0);
    assert_eq!(raw_greedy.resolve("xhigh").presence_penalty, 0.0);

    let raw_ov = parse_raw_sampling(
        &json!({"temperature": 0.8, "top_p": 0.9, "top_k": 40, "presence_penalty": 0.0}),
        &ctr,
    )
    .unwrap();
    let s_ov = raw_ov.resolve("off");
    assert!((s_ov.temperature - 0.8).abs() < 1e-6);
    assert!((s_ov.top_p - 0.9).abs() < 1e-6);
    assert_eq!(s_ov.top_k, 40);
    assert_eq!(s_ov.presence_penalty, 0.0);

    let raw_greedy_pp =
        parse_raw_sampling(&json!({"temperature": 0.0, "presence_penalty": 0.8}), &ctr).unwrap();
    assert!((raw_greedy_pp.resolve("off").presence_penalty - 0.8).abs() < 1e-6);

    let raw_nulls = parse_raw_sampling(
        &json!({"top_p": null, "top_k": null, "presence_penalty": null}),
        &ctr,
    )
    .unwrap();
    let s_null = raw_nulls.resolve("off");
    assert!((s_null.top_p - 1.0).abs() < 1e-6);
    assert_eq!(s_null.top_k, 0);
    assert_eq!(s_null.presence_penalty, 0.0);
}

#[tokio::test]
async fn test_hyper_mid_prefill_disconnect_sets_cancel_flag() {
    use tokio::io::AsyncWriteExt;
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let cancel_flag = Arc::new(AtomicI32::new(0));
    let flag_srv = cancel_flag.clone();
    let (entered_tx, entered_rx) = oneshot::channel::<()>();
    let entered_tx = Arc::new(std::sync::Mutex::new(Some(entered_tx)));

    let srv_task = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.unwrap();
        let io = TokioIo::new(stream);
        let svc = service_fn(move |_req: Request<Incoming>| {
            let flag = flag_srv.clone();
            let etx = entered_tx.clone();
            async move {
                let _guard = CancelDropGuard::new(flag);
                if let Some(tx) = etx.lock().unwrap().take() {
                    let _ = tx.send(());
                }
                // Simulate long prefill awaiting ready_rx.
                std::future::pending::<()>().await;
                Ok::<Response<BoxBody>, Infallible>(json_response(StatusCode::OK, json!({})))
            }
        });
        let _ = http1::Builder::new().serve_connection(io, svc).await;
    });

    let mut client = tokio::net::TcpStream::connect(addr).await.unwrap();
    client
        .write_all(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}",
        )
        .await
        .unwrap();
    entered_rx.await.unwrap();
    assert_eq!(cancel_flag.load(Ordering::Acquire), 0);

    // Client aborts connection mid-prefill.
    drop(client);
    let t0 = Instant::now();
    while cancel_flag.load(Ordering::Acquire) == 0 && t0.elapsed() < Duration::from_secs(1) {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(
        cancel_flag.load(Ordering::Acquire),
        1,
        "Hyper disconnect must immediately set cancel_flag via CancelDropGuard"
    );
    let _ = srv_task.await;
}

#[test]
fn test_extended_sampling_logprobs_stop_matched_and_cors() {
    let ctr = AtomicU64::new(1);
    let rs = parse_raw_sampling(
        &json!({
            "temperature": 0.5,
            "frequency_penalty": 0.75,
            "repetition_penalty": 1.25,
            "logit_bias": {"42": 150.0, "99": -120.0}
        }),
        &ctr,
    )
    .unwrap();
    let ext = rs.into_ext();
    assert!(ext.is_active());
    assert!((ext.frequency_penalty - 0.75).abs() < 1e-6);
    assert!((ext.repetition_penalty - 1.25).abs() < 1e-6);
    assert_eq!(ext.bias_ids.len(), 2);
    // Verify clamping to [-100.0, 100.0]
    for (&id, &val) in ext.bias_ids.iter().zip(ext.bias_vals.iter()) {
        if id == 42 {
            assert!((val - 100.0).abs() < 1e-6);
        } else {
            assert_eq!(id, 99);
            assert!((val + 100.0).abs() < 1e-6);
        }
    }
    // Invalid token ID rejected
    assert!(parse_raw_sampling(&json!({"logit_bias": {"999999": 1.0}}), &ctr).is_err());
    assert!(parse_raw_sampling(&json!({"repetition_penalty": -0.5}), &ctr).is_err());

    // Logprobs parsing (chat & legacy completions)
    assert_eq!(parse_logprobs_request(&json!({}), false).unwrap(), None);
    assert_eq!(
        parse_logprobs_request(&json!({"logprobs": true}), false).unwrap(),
        Some(0)
    );
    assert_eq!(
        parse_logprobs_request(&json!({"logprobs": true, "top_logprobs": 5}), false).unwrap(),
        Some(5)
    );
    assert_eq!(
        parse_logprobs_request(&json!({"logprobs": false, "top_logprobs": 5}), false).unwrap(),
        None
    );
    assert!(
        parse_logprobs_request(&json!({"logprobs": true, "top_logprobs": 25}), false).is_err()
    );
    assert_eq!(
        parse_logprobs_request(&json!({"logprobs": 3}), true).unwrap(),
        Some(3)
    );
    assert!(parse_logprobs_request(&json!({"logprobs": 21}), true).is_err());

    // StopStringFilter captures exact matched stop sequence
    let mut sf = StopStringFilter::new(vec!["END".to_string(), "STOP".to_string()]);
    let mut out = String::new();
    sf.push_into("hello STOP world", &mut out);
    assert!(sf.hit);
    assert_eq!(out, "hello ");
    assert_eq!(sf.matched.as_deref(), Some("STOP"));

    // Logprobs formatting
    let rec = TokenLogprobRecord {
        token: "Paris".to_string(),
        bytes: b"Paris".to_vec(),
        logprob: -0.05,
        top_logprobs: vec![
            ("Paris".to_string(), b"Paris".to_vec(), -0.05),
            ("Lyon".to_string(), b"Lyon".to_vec(), -3.2),
        ],
        text_offset: 12,
    };
    let chat_lp = format_chat_logprob_entry(&rec);
    assert_eq!(chat_lp["token"], "Paris");
    assert_eq!(chat_lp["top_logprobs"].as_array().unwrap().len(), 2);
    let cmpl_lp = format_completion_logprobs(&[rec]);
    assert_eq!(cmpl_lp["tokens"], json!(["Paris"]));
    assert_eq!(cmpl_lp["text_offset"], json!([12]));
    assert!(cmpl_lp["top_logprobs"][0]["Paris"].as_f64().unwrap() < 0.0);

    // CORS headers present on json_response
    let resp = json_response(StatusCode::OK, json!({"ok": true}));
    assert_eq!(
        resp.headers()
            .get("Access-Control-Allow-Origin")
            .unwrap()
            .to_str()
            .unwrap(),
        "*"
    );
    assert!(resp
        .headers()
        .get("Access-Control-Allow-Headers")
        .unwrap()
        .to_str()
        .unwrap()
        .contains("anthropic-version"));
}

#[test]
fn test_memory_payload_exposes_cumulative_tokens_and_log_file() {
    use crate::ffi::EngineTelemetry;
    use crate::scheduler::FileLogger;

    let tel = EngineTelemetry::default();
    let snap = tel.record_turn_tokens(2048, 1900, 148, 64, 256);
    assert_eq!(snap.total_turns, 1);
    assert_eq!(snap.total_tokens, 2304);

    let logger = FileLogger::disabled();
    assert!(!logger.is_enabled());
    assert_eq!(logger.path(), None);

    let payload = json!({
        "total_turns": tel.total_turns.load(Ordering::Relaxed),
        "total_prompt_tokens": tel.total_prompt_tokens.load(Ordering::Relaxed),
        "total_cached_tokens": tel.total_cached_tokens.load(Ordering::Relaxed),
        "total_prefilled_tokens": tel.total_prefilled_tokens.load(Ordering::Relaxed),
        "total_thinking_tokens": tel.total_thinking_tokens.load(Ordering::Relaxed),
        "total_completion_tokens": tel.total_completion_tokens.load(Ordering::Relaxed),
        "total_tokens": tel.total_tokens.load(Ordering::Relaxed),
        "log_file": logger.path(),
    });
    assert_eq!(payload["total_turns"], 1);
    assert_eq!(payload["total_prompt_tokens"], 2048);
    assert_eq!(payload["total_cached_tokens"], 1900);
    assert_eq!(payload["total_prefilled_tokens"], 148);
    assert_eq!(payload["total_thinking_tokens"], 64);
    assert_eq!(payload["total_completion_tokens"], 256);
    assert_eq!(payload["total_tokens"], 2304);
    assert!(payload["log_file"].is_null());
}
