use std::time::{Duration, Instant};
use tokio::sync::mpsc;

use super::turn_log::{fmt_dur, format_turn_log, TurnLog};
use super::SchedMsg;

#[test]
fn test_fmt_dur() {
    assert_eq!(fmt_dur(0.0012), "1.2ms");
    assert_eq!(fmt_dur(0.0564), "56ms");
    assert_eq!(fmt_dur(1.234), "1.23s");
}

#[test]
fn test_format_turn_log_cached_tool_mtp_and_effort() {
    let line = format_turn_log(&TurnLog {
        turn: 2,
        stream: true,
        status: "tool_calls",
        tool_calls: 1,
        effort: "xhigh",
        peak_batch: 1,
        n_slots: 2,
        slot_id: 1,
        switched_from: Some(0),
        prompt_len: 2310,
        cached_tokens: 2154,
        prefilled_tokens: 156,
        prefill_s: 0.04,
        n_images: 0,
        prep_s: 0.0005,
        wait_s: 0.0001,
        ttft_s: Some(0.042),
        completion_tokens: 148,
        reason_tokens: 92,
        budget_hit: false,
        decode_s: 0.56,
        use_mtp: true,
        mtp_drafted: 147,
        mtp_accepted: 118,
        lookup_drafted: 37,
        lookup_accepted: 34,
        pos: 2458,
        max_context: 1_048_576,
        vram_used_bytes: (22.99 * 1073741824.0) as u64,
        host_rss_bytes: (0.87 * 1073741824.0) as u64,
        total_s: 0.604,
    });
    assert!(line.starts_with("[server-rs] turn #2 [stream/tool_calls(1)] | effort=xhigh |"));
    assert!(line.contains("prompt=2310 (slot=0->1, cached=2154 93%, new=156 @ 3900 tok/s)"));
    assert!(!line.contains("prep="));
    assert!(!line.contains("wait="));
    assert!(line.contains("ttft=42ms"));
    assert!(line.contains("gen=148 tok (think=92) @ 262.5 tok/s"));
    assert!(line.contains("mtp=118/147 (80.3%)"));
    assert!(line.contains("lookup=34/37 (91.9%)"));
    assert!(line.contains("ctx=2458/1048576 (0.2%)"));
    assert!(line.contains("VRAM 22.99G RSS 0.87G"));
    assert!(line.contains("total=604ms"));
}

#[test]
fn test_format_turn_log_batch_and_budget_hit() {
    let line = format_turn_log(&TurnLog {
        turn: 7,
        stream: true,
        status: "stop",
        tool_calls: 0,
        effort: "xhigh",
        peak_batch: 4,
        n_slots: 8,
        slot_id: 3,
        switched_from: None,
        prompt_len: 500,
        cached_tokens: 0,
        prefilled_tokens: 500,
        prefill_s: 0.1,
        n_images: 0,
        prep_s: 0.001,
        wait_s: 0.002,
        ttft_s: Some(0.11),
        completion_tokens: 120,
        reason_tokens: 64,
        budget_hit: true,
        decode_s: 0.8,
        use_mtp: true,
        mtp_drafted: 0,
        mtp_accepted: 0,
        lookup_drafted: 0,
        lookup_accepted: 0,
        pos: 620,
        max_context: 1_048_576,
        vram_used_bytes: (23.10 * 1073741824.0) as u64,
        host_rss_bytes: (1.50 * 1073741824.0) as u64,
        total_s: 0.91,
    });
    assert!(line.contains("effort=xhigh | batch=4 | prompt=500 (slot=3,"));
    assert!(line.contains("gen=120 tok (think=64, budget_hit)"));
}

#[test]
fn test_format_turn_log_edge_cases() {
    let line = format_turn_log(&TurnLog {
        turn: 4,
        stream: false,
        status: "stop",
        tool_calls: 0,
        effort: "off",
        peak_batch: 1,
        n_slots: 1,
        slot_id: 0,
        switched_from: None,
        prompt_len: 1000,
        cached_tokens: 1000,
        prefilled_tokens: 0,
        prefill_s: 0.0,
        n_images: 2,
        prep_s: 0.015,
        wait_s: 0.25,
        ttft_s: Some(0.266),
        completion_tokens: 1,
        reason_tokens: 0,
        budget_hit: false,
        decode_s: 0.0,
        use_mtp: false,
        mtp_drafted: 0,
        mtp_accepted: 0,
        lookup_drafted: 0,
        lookup_accepted: 0,
        pos: 1001,
        max_context: 1_048_576,
        vram_used_bytes: (23.00 * 1073741824.0) as u64,
        host_rss_bytes: (1.00 * 1073741824.0) as u64,
        total_s: 0.268,
    });
    assert!(line.contains("[sync/stop] | effort=off |"));
    assert!(line.contains("prompt=1000 (cached=1000 100%, new=0, img=2)"));
    assert!(line.contains("prep=15ms | wait=250ms | ttft=266ms"));
    assert!(line.contains("gen=1 tok | ctx="));
    assert!(!line.contains("mtp="));
    assert!(!line.contains("lookup="));
}

#[test]
fn test_sched_shutdown_msg_wakes_blocked_thread_with_live_senders() {
    let (tx, mut rx) = mpsc::unbounded_channel::<SchedMsg>();
    // Simulate idle keep-alive HTTP connection tasks holding cloned senders.
    let _keepalive_clone_1 = tx.clone();
    let _keepalive_clone_2 = tx.clone();

    let t0 = Instant::now();
    let handle = std::thread::spawn(move || loop {
        match rx.blocking_recv() {
            Some(SchedMsg::Shutdown) | None => break,
            Some(SchedMsg::Job(_))
            | Some(SchedMsg::GetSlots(_))
            | Some(SchedMsg::ClearSlot(_)) => {}
        }
    });

    tx.send(SchedMsg::Shutdown).unwrap();
    handle.join().expect("scheduler thread panicked");
    assert!(
        t0.elapsed() < Duration::from_millis(250),
        "shutdown took too long: {:?}",
        t0.elapsed()
    );
}
