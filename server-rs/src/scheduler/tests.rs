use std::time::{Duration, Instant};
use tokio::sync::mpsc;

use super::runner_batch::{
    batch_adaptive_prefill_chunk_size, batch_should_skip_slot_save_on_retire,
    compute_batch_spec_max_new, drive_batch_spec_tokens, update_solo_promotion_hysteresis,
    SoloHysteresis, B1_PROMOTE_MIN_ELAPSED_MS, B1_PROMOTE_MIN_REM_TOKENS, B1_PROMOTE_MIN_STEPS,
};
use super::turn_log::{fmt_dur, format_turn_log, TurnLog};
use super::SchedMsg;
use crate::ffi::STOP_TOKEN_IDS;
use crate::streaming::{RepetitionLoopGuard, StopStringFilter};
use crate::tokenizer::THINK_END_ID;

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

#[test]
fn test_should_skip_slot_save_on_retire_policy() {
    // Active peer streams + text-only + rope_delta==0 + radix retained -> skip 200ms host KV save!
    assert!(batch_should_skip_slot_save_on_retire(true, 0, 0, true));
    // Retiring last request to Idle -> still save to keep parked slot warm!
    assert!(!batch_should_skip_slot_save_on_retire(false, 0, 0, true));
    // Multimodal or non-zero M-RoPE delta -> must save to slot.
    assert!(!batch_should_skip_slot_save_on_retire(true, 1, 0, true));
    assert!(!batch_should_skip_slot_save_on_retire(true, 0, -16, true));
    // Radix insert skipped (budget / <64 tok / BF16) -> must save to slot.
    assert!(!batch_should_skip_slot_save_on_retire(true, 0, 0, false));
}

#[test]
fn test_compute_batch_spec_max_new_boundaries() {
    // Unconstrained normal decode -> D=1 spec (max_new=2).
    assert_eq!(compute_batch_spec_max_new(100, 10, false, 0, 0), 2);
    assert_eq!(compute_batch_spec_max_new(100, 98, false, 0, 0), 2);
    // Final token boundary -> clamp to 1.
    assert_eq!(compute_batch_spec_max_new(100, 99, false, 0, 0), 1);
    assert_eq!(compute_batch_spec_max_new(100, 100, false, 0, 0), 1);
    // Thinking-budget boundary: clamp to 1 when reason_tokens + 1 >= thinking_budget.
    assert_eq!(compute_batch_spec_max_new(512, 62, true, 64, 62), 2);
    assert_eq!(compute_batch_spec_max_new(512, 63, true, 64, 63), 1);
    assert_eq!(compute_batch_spec_max_new(512, 64, true, 64, 64), 1);
    // Not in thinking or unlimited budget -> stays 2.
    assert_eq!(compute_batch_spec_max_new(512, 63, false, 64, 63), 2);
    assert_eq!(compute_batch_spec_max_new(512, 63, true, 0, 63), 2);
}

#[test]
fn test_adaptive_prefill_chunk_size_scaling() {
    assert_eq!(batch_adaptive_prefill_chunk_size(0, 1_000), 1024);
    assert_eq!(batch_adaptive_prefill_chunk_size(0, 150_000), 1024);
    assert_eq!(batch_adaptive_prefill_chunk_size(1, 1_000), 512);
    assert_eq!(batch_adaptive_prefill_chunk_size(1, 150_000), 512);
    assert_eq!(batch_adaptive_prefill_chunk_size(2, 65_535), 256);
    assert_eq!(batch_adaptive_prefill_chunk_size(2, 65_536), 128);
    assert_eq!(batch_adaptive_prefill_chunk_size(3, 150_000), 128);
}

#[test]
fn test_solo_promotion_hysteresis_steps_elapsed_rem_and_reset() {
    let t0 = Instant::now();
    let mut st: Option<SoloHysteresis> = None;

    // Below remaining-token floor (< 96) never promotes and leaves state cleared.
    assert!(!update_solo_promotion_hysteresis(
        &mut st,
        7,
        B1_PROMOTE_MIN_REM_TOKENS - 1,
        t0
    ));
    assert!(st.is_none());

    // Step-based trigger: steps 1..15 within <40ms stay false; step 16 triggers true.
    for step in 1..B1_PROMOTE_MIN_STEPS {
        assert!(!update_solo_promotion_hysteresis(
            &mut st,
            7,
            B1_PROMOTE_MIN_REM_TOKENS,
            t0 + Duration::from_millis(step as u64),
        ));
    }
    assert!(update_solo_promotion_hysteresis(
        &mut st,
        7,
        B1_PROMOTE_MIN_REM_TOKENS,
        t0 + Duration::from_millis(B1_PROMOTE_MIN_STEPS as u64),
    ));

    // Elapsed-time trigger: >= 40ms triggers even on step 2.
    st = None;
    assert!(!update_solo_promotion_hysteresis(&mut st, 9, 256, t0));
    assert!(!update_solo_promotion_hysteresis(
        &mut st,
        9,
        256,
        t0 + Duration::from_millis(B1_PROMOTE_MIN_ELAPSED_MS - 1),
    ));
    assert!(update_solo_promotion_hysteresis(
        &mut st,
        9,
        256,
        t0 + Duration::from_millis(B1_PROMOTE_MIN_ELAPSED_MS),
    ));

    // Different turn_id resets counter to 1 instead of inheriting prior turn's steps.
    st = None;
    for _ in 0..10 {
        assert!(!update_solo_promotion_hysteresis(&mut st, 11, 256, t0));
    }
    assert!(!update_solo_promotion_hysteresis(&mut st, 12, 256, t0));
    assert_eq!(st.unwrap().turn_id, 12);
    assert_eq!(st.unwrap().steps, 1);
}

#[test]
fn test_drive_batch_spec_tokens_state_machine() {
    // 1. Two normal tokens -> both emitted, coalesce=true, continues decoding from tok_1.
    let mut seen = Vec::new();
    let r1 = drive_batch_spec_tokens(&[101, 202], 50, true, |tid, coal| {
        assert!(coal);
        seen.push(tid);
        false
    });
    assert_eq!(seen, vec![101, 202]);
    assert_eq!(r1.processed, 2);
    assert_eq!(r1.last_tok, 202);
    assert!(!r1.stopped);
    assert!(!r1.hit_stop_tok);

    // 2. tok_0 is EOS -> stops immediately without touching tok_1.
    seen.clear();
    let r2 = drive_batch_spec_tokens(&[STOP_TOKEN_IDS[1], 202], 50, true, |tid, _| {
        seen.push(tid);
        false
    });
    assert!(seen.is_empty());
    assert_eq!(r2.processed, 1);
    assert_eq!(r2.last_tok, 50);
    assert!(r2.stopped && r2.hit_stop_tok);

    // 3. tok_0 normal, tok_1 is EOS -> emits tok_0 then stops with finish_reason="stop".
    seen.clear();
    let r3 = drive_batch_spec_tokens(&[101, STOP_TOKEN_IDS[0]], 50, true, |tid, _| {
        seen.push(tid);
        false
    });
    assert_eq!(seen, vec![101]);
    assert_eq!(r3.processed, 2);
    assert_eq!(r3.last_tok, 101);
    assert!(r3.stopped && r3.hit_stop_tok);

    // 4. tok_0 triggers string StopStringFilter -> tok_1 is ignored (never emitted).
    let mut sf = StopStringFilter::new(vec!["STOP".to_string()]);
    let mut out = String::new();
    seen.clear();
    let r4 = drive_batch_spec_tokens(&[1, 2], 50, true, |tid, _| {
        seen.push(tid);
        let piece = if tid == 1 { "helloSTOP" } else { "extra" };
        sf.push_into(piece, &mut out);
        sf.hit
    });
    assert_eq!(seen, vec![1]);
    assert_eq!(out, "hello");
    assert_eq!(r4.processed, 1);
    assert_eq!(r4.last_tok, 1);
    assert!(r4.stopped && !r4.hit_stop_tok);

    // 5. tok_0 hits max_tokens -> stops at 1 token, tok_1 ignored.
    let mut comp = 9usize;
    let max_tokens = 10usize;
    seen.clear();
    let r5 = drive_batch_spec_tokens(&[11, 22], 50, true, |tid, _| {
        seen.push(tid);
        comp += 1;
        comp >= max_tokens
    });
    assert_eq!(seen, vec![11]);
    assert_eq!(r5.processed, 1);
    assert!(r5.stopped && !r5.hit_stop_tok);

    // 6. tok_0 triggers RepetitionLoopGuard (256 consecutive repeats) -> tok_1 ignored.
    let mut guard = RepetitionLoopGuard::new(true, 1024);
    for _ in 0..255 {
        assert!(guard.push(777).is_none());
    }
    seen.clear();
    let r6 = drive_batch_spec_tokens(&[777, 888], 50, true, |tid, _| {
        seen.push(tid);
        guard.push(tid).is_some()
    });
    assert_eq!(seen, vec![777]);
    assert_eq!(r6.processed, 1);
    assert!(r6.stopped && !r6.hit_stop_tok);

    // 7. tok_0 == THINK_END_ID transitions thinking -> content, tok_1 emitted as content.
    let mut in_thinking = true;
    let mut content_toks = Vec::new();
    let r7 = drive_batch_spec_tokens(&[THINK_END_ID, 303], 50, true, |tid, _| {
        if tid == THINK_END_ID && in_thinking {
            in_thinking = false;
        } else if !in_thinking {
            content_toks.push(tid);
        }
        false
    });
    assert!(!in_thinking);
    assert_eq!(content_toks, vec![303]);
    assert_eq!(r7.processed, 2);
    assert_eq!(r7.last_tok, 303);
    assert!(!r7.stopped);

    // 8. Empty emitted slice -> stopped cleanly, last_tok unchanged.
    let r8 = drive_batch_spec_tokens(&[], 50, false, |_, _| false);
    assert_eq!(r8.processed, 0);
    assert_eq!(r8.last_tok, 50);
    assert!(r8.stopped && !r8.hit_stop_tok);
}
