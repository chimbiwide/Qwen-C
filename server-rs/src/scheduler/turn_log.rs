use std::fmt::Write as _;

pub(super) fn fmt_dur(secs: f64) -> String {
    let ms = secs * 1000.0;
    if ms < 10.0 {
        format!("{ms:.1}ms")
    } else if ms < 1000.0 {
        format!("{ms:.0}ms")
    } else {
        format!("{secs:.2}s")
    }
}

pub(super) struct TurnLog<'a> {
    pub turn: u64,
    pub stream: bool,
    pub status: &'a str,
    pub tool_calls: usize,
    pub effort: &'a str,
    pub peak_batch: usize,
    pub n_slots: usize,
    pub slot_id: usize,
    pub switched_from: Option<usize>,
    pub prompt_len: usize,
    pub cached_tokens: usize,
    pub prefilled_tokens: usize,
    pub prefill_s: f64,
    pub n_images: usize,
    pub prep_s: f64,
    pub wait_s: f64,
    pub ttft_s: Option<f64>,
    pub completion_tokens: usize,
    pub reason_tokens: usize,
    pub budget_hit: bool,
    pub decode_s: f64,
    pub use_mtp: bool,
    pub mtp_drafted: u64,
    pub mtp_accepted: u64,
    pub lookup_drafted: u64,
    pub lookup_accepted: u64,
    pub pos: i32,
    pub max_context: i32,
    pub vram_used_bytes: u64,
    pub host_rss_bytes: u64,
    pub total_s: f64,
}

pub(super) fn format_turn_log(t: &TurnLog<'_>) -> String {
    let mut out = String::with_capacity(288);
    let mode = if t.stream { "stream" } else { "sync" };
    if t.tool_calls > 0 && t.status == "tool_calls" {
        let _ = write!(
            out,
            "[server-rs] turn #{} [{}/tool_calls({})]",
            t.turn, mode, t.tool_calls
        );
    } else if t.tool_calls > 0 {
        let _ = write!(
            out,
            "[server-rs] turn #{} [{}/{} tools={}]",
            t.turn, mode, t.status, t.tool_calls
        );
    } else {
        let _ = write!(out, "[server-rs] turn #{} [{}/{}]", t.turn, mode, t.status);
    }

    let _ = write!(out, " | effort={}", t.effort);
    if t.peak_batch > 1 {
        let _ = write!(out, " | batch={}", t.peak_batch);
    }

    let cache_pct = if t.prompt_len == 0 {
        0
    } else if t.cached_tokens >= t.prompt_len {
        100
    } else {
        ((t.cached_tokens * 100) / t.prompt_len).min(99)
    };
    let _ = write!(out, " | prompt={} (", t.prompt_len);
    if t.n_slots > 1 {
        if let Some(prev) = t.switched_from {
            let _ = write!(out, "slot={prev}->{}, ", t.slot_id);
        } else {
            let _ = write!(out, "slot={}, ", t.slot_id);
        }
    }
    let _ = write!(
        out,
        "cached={} {}%, new={}",
        t.cached_tokens, cache_pct, t.prefilled_tokens
    );
    if t.prefilled_tokens > 0 && t.prefill_s > 0.0 {
        let _ = write!(
            out,
            " @ {:.0} tok/s",
            t.prefilled_tokens as f64 / t.prefill_s
        );
    }
    if t.n_images > 0 {
        let _ = write!(out, ", img={}", t.n_images);
    }
    out.push(')');

    if t.prep_s >= 0.005 {
        let _ = write!(out, " | prep={}", fmt_dur(t.prep_s));
    }
    if t.wait_s >= 0.005 {
        let _ = write!(out, " | wait={}", fmt_dur(t.wait_s));
    }
    if let Some(ttft) = t.ttft_s {
        let _ = write!(out, " | ttft={}", fmt_dur(ttft));
    }

    let _ = write!(out, " | gen={} tok", t.completion_tokens);
    if t.reason_tokens > 0 {
        if t.budget_hit {
            let _ = write!(out, " (think={}, budget_hit)", t.reason_tokens);
        } else {
            let _ = write!(out, " (think={})", t.reason_tokens);
        }
    } else if t.budget_hit {
        out.push_str(" (budget_hit)");
    }
    if t.completion_tokens >= 2 && t.decode_s > 0.0 {
        let _ = write!(
            out,
            " @ {:.1} tok/s",
            (t.completion_tokens - 1) as f64 / t.decode_s
        );
    }

    if t.use_mtp && t.mtp_drafted > 0 {
        let acc_pct = 100.0 * (t.mtp_accepted as f64) / (t.mtp_drafted as f64);
        let _ = write!(
            out,
            " | mtp={}/{} ({:.1}%)",
            t.mtp_accepted, t.mtp_drafted, acc_pct
        );
    }
    if t.use_mtp && t.lookup_drafted > 0 {
        let acc_pct = 100.0 * (t.lookup_accepted as f64) / (t.lookup_drafted as f64);
        let _ = write!(
            out,
            " | lookup={}/{} ({:.1}%)",
            t.lookup_accepted, t.lookup_drafted, acc_pct
        );
    }

    let ctx_pct = if t.max_context > 0 {
        100.0 * (t.pos.max(0) as f64) / (t.max_context as f64)
    } else {
        0.0
    };
    let _ = write!(
        out,
        " | ctx={}/{} ({:.1}%) | VRAM {:.2}G RSS {:.2}G | total={}",
        t.pos.max(0),
        t.max_context,
        ctx_pct,
        t.vram_used_bytes as f64 / 1073741824.0,
        t.host_rss_bytes as f64 / 1073741824.0,
        fmt_dur(t.total_s),
    );
    out
}

pub(super) fn emit_turn_log(t: &TurnLog<'_>) {
    eprintln!("{}", format_turn_log(t));
}
