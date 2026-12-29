use std::fmt::Write as _;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write as _};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Mutex};
use std::thread::JoinHandle;
use std::time::{SystemTime, UNIX_EPOCH};

use super::turn_log::compute_cache_pct;
use super::CumulativeTokens;

/// Converts days since Unix epoch (1970-01-01) to proleptic Gregorian `(year, month, day)`
/// using Howard Hinnant's civil-from-days algorithm (exact across all leap centuries).
fn civil_from_days(days_since_epoch: i64) -> (i64, u32, u32) {
    let z = days_since_epoch + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    (year, m as u32, d as u32)
}

/// Formats a Unix timestamp `(secs, millis)` as UTC ISO-8601 millisecond precision:
/// `YYYY-MM-DDTHH:MM:SS.mmmZ`.
pub fn format_utc_millis_from_unix(secs: u64, millis: u32) -> String {
    let days = (secs / 86_400) as i64;
    let rem_secs = (secs % 86_400) as u32;
    let hour = rem_secs / 3600;
    let min = (rem_secs % 3600) / 60;
    let sec = rem_secs % 60;
    let (year, month, day) = civil_from_days(days);
    let ms = millis.min(999);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{min:02}:{sec:02}.{ms:03}Z")
}

/// Returns the current UTC wall-clock timestamp formatted as `YYYY-MM-DDTHH:MM:SS.mmmZ`.
pub fn utc_now_iso_millis() -> String {
    let d = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    format_utc_millis_from_unix(d.as_secs(), d.subsec_millis())
}

/// Writes an unquoted `key=value` token value, replacing whitespace or control chars with `_`
/// so a field can never break whitespace tokenization or emit a second line.
fn push_kv_val(out: &mut String, val: &str) {
    if val.is_empty() {
        out.push_str("none");
        return;
    }
    for ch in val.chars() {
        if ch.is_whitespace() || ch.is_control() {
            out.push('_');
        } else {
            out.push(ch);
        }
    }
}

/// Writes a single-line double-quoted value with `\`, `"`, `\n`, `\r`, `\t` escaped so
/// `err="..."` always preserves the 1-record-per-line invariant.
fn push_quoted_escaped(out: &mut String, val: &str) {
    out.push('"');
    for ch in val.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => out.push(' '),
            c => out.push(c),
        }
    }
    out.push('"');
}

pub struct StartupEvent<'a> {
    pub pid: u32,
    pub model: &'a str,
    pub catalog: &'a [&'a str],
    pub host: &'a str,
    pub port: u16,
    pub max_context: i32,
    pub max_batch: usize,
    pub slots: usize,
    pub slot_ram_mib: usize,
    pub kv_dtype: &'a str,
    pub use_mtp: bool,
    pub mtp_draft_steps: i32,
    pub vision_enabled: bool,
    pub vram_used_mib: usize,
    pub vram_total_mib: usize,
    pub rss_mib: usize,
    pub load_ms: f64,
}

pub struct TurnEvent<'a> {
    pub turn: u64,
    pub req_id: &'a str,
    pub api: &'a str,
    pub stream: bool,
    pub status: &'a str,
    pub model: &'a str,
    pub effort: &'a str,
    pub slot: Option<usize>,
    pub switched_from: Option<usize>,
    pub seq: Option<i32>,
    pub peak_batch: usize,
    pub tools: usize,
    pub imgs: usize,
    pub prompt_tok: usize,
    pub cached_tok: usize,
    pub prefill_tok: usize,
    pub prefill_s: f64,
    pub think_tok: usize,
    pub budget_hit: bool,
    pub out_tok: usize,
    pub prep_s: f64,
    pub wait_s: f64,
    pub ttft_s: Option<f64>,
    pub decode_s: f64,
    pub total_s: f64,
    pub mtp_accepted: u64,
    pub mtp_drafted: u64,
    pub lookup_accepted: u64,
    pub lookup_drafted: u64,
    pub ctx_pos: i32,
    pub vram_used_bytes: u64,
    pub host_rss_bytes: u64,
    pub cum: CumulativeTokens,
    pub err: Option<&'a str>,
}

pub fn format_startup_event(ts: &str, e: &StartupEvent<'_>) -> String {
    let mut out = String::with_capacity(288);
    let _ = write!(out, "ts={ts} event=startup pid={} model=", e.pid);
    push_kv_val(&mut out, e.model);
    out.push_str(" catalog=");
    if e.catalog.is_empty() {
        out.push_str("none");
    } else {
        for (i, id) in e.catalog.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            push_kv_val(&mut out, id);
        }
    }
    out.push_str(" host=");
    push_kv_val(&mut out, e.host);
    let mtp_tag = if e.use_mtp { "on" } else { "off" };
    let mtp_d = if e.use_mtp { e.mtp_draft_steps } else { 0 };
    let vis_tag = if e.vision_enabled { "on" } else { "off" };
    let _ = write!(
        out,
        " port={} max_context={} max_batch={} slots={} slot_ram_mib={} kv_dtype={} mtp={} mtp_d={} vision={} vram_used_mib={} vram_total_mib={} rss_mib={} load_ms={:.1}",
        e.port,
        e.max_context,
        e.max_batch,
        e.slots,
        e.slot_ram_mib,
        e.kv_dtype,
        mtp_tag,
        mtp_d,
        vis_tag,
        e.vram_used_mib,
        e.vram_total_mib,
        e.rss_mib,
        e.load_ms
    );
    out
}

pub fn format_turn_event(ts: &str, e: &TurnEvent<'_>) -> String {
    let mut out = String::with_capacity(512);
    let mode = if e.stream { "stream" } else { "sync" };
    let cache_pct = compute_cache_pct(e.prompt_tok, e.cached_tok);
    let prefill_ms = e.prefill_s * 1000.0;
    let prefill_tps = if e.prefill_tok > 0 && e.prefill_s > 0.0 {
        e.prefill_tok as f64 / e.prefill_s
    } else {
        0.0
    };
    let total_turn_tok = e.prompt_tok.saturating_add(e.out_tok);
    let prep_ms = e.prep_s * 1000.0;
    let wait_ms = e.wait_s * 1000.0;
    let ttft_ms = e.ttft_s.unwrap_or(0.0) * 1000.0;
    let decode_ms = e.decode_s * 1000.0;
    let total_ms = e.total_s * 1000.0;
    let decode_tps = if e.out_tok >= 2 && e.decode_s > 0.0 {
        (e.out_tok - 1) as f64 / e.decode_s
    } else {
        0.0
    };
    let vram_mib = e.vram_used_bytes / (1024 * 1024);
    let rss_mib = e.host_rss_bytes / (1024 * 1024);

    let _ = write!(out, "ts={ts} event=turn turn={} req_id=", e.turn);
    push_kv_val(&mut out, e.req_id);
    let _ = write!(out, " api={} mode={mode} status={} model=", e.api, e.status);
    push_kv_val(&mut out, e.model);
    let _ = write!(out, " effort={} slot=", e.effort);
    match e.slot {
        Some(s) => {
            let _ = write!(out, "{s}");
        }
        None => out.push_str("none"),
    }
    out.push_str(" switched_from=");
    match e.switched_from {
        Some(prev) => {
            let _ = write!(out, "{prev}");
        }
        None => out.push_str("none"),
    }
    out.push_str(" seq=");
    match e.seq {
        Some(sq) => {
            let _ = write!(out, "{sq}");
        }
        None => out.push_str("none"),
    }
    let _ = write!(
        out,
        " peak_batch={} tools={} imgs={} prompt_tok={} cached_tok={} cache_pct={} prefill_tok={} prefill_ms={:.1} prefill_tps={:.1} think_tok={} budget_hit={} out_tok={} total_turn_tok={} prep_ms={:.1} wait_ms={:.1} ttft_ms={:.1} decode_ms={:.1} total_ms={:.1} decode_tps={:.1} mtp_acc={}/{} lookup_acc={}/{} ctx_pos={} vram_mib={} rss_mib={} cum_turns={} cum_prompt_tok={} cum_cached_tok={} cum_prefill_tok={} cum_think_tok={} cum_out_tok={} cum_total_tok={}",
        e.peak_batch,
        e.tools,
        e.imgs,
        e.prompt_tok,
        e.cached_tok,
        cache_pct,
        e.prefill_tok,
        prefill_ms,
        prefill_tps,
        e.think_tok,
        usize::from(e.budget_hit),
        e.out_tok,
        total_turn_tok,
        prep_ms,
        wait_ms,
        ttft_ms,
        decode_ms,
        total_ms,
        decode_tps,
        e.mtp_accepted,
        e.mtp_drafted,
        e.lookup_accepted,
        e.lookup_drafted,
        e.ctx_pos.max(0),
        vram_mib,
        rss_mib,
        e.cum.total_turns,
        e.cum.total_prompt_tokens,
        e.cum.total_cached_tokens,
        e.cum.total_prefilled_tokens,
        e.cum.total_thinking_tokens,
        e.cum.total_completion_tokens,
        e.cum.total_tokens,
    );
    if let Some(err_msg) = e.err {
        out.push_str(" err=");
        push_quoted_escaped(&mut out, err_msg);
    }
    out
}

pub fn format_swap_event(
    ts: &str,
    from_model: &str,
    to_model: &str,
    swap_ms: f64,
    ok: bool,
    err: Option<&str>,
) -> String {
    let mut out = String::with_capacity(160);
    let _ = write!(out, "ts={ts} event=swap from_model=");
    push_kv_val(&mut out, from_model);
    out.push_str(" to_model=");
    push_kv_val(&mut out, to_model);
    let status = if ok { "ok" } else { "err" };
    let _ = write!(out, " swap_ms={swap_ms:.1} status={status}");
    if let Some(err_msg) = err {
        out.push_str(" err=");
        push_quoted_escaped(&mut out, err_msg);
    }
    out
}

pub fn format_slot_clear_event(
    ts: &str,
    target: &str,
    slots_cleared: usize,
    radix_cleared: bool,
    err: Option<&str>,
) -> String {
    let mut out = String::with_capacity(128);
    let _ = write!(out, "ts={ts} event=slot_clear target=");
    push_kv_val(&mut out, target);
    let _ = write!(
        out,
        " slots_cleared={slots_cleared} radix_cleared={radix_cleared}"
    );
    if let Some(err_msg) = err {
        out.push_str(" err=");
        push_quoted_escaped(&mut out, err_msg);
    }
    out
}

pub fn format_shutdown_event(ts: &str, cum: &CumulativeTokens) -> String {
    format!(
        "ts={ts} event=shutdown cum_turns={} cum_prompt_tok={} cum_cached_tok={} cum_prefill_tok={} cum_think_tok={} cum_out_tok={} cum_total_tok={}",
        cum.total_turns,
        cum.total_prompt_tokens,
        cum.total_cached_tokens,
        cum.total_prefilled_tokens,
        cum.total_thinking_tokens,
        cum.total_completion_tokens,
        cum.total_tokens,
    )
}

fn writer_loop(file: File, rx: mpsc::Receiver<String>, path: &str) {
    let mut writer = BufWriter::with_capacity(16 * 1024, file);
    let mut warned = false;
    let write_one = |line: String, w: &mut BufWriter<File>, warned: &mut bool| {
        if let Err(e) = writeln!(w, "{line}") {
            if !*warned {
                eprintln!("[server-rs] warning: failed writing to log file '{path}': {e}");
                *warned = true;
            }
        }
    };
    while let Ok(first) = rx.recv() {
        write_one(first, &mut writer, &mut warned);
        while let Ok(next) = rx.try_recv() {
            write_one(next, &mut writer, &mut warned);
        }
        if let Err(e) = writer.flush() {
            if !warned {
                eprintln!("[server-rs] warning: failed flushing log file '{path}': {e}");
                warned = true;
            }
        }
    }
    let _ = writer.flush();
}

/// Non-blocking structured file logger backed by a dedicated background writer thread.
/// Disk I/O never runs on the GPU scheduler thread or Tokio HTTP workers.
pub struct FileLogger {
    path: Option<String>,
    enabled: AtomicBool,
    tx: Mutex<Option<mpsc::Sender<String>>>,
    handle: Mutex<Option<JoinHandle<()>>>,
}

impl FileLogger {
    pub fn disabled() -> Self {
        Self {
            path: None,
            enabled: AtomicBool::new(false),
            tx: Mutex::new(None),
            handle: Mutex::new(None),
        }
    }

    pub fn open(path: Option<&str>) -> Self {
        let Some(raw_path) = path else {
            return Self::disabled();
        };
        let trimmed = raw_path.trim();
        if trimmed.is_empty() {
            return Self::disabled();
        }
        let p = Path::new(trimmed);
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                if let Err(e) = std::fs::create_dir_all(parent) {
                    eprintln!(
                        "[server-rs] warning: failed to create log directory '{}': {e}; continuing without file logging",
                        parent.display()
                    );
                    return Self::disabled();
                }
            }
        }
        let file = match OpenOptions::new().create(true).append(true).open(p) {
            Ok(f) => f,
            Err(e) => {
                eprintln!(
                    "[server-rs] warning: failed to open log file '{}': {e}; continuing without file logging",
                    p.display()
                );
                return Self::disabled();
            }
        };
        let (tx, rx) = mpsc::channel::<String>();
        let path_owned = trimmed.to_string();
        let path_thread = path_owned.clone();
        match std::thread::Builder::new()
            .name("qwen-file-log".to_string())
            .spawn(move || writer_loop(file, rx, &path_thread))
        {
            Ok(handle) => Self {
                path: Some(path_owned),
                enabled: AtomicBool::new(true),
                tx: Mutex::new(Some(tx)),
                handle: Mutex::new(Some(handle)),
            },
            Err(e) => {
                eprintln!(
                    "[server-rs] warning: failed to spawn log writer thread: {e}; continuing without file logging"
                );
                Self::disabled()
            }
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Acquire)
    }

    #[inline]
    pub fn path(&self) -> Option<&str> {
        if self.is_enabled() {
            self.path.as_deref()
        } else {
            None
        }
    }

    fn write_line(&self, line: String) {
        if !self.is_enabled() {
            return;
        }
        let guard = self.tx.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref tx) = *guard {
            let _ = tx.send(line);
        }
    }

    pub fn log_startup(&self, e: &StartupEvent<'_>) {
        if !self.is_enabled() {
            return;
        }
        let ts = utc_now_iso_millis();
        self.write_line(format_startup_event(&ts, e));
    }

    pub fn log_turn(&self, e: &TurnEvent<'_>) {
        if !self.is_enabled() {
            return;
        }
        let ts = utc_now_iso_millis();
        self.write_line(format_turn_event(&ts, e));
    }

    pub fn log_swap(
        &self,
        from_model: &str,
        to_model: &str,
        swap_ms: f64,
        ok: bool,
        err: Option<&str>,
    ) {
        if !self.is_enabled() {
            return;
        }
        let ts = utc_now_iso_millis();
        self.write_line(format_swap_event(&ts, from_model, to_model, swap_ms, ok, err));
    }

    pub fn log_slot_clear(
        &self,
        target: &str,
        slots_cleared: usize,
        radix_cleared: bool,
        err: Option<&str>,
    ) {
        if !self.is_enabled() {
            return;
        }
        let ts = utc_now_iso_millis();
        self.write_line(format_slot_clear_event(
            &ts,
            target,
            slots_cleared,
            radix_cleared,
            err,
        ));
    }

    pub fn log_shutdown(&self, cum: &CumulativeTokens) {
        if !self.is_enabled() {
            return;
        }
        let ts = utc_now_iso_millis();
        self.write_line(format_shutdown_event(&ts, cum));
    }

    /// Closes the channel, drains and flushes all queued log lines to disk, and joins the
    /// background writer thread. Idempotent across explicit calls and `Drop`.
    pub fn shutdown(&self) {
        self.enabled.store(false, Ordering::Release);
        {
            let mut guard = self.tx.lock().unwrap_or_else(|e| e.into_inner());
            guard.take();
        }
        let handle = {
            let mut guard = self.handle.lock().unwrap_or_else(|e| e.into_inner());
            guard.take()
        };
        if let Some(h) = handle {
            let _ = h.join();
        }
    }
}

impl Drop for FileLogger {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    fn unique_temp_dir(tag: &str) -> std::path::PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("qwen_file_log_test_{tag}_{}_{n}", std::process::id()))
    }

    fn sample_startup<'a>() -> StartupEvent<'a> {
        StartupEvent {
            pid: 4242,
            model: "qwen4-35b-a3b",
            catalog: &["qwen4-35b-a3b", "qwen4-35b-a3b-uncensored"],
            host: "127.0.0.1",
            port: 8089,
            max_context: 1_048_576,
            max_batch: 4,
            slots: 8,
            slot_ram_mib: 65_536,
            kv_dtype: "int8",
            use_mtp: true,
            mtp_draft_steps: 2,
            vision_enabled: true,
            vram_used_mib: 22_000,
            vram_total_mib: 32_607,
            rss_mib: 1_200,
            load_ms: 2345.6,
        }
    }

    fn sample_turn<'a>(cum: CumulativeTokens) -> TurnEvent<'a> {
        TurnEvent {
            turn: 42,
            req_id: "chatcmpl-123456",
            api: "chat",
            stream: true,
            status: "tool_calls",
            model: "qwen4-35b-a3b",
            effort: "high",
            slot: Some(2),
            switched_from: Some(1),
            seq: Some(0),
            peak_batch: 4,
            tools: 1,
            imgs: 0,
            prompt_tok: 85_032,
            cached_tok: 84_999,
            prefill_tok: 33,
            prefill_s: 0.0081,
            think_tok: 64,
            budget_hit: false,
            out_tok: 218,
            prep_s: 0.0012,
            wait_s: 0.0004,
            ttft_s: Some(0.0194),
            decode_s: 1.3362,
            total_s: 1.3564,
            mtp_accepted: 120,
            mtp_drafted: 150,
            lookup_accepted: 51,
            lookup_drafted: 60,
            ctx_pos: 85_250,
            vram_used_bytes: 23_648 * 1024 * 1024,
            host_rss_bytes: 44_954 * 1024 * 1024,
            cum,
            err: None,
        }
    }

    #[test]
    fn test_utc_iso8601_millis_formatting() {
        assert_eq!(format_utc_millis_from_unix(0, 0), "1970-01-01T00:00:00.000Z");
        assert_eq!(
            format_utc_millis_from_unix(11_016 * 86_400 + 86_399, 5),
            "2000-02-29T23:59:59.005Z"
        );
        assert_eq!(
            format_utc_millis_from_unix(1_709_210_096, 789),
            "2024-02-29T12:34:56.789Z"
        );
        assert_eq!(
            format_utc_millis_from_unix(47_541 * 86_400, 0),
            "2100-03-01T00:00:00.000Z"
        );
        assert_eq!(
            format_utc_millis_from_unix(1_798_557_004, 123),
            "2026-12-29T15:10:04.123Z"
        );
        let now = utc_now_iso_millis();
        assert_eq!(now.len(), 24);
        assert!(now.ends_with('Z'));
        assert_eq!(&now[10..11], "T");
        assert_eq!(&now[19..20], ".");
    }

    #[test]
    fn test_format_turn_event_greppable_fields_and_error_sanitization() {
        let cum = CumulativeTokens {
            total_turns: 42,
            total_prompt_tokens: 1_234_567,
            total_cached_tokens: 1_200_000,
            total_prefilled_tokens: 34_567,
            total_thinking_tokens: 4_321,
            total_completion_tokens: 9_876,
            total_tokens: 1_244_443,
        };
        let line = format_turn_event("2026-12-29T15:10:04.123Z", &sample_turn(cum));
        assert!(!line.contains('\n'));
        assert!(line.starts_with("ts=2026-12-29T15:10:04.123Z event=turn turn=42 req_id=chatcmpl-123456 "));
        for expected in [
            "api=chat", "mode=stream", "status=tool_calls", "model=qwen4-35b-a3b", "effort=high",
            "slot=2", "switched_from=1", "seq=0", "peak_batch=4", "tools=1", "imgs=0",
            "prompt_tok=85032", "cached_tok=84999", "cache_pct=99", "prefill_tok=33",
            "prefill_ms=8.1", "prefill_tps=4074.1", "think_tok=64", "budget_hit=0",
            "out_tok=218", "total_turn_tok=85250", "prep_ms=1.2", "wait_ms=0.4", "ttft_ms=19.4",
            "decode_ms=1336.2", "total_ms=1356.4", "decode_tps=162.4", "mtp_acc=120/150",
            "lookup_acc=51/60", "ctx_pos=85250", "vram_mib=23648", "rss_mib=44954",
            "cum_turns=42", "cum_prompt_tok=1234567", "cum_cached_tok=1200000",
            "cum_prefill_tok=34567", "cum_think_tok=4321", "cum_out_tok=9876",
            "cum_total_tok=1244443",
        ] {
            assert!(
                line.split_whitespace().any(|tok| tok == expected),
                "missing token {expected:?} in: {line}"
            );
        }

        let mut err_ev = sample_turn(cum);
        err_ev.turn = 43;
        err_ev.req_id = "msg_99";
        err_ev.api = "messages";
        err_ev.stream = false;
        err_ev.status = "error";
        err_ev.slot = None;
        err_ev.switched_from = None;
        err_ev.seq = None;
        err_ev.err = Some("CUDA OOM:\n\"bad\\path\"\tline2");
        let err_line = format_turn_event("2026-12-29T15:10:05.000Z", &err_ev);
        assert!(!err_line.contains('\n') && !err_line.contains('\r'));
        assert!(err_line.contains("api=messages mode=sync status=error"));
        assert!(err_line.contains("slot=none switched_from=none seq=none"));
        assert!(err_line.ends_with(r#" err="CUDA OOM:\n\"bad\\path\"\tline2""#));
    }

    #[test]
    fn test_format_lifecycle_events() {
        let startup = format_startup_event("2026-12-29T15:00:00.000Z", &sample_startup());
        assert!(!startup.contains('\n'));
        for expected in [
            "ts=2026-12-29T15:00:00.000Z", "event=startup", "pid=4242", "model=qwen4-35b-a3b",
            "catalog=qwen4-35b-a3b,qwen4-35b-a3b-uncensored", "host=127.0.0.1", "port=8089",
            "max_context=1048576", "max_batch=4", "slots=8", "slot_ram_mib=65536",
            "kv_dtype=int8", "mtp=on", "mtp_d=2", "vision=on", "vram_used_mib=22000",
            "vram_total_mib=32607", "rss_mib=1200", "load_ms=2345.6",
        ] {
            assert!(
                startup.split_whitespace().any(|tok| tok == expected),
                "missing {expected:?} in: {startup}"
            );
        }

        let swap_ok = format_swap_event(
            "2026-12-29T15:01:00.000Z",
            "qwen4-35b-a3b",
            "qwen4-35b-a3b-uncensored",
            2150.4,
            true,
            None,
        );
        assert_eq!(
            swap_ok,
            "ts=2026-12-29T15:01:00.000Z event=swap from_model=qwen4-35b-a3b to_model=qwen4-35b-a3b-uncensored swap_ms=2150.4 status=ok"
        );

        let swap_err = format_swap_event(
            "2026-12-29T15:01:05.000Z",
            "qwen4-35b-a3b",
            "qwen4-35b-a3b-uncensored",
            120.0,
            false,
            Some("missing\nweights"),
        );
        assert!(!swap_err.contains('\n'));
        assert!(swap_err.ends_with(r#" status=err err="missing\nweights""#));

        assert_eq!(
            format_slot_clear_event("2026-12-29T15:02:00.000Z", "all", 8, true, None),
            "ts=2026-12-29T15:02:00.000Z event=slot_clear target=all slots_cleared=8 radix_cleared=true"
        );

        let cum = CumulativeTokens {
            total_turns: 10,
            total_prompt_tokens: 5000,
            total_cached_tokens: 4000,
            total_prefilled_tokens: 1000,
            total_thinking_tokens: 300,
            total_completion_tokens: 700,
            total_tokens: 5700,
        };
        assert_eq!(
            format_shutdown_event("2026-12-29T15:03:00.000Z", &cum),
            "ts=2026-12-29T15:03:00.000Z event=shutdown cum_turns=10 cum_prompt_tok=5000 cum_cached_tok=4000 cum_prefill_tok=1000 cum_think_tok=300 cum_out_tok=700 cum_total_tok=5700"
        );
    }

    #[test]
    fn test_file_logger_write_flush_append_and_unwritable_fallback() {
        let dir = unique_temp_dir("write_flush");
        let log_path = dir.join("nested").join("qwen-server.log");
        let log_str = log_path.to_string_lossy().into_owned();
        let cum = CumulativeTokens {
            total_turns: 1,
            total_prompt_tokens: 100,
            total_cached_tokens: 80,
            total_prefilled_tokens: 20,
            total_thinking_tokens: 15,
            total_completion_tokens: 40,
            total_tokens: 140,
        };

        {
            let logger = FileLogger::open(Some(&log_str));
            assert!(logger.is_enabled());
            assert_eq!(logger.path(), Some(log_str.as_str()));
            logger.log_startup(&sample_startup());
            logger.log_turn(&sample_turn(cum));
            logger.log_swap("a", "b", 10.5, true, None);
            logger.log_slot_clear("0", 1, false, None);
            logger.log_shutdown(&cum);
            logger.shutdown();
            assert!(!logger.is_enabled());
            assert_eq!(logger.path(), None);
        }

        // Re-open in append mode and rely on Drop to flush + join writer thread.
        {
            let logger2 = FileLogger::open(Some(&log_str));
            assert!(logger2.is_enabled());
            logger2.log_slot_clear("all", 2, true, None);
        }

        let content = std::fs::read_to_string(&log_path).expect("log file should exist");
        let lines: Vec<&str> = content.lines().collect();
        assert_eq!(lines.len(), 6, "expected 6 appended lines, got: {content}");
        assert!(lines[0].contains(" event=startup "));
        assert!(lines[1].contains(" event=turn turn=42 "));
        assert!(lines[2].contains(" event=swap "));
        assert!(lines[3].contains(" event=slot_clear target=0 "));
        assert!(lines[4].contains(" event=shutdown cum_turns=1 "));
        assert!(lines[5].contains(" event=slot_clear target=all slots_cleared=2 radix_cleared=true"));

        // Opening a path whose parent is an existing regular file must fail gracefully.
        let bad_path = log_path.join("cannot_create_child.log");
        let bad_logger = FileLogger::open(Some(&bad_path.to_string_lossy()));
        assert!(!bad_logger.is_enabled());
        assert_eq!(bad_logger.path(), None);
        bad_logger.log_shutdown(&cum);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_file_logger_concurrent_burst_and_kv_sanitization() {
        let dir = unique_temp_dir("concurrent_burst");
        let log_path = dir.join("burst.log");
        let logger = std::sync::Arc::new(FileLogger::open(Some(&log_path.to_string_lossy())));
        assert!(logger.is_enabled());

        let mut handles = Vec::new();
        for tid in 0..4u64 {
            let lg = logger.clone();
            handles.push(std::thread::spawn(move || {
                for i in 0..50u64 {
                    let mut ev = sample_turn(CumulativeTokens::default());
                    ev.turn = tid * 100 + i + 1;
                    ev.model = "my model\nwith\tspaces";
                    ev.req_id = "req id\r1";
                    ev.api = ["chat", "messages", "responses", "completions"][(i % 4) as usize];
                    ev.err = (i % 10 == 0).then_some("line1\nline2 \"quoted\"");
                    lg.log_turn(&ev);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        logger.shutdown();

        let content = std::fs::read_to_string(&log_path).expect("burst log should exist");
        let lines: Vec<&str> = content.lines().collect();
        assert_eq!(lines.len(), 200, "all 200 concurrent lines must flush");
        for line in &lines {
            assert!(line.starts_with("ts="));
            assert!(line.contains(" event=turn "));
            assert!(line.contains(" req_id=req_id_1 "));
            assert!(line.contains(" model=my_model_with_spaces "));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
