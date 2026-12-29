mod anthropic;
mod chat;
mod config;
mod ffi;
mod grammar;
mod http;
mod responses;
mod scheduler;
mod streaming;
mod tokenizer;
mod tools;
mod vision;

use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper_util::rt::{TokioIo, TokioTimer};
use std::net::SocketAddr;
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, Semaphore};

use crate::config::{
    discover_model_catalog, format_startup_banner, parse_cli, run_tokenizer_cli_tool,
    EngineOpenConfig,
};
use crate::ffi::{EngineTelemetry, QW_KV_INT8, QW_MAX_BATCH};
use crate::http::handle_request;
use crate::scheduler::{
    scheduler_loop, AppState, FileLogger, LiveMemSnapshot, SchedMsg, StartupEvent,
};
use crate::tokenizer::Qwen4Tokenizer;

const MAX_CONCURRENT_CONNS: usize = 64;

#[tokio::main]
async fn main() {
    let mut cfg = parse_cli().unwrap_or_else(|e| {
        eprintln!("[server-rs] argument error: {e}");
        std::process::exit(2);
    });
    let t0 = Instant::now();

    if cfg.bench_tokenizer || cfg.dump_chat_tokens {
        run_tokenizer_cli_tool(&cfg, t0);
        return;
    }

    let addr: SocketAddr = format!("{}:{}", cfg.host, cfg.port).parse().unwrap_or_else(|e| {
        eprintln!("[server-rs] invalid host:port ({}:{}): {e}", cfg.host, cfg.port);
        std::process::exit(2);
    });
    let listener = TcpListener::bind(addr).await.unwrap_or_else(|e| {
        eprintln!("[server-rs] failed to bind {addr}: {e}");
        std::process::exit(1);
    });

    // Overlap CPU tokenizer loading (~25 ms) behind GPU weight loading + KV prep (~2.3 s)!
    let tok_dir = cfg.tokenizer.clone();
    let tok_handle = std::thread::Builder::new()
        .name("qwen-tok-load".to_string())
        .spawn(move || {
            let tt = Instant::now();
            (Qwen4Tokenizer::load(&tok_dir), tt.elapsed().as_secs_f64() * 1000.0)
        })
        .expect("failed to spawn tokenizer loader thread");

    if cfg.uncensored && !Path::new(&cfg.weights).is_dir() {
        eprintln!(
            "[server-rs] uncensored weights directory not found: {} (pack with tools/pack_weights.py --pack-runtime-int8 --src ~/models/Qwen4-35B-Uncensored --out weights/uncensored --reuse-from weights --base-src ~/models/Qwen4-35B)",
            cfg.weights
        );
        std::process::exit(1);
    }

    let engine_cfg = EngineOpenConfig::from_cli(&cfg);
    let eng = engine_cfg.open_engine(&cfg.weights).unwrap_or_else(|e| {
        eprintln!("[server-rs] failed to open engine: {e}");
        std::process::exit(1);
    });
    let (tok_res, tok_ms) = tok_handle.join().unwrap_or_else(|_| {
        eprintln!("[server-rs] tokenizer loader thread panicked");
        std::process::exit(1);
    });
    let tok = tok_res.unwrap_or_else(|e| {
        eprintln!("[server-rs] failed to load tokenizer: {e}");
        std::process::exit(1);
    });

    let eff_max_batch = cfg.max_batch.min(eng.batch_max()).clamp(1, QW_MAX_BATCH);
    let tel = EngineTelemetry::default();
    tel.max_batch_size.store(eff_max_batch as u64, Ordering::Relaxed);
    let mi = eng.mem_info(&tel).expect("qw_mem_info failed");
    let mem_snap = LiveMemSnapshot::new(mi.vram_used_bytes, mi.vram_total_bytes);

    // Pre-resolve exact single-token ID for "\n" used during thinking-budget </think>\n injection.
    let mut nl_ids = Vec::new();
    let _ = tok.tokenize_segment("\n", false, &mut nl_ids);
    let nl_token_id = (nl_ids.len() == 1).then(|| nl_ids[0]);

    let model_catalog = discover_model_catalog(&cfg);
    let total_s = t0.elapsed().as_secs_f64();

    let file_log = FileLogger::open(cfg.log_file.as_deref());
    if !file_log.is_enabled() {
        cfg.log_file = None;
    }
    let (_, slot_budget_bytes) = eng.slot_ram_info();
    let catalog_ids: Vec<&str> = model_catalog.iter().map(|m| m.id.as_str()).collect();
    file_log.log_startup(&StartupEvent {
        pid: std::process::id(),
        model: &cfg.model,
        catalog: &catalog_ids,
        host: &cfg.host,
        port: cfg.port,
        max_context: cfg.max_context,
        max_batch: eff_max_batch,
        slots: eng.slot_count(),
        slot_ram_mib: slot_budget_bytes / (1024 * 1024),
        kv_dtype: if engine_cfg.kv_code == QW_KV_INT8 {
            "int8"
        } else {
            "bf16"
        },
        use_mtp: cfg.use_mtp,
        mtp_draft_steps: cfg.mtp_draft_steps,
        vision_enabled: cfg.enable_vision,
        vram_used_mib: mi.vram_used_bytes / (1024 * 1024),
        vram_total_mib: mi.vram_total_bytes / (1024 * 1024),
        rss_mib: mi.host_rss_bytes / (1024 * 1024),
        load_ms: total_s * 1000.0,
    });

    eprintln!(
        "{}",
        format_startup_banner(
            &cfg, &eng, engine_cfg.kv_code, &mi, &model_catalog, eff_max_batch, total_s, tok_ms, addr
        )
    );

    let (sched_tx, sched_rx) = mpsc::unbounded_channel::<SchedMsg>();
    let state = Arc::new(AppState {
        sched_tx,
        telemetry: tel,
        mem_snap,
        tokenizer: tok,
        nl_token_id,
        models: model_catalog,
        active_model_idx: AtomicUsize::new(0),
        engine_cfg,
        allowed_media_dir: cfg.allowed_media_dir,
        max_context: cfg.max_context,
        max_batch: eff_max_batch,
        max_thinking_tokens: cfg.max_thinking_tokens,
        use_mtp: cfg.use_mtp,
        mtp_draft_steps: cfg.mtp_draft_steps,
        vision_enabled: cfg.enable_vision,
        loop_guard: cfg.loop_guard,
        log_turns: cfg.log_turns,
        file_log,
        turn_counter: AtomicU64::new(0),
        rng_counter: AtomicU64::new(1),
    });

    let sched_state = state.clone();
    let sched_handle = std::thread::Builder::new()
        .name("qwen-gpu-sched".to_string())
        .spawn(move || scheduler_loop(eng, sched_state, sched_rx))
        .expect("failed to spawn GPU scheduler thread");

    let conn_sem = Arc::new(Semaphore::new(MAX_CONCURRENT_CONNS));
    let mut conn_tasks: tokio::task::JoinSet<()> = tokio::task::JoinSet::new();
    let mut sigterm =
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();

    loop {
        tokio::select! {
            accept_res = listener.accept() => {
                while conn_tasks.try_join_next().is_some() {}
                let Ok((stream, _)) = accept_res else {
                    if let Err(e) = accept_res { eprintln!("[server-rs] accept error: {e}"); }
                    continue;
                };
                let Ok(permit) = conn_sem.clone().try_acquire_owned() else { continue };
                let _ = stream.set_nodelay(true);
                let io = TokioIo::new(stream);
                let st = state.clone();
                conn_tasks.spawn(async move {
                    let _permit = permit;
                    let svc = service_fn(move |req| handle_request(req, st.clone()));
                    if let Err(e) = http1::Builder::new()
                        .timer(TokioTimer::new())
                        .header_read_timeout(Duration::from_secs(30))
                        .serve_connection(io, svc)
                        .await
                    {
                        if !e.is_incomplete_message() {
                            eprintln!("[server-rs] http error: {e}");
                        }
                    }
                });
            }
            _ = tokio::signal::ctrl_c() => {
                eprintln!("[server-rs] shutting down...");
                break;
            }
            _ = async {
                if let Some(ref mut s) = sigterm {
                    let _ = s.recv().await;
                } else {
                    std::future::pending::<()>().await;
                }
            } => {
                eprintln!("[server-rs] received SIGTERM, shutting down...");
                break;
            }
        }
    }

    drop(listener);
    conn_tasks.abort_all();
    let _ = state.sched_tx.send(SchedMsg::Shutdown);
    let _ = sched_handle.join();
    let final_cum = state.telemetry.cumulative_tokens();
    state.file_log.log_shutdown(&final_cum);
    state.file_log.shutdown();
    drop(state);
}
