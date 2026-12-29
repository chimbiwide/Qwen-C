use serde_json::Value;
use std::env;
use std::ffi::c_int;
use std::io::Read;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::ffi::{read_host_rss_bytes, MemInfo, QwenEngine, QW_KV_BF16, QW_KV_INT8, QW_MAX_BATCH};
use crate::http::prepare_chat_input;
use crate::tokenizer::Qwen4Tokenizer;

#[derive(Debug, Clone)]
pub struct ModelSpec {
    pub id: String,
    pub weights_dir: String,
}

#[derive(Debug, Clone)]
pub struct EngineOpenConfig {
    pub max_context: i32,
    pub kv_code: c_int,
    pub use_mtp: bool,
    pub mtp_draft_steps: i32,
    pub mtp_override: Option<(i32, f32)>,
    pub mtp_shortlist: Option<i32>,
    pub prompt_lookup: Option<bool>,
    pub enable_vision: bool,
    pub slot_ram_budget: Option<usize>,
}

impl EngineOpenConfig {
    pub fn from_cli(cfg: &CliArgs) -> Self {
        let kv_code = if cfg.kv_dtype == "int8" || cfg.use_mtp || cfg.enable_vision {
            QW_KV_INT8
        } else {
            QW_KV_BF16
        };
        let mtp_override = if cfg.mtp_cli_explicit {
            Some((cfg.mtp_draft_steps, cfg.mtp_adaptive))
        } else {
            None
        };
        let slot_ram_budget = cfg
            .slot_ram_mib
            .map(|mib| mib.saturating_mul(1024 * 1024));
        Self {
            max_context: cfg.max_context,
            kv_code,
            use_mtp: cfg.use_mtp,
            mtp_draft_steps: cfg.mtp_draft_steps,
            mtp_override,
            mtp_shortlist: cfg.mtp_shortlist,
            prompt_lookup: cfg.prompt_lookup,
            enable_vision: cfg.enable_vision,
            slot_ram_budget,
        }
    }

    pub fn open_engine(&self, weights_dir: &str) -> Result<QwenEngine, String> {
        QwenEngine::open(
            weights_dir,
            self.max_context,
            self.kv_code,
            self.use_mtp,
            self.mtp_draft_steps,
            self.mtp_override,
            self.mtp_shortlist,
            self.prompt_lookup,
            self.enable_vision,
            self.slot_ram_budget,
        )
    }
}

pub const DEFAULT_LOG_FILE: &str = "logs/qwen-server.log";

pub struct CliArgs {
    pub weights: String,
    pub tokenizer: String,
    pub uncensored: bool,
    pub host: String,
    pub port: u16,
    pub max_context: i32,
    pub max_batch: usize,
    pub max_thinking_tokens: usize,
    pub slot_ram_mib: Option<usize>,
    pub kv_dtype: String,
    pub use_mtp: bool,
    pub mtp_draft_steps: i32,
    pub mtp_adaptive: f32,
    pub mtp_cli_explicit: bool,
    pub mtp_shortlist: Option<i32>,
    pub prompt_lookup: Option<bool>,
    pub enable_vision: bool,
    pub loop_guard: bool,
    pub allowed_media_dir: Option<String>,
    pub model: String,
    pub log_turns: bool,
    pub log_file: Option<String>,
    pub bench_tokenizer: bool,
    pub dump_chat_tokens: bool,
}

pub fn discover_model_catalog(cfg: &CliArgs) -> Vec<ModelSpec> {
    let mut catalog = vec![ModelSpec {
        id: cfg.model.clone(),
        weights_dir: cfg.weights.clone(),
    }];
    let wpath = Path::new(&cfg.weights);
    if !cfg.uncensored {
        let unc_dir = wpath.join("uncensored");
        if unc_dir.join("manifest_int8.json").is_file()
            && !catalog
                .iter()
                .any(|m| m.id.eq_ignore_ascii_case("qwen4-35b-a3b-uncensored"))
        {
            catalog.push(ModelSpec {
                id: "qwen4-35b-a3b-uncensored".to_string(),
                weights_dir: unc_dir.to_string_lossy().into_owned(),
            });
        }
    } else if let Some(parent) = wpath.parent() {
        if parent.join("manifest_int8.json").is_file()
            && !catalog
                .iter()
                .any(|m| m.id.eq_ignore_ascii_case("qwen4-35b-a3b"))
        {
            catalog.push(ModelSpec {
                id: "qwen4-35b-a3b".to_string(),
                weights_dir: parent.to_string_lossy().into_owned(),
            });
        }
    }
    catalog
}

fn default_repo_weights() -> String {
    let exe = env::current_exe().ok();
    if let Some(p) = exe {
        // server-rs/target/release/qwen-server -> repo/weights
        for anc in p.ancestors().skip(1) {
            let cand = anc.join("weights");
            if cand.is_dir() {
                return cand.to_string_lossy().into_owned();
            }
        }
    }
    "weights".to_string()
}

fn default_uncensored_weights(base_weights: &str) -> String {
    PathBuf::from(base_weights)
        .join("uncensored")
        .to_string_lossy()
        .into_owned()
}

fn default_tokenizer_dir(weights_dir: &str, uncensored: bool) -> String {
    let in_weights = Path::new(weights_dir);
    if in_weights.join("tiktoken.model").is_file()
        && in_weights.join("tokenizer_config.json").is_file()
    {
        return weights_dir.to_string();
    }
    let home = env::var("HOME").unwrap_or_else(|_| "/home/user".to_string());
    if uncensored {
        let unc_dir = PathBuf::from(&home)
            .join("models")
            .join("Qwen4-35B-Uncensored");
        if unc_dir.join("tiktoken.model").is_file()
            && unc_dir.join("tokenizer_config.json").is_file()
        {
            return unc_dir.to_string_lossy().into_owned();
        }
    }
    PathBuf::from(home)
        .join("models")
        .join("Qwen4-35B")
        .to_string_lossy()
        .into_owned()
}

const CLI_HELP: &str =
    "qwen-server: Pure-Rust OpenAI-compatible Continuous-Batching HTTP/SSE server statically linked to libqwen.a\n\
     Defaults: --host 100.68.32.19 --port 8089 --max-context 1048576 --max-batch 4 --max-thinking-tokens 0 --kv-dtype int8 --use-mtp --mtp-draft-steps 2 --mtp-adaptive 0.85 --mtp-shortlist 65536 --prompt-lookup --enable-vision --loop-guard --turn-log --log-file logs/qwen-server.log\n\
     Flags: --uncensored|--no-uncensored --weights DIR --tokenizer DIR --host IP --port N --max-context N --max-batch 1..4 --max-thinking-tokens N --slot-ram-mib N \
     --kv-dtype int8|bf16 --use-mtp|--no-mtp --mtp-draft-steps 1|2|3 --mtp-adaptive F --mtp-shortlist N \
     --prompt-lookup|--no-prompt-lookup --enable-vision|--no-vision --loop-guard|--no-loop-guard --allowed-media-dir DIR --model NAME --turn-log|--no-turn-log|--quiet --log-file PATH|--no-log-file [--bench-tokenizer] [--dump-chat-tokens]";

fn parse_env_log_file(raw: Option<&str>) -> Option<String> {
    match raw {
        None => Some(DEFAULT_LOG_FILE.to_string()),
        Some(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() || trimmed == "0" || trimmed.eq_ignore_ascii_case("none") {
                None
            } else {
                Some(trimmed.to_string())
            }
        }
    }
}

pub fn parse_cli() -> Result<CliArgs, String> {
    let weights_default = default_repo_weights();
    let env_d = env::var("QWEN_MTP_DRAFT_STEPS")
        .ok()
        .and_then(|s| s.parse::<i32>().ok())
        .filter(|d| (1..=3).contains(d))
        .unwrap_or(2);
    let env_ap = env::var("QWEN_MTP_ADAPTIVE")
        .ok()
        .and_then(|s| s.parse::<f32>().ok())
        .filter(|a| a.is_finite() && *a >= 0.0 && *a < 1.0)
        .unwrap_or(0.85);
    let env_lg = env::var("QWEN_LOOP_GUARD")
        .ok()
        .and_then(|s| s.parse::<i32>().ok())
        .map(|v| v != 0)
        .unwrap_or(true);
    let env_max_batch = env::var("QWEN_MAX_BATCH")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&b| (1..=QW_MAX_BATCH).contains(&b))
        .unwrap_or(QW_MAX_BATCH);
    let env_think_cap = env::var("QWEN_MAX_THINKING_TOKENS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    let env_uncensored = env::var("QWEN_UNCENSORED")
        .ok()
        .and_then(|s| s.parse::<i32>().ok())
        .map(|v| v != 0)
        .unwrap_or(false);
    let env_log_file = parse_env_log_file(env::var("QWEN_LOG_FILE").ok().as_deref());

    let args: Vec<String> = env::args().skip(1).collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{CLI_HELP}");
        std::process::exit(0);
    }
    parse_cli_from(
        &args,
        &weights_default,
        env_d,
        env_ap,
        env_lg,
        env_max_batch,
        env_think_cap,
        env_uncensored,
        env_log_file,
    )
}

#[allow(clippy::too_many_arguments)]
fn parse_cli_from(
    args: &[String],
    weights_default: &str,
    env_d: i32,
    env_ap: f32,
    env_lg: bool,
    env_max_batch: usize,
    env_think_cap: usize,
    env_uncensored: bool,
    env_log_file: Option<String>,
) -> Result<CliArgs, String> {
    let mut weights_explicit = false;
    let mut tokenizer_explicit = false;
    let mut model_explicit = false;
    let mut cfg = CliArgs {
        weights: weights_default.to_string(),
        tokenizer: String::new(),
        uncensored: env_uncensored,
        host: "100.68.32.19".to_string(),
        port: 8089,
        max_context: 1_048_576,
        max_batch: env_max_batch,
        max_thinking_tokens: env_think_cap,
        slot_ram_mib: None,
        kv_dtype: "int8".to_string(),
        use_mtp: true,
        mtp_draft_steps: env_d,
        mtp_adaptive: env_ap,
        mtp_cli_explicit: false,
        mtp_shortlist: None,
        prompt_lookup: None,
        enable_vision: true,
        loop_guard: env_lg,
        allowed_media_dir: None,
        model: "qwen4-35b-a3b".to_string(),
        log_turns: true,
        log_file: env_log_file,
        bench_tokenizer: false,
        dump_chat_tokens: false,
    };

    let mut i = 0;
    while i < args.len() {
        let next_val = |idx: &mut usize, flag: &str| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match args[i].as_str() {
            "--uncensored" => cfg.uncensored = true,
            "--no-uncensored" => cfg.uncensored = false,
            "--weights" => {
                cfg.weights = next_val(&mut i, "--weights")?;
                weights_explicit = true;
            }
            "--tokenizer" => {
                cfg.tokenizer = next_val(&mut i, "--tokenizer")?;
                tokenizer_explicit = true;
            }
            "--host" => cfg.host = next_val(&mut i, "--host")?,
            "--port" => {
                cfg.port = next_val(&mut i, "--port")?
                    .parse()
                    .map_err(|_| "invalid --port".to_string())?
            }
            "--max-context" => {
                cfg.max_context = next_val(&mut i, "--max-context")?
                    .parse()
                    .map_err(|_| "invalid --max-context".to_string())?
            }
            "--max-batch" => {
                cfg.max_batch = next_val(&mut i, "--max-batch")?
                    .parse()
                    .map_err(|_| "invalid --max-batch".to_string())?;
            }
            "--max-thinking-tokens" => {
                cfg.max_thinking_tokens = next_val(&mut i, "--max-thinking-tokens")?
                    .parse()
                    .map_err(|_| "invalid --max-thinking-tokens".to_string())?;
            }
            "--slot-ram-mib" => {
                let mib: usize = next_val(&mut i, "--slot-ram-mib")?
                    .parse()
                    .map_err(|_| "invalid --slot-ram-mib".to_string())?;
                cfg.slot_ram_mib = Some(mib);
            }
            "--kv-dtype" => cfg.kv_dtype = next_val(&mut i, "--kv-dtype")?,
            "--use-mtp" => cfg.use_mtp = true,
            "--no-mtp" => cfg.use_mtp = false,
            "--mtp-draft-steps" => {
                cfg.mtp_draft_steps = next_val(&mut i, "--mtp-draft-steps")?
                    .parse()
                    .map_err(|_| "invalid --mtp-draft-steps".to_string())?;
                cfg.mtp_cli_explicit = true;
            }
            "--mtp-adaptive" => {
                cfg.mtp_adaptive = next_val(&mut i, "--mtp-adaptive")?
                    .parse()
                    .map_err(|_| "invalid --mtp-adaptive".to_string())?;
                cfg.mtp_cli_explicit = true;
            }
            "--mtp-shortlist" => {
                let v: i32 = next_val(&mut i, "--mtp-shortlist")?
                    .parse()
                    .map_err(|_| "invalid --mtp-shortlist".to_string())?;
                if v < 0 {
                    return Err("--mtp-shortlist must be >= 0".to_string());
                }
                cfg.mtp_shortlist = Some(v);
            }
            "--prompt-lookup" => cfg.prompt_lookup = Some(true),
            "--no-prompt-lookup" => cfg.prompt_lookup = Some(false),
            "--enable-vision" => cfg.enable_vision = true,
            "--no-vision" => cfg.enable_vision = false,
            "--loop-guard" => cfg.loop_guard = true,
            "--no-loop-guard" => cfg.loop_guard = false,
            "--allowed-media-dir" => {
                cfg.allowed_media_dir = Some(next_val(&mut i, "--allowed-media-dir")?)
            }
            "--model" => {
                cfg.model = next_val(&mut i, "--model")?;
                model_explicit = true;
            }
            "--turn-log" => cfg.log_turns = true,
            "--no-turn-log" | "--quiet" => cfg.log_turns = false,
            "--log-file" => {
                let val = next_val(&mut i, "--log-file")?;
                let trimmed = val.trim();
                if trimmed.is_empty() || trimmed == "0" || trimmed.eq_ignore_ascii_case("none") {
                    cfg.log_file = None;
                } else {
                    cfg.log_file = Some(trimmed.to_string());
                }
            }
            "--no-log-file" => cfg.log_file = None,
            "--bench-tokenizer" => cfg.bench_tokenizer = true,
            "--dump-chat-tokens" => cfg.dump_chat_tokens = true,
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }
    if cfg.uncensored {
        if !weights_explicit {
            cfg.weights = default_uncensored_weights(weights_default);
        }
        if !model_explicit {
            cfg.model = "qwen4-35b-a3b-uncensored".to_string();
        }
    }
    if !tokenizer_explicit {
        cfg.tokenizer = default_tokenizer_dir(&cfg.weights, cfg.uncensored);
    }
    if cfg.max_context <= 0 {
        return Err(format!(
            "--max-context must be > 0, got {}",
            cfg.max_context
        ));
    }
    if !(1..=QW_MAX_BATCH).contains(&cfg.max_batch) {
        return Err(format!(
            "--max-batch must be in 1..={QW_MAX_BATCH}, got {}",
            cfg.max_batch
        ));
    }
    if cfg.kv_dtype != "bf16" && cfg.kv_dtype != "int8" {
        return Err(format!("invalid --kv-dtype: {}", cfg.kv_dtype));
    }
    if !(1..=3).contains(&cfg.mtp_draft_steps) {
        return Err("--mtp-draft-steps must be 1, 2, or 3".to_string());
    }
    if !cfg.mtp_adaptive.is_finite() || cfg.mtp_adaptive < 0.0 || cfg.mtp_adaptive >= 1.0 {
        return Err(format!(
            "--mtp-adaptive must be finite in [0.0, 1.0), got {}",
            cfg.mtp_adaptive
        ));
    }
    Ok(cfg)
}

#[allow(clippy::too_many_arguments)]
pub fn format_startup_banner(
    cfg: &CliArgs,
    eng: &QwenEngine,
    kv_code: c_int,
    mi: &MemInfo,
    catalog: &[ModelSpec],
    eff_max_batch: usize,
    total_s: f64,
    tok_ms: f64,
    addr: SocketAddr,
) -> String {
    let kv_base = if kv_code == QW_KV_INT8 {
        "int8"
    } else {
        "bf16"
    };
    let (_, slot_budget_bytes) = eng.slot_ram_info();
    let kv_str = format!(
        "{kv_base}(slots={},ram={}MiB)",
        eng.slot_count(),
        slot_budget_bytes / (1024 * 1024)
    );
    let eff_pl = cfg.prompt_lookup.unwrap_or_else(|| {
        env::var("QWEN_PROMPT_LOOKUP")
            .ok()
            .and_then(|s| s.parse::<i32>().ok())
            .map(|v| v != 0)
            .unwrap_or(true)
    });
    let eff_sl = cfg.mtp_shortlist.unwrap_or_else(|| {
        env::var("QWEN_MTP_SHORTLIST")
            .ok()
            .and_then(|s| s.parse::<i32>().ok())
            .unwrap_or(65_536)
    });
    let mtp_str = if cfg.use_mtp {
        let pl_tag = if eff_pl { "pl=on" } else { "pl=off" };
        if cfg.mtp_adaptive > 0.0 && cfg.mtp_draft_steps > 1 {
            format!(
                "mtp=on(D={},adapt={:.2},sl={},{})",
                cfg.mtp_draft_steps, cfg.mtp_adaptive, eff_sl, pl_tag
            )
        } else {
            format!(
                "mtp=on(D={},sl={},{})",
                cfg.mtp_draft_steps, eff_sl, pl_tag
            )
        }
    } else {
        "mtp=off".to_string()
    };
    let vis_str = if cfg.enable_vision {
        "vision=on"
    } else {
        "vision=off"
    };
    let lg_str = if cfg.loop_guard {
        "loop_guard=on"
    } else {
        "loop_guard=off"
    };
    let log_str = if cfg.log_turns { "log=on" } else { "log=off" };
    let log_file_str = match cfg.log_file.as_deref() {
        Some(p) => format!("log_file={p}"),
        None => "log_file=off".to_string(),
    };
    let catalog_names: Vec<&str> = catalog.iter().map(|m| m.id.as_str()).collect();
    format!(
        "[server-rs] loaded in {:.2}s (tok {:.1}ms) | model={} (catalog=[{}]) | max_context={} | max_batch={} | kv={} | {} | {} | {} | {} | {} | VRAM {:.2}/{:.2} GiB | VmRSS {:.2} GiB | listening on http://{}",
        total_s,
        tok_ms,
        cfg.model,
        catalog_names.join(", "),
        cfg.max_context,
        eff_max_batch,
        kv_str,
        mtp_str,
        vis_str,
        lg_str,
        log_str,
        log_file_str,
        mi.vram_used_bytes as f64 / 1073741824.0,
        mi.vram_total_bytes as f64 / 1073741824.0,
        mi.host_rss_bytes as f64 / 1073741824.0,
        addr
    )
}

pub fn run_tokenizer_cli_tool(cfg: &CliArgs, t0: Instant) {
    let tok = match Qwen4Tokenizer::load(&cfg.tokenizer) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("[server-rs] failed to load tokenizer: {e}");
            std::process::exit(1);
        }
    };
    let tok_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if cfg.bench_tokenizer {
        let rss_mib = read_host_rss_bytes() as f64 / (1024.0 * 1024.0);
        println!(
            "Rust tokenizer load: {:.1} ms | vocab={} | Rust+Tok VmRSS: {:.1} MiB",
            tok_ms,
            tok.vocab_size(),
            rss_mib
        );
        return;
    }

    let mut stdin_buf = String::new();
    std::io::stdin().read_to_string(&mut stdin_buf).unwrap();
    let body: Value = serde_json::from_str(&stdin_buf).expect("invalid JSON on stdin");
    let parsed = prepare_chat_input(&tok, body, true, cfg.allowed_media_dir.as_deref())
        .expect("prepare_chat_input failed");
    println!("{}", serde_json::to_string(&parsed.prompt_tokens).unwrap());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cli_uncensored_flag_defaults_and_overrides() {
        let parse = |args: &[&str], env_unc: bool| -> CliArgs {
            let owned: Vec<String> = args.iter().map(|s| (*s).to_string()).collect();
            parse_cli_from(
                &owned,
                "/repo/weights",
                2,
                0.85,
                true,
                4,
                0,
                env_unc,
                Some(DEFAULT_LOG_FILE.to_string()),
            )
            .unwrap()
        };

        let base = parse(&[], false);
        assert!(!base.uncensored);
        assert_eq!(base.weights, "/repo/weights");
        assert_eq!(base.model, "qwen4-35b-a3b");

        let unc = parse(&["--uncensored"], false);
        assert!(unc.uncensored);
        assert_eq!(unc.weights, "/repo/weights/uncensored");
        assert_eq!(unc.model, "qwen4-35b-a3b-uncensored");

        let custom = parse(
            &["--uncensored", "--weights", "/custom/w", "--model", "npc-v1"],
            false,
        );
        assert!(custom.uncensored);
        assert_eq!(custom.weights, "/custom/w");
        assert_eq!(custom.model, "npc-v1");

        let env_on = parse(&[], true);
        assert!(env_on.uncensored);
        assert_eq!(env_on.weights, "/repo/weights/uncensored");
        assert_eq!(env_on.model, "qwen4-35b-a3b-uncensored");

        let env_overridden = parse(&["--no-uncensored"], true);
        assert!(!env_overridden.uncensored);
        assert_eq!(env_overridden.weights, "/repo/weights");
        assert_eq!(env_overridden.model, "qwen4-35b-a3b");
    }

    #[test]
    fn test_cli_log_file_defaults_env_and_overrides() {
        let parse = |args: &[&str], env_val: Option<&str>| -> Result<CliArgs, String> {
            let owned: Vec<String> = args.iter().map(|s| (*s).to_string()).collect();
            parse_cli_from(
                &owned,
                "/repo/weights",
                2,
                0.85,
                true,
                4,
                0,
                false,
                parse_env_log_file(env_val),
            )
        };

        // Default when env unset.
        let def = parse(&[], None).unwrap();
        assert_eq!(def.log_file.as_deref(), Some("logs/qwen-server.log"));
        assert!(def.log_turns);

        // --quiet disables stderr turn log while keeping local log_file enabled.
        let quiet = parse(&["--quiet"], None).unwrap();
        assert!(!quiet.log_turns);
        assert_eq!(quiet.log_file.as_deref(), Some("logs/qwen-server.log"));

        // --no-log-file disables local log_file while keeping stderr turn log enabled.
        let nlf = parse(&["--no-log-file"], None).unwrap();
        assert!(nlf.log_turns);
        assert_eq!(nlf.log_file, None);

        // --log-file overrides path.
        let custom = parse(&["--log-file", "/tmp/my-qwen.log"], None).unwrap();
        assert_eq!(custom.log_file.as_deref(), Some("/tmp/my-qwen.log"));

        // Env overrides: disabled values ("", "0", "none", "NONE") and custom path.
        assert_eq!(parse(&[], Some("")).unwrap().log_file, None);
        assert_eq!(parse(&[], Some("0")).unwrap().log_file, None);
        assert_eq!(parse(&[], Some("none")).unwrap().log_file, None);
        assert_eq!(parse(&[], Some("NONE")).unwrap().log_file, None);
        assert_eq!(
            parse(&[], Some("/var/log/qwen.log"))
                .unwrap()
                .log_file
                .as_deref(),
            Some("/var/log/qwen.log")
        );

        // CLI flags override env.
        assert_eq!(
            parse(&["--log-file", "/tmp/override.log"], Some("none"))
                .unwrap()
                .log_file
                .as_deref(),
            Some("/tmp/override.log")
        );
        assert_eq!(
            parse(&["--no-log-file"], Some("/var/log/qwen.log"))
                .unwrap()
                .log_file,
            None
        );
        assert_eq!(parse(&["--log-file", "none"], None).unwrap().log_file, None);
        assert!(parse(&["--log-file"], None).is_err());

        // --no-turn-log also leaves file logging enabled, and CLI_HELP documents both flags.
        let ntl = parse(&["--no-turn-log"], None).unwrap();
        assert!(!ntl.log_turns);
        assert_eq!(ntl.log_file.as_deref(), Some("logs/qwen-server.log"));
        assert!(CLI_HELP.contains("--log-file logs/qwen-server.log"));
        assert!(CLI_HELP.contains("--log-file PATH|--no-log-file"));
    }
}
