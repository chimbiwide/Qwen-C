use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::time::Instant;

use super::{reject_job_early, AppState, SchedJob};
use crate::config::EngineOpenConfig;
use crate::ffi::{QwenEngine, QW_MAX_BATCH};

pub(super) enum SwapOutcome {
    Proceed(usize),
    RetryIdle,
    Fatal,
}

pub(super) fn open_engine_for_spec(
    weights_dir: &str,
    cfg: &EngineOpenConfig,
) -> Result<QwenEngine, String> {
    cfg.open_engine(weights_dir)
}

/// Checks if the head waiting job targets a different model in the discovered catalog.
/// Because this is only called from `SchedMode::Idle`, all prior in-flight requests have
/// already drained; drops the active engine to free GPU VRAM before reopening the target model.
pub(super) fn maybe_hot_swap(
    eng_opt: &mut Option<QwenEngine>,
    waiting: &mut VecDeque<SchedJob>,
    state: &AppState,
    max_batch_eff: &mut usize,
) -> SwapOutcome {
    let cur_idx = state.active_model_idx.load(Ordering::Acquire);
    let Some(target_idx) = waiting.front().and_then(|j| j.target_model_idx) else {
        return SwapOutcome::Proceed(cur_idx);
    };
    if target_idx == cur_idx || target_idx >= state.models.len() {
        return SwapOutcome::Proceed(cur_idx);
    }

    let from_name = state.models[cur_idx].id.clone();
    let to_spec = state.models[target_idx].clone();
    let t_swap = Instant::now();
    eprintln!(
        "[server-rs] hot-swapping model {from_name} -> {} ({})...",
        to_spec.id, to_spec.weights_dir
    );
    // Drop old engine FIRST to release all GPU VRAM before loading target model.
    drop(eng_opt.take());
    match open_engine_for_spec(&to_spec.weights_dir, &state.engine_cfg) {
        Ok(new_eng) => {
            state.active_model_idx.store(target_idx, Ordering::Release);
            *max_batch_eff = state
                .max_batch
                .min(new_eng.batch_max())
                .clamp(1, QW_MAX_BATCH);
            state
                .telemetry
                .max_batch_size
                .store(*max_batch_eff as u64, Ordering::Relaxed);
            state
                .mem_snap
                .update_from_engine(&new_eng, &state.telemetry);
            let swap_s = t_swap.elapsed().as_secs_f64();
            state
                .file_log
                .log_swap(&from_name, &to_spec.id, swap_s * 1000.0, true, None);
            eprintln!(
                "[server-rs] hot-swapped {from_name} -> {} in {:.2}s",
                to_spec.id, swap_s
            );
            *eng_opt = Some(new_eng);
            SwapOutcome::Proceed(target_idx)
        }
        Err(e) => {
            let swap_ms = t_swap.elapsed().as_secs_f64() * 1000.0;
            state
                .file_log
                .log_swap(&from_name, &to_spec.id, swap_ms, false, Some(&e));
            let msg = format!("Failed to hot-swap to {}: {e}", to_spec.id);
            eprintln!("[server-rs] {msg}; restoring {from_name}");
            while waiting.front().and_then(|j| j.target_model_idx) == Some(target_idx) {
                if let Some(bad_job) = waiting.pop_front() {
                    reject_job_early(bad_job, state, Some(msg.clone()));
                }
            }
            let prev_dir = &state.models[cur_idx].weights_dir;
            match open_engine_for_spec(prev_dir, &state.engine_cfg) {
                Ok(prev_eng) => {
                    state
                        .mem_snap
                        .update_from_engine(&prev_eng, &state.telemetry);
                    *eng_opt = Some(prev_eng);
                    SwapOutcome::RetryIdle
                }
                Err(e2) => {
                    let restore_err = format!("restore failed: {e2}");
                    state.file_log.log_swap(
                        &to_spec.id,
                        &from_name,
                        t_swap.elapsed().as_secs_f64() * 1000.0,
                        false,
                        Some(&restore_err),
                    );
                    eprintln!("[server-rs] FATAL: failed to restore {from_name}: {e2}");
                    SwapOutcome::Fatal
                }
            }
        }
    }
}
