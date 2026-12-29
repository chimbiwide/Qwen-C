use std::ffi::c_int;
use std::sync::atomic::{AtomicU64, Ordering};

use super::raw::{
    cudaMemGetInfo, qw_get_spec_stats, qw_mem_info, qw_radix_clear, qw_radix_stats, QwSpecStats,
    QW_MAX_SLOTS,
};
use super::types::RadixStats;
use super::QwenEngine;
use crate::scheduler::CumulativeTokens;

#[derive(Debug, Default)]
pub struct EngineTelemetry {
    pub pos: AtomicU64,
    pub n_snapshots: AtomicU64,
    pub n_slots: AtomicU64,
    pub active_slot: AtomicU64,
    pub slot_pos: [AtomicU64; QW_MAX_SLOTS],
    pub slot_switches: AtomicU64,
    pub slot_ram_used_bytes: AtomicU64,
    pub slot_ram_budget_bytes: AtomicU64,
    pub active_batch_size: AtomicU64,
    pub max_batch_size: AtomicU64,
    pub queued_requests: AtomicU64,
    pub batch_steps: AtomicU64,
    pub batch_tokens: AtomicU64,
    pub last_prefix_reused: AtomicU64,
    pub last_prefilled: AtomicU64,
    pub mtp_drafted: AtomicU64,
    pub mtp_accepted: AtomicU64,
    pub mtp_steps: AtomicU64,
    pub lookup_drafted: AtomicU64,
    pub lookup_accepted: AtomicU64,
    pub lookup_full_hits: AtomicU64,
    pub lookup_ext_hits: AtomicU64,
    pub radix_nodes: AtomicU64,
    pub radix_cached_blocks: AtomicU64,
    pub radix_shared_blocks: AtomicU64,
    pub radix_hits: AtomicU64,
    pub radix_hit_tokens: AtomicU64,
    pub total_turns: AtomicU64,
    pub total_prompt_tokens: AtomicU64,
    pub total_cached_tokens: AtomicU64,
    pub total_prefilled_tokens: AtomicU64,
    pub total_thinking_tokens: AtomicU64,
    pub total_completion_tokens: AtomicU64,
    pub total_tokens: AtomicU64,
}

impl EngineTelemetry {
    pub fn store_spec_stats(&self, s: &QwSpecStats) {
        self.mtp_steps.store(s.spec_steps, Ordering::Relaxed);
        self.mtp_drafted.store(s.mtp_drafted, Ordering::Relaxed);
        self.mtp_accepted.store(s.mtp_accepted, Ordering::Relaxed);
        self.lookup_drafted.store(s.lookup_drafted, Ordering::Relaxed);
        self.lookup_accepted.store(s.lookup_accepted, Ordering::Relaxed);
        self.lookup_full_hits.store(s.lookup_full_hits, Ordering::Relaxed);
        self.lookup_ext_hits.store(s.lookup_ext_hits, Ordering::Relaxed);
    }

    pub fn store_radix_stats(&self, r: &RadixStats) {
        self.radix_nodes
            .store(r.nodes.max(0) as u64, Ordering::Relaxed);
        self.radix_cached_blocks
            .store(r.cached_blocks.max(0) as u64, Ordering::Relaxed);
        self.radix_shared_blocks
            .store(r.shared_blocks.max(0) as u64, Ordering::Relaxed);
        self.radix_hits.store(r.hits, Ordering::Relaxed);
        self.radix_hit_tokens.store(r.hit_tokens, Ordering::Relaxed);
    }

    /// Atomically increments server-wide cumulative turn/token counters and returns
    /// the post-increment cumulative snapshot.
    pub fn record_turn_tokens(
        &self,
        prompt_tokens: u64,
        cached_tokens: u64,
        prefilled_tokens: u64,
        thinking_tokens: u64,
        completion_tokens: u64,
    ) -> CumulativeTokens {
        let turn_total = prompt_tokens.saturating_add(completion_tokens);
        let total_turns = self.total_turns.fetch_add(1, Ordering::Relaxed) + 1;
        let total_prompt_tokens = self
            .total_prompt_tokens
            .fetch_add(prompt_tokens, Ordering::Relaxed)
            + prompt_tokens;
        let total_cached_tokens = self
            .total_cached_tokens
            .fetch_add(cached_tokens, Ordering::Relaxed)
            + cached_tokens;
        let total_prefilled_tokens = self
            .total_prefilled_tokens
            .fetch_add(prefilled_tokens, Ordering::Relaxed)
            + prefilled_tokens;
        let total_thinking_tokens = self
            .total_thinking_tokens
            .fetch_add(thinking_tokens, Ordering::Relaxed)
            + thinking_tokens;
        let total_completion_tokens = self
            .total_completion_tokens
            .fetch_add(completion_tokens, Ordering::Relaxed)
            + completion_tokens;
        let total_tokens = self
            .total_tokens
            .fetch_add(turn_total, Ordering::Relaxed)
            + turn_total;
        CumulativeTokens {
            total_turns,
            total_prompt_tokens,
            total_cached_tokens,
            total_prefilled_tokens,
            total_thinking_tokens,
            total_completion_tokens,
            total_tokens,
        }
    }

    /// Lock-free snapshot of server-wide cumulative turn and token counters.
    pub fn cumulative_tokens(&self) -> CumulativeTokens {
        CumulativeTokens {
            total_turns: self.total_turns.load(Ordering::Relaxed),
            total_prompt_tokens: self.total_prompt_tokens.load(Ordering::Relaxed),
            total_cached_tokens: self.total_cached_tokens.load(Ordering::Relaxed),
            total_prefilled_tokens: self.total_prefilled_tokens.load(Ordering::Relaxed),
            total_thinking_tokens: self.total_thinking_tokens.load(Ordering::Relaxed),
            total_completion_tokens: self.total_completion_tokens.load(Ordering::Relaxed),
            total_tokens: self.total_tokens.load(Ordering::Relaxed),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_mem_info(
    vram_used_bytes: usize,
    vram_total_bytes: usize,
    host_rss_bytes: usize,
    pos: i32,
    max_context: i32,
    n_snapshots: i32,
    use_mtp: bool,
    mtp_draft_steps: i32,
    vision_enabled: bool,
    tel: &EngineTelemetry,
) -> MemInfo {
    let md = tel.mtp_drafted.load(Ordering::Relaxed);
    let ma = tel.mtp_accepted.load(Ordering::Relaxed);
    let ld = tel.lookup_drafted.load(Ordering::Relaxed);
    let la = tel.lookup_accepted.load(Ordering::Relaxed);
    let sd = md + ld;
    let sa = ma + la;
    let n_slots = (tel.n_slots.load(Ordering::Relaxed) as usize).clamp(1, QW_MAX_SLOTS);
    let active_slot = tel.active_slot.load(Ordering::Relaxed) as i32;
    let mut slot_pos = Vec::with_capacity(n_slots);
    for s in 0..n_slots {
        slot_pos.push(tel.slot_pos[s].load(Ordering::Relaxed) as i32);
    }
    let cum = tel.cumulative_tokens();
    MemInfo {
        vram_used_bytes,
        vram_total_bytes,
        host_rss_bytes,
        pos,
        max_context,
        n_snapshots,
        n_slots: n_slots as i32,
        active_slot,
        slot_pos,
        slot_switches: tel.slot_switches.load(Ordering::Relaxed),
        slot_ram_used_bytes: tel.slot_ram_used_bytes.load(Ordering::Relaxed) as usize,
        slot_ram_budget_bytes: tel.slot_ram_budget_bytes.load(Ordering::Relaxed) as usize,
        active_batch_size: tel.active_batch_size.load(Ordering::Relaxed) as usize,
        max_batch_size: tel.max_batch_size.load(Ordering::Relaxed) as usize,
        queued_requests: tel.queued_requests.load(Ordering::Relaxed) as usize,
        batch_steps: tel.batch_steps.load(Ordering::Relaxed),
        batch_tokens: tel.batch_tokens.load(Ordering::Relaxed),
        last_prefix_reused: tel.last_prefix_reused.load(Ordering::Relaxed),
        last_prefilled: tel.last_prefilled.load(Ordering::Relaxed),
        mtp_enabled: use_mtp,
        mtp_draft_steps: if use_mtp { mtp_draft_steps } else { 0 },
        mtp_drafted: md,
        mtp_accepted: ma,
        mtp_steps: tel.mtp_steps.load(Ordering::Relaxed),
        mtp_accept_rate: if md > 0 { ma as f64 / md as f64 } else { 0.0 },
        lookup_drafted: ld,
        lookup_accepted: la,
        lookup_full_hits: tel.lookup_full_hits.load(Ordering::Relaxed),
        lookup_ext_hits: tel.lookup_ext_hits.load(Ordering::Relaxed),
        lookup_accept_rate: if ld > 0 { la as f64 / ld as f64 } else { 0.0 },
        spec_drafted: sd,
        spec_accepted: sa,
        spec_accept_rate: if sd > 0 { sa as f64 / sd as f64 } else { 0.0 },
        vision_enabled,
        radix_nodes: tel.radix_nodes.load(Ordering::Relaxed) as i32,
        radix_cached_blocks: tel.radix_cached_blocks.load(Ordering::Relaxed) as i32,
        radix_shared_blocks: tel.radix_shared_blocks.load(Ordering::Relaxed) as i32,
        radix_hits: tel.radix_hits.load(Ordering::Relaxed),
        radix_hit_tokens: tel.radix_hit_tokens.load(Ordering::Relaxed),
        total_turns: cum.total_turns,
        total_prompt_tokens: cum.total_prompt_tokens,
        total_cached_tokens: cum.total_cached_tokens,
        total_prefilled_tokens: cum.total_prefilled_tokens,
        total_thinking_tokens: cum.total_thinking_tokens,
        total_completion_tokens: cum.total_completion_tokens,
        total_tokens: cum.total_tokens,
    }
}

pub fn read_host_rss_bytes() -> usize {
    if let Ok(s) = std::fs::read_to_string("/proc/self/status") {
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                if let Some(kb_str) = rest.split_whitespace().next() {
                    if let Ok(kb) = kb_str.parse::<usize>() {
                        return kb.saturating_mul(1024);
                    }
                }
            }
        }
    }
    0
}

pub fn live_mem_info(
    max_context: i32,
    use_mtp: bool,
    mtp_draft_steps: i32,
    vision_enabled: bool,
    tel: &EngineTelemetry,
) -> MemInfo {
    let mut free = 0usize;
    let mut total = 0usize;
    let rc = unsafe { cudaMemGetInfo(&mut free, &mut total) };
    let used = if rc == 0 && total >= free { total - free } else { 0 };
    let rss = read_host_rss_bytes();
    build_mem_info(
        used,
        total,
        rss,
        tel.pos.load(Ordering::Relaxed) as i32,
        max_context,
        tel.n_snapshots.load(Ordering::Relaxed) as i32,
        use_mtp,
        mtp_draft_steps,
        vision_enabled,
        tel,
    )
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct MemInfo {
    pub vram_used_bytes: usize,
    pub vram_total_bytes: usize,
    pub host_rss_bytes: usize,
    pub pos: i32,
    pub max_context: i32,
    pub n_snapshots: i32,
    pub n_slots: i32,
    pub active_slot: i32,
    pub slot_pos: Vec<i32>,
    pub slot_switches: u64,
    pub slot_ram_used_bytes: usize,
    pub slot_ram_budget_bytes: usize,
    pub active_batch_size: usize,
    pub max_batch_size: usize,
    pub queued_requests: usize,
    pub batch_steps: u64,
    pub batch_tokens: u64,
    pub last_prefix_reused: u64,
    pub last_prefilled: u64,
    pub mtp_enabled: bool,
    pub mtp_draft_steps: i32,
    pub mtp_drafted: u64,
    pub mtp_accepted: u64,
    pub mtp_steps: u64,
    pub mtp_accept_rate: f64,
    pub lookup_drafted: u64,
    pub lookup_accepted: u64,
    pub lookup_full_hits: u64,
    pub lookup_ext_hits: u64,
    pub lookup_accept_rate: f64,
    pub spec_drafted: u64,
    pub spec_accepted: u64,
    pub spec_accept_rate: f64,
    pub vision_enabled: bool,
    pub radix_nodes: i32,
    pub radix_cached_blocks: i32,
    pub radix_shared_blocks: i32,
    pub radix_hits: u64,
    pub radix_hit_tokens: u64,
    pub total_turns: u64,
    pub total_prompt_tokens: u64,
    pub total_cached_tokens: u64,
    pub total_prefilled_tokens: u64,
    pub total_thinking_tokens: u64,
    pub total_completion_tokens: u64,
    pub total_tokens: u64,
}

impl QwenEngine {
    pub fn radix_stats(&self) -> RadixStats {
        let mut nodes: c_int = 0;
        let mut cached_blocks: c_int = 0;
        let mut shared_blocks: c_int = 0;
        let mut hits: u64 = 0;
        let mut hit_tokens: u64 = 0;
        let rc = unsafe {
            qw_radix_stats(
                self.ptr,
                &mut nodes,
                &mut cached_blocks,
                &mut shared_blocks,
                &mut hits,
                &mut hit_tokens,
            )
        };
        if rc == 0 {
            RadixStats {
                nodes,
                cached_blocks,
                shared_blocks,
                hits,
                hit_tokens,
            }
        } else {
            RadixStats::default()
        }
    }

    pub fn radix_clear(&mut self) -> Result<(), String> {
        let rc = unsafe { qw_radix_clear(self.ptr) };
        if rc != 0 {
            return Err("qw_radix_clear failed".to_string());
        }
        Ok(())
    }

    #[inline]
    pub fn spec_stats(&self) -> QwSpecStats {
        let mut out = QwSpecStats::default();
        let rc = unsafe { qw_get_spec_stats(self.ptr, &mut out) };
        if rc == 0 {
            out
        } else {
            QwSpecStats::default()
        }
    }

    pub fn mem_info(&self, tel: &EngineTelemetry) -> Result<MemInfo, String> {
        let mut vu = 0usize;
        let mut vt = 0usize;
        let mut rss = 0usize;
        let mut snaps: c_int = 0;
        let rc = unsafe { qw_mem_info(self.ptr, &mut vu, &mut vt, &mut rss, &mut snaps) };
        if rc != 0 {
            return Err("qw_mem_info failed".to_string());
        }
        tel.store_spec_stats(&self.spec_stats());
        self.sync_slot_telemetry(tel);
        Ok(build_mem_info(
            vu,
            vt,
            rss,
            self.pos(),
            self.max_context,
            snaps,
            self.use_mtp,
            self.mtp_draft_steps,
            self.vision_enabled,
            tel,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn test_cumulative_token_accounting_and_mem_info_json() {
        let tel = EngineTelemetry::default();
        assert_eq!(tel.cumulative_tokens(), CumulativeTokens::default());

        let s1 = tel.record_turn_tokens(1000, 800, 200, 50, 120);
        assert_eq!(
            s1,
            CumulativeTokens {
                total_turns: 1,
                total_prompt_tokens: 1000,
                total_cached_tokens: 800,
                total_prefilled_tokens: 200,
                total_thinking_tokens: 50,
                total_completion_tokens: 120,
                total_tokens: 1120,
            }
        );

        let s2 = tel.record_turn_tokens(500, 500, 0, 10, 40);
        assert_eq!(
            s2,
            CumulativeTokens {
                total_turns: 2,
                total_prompt_tokens: 1500,
                total_cached_tokens: 1300,
                total_prefilled_tokens: 200,
                total_thinking_tokens: 60,
                total_completion_tokens: 160,
                total_tokens: 1660,
            }
        );

        // Early abort/error turn increments total_turns without fabricating tokens.
        let s3 = tel.record_turn_tokens(0, 0, 0, 0, 0);
        assert_eq!(s3.total_turns, 3);
        assert_eq!(s3.total_tokens, 1660);
        assert_eq!(tel.cumulative_tokens(), s3);

        let mi = build_mem_info(1024, 4096, 2048, 64, 1_048_576, 2, true, 2, true, &tel);
        let val = serde_json::to_value(&mi).unwrap();
        assert_eq!(val["total_turns"], 3);
        assert_eq!(val["total_prompt_tokens"], 1500);
        assert_eq!(val["total_cached_tokens"], 1300);
        assert_eq!(val["total_prefilled_tokens"], 200);
        assert_eq!(val["total_thinking_tokens"], 60);
        assert_eq!(val["total_completion_tokens"], 160);
        assert_eq!(val["total_tokens"], 1660);
    }

    #[test]
    fn test_cumulative_token_accounting_concurrent_threads() {
        let tel = Arc::new(EngineTelemetry::default());
        let mut handles = Vec::new();
        for _ in 0..8 {
            let t = tel.clone();
            handles.push(std::thread::spawn(move || {
                for _ in 0..100 {
                    let _ = t.record_turn_tokens(100, 75, 25, 10, 20);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(
            tel.cumulative_tokens(),
            CumulativeTokens {
                total_turns: 800,
                total_prompt_tokens: 80_000,
                total_cached_tokens: 60_000,
                total_prefilled_tokens: 20_000,
                total_thinking_tokens: 8_000,
                total_completion_tokens: 16_000,
                total_tokens: 96_000,
            }
        );
    }
}
