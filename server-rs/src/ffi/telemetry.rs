use std::ffi::c_int;
use std::sync::atomic::{AtomicU64, Ordering};

use super::raw::{
    cudaMemGetInfo, qw_get_spec_stats, qw_mem_info, qw_radix_clear, qw_radix_stats, QwSpecStats,
    QW_MAX_SLOTS,
};
use super::types::RadixStats;
use super::QwenEngine;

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
