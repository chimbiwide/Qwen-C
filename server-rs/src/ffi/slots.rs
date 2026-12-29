use std::ffi::c_int;
use std::sync::atomic::Ordering;

use super::raw::{
    qw_slot_active, qw_slot_clear, qw_slot_count, qw_slot_info, qw_slot_pos, qw_slot_prefix_match,
    qw_slot_ram_info, qw_slot_snapshot_pos_le, QW_MAX_SLOTS,
};
use super::telemetry::EngineTelemetry;
use super::types::{CachedImageSpan, PreppedImage, SlotDetail};
use super::QwenEngine;

/// Minimum LCP (beyond the ~15-token synthetic effort header) to count as a true session hit.
const MIN_SESSION_HIT_TOKENS: usize = 24;

/// Minimum extra prefix tokens a GPU Radix entry must provide over the best parked slot for
/// `SchedMode::Idle` single requests to warm-start from the GPU Radix Cache.
pub(crate) const B1_RADIX_MIN_ADVANTAGE: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PrefixLoadSource {
    Radix(usize),
    Slot(usize),
    Fresh,
}

/// Pure-CPU prefix-source decision for `batch_choose_slot_and_load`: prefers zero-copy GPU Radix
/// whenever `is_text_only && radix_avail > 0 && radix_avail >= slot_lcp` (including ties), avoiding
/// redundant Radix restore + free + host-slot reload when a parked slot is strictly deeper.
#[inline]
pub(crate) fn choose_prefix_load_source(
    is_text_only: bool,
    radix_avail: usize,
    slot_lcp: usize,
) -> PrefixLoadSource {
    if is_text_only && radix_avail > 0 && radix_avail >= slot_lcp {
        PrefixLoadSource::Radix(radix_avail)
    } else if slot_lcp > 0 {
        PrefixLoadSource::Slot(slot_lcp)
    } else {
        PrefixLoadSource::Fresh
    }
}

/// Returns `true` when an idle `B=1` text-only request should warm-start from the GPU Radix Cache:
/// - When `best_slot_is_live` (the best matching slot is already live on GPU in `B=1` buffers with
///   zero restore cost), require Radix to beat `best_slot_lcp` by `>= B1_RADIX_MIN_ADVANTAGE` (64).
/// - When `!best_slot_is_live` (all candidate slots are parked in host RAM or empty), prefer
///   zero-copy GPU Radix whenever `radix_avail >= MIN_SESSION_HIT_TOKENS` (24) and
///   `radix_avail >= best_slot_lcp` (including ties), avoiding a redundant PCIe `qw_slot_switch`.
#[inline]
pub(crate) fn should_use_b1_radix_prefix(
    is_text_only: bool,
    batch_supported: bool,
    best_slot_is_live: bool,
    radix_avail: usize,
    best_slot_lcp: usize,
) -> bool {
    if !is_text_only || !batch_supported {
        return false;
    }
    if best_slot_is_live {
        radix_avail.saturating_sub(best_slot_lcp) >= B1_RADIX_MIN_ADVANTAGE
    } else {
        radix_avail >= MIN_SESSION_HIT_TOKENS && radix_avail >= best_slot_lcp
    }
}

/// Returns `true` when `preferred_slot` holds a parked host-RAM snapshot (`occupied && !is_active`)
/// that must be cleared via `qw_slot_clear` before `qw_batch_release_to_b1_fast` so C's
/// `qw_eng_ensure_active_slot_unoccupied` neither duplicates stale state nor evicts a protected slot.
/// Never returns `true` when `slot_is_live_active` (where `qw_slot_clear` would call `qw_engine_reset`).
#[inline]
pub(crate) fn should_clear_parked_slot_before_b1_release(
    slot_occupied: bool,
    slot_is_live_active: bool,
) -> bool {
    slot_occupied && !slot_is_live_active
}

#[derive(Debug, Clone, Copy)]
pub struct SlotCandidate {
    pub pos: usize,
    pub lcp: usize,
    pub stamp: u64,
}

/// Selects the optimal unpinned prefix-cache slot in `[0..candidates.len())` (up to N=8 slots):
/// - Tier 2 (Session Prefix Hit: `lcp > 24 && 4 * lcp > pos`): maximizes `lcp` (tie-breaking to `active_slot`, then MRU).
/// - Tier 1 (Empty Slot: `pos == 0`): preserves populated sessions instead of evicting them for mere boilerplate LCP.
/// - Tier 0 (Eviction when all unpinned slots are populated and divergent): protects any `>= 4x` larger (`>= 4096`-tok)
///   main session(s) relative to smaller unpinned slots against subagent churn; otherwise evicts LRU (`min stamp`).
pub fn choose_best_slot_ex(
    candidates: &[SlotCandidate],
    active_slot: usize,
    pinned: &[bool],
) -> Option<usize> {
    if candidates.is_empty() {
        return None;
    }
    let is_pinned = |idx: usize| pinned.get(idx).copied().unwrap_or(false);

    // Tier 2: look for a genuine session continuation/rollback match among unpinned slots.
    let mut best_hit: Option<(usize, usize, bool, u64)> = None;
    for (idx, c) in candidates.iter().enumerate() {
        if is_pinned(idx) {
            continue;
        }
        if c.lcp > MIN_SESSION_HIT_TOKENS && c.lcp.saturating_mul(4) > c.pos {
            let is_active = idx == active_slot;
            let rank = (c.lcp, is_active, c.stamp);
            match best_hit {
                None => best_hit = Some((idx, rank.0, rank.1, rank.2)),
                Some((_, b_lcp, b_act, b_stamp)) => {
                    if rank > (b_lcp, b_act, b_stamp) {
                        best_hit = Some((idx, rank.0, rank.1, rank.2));
                    }
                }
            }
        }
    }
    if let Some((idx, ..)) = best_hit {
        return Some(idx);
    }

    // Tier 1: prefer an empty unpinned slot (zero cached tokens destroyed; tie-break to active_slot).
    if active_slot < candidates.len() && !is_pinned(active_slot) && candidates[active_slot].pos == 0
    {
        return Some(active_slot);
    }
    for (idx, c) in candidates.iter().enumerate() {
        if !is_pinned(idx) && c.pos == 0 {
            return Some(idx);
        }
    }

    // Tier 0: all unpinned slots hold divergent sessions.
    // Find minimum pos among unpinned slots; protect any >= 4096-tok slot that is >= 4x larger than min_pos
    // if at least one smaller evictable slot exists.
    let min_pos = candidates
        .iter()
        .enumerate()
        .filter(|&(idx, _)| !is_pinned(idx))
        .map(|(_, c)| c.pos)
        .min()?;

    let is_protected = |c: &SlotCandidate| c.pos >= 4096 && c.pos >= min_pos.saturating_mul(4);
    let has_unprotected = candidates
        .iter()
        .enumerate()
        .any(|(idx, c)| !is_pinned(idx) && !is_protected(c));

    candidates
        .iter()
        .enumerate()
        .filter(|&(idx, c)| !is_pinned(idx) && (!has_unprotected || !is_protected(c)))
        .min_by_key(|&(idx, c)| (c.stamp, idx == active_slot))
        .map(|(idx, _)| idx)
}

#[cfg(test)]
pub fn choose_best_slot(candidates: &[SlotCandidate], active_slot: usize) -> usize {
    choose_best_slot_ex(candidates, active_slot, &[]).unwrap_or(0)
}

/// Clamps raw token LCP against multimodal image-hash spans and restorable snapshot boundaries.
pub fn clamp_slot_lcp(
    mut lcp: usize,
    slot_pos: usize,
    cached_images: &[CachedImageSpan],
    images_meta: &[PreppedImage],
    mut snapshot_pos_le: impl FnMut(i32) -> i32,
) -> usize {
    if cached_images.is_empty() && images_meta.is_empty() {
        return lcp;
    }

    let mut cached_by_pos = rustc_hash::FxHashMap::default();
    for c in cached_images {
        if c.end <= slot_pos {
            cached_by_pos.insert((c.start, c.end), c.hash.as_str());
        }
    }
    let mut new_by_pos = rustc_hash::FxHashMap::default();
    for im in images_meta {
        new_by_pos.insert((im.start, im.end), im.hash.as_str());
        if im.start < lcp
            && (im.end > lcp || cached_by_pos.get(&(im.start, im.end)) != Some(&im.hash.as_str()))
        {
            lcp = lcp.min(im.start);
        }
    }
    for c in cached_images {
        if c.start < lcp
            && (c.end > lcp || new_by_pos.get(&(c.start, c.end)) != Some(&c.hash.as_str()))
        {
            lcp = lcp.min(c.start);
        }
    }

    // Fixed-point snapshot clamp so evicted/non-exact snapshots can never cause 1D replay of cached image spans.
    if !cached_images.is_empty() {
        while lcp > 0 {
            let sp = snapshot_pos_le(lcp as i32).max(0) as usize;
            let mut clamped = false;
            for c in cached_images {
                if c.end > sp && c.start < lcp {
                    lcp = lcp.min(c.start);
                    clamped = true;
                    break;
                }
            }
            if !clamped {
                break;
            }
        }
    }
    lcp
}

impl QwenEngine {
    #[inline]
    pub fn slot_count(&self) -> usize {
        unsafe { qw_slot_count(self.ptr) }.clamp(1, QW_MAX_SLOTS as c_int) as usize
    }

    #[inline]
    pub fn slot_active(&self) -> usize {
        let n = self.slot_count();
        (unsafe { qw_slot_active(self.ptr) }.max(0) as usize).min(n - 1)
    }

    #[inline]
    pub fn slot_pos(&self, slot_id: usize) -> i32 {
        if slot_id >= self.slot_count() {
            return 0;
        }
        unsafe { qw_slot_pos(self.ptr, slot_id as c_int) }.max(0)
    }

    /// Returns `true` iff `slot_id` holds a parked host-RAM snapshot (`occupied == 1 && !is_active`).
    /// Safe to clear via `slot_clear` without triggering `qw_engine_reset` on live GPU state.
    pub fn slot_is_parked(&self, slot_id: usize) -> bool {
        if slot_id >= self.slot_count() {
            return false;
        }
        let mut occupied: c_int = 0;
        let mut pos: c_int = 0;
        let mut is_active: c_int = 0;
        let mut lru: u64 = 0;
        let mut ram_bytes: usize = 0;
        let rc = unsafe {
            qw_slot_info(
                self.ptr,
                slot_id as c_int,
                &mut occupied,
                &mut pos,
                &mut is_active,
                &mut lru,
                &mut ram_bytes,
            )
        };
        rc == 0 && should_clear_parked_slot_before_b1_release(occupied != 0, is_active != 0)
    }

    #[inline]
    pub fn slot_ram_info(&self) -> (usize, usize) {
        let mut used = 0usize;
        let mut budget = 0usize;
        let rc = unsafe { qw_slot_ram_info(self.ptr, &mut used, &mut budget) };
        if rc == 0 {
            (used, budget)
        } else {
            (0, 0)
        }
    }

    pub fn sync_slot_telemetry(&self, tel: &EngineTelemetry) {
        let n = self.slot_count();
        tel.n_slots.store(n as u64, Ordering::Relaxed);
        tel.active_slot
            .store(self.slot_active() as u64, Ordering::Relaxed);
        for s in 0..QW_MAX_SLOTS {
            let p = if s < n { self.slot_pos(s) as u64 } else { 0 };
            tel.slot_pos[s].store(p, Ordering::Relaxed);
        }
        let (ram_used, ram_budget) = self.slot_ram_info();
        tel.slot_ram_used_bytes
            .store(ram_used as u64, Ordering::Relaxed);
        tel.slot_ram_budget_bytes
            .store(ram_budget as u64, Ordering::Relaxed);
        tel.store_radix_stats(&self.radix_stats());
    }

    pub fn slot_clear(&mut self, slot_id: usize) -> Result<(), String> {
        if slot_id >= self.slot_count() {
            return Err(format!("slot_id {slot_id} out of range"));
        }
        let rc = unsafe { qw_slot_clear(self.ptr, slot_id as c_int) };
        if rc != 0 {
            return Err(format!("qw_slot_clear({slot_id}) failed"));
        }
        self.cached_images[slot_id].clear();
        self.slot_stamp[slot_id] = 0;
        Ok(())
    }

    pub fn slot_info_all(&self) -> Vec<SlotDetail> {
        let n = self.slot_count();
        let mut out = Vec::with_capacity(n);
        for s in 0..n {
            let mut occupied: c_int = 0;
            let mut pos: c_int = 0;
            let mut is_active: c_int = 0;
            let mut lru: u64 = 0;
            let mut ram_bytes: usize = 0;
            let rc = unsafe {
                qw_slot_info(
                    self.ptr,
                    s as c_int,
                    &mut occupied,
                    &mut pos,
                    &mut is_active,
                    &mut lru,
                    &mut ram_bytes,
                )
            };
            if rc == 0 {
                out.push(SlotDetail {
                    id: s,
                    occupied: occupied != 0,
                    pos,
                    is_active: is_active != 0,
                    lru_stamp: lru.max(self.slot_stamp[s]),
                    ram_bytes,
                });
            } else {
                out.push(SlotDetail {
                    id: s,
                    occupied: false,
                    pos: 0,
                    is_active: s == self.slot_active(),
                    lru_stamp: self.slot_stamp[s],
                    ram_bytes: 0,
                });
            }
        }
        out
    }

    /// Evaluates all prefix-cache slots `[0..n_slots)` against `prompt_tokens` and `images_meta`.
    pub(super) fn eval_slot_candidates(
        &self,
        prompt_tokens: &[i32],
        images_meta: &[PreppedImage],
    ) -> Result<([SlotCandidate; QW_MAX_SLOTS], usize), String> {
        let n_prompt = c_int::try_from(prompt_tokens.len()).map_err(|_| {
            format!(
                "prompt token count {} overflows c_int",
                prompt_tokens.len()
            )
        })?;
        let n_slots = self.slot_count();
        let mut cands = [SlotCandidate {
            pos: 0,
            lcp: 0,
            stamp: 0,
        }; QW_MAX_SLOTS];

        let ptr_copy = self.ptr;
        for (slot, cand) in cands.iter_mut().enumerate().take(n_slots) {
            let s_pos_raw = unsafe { qw_slot_pos(ptr_copy, slot as c_int) };
            if s_pos_raw < 0 {
                return Err(format!("qw_slot_pos({slot}) failed"));
            }
            let s_pos = s_pos_raw as usize;
            let raw_lcp = if s_pos == 0 {
                0
            } else {
                let m = unsafe {
                    qw_slot_prefix_match(ptr_copy, slot as c_int, prompt_tokens.as_ptr(), n_prompt)
                };
                if m < 0 {
                    return Err(format!("qw_slot_prefix_match({slot}) failed"));
                }
                m as usize
            };
            let clamped = clamp_slot_lcp(
                raw_lcp,
                s_pos,
                &self.cached_images[slot],
                images_meta,
                |p| unsafe { qw_slot_snapshot_pos_le(ptr_copy, slot as c_int, p) },
            );
            *cand = SlotCandidate {
                pos: s_pos,
                lcp: clamped,
                stamp: self.slot_stamp[slot],
            };
        }
        Ok((cands, n_slots))
    }
}
