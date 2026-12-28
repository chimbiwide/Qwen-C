use std::ffi::{c_char, c_float, c_int, c_void, CString};
use std::fmt;
use std::ptr;
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};

pub const QW_KV_BF16: c_int = 0;
pub const QW_KV_INT8: c_int = 1;
pub const QW_ERR_CANCELLED: c_int = -2;
pub const QW_MAX_SLOTS: usize = 8;
pub const QW_MAX_BATCH: usize = 4;
pub const QW_SPEC_MAX_OUT: usize = 8;
pub const QW_MAX_TOP_LOGPROBS: usize = 20;
pub const QW_MAX_LOGIT_BIAS: usize = 256;
pub const VISION_VRAM_RESERVE_BYTES: usize = 256 * 1024 * 1024;
pub const STOP_TOKEN_IDS: [i32; 2] = [248044, 248046]; // <|endoftext|>, <|im_end|>
pub const STOP_AND_THINK_END_IDS: [i32; 3] = [248044, 248046, crate::tokenizer::THINK_END_ID];

type QwSpecMaskCb = extern "C" fn(
    ctx: *mut c_void,
    draft_tokens: *const i32,
    n_draft: c_int,
    out_masks: *mut *const u32,
    out_mask_ids: *mut u64,
) -> c_int;

extern "C" fn spec_mask_trampoline(
    ctx: *mut c_void,
    draft_tokens: *const i32,
    n_draft: c_int,
    out_masks: *mut *const u32,
    out_mask_ids: *mut u64,
) -> c_int {
    if ctx.is_null() || out_masks.is_null() || n_draft < 0 || (n_draft as usize) >= QW_SPEC_MAX_OUT {
        return -1;
    }
    let decoder = unsafe { &mut *(ctx as *mut crate::grammar::ConstrainedDecoder) };
    let n = n_draft as usize;
    let drafts = if n == 0 || draft_tokens.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(draft_tokens, n) }
    };
    let masks_sl = unsafe { std::slice::from_raw_parts_mut(out_masks, n + 1) };
    let mut local_ids = [0u64; QW_SPEC_MAX_OUT];
    let ids_sl = if out_mask_ids.is_null() {
        &mut local_ids[..n + 1]
    } else {
        unsafe { std::slice::from_raw_parts_mut(out_mask_ids, n + 1) }
    };
    decoder.fill_spec_masks(drafts, masks_sl, ids_sl);
    0
}

/// Minimum LCP (beyond the ~15-token synthetic effort header) to count as a true session hit.
const MIN_SESSION_HIT_TOKENS: usize = 24;

#[derive(Debug, Clone)]
pub enum EngineErr {
    Cancelled,
    Msg(String),
}

impl fmt::Display for EngineErr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EngineErr::Cancelled => write!(f, "cancelled"),
            EngineErr::Msg(s) => write!(f, "{s}"),
        }
    }
}

impl From<String> for EngineErr {
    fn from(s: String) -> Self {
        EngineErr::Msg(s)
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QwOptions {
    pub max_context: c_int,
    pub kv_dtype: c_int,
    pub use_mtp: c_int,
    pub vram_reserve_bytes: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QwSampling {
    pub temperature: c_float,
    pub top_p: c_float,
    pub top_k: c_int,
    pub min_p: c_float,
    pub presence_penalty: c_float,
    pub seed: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct QwLogprobEntry {
    pub token_id: i32,
    pub logprob: c_float,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QwTokenLogprobs {
    pub token_id: i32,
    pub logprob: c_float,
    pub n_top: c_int,
    pub top: [QwLogprobEntry; QW_MAX_TOP_LOGPROBS],
}

impl Default for QwTokenLogprobs {
    fn default() -> Self {
        Self {
            token_id: 0,
            logprob: 0.0,
            n_top: 0,
            top: [QwLogprobEntry::default(); QW_MAX_TOP_LOGPROBS],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QwSamplingExt {
    pub frequency_penalty: c_float,
    pub repetition_penalty: c_float,
    pub bias_ids: *const i32,
    pub bias_vals: *const c_float,
    pub n_bias: c_int,
}

#[derive(Debug, Clone)]
pub struct SamplingExt {
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub bias_ids: Vec<i32>,
    pub bias_vals: Vec<f32>,
}

impl Default for SamplingExt {
    fn default() -> Self {
        Self {
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            bias_ids: Vec::new(),
            bias_vals: Vec::new(),
        }
    }
}

impl SamplingExt {
    #[inline]
    pub fn is_active(&self) -> bool {
        self.frequency_penalty != 0.0
            || (self.repetition_penalty > 0.0 && (self.repetition_penalty - 1.0).abs() > 1e-6)
            || !self.bias_ids.is_empty()
    }

    #[inline]
    pub fn as_ffi(&self) -> QwSamplingExt {
        let n = self
            .bias_ids
            .len()
            .min(self.bias_vals.len())
            .min(QW_MAX_LOGIT_BIAS);
        QwSamplingExt {
            frequency_penalty: self.frequency_penalty,
            repetition_penalty: self.repetition_penalty,
            bias_ids: if n > 0 {
                self.bias_ids.as_ptr()
            } else {
                ptr::null()
            },
            bias_vals: if n > 0 {
                self.bias_vals.as_ptr()
            } else {
                ptr::null()
            },
            n_bias: n as c_int,
        }
    }
}

#[derive(Debug, Default, Clone, Copy, serde::Serialize)]
pub struct RadixStats {
    pub nodes: i32,
    pub cached_blocks: i32,
    pub shared_blocks: i32,
    pub hits: u64,
    pub hit_tokens: u64,
}

#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct SlotDetail {
    pub id: usize,
    pub occupied: bool,
    pub pos: i32,
    pub is_active: bool,
    pub lru_stamp: u64,
    pub ram_bytes: usize,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct QwSpecStats {
    pub spec_steps: u64,
    pub mtp_drafted: u64,
    pub mtp_accepted: u64,
    pub lookup_drafted: u64,
    pub lookup_accepted: u64,
    pub lookup_full_hits: u64,
    pub lookup_ext_hits: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QwBatchStepItem {
    pub seq_id: c_int,
    pub token: i32,
    pub sampling: QwSampling,
    pub allowed_mask: *const u32,
    pub skip_sample: c_int,
}

#[repr(C)]
pub struct QwEngineOpaque {
    _private: [u8; 0],
}

extern "C" {
    fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> c_int;
    fn qw_weights_prefetch_vision_start(weights_dir: *const c_char);
    fn qw_weights_prefetch_vision_discard();
    fn qw_open(weights_dir: *const c_char, opt: *const QwOptions) -> *mut QwEngineOpaque;
    fn qw_close(e: *mut QwEngineOpaque);
    fn qw_pos(e: *const QwEngineOpaque) -> c_int;
    fn qw_truncate(e: *mut QwEngineOpaque, n_tokens: c_int) -> c_int;
    fn qw_save_snapshot(e: *mut QwEngineOpaque) -> c_int;
    fn qw_slot_count(e: *const QwEngineOpaque) -> c_int;
    fn qw_slot_active(e: *const QwEngineOpaque) -> c_int;
    fn qw_slot_pos(e: *const QwEngineOpaque, slot_id: c_int) -> c_int;
    fn qw_slot_prefix_match(
        e: *const QwEngineOpaque,
        slot_id: c_int,
        tokens: *const i32,
        n: c_int,
    ) -> c_int;
    fn qw_slot_snapshot_pos_le(e: *const QwEngineOpaque, slot_id: c_int, pos: c_int) -> c_int;
    fn qw_slot_switch(e: *mut QwEngineOpaque, slot_id: c_int) -> c_int;
    fn qw_slot_clear(e: *mut QwEngineOpaque, slot_id: c_int) -> c_int;
    fn qw_slot_set_ram_budget(e: *mut QwEngineOpaque, max_bytes: usize) -> c_int;
    fn qw_slot_ram_info(
        e: *const QwEngineOpaque,
        used_bytes: *mut usize,
        budget_bytes: *mut usize,
    ) -> c_int;
    fn qw_slot_info(
        e: *const QwEngineOpaque,
        slot_id: c_int,
        out_occupied: *mut c_int,
        out_pos: *mut c_int,
        out_is_active: *mut c_int,
        out_lru: *mut u64,
        out_ram_bytes: *mut usize,
    ) -> c_int;
    fn qw_radix_stats(
        e: *const QwEngineOpaque,
        out_nodes: *mut c_int,
        out_cached_blocks: *mut c_int,
        out_shared_blocks: *mut c_int,
        out_hits: *mut u64,
        out_hit_tokens: *mut u64,
    ) -> c_int;
    fn qw_radix_clear(e: *mut QwEngineOpaque) -> c_int;
    fn qw_batch_load_radix_prefix(
        e: *mut QwEngineOpaque,
        seq_id: c_int,
        tokens: *const i32,
        n: c_int,
    ) -> c_int;
    fn qw_prefill_cancellable(
        e: *mut QwEngineOpaque,
        tokens: *const i32,
        n: c_int,
        cancel_flag: *const c_int,
    ) -> c_int;
    fn qw_decode(e: *mut QwEngineOpaque, token: i32) -> c_int;
    fn qw_sample_masked(
        e: *mut QwEngineOpaque,
        s: *const QwSampling,
        allowed_mask: *const u32,
        token: *mut i32,
    ) -> c_int;
    fn qw_sample_masked_cached(
        e: *mut QwEngineOpaque,
        s: *const QwSampling,
        allowed_mask: *const u32,
        mask_id: u64,
        token: *mut i32,
    ) -> c_int;
    fn qw_sample_ext_cached(
        e: *mut QwEngineOpaque,
        s: *const QwSampling,
        ext: *const QwSamplingExt,
        allowed_mask: *const u32,
        mask_id: u64,
        top_logprobs: c_int,
        token: *mut i32,
        out_lp: *mut QwTokenLogprobs,
    ) -> c_int;
    fn qw_compute_logprobs(
        e: *mut QwEngineOpaque,
        seq_id: c_int,
        allowed_mask: *const u32,
        mask_id: u64,
        chosen_token: i32,
        top_logprobs: c_int,
        out_lp: *mut QwTokenLogprobs,
    ) -> c_int;
    fn qw_reset_presence(e: *mut QwEngineOpaque) -> c_int;
    fn qw_mem_info(
        e: *const QwEngineOpaque,
        vram_used_bytes: *mut usize,
        vram_total_bytes: *mut usize,
        host_rss_bytes: *mut usize,
        n_snapshots: *mut c_int,
    ) -> c_int;
    fn qw_spec_step(
        e: *mut QwEngineOpaque,
        base_token: i32,
        s: *const QwSampling,
        max_new: c_int,
        stop_ids: *const i32,
        n_stop_ids: c_int,
        out_tokens: *mut i32,
        out_n_tokens: *mut c_int,
        out_drafted: *mut c_int,
        out_accepted: *mut c_int,
    ) -> c_int;
    fn qw_spec_step_masked(
        e: *mut QwEngineOpaque,
        base_token: i32,
        s: *const QwSampling,
        max_new: c_int,
        stop_ids: *const i32,
        n_stop_ids: c_int,
        static_mask: *const u32,
        static_mask_id: u64,
        mask_cb: Option<QwSpecMaskCb>,
        mask_ctx: *mut c_void,
        out_tokens: *mut i32,
        out_n_tokens: *mut c_int,
        out_drafted: *mut c_int,
        out_accepted: *mut c_int,
    ) -> c_int;
    fn qw_set_mtp_adaptive(
        e: *mut QwEngineOpaque,
        max_draft_steps: c_int,
        min_top1_prob: c_float,
    ) -> c_int;
    fn qw_get_spec_stats(e: *const QwEngineOpaque, out: *mut QwSpecStats) -> c_int;
    fn qw_set_prompt_lookup(e: *mut QwEngineOpaque, enable: c_int) -> c_int;
    fn qw_set_mtp_shortlist(e: *mut QwEngineOpaque, v_short: c_int) -> c_int;
    fn qw_enable_vision(e: *mut QwEngineOpaque, weights_dir: *const c_char) -> c_int;
    fn qw_rope_delta(e: *const QwEngineOpaque) -> c_int;
    fn qw_encode_image(
        e: *mut QwEngineOpaque,
        patches_bf16: *const u16,
        grid_h: c_int,
        grid_w: c_int,
        out_embeds_bf16: *mut u16,
    ) -> c_int;
    fn qw_prefill_multimodal_cancellable(
        e: *mut QwEngineOpaque,
        tokens: *const i32,
        n: c_int,
        vis_embeds: *const u16,
        n_vis_tokens: c_int,
        pos3d: *const i32,
        next_rope_delta: c_int,
        cancel_flag: *const c_int,
    ) -> c_int;

    /* Continuous Batching B=1..4 API */
    fn qw_batch_max(e: *const QwEngineOpaque) -> c_int;
    fn qw_batch_active_count(e: *const QwEngineOpaque) -> c_int;
    fn qw_batch_adopt_active(e: *mut QwEngineOpaque) -> c_int;
    fn qw_batch_alloc_seq(e: *mut QwEngineOpaque) -> c_int;
    fn qw_batch_free_seq(e: *mut QwEngineOpaque, seq_id: c_int) -> c_int;
    fn qw_batch_seq_pos(e: *const QwEngineOpaque, seq_id: c_int) -> c_int;
    fn qw_batch_seq_rope_delta(e: *const QwEngineOpaque, seq_id: c_int) -> c_int;
    fn qw_batch_seq_reset_presence(e: *mut QwEngineOpaque, seq_id: c_int) -> c_int;
    fn qw_batch_can_use_b1_fast(e: *const QwEngineOpaque, seq_id: c_int) -> c_int;
    fn qw_batch_release_to_b1_fast(e: *mut QwEngineOpaque) -> c_int;
    fn qw_batch_promote_seq_to_b1_fast(
        e: *mut QwEngineOpaque,
        seq_id: c_int,
        slot_id: c_int,
    ) -> c_int;
    fn qw_batch_load_slot(
        e: *mut QwEngineOpaque,
        seq_id: c_int,
        slot_id: c_int,
        max_pos: c_int,
    ) -> c_int;
    fn qw_batch_save_to_slot(e: *mut QwEngineOpaque, seq_id: c_int, slot_id: c_int) -> c_int;
    fn qw_batch_prefill_chunk(
        e: *mut QwEngineOpaque,
        seq_id: c_int,
        tokens: *const i32,
        n: c_int,
        compute_logits: c_int,
        cancel_flag: *const c_int,
    ) -> c_int;
    fn qw_batch_prefill_multimodal_chunk(
        e: *mut QwEngineOpaque,
        seq_id: c_int,
        tokens: *const i32,
        n: c_int,
        vis_embeds: *const u16,
        n_vis_tokens: c_int,
        pos3d: *const i32,
        update_rope_delta: c_int,
        next_rope_delta: c_int,
        compute_logits: c_int,
        cancel_flag: *const c_int,
    ) -> c_int;
    fn qw_batch_sample_seq(
        e: *mut QwEngineOpaque,
        seq_id: c_int,
        s: *const QwSampling,
        allowed_mask: *const u32,
        out_token: *mut i32,
    ) -> c_int;
    fn qw_batch_sample_seq_cached(
        e: *mut QwEngineOpaque,
        seq_id: c_int,
        s: *const QwSampling,
        allowed_mask: *const u32,
        mask_id: u64,
        out_token: *mut i32,
    ) -> c_int;
    fn qw_batch_sample_seq_ext_cached(
        e: *mut QwEngineOpaque,
        seq_id: c_int,
        s: *const QwSampling,
        ext: *const QwSamplingExt,
        allowed_mask: *const u32,
        mask_id: u64,
        top_logprobs: c_int,
        out_token: *mut i32,
        out_lp: *mut QwTokenLogprobs,
    ) -> c_int;
    fn qw_batch_force_tokens(
        e: *mut QwEngineOpaque,
        seq_id: c_int,
        tokens: *const i32,
        n_tokens: c_int,
    ) -> c_int;
    fn qw_batch_decode_step(
        e: *mut QwEngineOpaque,
        items: *const QwBatchStepItem,
        n_items: c_int,
        out_tokens: *mut i32,
    ) -> c_int;
    fn qw_batch_decode_step_cached(
        e: *mut QwEngineOpaque,
        items: *const QwBatchStepItem,
        mask_ids: *const u64,
        n_items: c_int,
        out_tokens: *mut i32,
    ) -> c_int;
}

#[derive(Debug, Clone)]
pub struct CachedImageSpan {
    pub start: usize,
    pub end: usize,
    pub hash: String,
}

#[derive(Debug, Clone)]
pub struct PreppedImage {
    pub start: usize,
    pub end: usize,
    pub grid_h: i32,
    pub grid_w: i32,
    pub patches: std::sync::Arc<Vec<u16>>,
    pub hash: String,
}

/// Zero-heap-alloc stack result for `qw_spec_step` (B=1..8 verify).
#[derive(Debug, Clone, Copy)]
pub struct SpecStepOut {
    pub tokens: [i32; QW_SPEC_MAX_OUT],
    pub n_tokens: usize,
}

impl SpecStepOut {
    #[inline]
    pub fn as_slice(&self) -> &[i32] {
        &self.tokens[..self.n_tokens]
    }
}

#[derive(Debug, Clone, Copy)]
pub struct PreparePromptOut {
    pub cached_tokens: usize,
    pub prefilled_tokens: usize,
    pub slot_id: usize,
    pub switched_from: Option<usize>,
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

pub struct QwenEngine {
    ptr: *mut QwEngineOpaque,
    pub max_context: i32,
    pub use_mtp: bool,
    pub mtp_draft_steps: i32,
    pub vision_enabled: bool,
    pub cached_images: [Vec<CachedImageSpan>; QW_MAX_SLOTS],
    pub seq_cached_images: [Vec<CachedImageSpan>; QW_MAX_BATCH],
    slot_stamp: [u64; QW_MAX_SLOTS],
    slot_clock: u64,
}

// Engine handle is exclusively owned by the dedicated GPU scheduler thread.
unsafe impl Send for QwenEngine {}

impl QwenEngine {
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        weights_dir: &str,
        max_context: i32,
        kv_dtype: c_int,
        use_mtp: bool,
        mtp_draft_steps: i32,
        mtp_adaptive_override: Option<(i32, f32)>,
        mtp_shortlist_override: Option<i32>,
        prompt_lookup_override: Option<bool>,
        enable_vision: bool,
        slot_ram_budget_bytes: Option<usize>,
    ) -> Result<Self, String> {
        if max_context <= 0 {
            return Err(format!("max_context must be > 0, got {max_context}"));
        }
        let c_dir = CString::new(weights_dir).map_err(|_| "invalid weights_dir".to_string())?;
        struct VisPrefetchGuard(bool);
        impl Drop for VisPrefetchGuard {
            fn drop(&mut self) {
                if self.0 {
                    unsafe { qw_weights_prefetch_vision_discard() };
                }
            }
        }
        let mut vis_guard = VisPrefetchGuard(false);
        if enable_vision {
            // Overlap vision_bf16.bin (852 MiB) THP mmap+pread behind cudaFree(0) and
            // cudaHostRegister behind experts_nvfp4.bin upload!
            unsafe { qw_weights_prefetch_vision_start(c_dir.as_ptr()) };
            vis_guard.0 = true;
        }
        let opt = QwOptions {
            max_context,
            kv_dtype,
            use_mtp: if use_mtp { 1 } else { 0 },
            vram_reserve_bytes: if enable_vision {
                VISION_VRAM_RESERVE_BYTES
            } else {
                0
            },
        };
        let ptr = unsafe { qw_open(c_dir.as_ptr(), &opt) };
        if ptr.is_null() {
            return Err(format!(
                "qw_open({weights_dir}, max_context={max_context}) failed"
            ));
        }
        if use_mtp {
            if let Some((d, adapt)) = mtp_adaptive_override {
                let rc = unsafe { qw_set_mtp_adaptive(ptr, d, adapt) };
                if rc != 0 {
                    unsafe { qw_close(ptr) };
                    return Err(format!("configuring MTP (D={d}, adapt={adapt}) failed"));
                }
            }
            if let Some(v_short) = mtp_shortlist_override {
                let rc = unsafe { qw_set_mtp_shortlist(ptr, v_short) };
                if rc != 0 {
                    unsafe { qw_close(ptr) };
                    return Err(format!("configuring MTP shortlist (V={v_short}) failed"));
                }
            }
        }
        if let Some(pl_en) = prompt_lookup_override {
            let rc = unsafe { qw_set_prompt_lookup(ptr, if pl_en { 1 } else { 0 }) };
            if rc != 0 {
                unsafe { qw_close(ptr) };
                return Err(format!("configuring prompt_lookup ({pl_en}) failed"));
            }
        }
        if let Some(budget) = slot_ram_budget_bytes {
            let rc = unsafe { qw_slot_set_ram_budget(ptr, budget) };
            if rc != 0 {
                unsafe { qw_close(ptr) };
                return Err(format!("qw_slot_set_ram_budget({budget}) failed"));
            }
        }
        if enable_vision {
            let rc = unsafe { qw_enable_vision(ptr, c_dir.as_ptr()) };
            if rc != 0 {
                unsafe { qw_close(ptr) };
                return Err(format!("qw_enable_vision({weights_dir}) failed"));
            }
            vis_guard.0 = false;
        }
        Ok(Self {
            ptr,
            max_context,
            use_mtp,
            mtp_draft_steps,
            vision_enabled: enable_vision,
            cached_images: std::array::from_fn(|_| Vec::new()),
            seq_cached_images: std::array::from_fn(|_| Vec::new()),
            slot_stamp: [0; QW_MAX_SLOTS],
            slot_clock: 0,
        })
    }

    #[inline]
    pub fn pos(&self) -> i32 {
        unsafe { qw_pos(self.ptr) }
    }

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

    #[inline]
    pub fn batch_max(&self) -> usize {
        unsafe { qw_batch_max(self.ptr) }.clamp(1, QW_MAX_BATCH as c_int) as usize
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

    pub fn batch_load_radix_prefix(&mut self, seq_id: c_int, tokens: &[i32]) -> Result<usize, String> {
        if tokens.is_empty() {
            return Ok(0);
        }
        let n = c_int::try_from(tokens.len()).map_err(|_| {
            format!(
                "batch_load_radix_prefix token count {} overflows c_int",
                tokens.len()
            )
        })?;
        let rc = unsafe { qw_batch_load_radix_prefix(self.ptr, seq_id, tokens.as_ptr(), n) };
        if rc < 0 {
            return Err(format!("qw_batch_load_radix_prefix(seq={seq_id}) failed"));
        }
        Ok(rc as usize)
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

    pub fn truncate(&mut self, n_tokens: i32) -> Result<(), String> {
        let rc = unsafe { qw_truncate(self.ptr, n_tokens) };
        if rc != 0 {
            return Err(format!("qw_truncate({n_tokens}) failed"));
        }
        let keep = n_tokens.max(0) as usize;
        let active = self.slot_active();
        self.cached_images[active].retain(|s| s.end <= keep);
        Ok(())
    }

    pub fn rope_delta(&self) -> i32 {
        unsafe { qw_rope_delta(self.ptr) }
    }

    pub fn save_snapshot(&mut self) -> Result<(), String> {
        if self.pos() > 0 {
            let rc = unsafe { qw_save_snapshot(self.ptr) };
            if rc != 0 {
                return Err("qw_save_snapshot failed".to_string());
            }
        }
        Ok(())
    }

    pub fn reset_presence(&mut self) -> Result<(), String> {
        let rc = unsafe { qw_reset_presence(self.ptr) };
        if rc != 0 {
            return Err("qw_reset_presence failed".to_string());
        }
        Ok(())
    }

    pub fn prefill_cancellable(
        &mut self,
        tokens: &[i32],
        cancel_flag: &AtomicI32,
    ) -> Result<(), EngineErr> {
        if tokens.is_empty() {
            return Ok(());
        }
        if cancel_flag.load(Ordering::Acquire) != 0 {
            return Err(EngineErr::Cancelled);
        }
        let n = c_int::try_from(tokens.len())
            .map_err(|_| format!("qw_prefill token count {} overflows c_int", tokens.len()))?;
        let rc = unsafe {
            qw_prefill_cancellable(
                self.ptr,
                tokens.as_ptr(),
                n,
                cancel_flag.as_ptr() as *const c_int,
            )
        };
        if rc == QW_ERR_CANCELLED {
            return Err(EngineErr::Cancelled);
        }
        if rc != 0 {
            return Err(EngineErr::Msg(format!(
                "qw_prefill_cancellable(n={}) failed",
                tokens.len()
            )));
        }
        Ok(())
    }

    pub fn encode_image(
        &mut self,
        patches: &[u16],
        grid_h: i32,
        grid_w: i32,
    ) -> Result<Vec<u16>, String> {
        if !self.vision_enabled {
            return Err("Vision is disabled; restart server with --enable-vision".to_string());
        }
        if grid_h <= 0 || grid_w <= 0 || grid_h % 2 != 0 || grid_w % 2 != 0 {
            return Err(format!("invalid vision grid {grid_h}x{grid_w}"));
        }
        let n_patches = (grid_h as usize)
            .checked_mul(grid_w as usize)
            .ok_or_else(|| format!("vision grid overflow: {grid_h}x{grid_w}"))?;
        let expect_patches = n_patches
            .checked_mul(1536)
            .ok_or_else(|| "vision patch buffer size overflow".to_string())?;
        if patches.len() != expect_patches {
            return Err(format!(
                "encode_image patch len {} != expected {} ({grid_h}x{grid_w})",
                patches.len(),
                expect_patches
            ));
        }
        let n_vis = n_patches / 4;
        let out_len = n_vis
            .checked_mul(2048)
            .ok_or_else(|| "vision embedding buffer size overflow".to_string())?;
        let mut out = vec![0u16; out_len];
        let rc = unsafe {
            qw_encode_image(
                self.ptr,
                patches.as_ptr(),
                grid_h,
                grid_w,
                out.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("qw_encode_image({grid_h}x{grid_w}) failed"));
        }
        Ok(out)
    }

    pub fn prefill_multimodal_cancellable(
        &mut self,
        tokens: &[i32],
        vis_embeds: Option<&[u16]>,
        pos3d: &[i32],
        next_rope_delta: i32,
        cancel_flag: &AtomicI32,
    ) -> Result<(), EngineErr> {
        if tokens.is_empty() {
            return Ok(());
        }
        if cancel_flag.load(Ordering::Acquire) != 0 {
            return Err(EngineErr::Cancelled);
        }
        let n_tok = c_int::try_from(tokens.len()).map_err(|_| {
            format!(
                "qw_prefill_multimodal token count {} overflows c_int",
                tokens.len()
            )
        })?;
        let expect_pos3d = tokens
            .len()
            .checked_mul(3)
            .ok_or_else(|| "pos3d buffer size overflow".to_string())?;
        if pos3d.len() != expect_pos3d {
            return Err(EngineErr::Msg(format!(
                "prefill_multimodal pos3d len {} != expected {}",
                pos3d.len(),
                expect_pos3d
            )));
        }
        let (vis_ptr, n_vis_tokens) = match vis_embeds {
            Some(v) if !v.is_empty() => {
                if v.len() % 2048 != 0 {
                    return Err(EngineErr::Msg(format!(
                        "vis_embeds len {} not divisible by 2048",
                        v.len()
                    )));
                }
                let nv = c_int::try_from(v.len() / 2048)
                    .map_err(|_| "vis_embeds token count overflows c_int".to_string())?;
                (v.as_ptr(), nv)
            }
            _ => (ptr::null(), 0),
        };
        let rc = unsafe {
            qw_prefill_multimodal_cancellable(
                self.ptr,
                tokens.as_ptr(),
                n_tok,
                vis_ptr,
                n_vis_tokens,
                pos3d.as_ptr(),
                next_rope_delta,
                cancel_flag.as_ptr() as *const c_int,
            )
        };
        if rc == QW_ERR_CANCELLED {
            return Err(EngineErr::Cancelled);
        }
        if rc != 0 {
            return Err(EngineErr::Msg(format!(
                "qw_prefill_multimodal_cancellable(n={}, n_vis={n_vis_tokens}) failed",
                tokens.len()
            )));
        }
        Ok(())
    }

    pub fn decode(&mut self, token: i32) -> Result<(), String> {
        let rc = unsafe { qw_decode(self.ptr, token) };
        if rc != 0 {
            return Err(format!("qw_decode({token}) failed"));
        }
        Ok(())
    }

    #[allow(dead_code)]
    pub fn sample_masked(
        &mut self,
        s: &QwSampling,
        allowed_mask: Option<&[u32]>,
    ) -> Result<i32, String> {
        let mut tok: i32 = 0;
        let mask_ptr = allowed_mask.map_or(ptr::null(), |m| m.as_ptr());
        let rc = unsafe { qw_sample_masked(self.ptr, s, mask_ptr, &mut tok) };
        if rc != 0 {
            return Err("qw_sample_masked failed".to_string());
        }
        Ok(tok)
    }

    pub fn sample_masked_cached(
        &mut self,
        s: &QwSampling,
        allowed_mask: Option<(&[u32], u64)>,
    ) -> Result<i32, String> {
        let mut tok: i32 = 0;
        let (mask_ptr, mask_id) = match allowed_mask {
            Some((m, id)) => (m.as_ptr(), id),
            None => (ptr::null(), 0),
        };
        let rc = unsafe { qw_sample_masked_cached(self.ptr, s, mask_ptr, mask_id, &mut tok) };
        if rc != 0 {
            return Err("qw_sample_masked_cached failed".to_string());
        }
        Ok(tok)
    }

    pub fn sample_ext_cached(
        &mut self,
        s: &QwSampling,
        ext: Option<&SamplingExt>,
        allowed_mask: Option<(&[u32], u64)>,
        top_logprobs: Option<i32>,
    ) -> Result<(i32, Option<QwTokenLogprobs>), String> {
        let mut tok: i32 = 0;
        let (mask_ptr, mask_id) = match allowed_mask {
            Some((m, id)) => (m.as_ptr(), id),
            None => (ptr::null(), 0),
        };
        let ext_ffi = ext.filter(|e| e.is_active()).map(SamplingExt::as_ffi);
        let ext_ptr = ext_ffi.as_ref().map_or(ptr::null(), |e| e as *const _);
        let mut lp = QwTokenLogprobs::default();
        let (top_k, lp_ptr) = match top_logprobs {
            Some(k) => (k.clamp(0, QW_MAX_TOP_LOGPROBS as c_int), &mut lp as *mut _),
            None => (0, ptr::null_mut()),
        };
        let rc = unsafe {
            qw_sample_ext_cached(
                self.ptr,
                s,
                ext_ptr,
                mask_ptr,
                mask_id,
                top_k,
                &mut tok,
                lp_ptr,
            )
        };
        if rc != 0 {
            return Err("qw_sample_ext_cached failed".to_string());
        }
        Ok((tok, top_logprobs.map(|_| lp)))
    }

    #[allow(dead_code)]
    pub fn compute_logprobs(
        &mut self,
        seq_id: c_int,
        allowed_mask: Option<(&[u32], u64)>,
        chosen_token: i32,
        top_logprobs: i32,
    ) -> Result<QwTokenLogprobs, String> {
        let (mask_ptr, mask_id) = match allowed_mask {
            Some((m, id)) => (m.as_ptr(), id),
            None => (ptr::null(), 0),
        };
        let mut lp = QwTokenLogprobs::default();
        let rc = unsafe {
            qw_compute_logprobs(
                self.ptr,
                seq_id,
                mask_ptr,
                mask_id,
                chosen_token,
                top_logprobs.clamp(0, QW_MAX_TOP_LOGPROBS as c_int),
                &mut lp,
            )
        };
        if rc != 0 {
            return Err(format!("qw_compute_logprobs(seq={seq_id}) failed"));
        }
        Ok(lp)
    }

    pub fn spec_step(
        &mut self,
        base_token: i32,
        s: &QwSampling,
        max_new: i32,
    ) -> Result<SpecStepOut, String> {
        let mut out_toks = [0i32; QW_SPEC_MAX_OUT];
        let mut n_out: c_int = 0;
        let mut d_cnt: c_int = 0;
        let mut a_cnt: c_int = 0;
        let rc = unsafe {
            qw_spec_step(
                self.ptr,
                base_token,
                s,
                max_new,
                STOP_TOKEN_IDS.as_ptr(),
                STOP_TOKEN_IDS.len() as c_int,
                out_toks.as_mut_ptr(),
                &mut n_out,
                &mut d_cnt,
                &mut a_cnt,
            )
        };
        if rc != 0 {
            return Err(format!(
                "qw_spec_step(base={base_token}, max_new={max_new}) failed"
            ));
        }
        if n_out < 0 || (n_out as usize) > out_toks.len() {
            return Err(format!("qw_spec_step returned invalid out_n_tokens={n_out}"));
        }
        Ok(SpecStepOut {
            tokens: out_toks,
            n_tokens: n_out as usize,
        })
    }

    /// Speculative MTP + Prompt-Lookup verify with a static bitmask (e.g. `<think>...</think>`),
    /// skipping redundant 31 KB H2D copies via `static_mask_id`!
    pub fn spec_step_masked_static(
        &mut self,
        base_token: i32,
        s: &QwSampling,
        max_new: i32,
        stop_ids: &[i32],
        static_mask: &[u32],
        static_mask_id: u64,
    ) -> Result<SpecStepOut, String> {
        let mut out_toks = [0i32; QW_SPEC_MAX_OUT];
        let mut n_out: c_int = 0;
        let mut d_cnt: c_int = 0;
        let mut a_cnt: c_int = 0;
        let rc = unsafe {
            qw_spec_step_masked(
                self.ptr,
                base_token,
                s,
                max_new,
                stop_ids.as_ptr(),
                stop_ids.len() as c_int,
                static_mask.as_ptr(),
                static_mask_id,
                None,
                ptr::null_mut(),
                out_toks.as_mut_ptr(),
                &mut n_out,
                &mut d_cnt,
                &mut a_cnt,
            )
        };
        if rc != 0 {
            return Err(format!(
                "qw_spec_step_masked(static, base={base_token}, max_new={max_new}) failed"
            ));
        }
        if n_out < 0 || (n_out as usize) > out_toks.len() {
            return Err(format!(
                "qw_spec_step_masked returned invalid out_n_tokens={n_out}"
            ));
        }
        Ok(SpecStepOut {
            tokens: out_toks,
            n_tokens: n_out as usize,
        })
    }

    /// Speculative MTP + Prompt-Lookup verify with dynamic per-row grammar bitmasks computed
    /// overlapped behind GPU `verify_graph[B]` via `spec_mask_trampoline`!
    pub fn spec_step_masked_dynamic(
        &mut self,
        base_token: i32,
        s: &QwSampling,
        max_new: i32,
        stop_ids: &[i32],
        constraint: &mut crate::grammar::ConstrainedDecoder,
    ) -> Result<SpecStepOut, String> {
        let (row0_ptr, row0_id) = match constraint.allowed_mask_with_id() {
            Some((m, id)) => (m.as_ptr(), id),
            None => (ptr::null(), 0),
        };
        let mut out_toks = [0i32; QW_SPEC_MAX_OUT];
        let mut n_out: c_int = 0;
        let mut d_cnt: c_int = 0;
        let mut a_cnt: c_int = 0;
        let ctx_ptr = (constraint as *mut crate::grammar::ConstrainedDecoder) as *mut c_void;
        let rc = unsafe {
            qw_spec_step_masked(
                self.ptr,
                base_token,
                s,
                max_new,
                stop_ids.as_ptr(),
                stop_ids.len() as c_int,
                row0_ptr,
                row0_id,
                Some(spec_mask_trampoline),
                ctx_ptr,
                out_toks.as_mut_ptr(),
                &mut n_out,
                &mut d_cnt,
                &mut a_cnt,
            )
        };
        if rc != 0 {
            return Err(format!(
                "qw_spec_step_masked(dynamic, base={base_token}, max_new={max_new}) failed"
            ));
        }
        if n_out < 0 || (n_out as usize) > out_toks.len() {
            return Err(format!(
                "qw_spec_step_masked returned invalid out_n_tokens={n_out}"
            ));
        }
        Ok(SpecStepOut {
            tokens: out_toks,
            n_tokens: n_out as usize,
        })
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

    /// Evaluates all prefix-cache slots `[0..n_slots)` against `prompt_tokens` and `images_meta`.
    fn eval_slot_candidates(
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

    pub fn prepare_prompt_cancellable(
        &mut self,
        prompt_tokens: &[i32],
        system_prefix_len: usize,
        images_meta: &[PreppedImage],
        cancel_flag: &AtomicI32,
        tel: &EngineTelemetry,
    ) -> Result<PreparePromptOut, EngineErr> {
        if prompt_tokens.is_empty() {
            return Err(EngineErr::Msg("empty prompt".to_string()));
        }
        if cancel_flag.load(Ordering::Acquire) != 0 {
            return Err(EngineErr::Cancelled);
        }

        let prev_slot = self.slot_active();
        let (cands, n_slots) = self.eval_slot_candidates(prompt_tokens, images_meta)?;

        let chosen_slot = choose_best_slot_ex(&cands[..n_slots], prev_slot, &[]).unwrap_or(0);
        let lcp = cands[chosen_slot].lcp;
        let live_pos = self.pos().max(0) as usize;
        let same_slot_parked = chosen_slot == prev_slot
            && cands[chosen_slot].pos > 0
            && live_pos != cands[chosen_slot].pos;

        let switched_from = if chosen_slot != prev_slot {
            let rc = unsafe { qw_slot_switch(self.ptr, chosen_slot as c_int) };
            if rc != 0 {
                return Err(EngineErr::Msg(format!(
                    "qw_slot_switch({prev_slot} -> {chosen_slot}) failed"
                )));
            }
            let parked_keep = self.slot_pos(prev_slot) as usize;
            self.cached_images[prev_slot].retain(|s| s.end <= parked_keep);
            tel.slot_switches.fetch_add(1, Ordering::Relaxed);
            Some(prev_slot)
        } else if same_slot_parked {
            // Active slot was parked in host RAM (e.g. after a batched turn retired seq 0) while live GPU pos == 0:
            // restore it via qw_slot_switch when reusing prefix, or clear in O(1) if evicting with lcp == 0.
            let rc = if lcp > 0 {
                unsafe { qw_slot_switch(self.ptr, chosen_slot as c_int) }
            } else {
                unsafe { qw_slot_clear(self.ptr, chosen_slot as c_int) }
            };
            if rc != 0 {
                return Err(EngineErr::Msg(format!(
                    "qw_slot_{}({chosen_slot}) failed (parked pos={}, live_pos={live_pos}, lcp={lcp})",
                    if lcp > 0 { "switch" } else { "clear" },
                    cands[chosen_slot].pos
                )));
            }
            None
        } else {
            None
        };

        let active = self.slot_active();
        self.slot_clock += 1;
        self.slot_stamp[active] = self.slot_clock;

        self.truncate(lcp as i32)?;
        let suffix_start = lcp;

        let suffix = &prompt_tokens[suffix_start..];
        if !suffix.is_empty() {
            let has_suffix_images = images_meta.iter().any(|im| im.start >= suffix_start);
            if has_suffix_images {
                let suffix_images: Vec<&PreppedImage> = images_meta
                    .iter()
                    .filter(|im| im.start >= suffix_start)
                    .collect();
                let start_delta = self.rope_delta();
                let grids: Vec<(i32, i32)> =
                    suffix_images.iter().map(|im| (im.grid_h, im.grid_w)).collect();
                let (pos3d, next_delta) = crate::vision::compute_mrope_positions(
                    suffix,
                    &grids,
                    suffix_start as i32,
                    start_delta,
                )?;
                let mut vis_all: Vec<u16> = Vec::new();
                for im in &suffix_images {
                    if cancel_flag.load(Ordering::Acquire) != 0 {
                        return Err(EngineErr::Cancelled);
                    }
                    let emb = self.encode_image(&im.patches, im.grid_h, im.grid_w)?;
                    vis_all.extend_from_slice(&emb);
                }
                if let Err(e) = self.prefill_multimodal_cancellable(
                    suffix,
                    Some(&vis_all),
                    &pos3d,
                    next_delta,
                    cancel_flag,
                ) {
                    if !matches!(e, EngineErr::Cancelled) && self.truncate(lcp as i32).is_err() {
                        let _ = self.truncate(0);
                    }
                    self.sync_slot_telemetry(tel);
                    return Err(e);
                }
                let cur_active = self.slot_active();
                for im in &suffix_images {
                    self.cached_images[cur_active].push(CachedImageSpan {
                        start: im.start,
                        end: im.end,
                        hash: im.hash.clone(),
                    });
                }
            } else {
                // Capture an exact CoW radix checkpoint at the system/tools prefix boundary (>= 64 tok)
                // so subsequent concurrent requests sharing this system prompt hit zero-copy KV blocks!
                let split_sys = images_meta.is_empty()
                    && system_prefix_len >= 64
                    && suffix_start < system_prefix_len
                    && system_prefix_len < prompt_tokens.len();
                let pf_res = if split_sys {
                    self.prefill_cancellable(
                        &prompt_tokens[suffix_start..system_prefix_len],
                        cancel_flag,
                    )
                    .and_then(|()| {
                        self.prefill_cancellable(&prompt_tokens[system_prefix_len..], cancel_flag)
                    })
                } else {
                    self.prefill_cancellable(suffix, cancel_flag)
                };
                if let Err(e) = pf_res {
                    if !matches!(e, EngineErr::Cancelled) && self.truncate(lcp as i32).is_err() {
                        let _ = self.truncate(0);
                    }
                    self.sync_slot_telemetry(tel);
                    return Err(e);
                }
            }
            self.save_snapshot()?;
        }

        self.sync_slot_telemetry(tel);
        tel.last_prefix_reused
            .store(suffix_start as u64, Ordering::Relaxed);
        tel.last_prefilled
            .store(suffix.len() as u64, Ordering::Relaxed);
        Ok(PreparePromptOut {
            cached_tokens: suffix_start,
            prefilled_tokens: suffix.len(),
            slot_id: active,
            switched_from,
        })
    }

    /* ================= Continuous Batching B=1..4 Wrappers ================= */

    pub fn batch_adopt_active(&mut self, active_slot: usize) -> Result<c_int, String> {
        let rc = unsafe { qw_batch_adopt_active(self.ptr) };
        if rc != 0 {
            return Err("qw_batch_adopt_active failed".to_string());
        }
        if active_slot < QW_MAX_SLOTS {
            self.seq_cached_images[0] = self.cached_images[active_slot].clone();
        }
        Ok(0)
    }

    pub fn batch_alloc_seq(&mut self) -> Result<c_int, String> {
        let seq_id = unsafe { qw_batch_alloc_seq(self.ptr) };
        if seq_id < 0 || (seq_id as usize) >= QW_MAX_BATCH {
            return Err(format!("qw_batch_alloc_seq failed (rc={seq_id})"));
        }
        self.seq_cached_images[seq_id as usize].clear();
        Ok(seq_id)
    }

    pub fn batch_free_seq(&mut self, seq_id: c_int) -> Result<(), String> {
        if seq_id >= 0 && (seq_id as usize) < QW_MAX_BATCH {
            self.seq_cached_images[seq_id as usize].clear();
        }
        let rc = unsafe { qw_batch_free_seq(self.ptr, seq_id) };
        if rc != 0 {
            return Err(format!("qw_batch_free_seq({seq_id}) failed"));
        }
        Ok(())
    }

    #[inline]
    pub fn batch_seq_pos(&self, seq_id: c_int) -> i32 {
        unsafe { qw_batch_seq_pos(self.ptr, seq_id) }.max(0)
    }

    #[inline]
    pub fn batch_seq_is_active(&self, seq_id: c_int) -> bool {
        unsafe { qw_batch_active_count(self.ptr) > 0 && qw_batch_seq_pos(self.ptr, seq_id) >= 0 }
    }

    #[inline]
    pub fn batch_seq_rope_delta(&self, seq_id: c_int) -> i32 {
        unsafe { qw_batch_seq_rope_delta(self.ptr, seq_id) }
    }

    pub fn batch_seq_reset_presence(&mut self, seq_id: c_int) -> Result<(), String> {
        let rc = unsafe { qw_batch_seq_reset_presence(self.ptr, seq_id) };
        if rc != 0 {
            return Err(format!("qw_batch_seq_reset_presence({seq_id}) failed"));
        }
        Ok(())
    }

    #[inline]
    pub fn batch_can_use_b1_fast(&self, seq_id: c_int) -> bool {
        (unsafe { qw_batch_can_use_b1_fast(self.ptr, seq_id) }) == 1
    }

    pub fn batch_release_to_b1_fast(&mut self, slot_id: usize) -> Result<(), String> {
        let rc = unsafe { qw_batch_release_to_b1_fast(self.ptr) };
        if rc != 0 {
            return Err("qw_batch_release_to_b1_fast failed".to_string());
        }
        if slot_id < QW_MAX_SLOTS {
            let keep = self.pos().max(0) as usize;
            self.cached_images[slot_id] = self.seq_cached_images[0]
                .iter()
                .filter(|s| s.end <= keep)
                .cloned()
                .collect();
        }
        self.seq_cached_images[0].clear();
        Ok(())
    }

    /// Promotes a lone surviving batch `seq_id` (including `seq_id != 0`!) back to primary B=1
    /// fast path with MTP enabled, preserving presence mask, RNG state, and multimodal image metadata.
    pub fn batch_promote_seq_to_b1_fast(
        &mut self,
        seq_id: c_int,
        slot_id: usize,
        tel: &EngineTelemetry,
    ) -> Result<(), String> {
        let rc = unsafe { qw_batch_promote_seq_to_b1_fast(self.ptr, seq_id, slot_id as c_int) };
        if rc != 0 {
            return Err(format!(
                "qw_batch_promote_seq_to_b1_fast(seq={seq_id}, slot={slot_id}) failed"
            ));
        }
        if seq_id >= 0 && (seq_id as usize) < QW_MAX_BATCH && slot_id < QW_MAX_SLOTS {
            let keep = self.pos().max(0) as usize;
            self.cached_images[slot_id] = self.seq_cached_images[seq_id as usize]
                .iter()
                .filter(|s| s.end <= keep)
                .cloned()
                .collect();
            self.seq_cached_images[seq_id as usize].clear();
            self.slot_clock += 1;
            self.slot_stamp[slot_id] = self.slot_clock;
        }
        self.sync_slot_telemetry(tel);
        Ok(())
    }

    /// Parks the currently live GPU B=1 active_slot into host prefix-cache RAM when entering
    /// `Batched` mode directly from an idle multi-request burst so warm cache is never lost.
    pub fn park_active_slot_for_batch(&mut self, tel: &EngineTelemetry) -> Result<(), String> {
        if self.pos() <= 0 {
            return Ok(());
        }
        let active_slot = self.slot_active();
        let seq0 = self.batch_adopt_active(active_slot)?;
        let save_res = self.batch_save_to_slot(seq0, active_slot, tel);
        let free_res = self.batch_free_seq(seq0);
        self.sync_slot_telemetry(tel);
        save_res?;
        free_res
    }

    /// Selects the best unpinned prefix-cache slot and warm-starts `seq_id` from either the
    /// zero-copy GPU CoW Radix Prefix Cache (preferred whenever `radix_pos >= slot_lcp`) or the
    /// host-RAM parked prefix-cache slot. Returns `(chosen_slot, restored_pos)`.
    pub fn batch_choose_slot_and_load(
        &mut self,
        seq_id: &mut c_int,
        prompt_tokens: &[i32],
        images_meta: &[PreppedImage],
        pinned_slots: &[bool; QW_MAX_SLOTS],
        tel: &EngineTelemetry,
    ) -> Result<(usize, usize), String> {
        let prev_slot = self.slot_active();
        let (cands, n_slots) = self.eval_slot_candidates(prompt_tokens, images_meta)?;
        let chosen_slot = choose_best_slot_ex(&cands[..n_slots], prev_slot, pinned_slots)
            .ok_or_else(|| "no unpinned prefix-cache slot available".to_string())?;
        let slot_lcp = cands[chosen_slot].lcp;

        self.slot_clock += 1;
        self.slot_stamp[chosen_slot] = self.slot_clock;

        // SGLang-inspired CoW Radix Prefix Cache: for text-only prompts, attempt zero-copy GPU
        // physical-block sharing first! Only fall back to host-slot restore when a parked slot
        // holds a strictly deeper prefix than the GPU radix tree.
        let mut radix_pos = 0usize;
        if images_meta.is_empty() {
            radix_pos = self
                .batch_load_radix_prefix(*seq_id, prompt_tokens)
                .unwrap_or(0);
            if radix_pos > 0 && radix_pos >= slot_lcp {
                if (*seq_id as usize) < QW_MAX_BATCH {
                    self.seq_cached_images[*seq_id as usize].clear();
                }
                tel.store_radix_stats(&self.radix_stats());
                return Ok((chosen_slot, radix_pos));
            }
            if radix_pos > 0 && slot_lcp > radix_pos {
                // Free the shallower radix-loaded seq and re-allocate a clean empty seq for the deeper slot.
                self.batch_free_seq(*seq_id)?;
                *seq_id = self.batch_alloc_seq()?;
                radix_pos = 0;
            }
        }

        let restored_pos = if slot_lcp > 0 {
            let r = unsafe {
                qw_batch_load_slot(self.ptr, *seq_id, chosen_slot as c_int, slot_lcp as c_int)
            };
            if r < 0 {
                return Err(format!(
                    "qw_batch_load_slot(seq={}, slot={chosen_slot}, max_pos={slot_lcp}) failed",
                    *seq_id
                ));
            }
            if chosen_slot != prev_slot {
                tel.slot_switches.fetch_add(1, Ordering::Relaxed);
            }
            r as usize
        } else {
            radix_pos
        };

        if (*seq_id as usize) < QW_MAX_BATCH {
            self.seq_cached_images[*seq_id as usize] = self.cached_images[chosen_slot]
                .iter()
                .filter(|s| s.end <= restored_pos)
                .cloned()
                .collect();
        }
        Ok((chosen_slot, restored_pos))
    }

    pub fn batch_save_to_slot(
        &mut self,
        seq_id: c_int,
        slot_id: usize,
        tel: &EngineTelemetry,
    ) -> Result<(), String> {
        let rc = unsafe { qw_batch_save_to_slot(self.ptr, seq_id, slot_id as c_int) };
        if rc != 0 {
            return Err(format!(
                "qw_batch_save_to_slot(seq={seq_id}, slot={slot_id}) failed"
            ));
        }
        if slot_id < QW_MAX_SLOTS && (seq_id as usize) < QW_MAX_BATCH {
            let keep = self.slot_pos(slot_id).max(0) as usize;
            self.cached_images[slot_id] = self.seq_cached_images[seq_id as usize]
                .iter()
                .filter(|s| s.end <= keep)
                .cloned()
                .collect();
            self.slot_clock += 1;
            self.slot_stamp[slot_id] = self.slot_clock;
        }
        self.sync_slot_telemetry(tel);
        Ok(())
    }

    pub fn record_seq_images(&mut self, seq_id: c_int, spans: &[CachedImageSpan]) {
        if seq_id >= 0 && (seq_id as usize) < QW_MAX_BATCH {
            self.seq_cached_images[seq_id as usize].extend_from_slice(spans);
        }
    }

    pub fn batch_prefill_chunk(
        &mut self,
        seq_id: c_int,
        tokens: &[i32],
        compute_logits: bool,
        cancel_flag: &AtomicI32,
    ) -> Result<(), EngineErr> {
        if tokens.is_empty() {
            return Ok(());
        }
        if cancel_flag.load(Ordering::Acquire) != 0 {
            return Err(EngineErr::Cancelled);
        }
        let n = c_int::try_from(tokens.len())
            .map_err(|_| format!("batch_prefill_chunk token count {} overflows c_int", tokens.len()))?;
        let rc = unsafe {
            qw_batch_prefill_chunk(
                self.ptr,
                seq_id,
                tokens.as_ptr(),
                n,
                if compute_logits { 1 } else { 0 },
                cancel_flag.as_ptr() as *const c_int,
            )
        };
        if rc == QW_ERR_CANCELLED {
            return Err(EngineErr::Cancelled);
        }
        if rc != 0 {
            return Err(EngineErr::Msg(format!(
                "qw_batch_prefill_chunk(seq={seq_id}, n={}) failed",
                tokens.len()
            )));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn batch_prefill_multimodal_chunk(
        &mut self,
        seq_id: c_int,
        tokens: &[i32],
        vis_embeds: Option<&[u16]>,
        pos3d: &[i32],
        update_rope_delta: bool,
        next_rope_delta: i32,
        compute_logits: bool,
        cancel_flag: &AtomicI32,
    ) -> Result<(), EngineErr> {
        if tokens.is_empty() {
            return Ok(());
        }
        if cancel_flag.load(Ordering::Acquire) != 0 {
            return Err(EngineErr::Cancelled);
        }
        let n_tok = c_int::try_from(tokens.len()).map_err(|_| {
            format!(
                "batch_prefill_multimodal_chunk token count {} overflows c_int",
                tokens.len()
            )
        })?;
        let (vis_ptr, n_vis_tokens) = match vis_embeds {
            Some(v) if !v.is_empty() => {
                if v.len() % 2048 != 0 {
                    return Err(EngineErr::Msg(format!(
                        "vis_embeds len {} not divisible by 2048",
                        v.len()
                    )));
                }
                let nv = c_int::try_from(v.len() / 2048)
                    .map_err(|_| "vis_embeds token count overflows c_int".to_string())?;
                (v.as_ptr(), nv)
            }
            _ => (ptr::null(), 0),
        };
        let rc = unsafe {
            qw_batch_prefill_multimodal_chunk(
                self.ptr,
                seq_id,
                tokens.as_ptr(),
                n_tok,
                vis_ptr,
                n_vis_tokens,
                pos3d.as_ptr(),
                if update_rope_delta { 1 } else { 0 },
                next_rope_delta,
                if compute_logits { 1 } else { 0 },
                cancel_flag.as_ptr() as *const c_int,
            )
        };
        if rc == QW_ERR_CANCELLED {
            return Err(EngineErr::Cancelled);
        }
        if rc != 0 {
            return Err(EngineErr::Msg(format!(
                "qw_batch_prefill_multimodal_chunk(seq={seq_id}, n={}, n_vis={n_vis_tokens}) failed",
                tokens.len()
            )));
        }
        Ok(())
    }

    #[allow(dead_code)]
    pub fn batch_sample_seq(
        &mut self,
        seq_id: c_int,
        s: &QwSampling,
        allowed_mask: Option<&[u32]>,
    ) -> Result<i32, String> {
        let mut tok: i32 = 0;
        let mask_ptr = allowed_mask.map_or(ptr::null(), |m| m.as_ptr());
        let rc = unsafe { qw_batch_sample_seq(self.ptr, seq_id, s, mask_ptr, &mut tok) };
        if rc != 0 {
            return Err(format!("qw_batch_sample_seq({seq_id}) failed"));
        }
        Ok(tok)
    }

    pub fn batch_sample_seq_cached(
        &mut self,
        seq_id: c_int,
        s: &QwSampling,
        allowed_mask: Option<(&[u32], u64)>,
    ) -> Result<i32, String> {
        let mut tok: i32 = 0;
        let (mask_ptr, mask_id) = match allowed_mask {
            Some((m, id)) => (m.as_ptr(), id),
            None => (ptr::null(), 0),
        };
        let rc = unsafe {
            qw_batch_sample_seq_cached(self.ptr, seq_id, s, mask_ptr, mask_id, &mut tok)
        };
        if rc != 0 {
            return Err(format!("qw_batch_sample_seq_cached({seq_id}) failed"));
        }
        Ok(tok)
    }

    pub fn batch_sample_seq_ext_cached(
        &mut self,
        seq_id: c_int,
        s: &QwSampling,
        ext: Option<&SamplingExt>,
        allowed_mask: Option<(&[u32], u64)>,
        top_logprobs: Option<i32>,
    ) -> Result<(i32, Option<QwTokenLogprobs>), String> {
        let mut tok: i32 = 0;
        let (mask_ptr, mask_id) = match allowed_mask {
            Some((m, id)) => (m.as_ptr(), id),
            None => (ptr::null(), 0),
        };
        let ext_ffi = ext.filter(|e| e.is_active()).map(SamplingExt::as_ffi);
        let ext_ptr = ext_ffi.as_ref().map_or(ptr::null(), |e| e as *const _);
        let mut lp = QwTokenLogprobs::default();
        let (top_k, lp_ptr) = match top_logprobs {
            Some(k) => (k.clamp(0, QW_MAX_TOP_LOGPROBS as c_int), &mut lp as *mut _),
            None => (0, ptr::null_mut()),
        };
        let rc = unsafe {
            qw_batch_sample_seq_ext_cached(
                self.ptr,
                seq_id,
                s,
                ext_ptr,
                mask_ptr,
                mask_id,
                top_k,
                &mut tok,
                lp_ptr,
            )
        };
        if rc != 0 {
            return Err(format!("qw_batch_sample_seq_ext_cached({seq_id}) failed"));
        }
        Ok((tok, top_logprobs.map(|_| lp)))
    }

    pub fn batch_force_tokens(&mut self, seq_id: c_int, tokens: &[i32]) -> Result<(), String> {
        if tokens.is_empty() {
            return Ok(());
        }
        let n = c_int::try_from(tokens.len())
            .map_err(|_| "force_tokens length overflows c_int".to_string())?;
        let rc = unsafe { qw_batch_force_tokens(self.ptr, seq_id, tokens.as_ptr(), n) };
        if rc != 0 {
            return Err(format!(
                "qw_batch_force_tokens(seq={seq_id}, n={n}) failed"
            ));
        }
        Ok(())
    }

    #[allow(dead_code)]
    pub fn batch_decode_step(
        &mut self,
        items: &[QwBatchStepItem],
        out_tokens: &mut [i32],
    ) -> Result<(), String> {
        if items.is_empty() {
            return Ok(());
        }
        if items.len() > QW_MAX_BATCH || out_tokens.len() < items.len() {
            return Err(format!(
                "invalid batch_decode_step len={} out={}",
                items.len(),
                out_tokens.len()
            ));
        }
        let rc = unsafe {
            qw_batch_decode_step(
                self.ptr,
                items.as_ptr(),
                items.len() as c_int,
                out_tokens.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("qw_batch_decode_step(B={}) failed", items.len()));
        }
        Ok(())
    }

    pub fn batch_decode_step_cached(
        &mut self,
        items: &[QwBatchStepItem],
        mask_ids: &[u64],
        out_tokens: &mut [i32],
    ) -> Result<(), String> {
        if items.is_empty() {
            return Ok(());
        }
        if items.len() > QW_MAX_BATCH
            || mask_ids.len() < items.len()
            || out_tokens.len() < items.len()
        {
            return Err(format!(
                "invalid batch_decode_step_cached len={} ids={} out={}",
                items.len(),
                mask_ids.len(),
                out_tokens.len()
            ));
        }
        let rc = unsafe {
            qw_batch_decode_step_cached(
                self.ptr,
                items.as_ptr(),
                mask_ids.as_ptr(),
                items.len() as c_int,
                out_tokens.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!(
                "qw_batch_decode_step_cached(B={}) failed",
                items.len()
            ));
        }
        Ok(())
    }
}

impl Drop for QwenEngine {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { qw_close(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_choose_best_slot_routing_scenarios() {
        // 1. Cold start: both empty -> active slot 0.
        let c = [
            SlotCandidate { pos: 0, lcp: 0, stamp: 0 },
            SlotCandidate { pos: 0, lcp: 0, stamp: 0 },
        ];
        assert_eq!(choose_best_slot(&c, 0), 0);

        // 2. Divergent Session B arrives sharing 17-tok effort header (or 400-tok Pi tools header)
        //    while Session A (12,280 tok) sits in Slot 0 and Slot 1 is empty -> MUST route to empty Slot 1!
        let c_div_17 = [
            SlotCandidate { pos: 12_280, lcp: 17, stamp: 1 },
            SlotCandidate { pos: 0, lcp: 0, stamp: 0 },
        ];
        assert_eq!(choose_best_slot(&c_div_17, 0), 1);

        let c_div_tools = [
            SlotCandidate { pos: 12_280, lcp: 400, stamp: 1 },
            SlotCandidate { pos: 0, lcp: 0, stamp: 0 },
        ];
        assert_eq!(choose_best_slot(&c_div_tools, 0), 1);

        // 3. Continuation / rollback / stripped-thinking in Session A -> stays on Slot 0!
        let c_cont = [
            SlotCandidate { pos: 6_100, lcp: 2_000, stamp: 1 },
            SlotCandidate { pos: 0, lcp: 0, stamp: 0 },
        ];
        assert_eq!(choose_best_slot(&c_cont, 0), 0);

        // 4. Alternating A2 <-> B2 between two warm slots -> hits exact matching slot every time!
        let c_a2 = [
            SlotCandidate { pos: 12_280, lcp: 12_268, stamp: 1 },
            SlotCandidate { pos: 14_877, lcp: 400, stamp: 2 },
        ];
        assert_eq!(choose_best_slot(&c_a2, 1), 0);

        let c_b2 = [
            SlotCandidate { pos: 12_320, lcp: 400, stamp: 3 },
            SlotCandidate { pos: 14_877, lcp: 14_861, stamp: 2 },
        ];
        assert_eq!(choose_best_slot(&c_b2, 0), 1);

        // 5. Third session C when Slot 0 (12k, old stamp=1) & Slot 1 (14k, live stamp=2) are comparable -> evicts LRU Slot 0!
        let c_third_lru = [
            SlotCandidate { pos: 12_000, lcp: 17, stamp: 1 },
            SlotCandidate { pos: 14_000, lcp: 400, stamp: 2 },
        ];
        assert_eq!(choose_best_slot(&c_third_lru, 1), 0);

        // 6. Sequential small subagent 2 when Slot 0 holds 40k main session (stamp=1) and Slot 1 holds 3k subagent 1 (stamp=3)
        //    -> protects 40k main session in Slot 0 and evicts 3k subagent Slot 1!
        let c_protect_main = [
            SlotCandidate { pos: 40_000, lcp: 400, stamp: 1 },
            SlotCandidate { pos: 3_000, lcp: 400, stamp: 3 },
        ];
        assert_eq!(choose_best_slot(&c_protect_main, 1), 1);
    }

    #[test]
    fn test_choose_best_slot_dynamic_n8_and_pinned() {
        // 8 slots: slots 0..3 populated with 4 distinct sessions, slots 4..7 empty.
        let mut c8 = [SlotCandidate { pos: 0, lcp: 0, stamp: 0 }; 8];
        c8[0] = SlotCandidate { pos: 3000, lcp: 20, stamp: 1 };
        c8[1] = SlotCandidate { pos: 3100, lcp: 3050, stamp: 2 };
        c8[2] = SlotCandidate { pos: 2900, lcp: 20, stamp: 3 };
        c8[3] = SlotCandidate { pos: 2800, lcp: 20, stamp: 4 };

        // Exact hit on slot 1 when unpinned -> returns 1!
        let pinned_none = [false; 8];
        assert_eq!(choose_best_slot_ex(&c8, 3, &pinned_none), Some(1));

        // If slot 1 is PINNED by an active batch seq -> MUST pick empty slot 4 instead of stealing slot 1!
        let mut pinned_1 = [false; 8];
        pinned_1[1] = true;
        assert_eq!(choose_best_slot_ex(&c8, 1, &pinned_1), Some(4));

        // All 8 slots full: slot 0 holds 64k main session (oldest stamp=1), slots 1..7 hold 3k sessions.
        // Slot 2 is pinned -> protects 64k slot 0, skips pinned slot 2, evicts LRU unprotected slot 1 (stamp=2)!
        let c8_full = [
            SlotCandidate { pos: 64_000, lcp: 20, stamp: 1 },
            SlotCandidate { pos: 3_000, lcp: 20, stamp: 2 },
            SlotCandidate { pos: 3_000, lcp: 20, stamp: 3 },
            SlotCandidate { pos: 3_000, lcp: 20, stamp: 4 },
            SlotCandidate { pos: 3_000, lcp: 20, stamp: 5 },
            SlotCandidate { pos: 3_000, lcp: 20, stamp: 6 },
            SlotCandidate { pos: 3_000, lcp: 20, stamp: 7 },
            SlotCandidate { pos: 3_000, lcp: 20, stamp: 8 },
        ];
        let mut pinned_2 = [false; 8];
        pinned_2[2] = true;
        assert_eq!(choose_best_slot_ex(&c8_full, 7, &pinned_2), Some(1));

        // If slot 1 is also pinned, evicts slot 3 (stamp=4), STILL protecting 64k slot 0!
        pinned_2[1] = true;
        assert_eq!(choose_best_slot_ex(&c8_full, 7, &pinned_2), Some(3));
    }

    #[test]
    fn test_clamp_slot_lcp_multimodal_and_snapshots() {
        let cached = vec![CachedImageSpan {
            start: 20,
            end: 100,
            hash: "abc".to_string(),
        }];
        let prepped_same = vec![PreppedImage {
            start: 20,
            end: 100,
            grid_h: 16,
            grid_w: 20,
            patches: std::sync::Arc::new(Vec::new()),
            hash: "abc".to_string(),
        }];
        // Snapshot exists at 120 >= 100 -> full LCP=150 preserved.
        assert_eq!(clamp_slot_lcp(150, 160, &cached, &prepped_same, |_| 120), 150);
        // Snapshot evicted below 100 (e.g. sp=10) -> clamps to image start (20) to prevent 1D replay.
        assert_eq!(clamp_slot_lcp(150, 160, &cached, &prepped_same, |_| 10), 20);
        // Swapped image hash -> clamps to image start (20).
        let prepped_diff = vec![PreppedImage {
            start: 20,
            end: 100,
            grid_h: 16,
            grid_w: 20,
            patches: std::sync::Arc::new(Vec::new()),
            hash: "xyz".to_string(),
        }];
        assert_eq!(clamp_slot_lcp(150, 160, &cached, &prepped_diff, |_| 120), 20);
    }
}
