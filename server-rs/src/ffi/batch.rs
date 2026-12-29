use std::ffi::{c_int, c_void};
use std::ptr;
use std::sync::atomic::{AtomicI32, Ordering};

use super::raw::{
    batch_spec_mask_trampoline, qw_batch_active_count, qw_batch_adopt_active, qw_batch_alloc_seq,
    qw_batch_can_use_b1_fast, qw_batch_decode_step, qw_batch_decode_step_cached,
    qw_batch_force_tokens, qw_batch_free_seq, qw_batch_load_radix_prefix, qw_batch_load_slot,
    qw_batch_max, qw_batch_prefill_chunk, qw_batch_prefill_multimodal_chunk,
    qw_batch_promote_seq_to_b1_fast, qw_batch_radix_insert, qw_batch_release_to_b1_fast,
    qw_batch_sample_seq, qw_batch_sample_seq_cached, qw_batch_sample_seq_ext_cached,
    qw_batch_save_to_slot, qw_batch_seq_pos, qw_batch_seq_reset_presence,
    qw_batch_seq_rope_delta, qw_batch_spec_step_cached, qw_radix_match_len, run_parallel_mut,
    BatchSpecMaskCtx, QwBatchSpecItem, QwBatchSpecMaskCb, QwBatchStepItem, QwSampling,
    QwTokenLogprobs, QW_ERR_CANCELLED, QW_MAX_BATCH, QW_MAX_SLOTS, QW_MAX_TOP_LOGPROBS,
};
use super::slots::{choose_best_slot_ex, choose_prefix_load_source, PrefixLoadSource};
use super::telemetry::EngineTelemetry;
use super::types::{CachedImageSpan, EngineErr, PreppedImage, SamplingExt};
use super::QwenEngine;
use crate::grammar::ConstrainedDecoder;

const MIN_RADIX_SLOT_BUDGET_BYTES: usize = 128 * 1024 * 1024;
const RADIX_MIN_TOKENS: i32 = 64;

impl QwenEngine {
    #[inline]
    pub fn batch_max(&self) -> usize {
        unsafe { qw_batch_max(self.ptr) }.clamp(1, QW_MAX_BATCH as c_int) as usize
    }

    /// Pure-CPU lookup of the deepest valid cached Radix prefix length `<= tokens.len()` (0 GPU sync).
    #[inline]
    pub fn radix_match_len(&self, tokens: &[i32]) -> usize {
        if tokens.is_empty() {
            return 0;
        }
        let Ok(n) = c_int::try_from(tokens.len()) else {
            return 0;
        };
        unsafe { qw_radix_match_len(self.ptr, tokens.as_ptr(), n) }.max(0) as usize
    }

    /// Retains an active batch `seq_id`'s current prefix + recurrent checkpoint in the CoW Radix Cache.
    /// Returns `Ok(true)` if Radix retained the full sequence, `Ok(false)` if skipped (e.g. `< 64`
    /// tokens, non-zero M-RoPE delta, BF16 KV, or RAM budget below threshold), or `Err` on failure.
    pub fn batch_radix_insert(&mut self, seq_id: c_int) -> Result<bool, String> {
        let pos = self.batch_seq_pos(seq_id);
        let rope_delta = self.batch_seq_rope_delta(seq_id);
        let rc = unsafe { qw_batch_radix_insert(self.ptr, seq_id) };
        if rc != 0 {
            return Err(format!("qw_batch_radix_insert(seq={seq_id}) failed"));
        }
        if pos < RADIX_MIN_TOKENS || rope_delta != 0 {
            return Ok(false);
        }
        let (_, budget) = self.slot_ram_info();
        if budget < MIN_RADIX_SLOT_BUDGET_BYTES {
            return Ok(false);
        }
        let stats = self.radix_stats();
        let need_blocks = (pos + 3) / 4;
        Ok(stats.nodes > 0 && stats.cached_blocks >= need_blocks)
    }

    pub fn batch_load_radix_prefix(
        &mut self,
        seq_id: c_int,
        tokens: &[i32],
    ) -> Result<usize, String> {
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

    /// Releases an identity `seq 0` back to the `B=1` fast path, clearing `preferred_slot` first
    /// if it holds a parked host-RAM snapshot (`occupied && !is_active`) so C never leaks a stale
    /// duplicate or evicts a protected Tier-0 main session. Returns the actual `self.slot_active()`.
    pub fn batch_release_to_b1_fast(&mut self, preferred_slot: usize) -> Result<usize, String> {
        if !self.batch_can_use_b1_fast(0) {
            return Err("qw_batch_release_to_b1_fast precondition failed".to_string());
        }
        if self.batch_seq_is_active(0) && self.slot_is_parked(preferred_slot) {
            self.slot_clear(preferred_slot)?;
        }
        let rc = unsafe { qw_batch_release_to_b1_fast(self.ptr) };
        if rc != 0 {
            return Err("qw_batch_release_to_b1_fast failed".to_string());
        }
        let active = self.slot_active();
        if active < QW_MAX_SLOTS {
            let keep = self.pos().max(0) as usize;
            self.cached_images[active] = self.seq_cached_images[0]
                .iter()
                .filter(|s| s.end <= keep)
                .cloned()
                .collect();
            self.slot_clock += 1;
            self.slot_stamp[active] = self.slot_clock;
        }
        self.seq_cached_images[0].clear();
        Ok(active)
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

        // Pure-CPU radix prefix check BEFORE touching GPU state: eliminates double-restore
        // (63 MB GDN H2D + free + 63 MB memset + 1.8 GB slot reload) when a parked slot is deeper!
        let radix_avail = if images_meta.is_empty() {
            self.radix_match_len(prompt_tokens)
        } else {
            0
        };
        if let PrefixLoadSource::Radix(_) =
            choose_prefix_load_source(images_meta.is_empty(), radix_avail, slot_lcp)
        {
            let radix_pos = self
                .batch_load_radix_prefix(*seq_id, prompt_tokens)
                .unwrap_or(0);
            if radix_pos > 0 {
                if (*seq_id as usize) < QW_MAX_BATCH {
                    self.seq_cached_images[*seq_id as usize].clear();
                }
                tel.store_radix_stats(&self.radix_stats());
                return Ok((chosen_slot, radix_pos));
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
            0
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
        let n = c_int::try_from(tokens.len()).map_err(|_| {
            format!(
                "batch_prefill_chunk token count {} overflows c_int",
                tokens.len()
            )
        })?;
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

    /// Rebuilds dirty constrained grammar masks across `constraints` using the persistent 3-worker pool.
    pub fn warm_batch_masks(constraints: &mut [Option<&mut ConstrainedDecoder>]) {
        #[derive(Clone, Copy)]
        struct DecPtr(*mut ConstrainedDecoder);
        // SAFETY: `jobs[..n_dirty]` comes from distinct `&mut ConstrainedDecoder` refs in `constraints`.
        unsafe impl Send for DecPtr {}
        let mut jobs = [DecPtr(ptr::null_mut()); QW_MAX_BATCH];
        let mut n_dirty = 0usize;
        for c_opt in constraints.iter_mut() {
            if let Some(c) = c_opt.as_deref_mut() {
                if c.needs_mask_rebuild() && n_dirty < QW_MAX_BATCH {
                    jobs[n_dirty] = DecPtr(c as *mut ConstrainedDecoder);
                    n_dirty += 1;
                }
            }
        }
        if n_dirty > 0 {
            run_parallel_mut(&mut jobs[..n_dirty], |job| {
                let _ = unsafe { &mut *job.0 }.allowed_mask_with_id();
            });
        }
    }

    /// Runs lossless batched speculative decode (`B=1..4`, `D=1` -> `M <= 8` verify) with
    /// persistent-pool parallel row-0 warm-up and overlapped row-1 grammar mask callbacks.
    #[allow(clippy::too_many_arguments)]
    pub fn batch_spec_step_cached(
        &mut self,
        seq_ids: &[c_int],
        tokens: &[i32],
        max_news: &[c_int],
        samplings: &[QwSampling],
        constraints: &mut [Option<&mut ConstrainedDecoder>],
        stop_ids: &[i32],
        out_tokens: &mut [i32],
        out_counts: &mut [c_int],
    ) -> Result<(), String> {
        let n = seq_ids.len();
        if n == 0 {
            return Ok(());
        }
        if n > QW_MAX_BATCH
            || tokens.len() != n
            || max_news.len() != n
            || samplings.len() != n
            || constraints.len() != n
            || out_tokens.len() < n * 2
            || out_counts.len() < n
        {
            return Err(format!("invalid batch_spec_step_cached len={n}"));
        }

        Self::warm_batch_masks(constraints);

        let zero_item = QwBatchSpecItem {
            seq_id: 0,
            token: 0,
            max_new: 1,
            sampling: QwSampling {
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                min_p: 0.0,
                presence_penalty: 0.0,
                seed: 1,
            },
            mask_row0: ptr::null(),
            mask_id_row0: 0,
        };
        let mut items = [zero_item; QW_MAX_BATCH];
        let mut cb_decs: [Option<*mut ConstrainedDecoder>; QW_MAX_BATCH] = [None; QW_MAX_BATCH];
        let mut any_constrained = false;
        for k in 0..n {
            let (mask_ptr, mask_id, dec_ptr) = match constraints[k].as_deref_mut() {
                Some(c) if !c.is_unconstrained() => {
                    any_constrained = true;
                    let (p, id) = c
                        .allowed_mask_with_id()
                        .map_or((ptr::null(), 0), |(m, id)| (m.as_ptr(), id));
                    (p, id, Some(c as *mut ConstrainedDecoder))
                }
                _ => (ptr::null(), 0, None),
            };
            cb_decs[k] = dec_ptr;
            items[k] = QwBatchSpecItem {
                seq_id: seq_ids[k],
                token: tokens[k],
                max_new: max_news[k],
                sampling: samplings[k],
                mask_row0: mask_ptr,
                mask_id_row0: mask_id,
            };
        }

        let mut cb_ctx = BatchSpecMaskCtx {
            decs: cb_decs,
            n_items: n,
        };
        let (mask_cb, mask_ctx) = if any_constrained {
            (
                Some(batch_spec_mask_trampoline as QwBatchSpecMaskCb),
                (&mut cb_ctx as *mut BatchSpecMaskCtx).cast::<c_void>(),
            )
        } else {
            (None, ptr::null_mut())
        };
        let rc = unsafe {
            qw_batch_spec_step_cached(
                self.ptr,
                items.as_ptr(),
                n as c_int,
                stop_ids.as_ptr(),
                stop_ids.len() as c_int,
                mask_cb,
                mask_ctx,
                out_tokens.as_mut_ptr(),
                out_counts.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("qw_batch_spec_step_cached(B={n}) failed"));
        }
        Ok(())
    }
}
