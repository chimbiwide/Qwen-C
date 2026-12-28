use std::ffi::c_int;
use std::ptr;
use std::sync::atomic::{AtomicI32, Ordering};

use super::raw::{
    qw_batch_active_count, qw_batch_adopt_active, qw_batch_alloc_seq, qw_batch_can_use_b1_fast,
    qw_batch_decode_step, qw_batch_decode_step_cached, qw_batch_force_tokens, qw_batch_free_seq,
    qw_batch_load_radix_prefix, qw_batch_load_slot, qw_batch_max, qw_batch_prefill_chunk,
    qw_batch_prefill_multimodal_chunk, qw_batch_promote_seq_to_b1_fast,
    qw_batch_release_to_b1_fast, qw_batch_sample_seq, qw_batch_sample_seq_cached,
    qw_batch_sample_seq_ext_cached, qw_batch_save_to_slot, qw_batch_seq_pos,
    qw_batch_seq_reset_presence, qw_batch_seq_rope_delta, QwBatchStepItem, QwSampling,
    QwTokenLogprobs, QW_ERR_CANCELLED, QW_MAX_BATCH, QW_MAX_SLOTS, QW_MAX_TOP_LOGPROBS,
};
use super::slots::choose_best_slot_ex;
use super::telemetry::EngineTelemetry;
use super::types::{CachedImageSpan, EngineErr, PreppedImage, SamplingExt};
use super::QwenEngine;

impl QwenEngine {
    #[inline]
    pub fn batch_max(&self) -> usize {
        unsafe { qw_batch_max(self.ptr) }.clamp(1, QW_MAX_BATCH as c_int) as usize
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
}
