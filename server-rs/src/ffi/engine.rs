use std::ffi::{c_int, c_void, CString};
use std::ptr;
use std::sync::atomic::{AtomicI32, Ordering};

use super::raw::{
    qw_close, qw_compute_logprobs, qw_decode, qw_enable_vision, qw_encode_image, qw_open, qw_pos,
    qw_prefill_cancellable, qw_prefill_multimodal_cancellable, qw_reset_presence, qw_rope_delta,
    qw_sample_ext_cached, qw_sample_masked, qw_sample_masked_cached, qw_save_snapshot,
    qw_set_mtp_adaptive, qw_set_mtp_shortlist, qw_set_prompt_lookup, qw_slot_clear,
    qw_slot_set_ram_budget, qw_slot_switch, qw_spec_step, qw_spec_step_masked, qw_truncate,
    qw_weights_prefetch_vision_discard, qw_weights_prefetch_vision_start, spec_mask_trampoline,
    QwOptions, QwSampling, QwTokenLogprobs, QW_ERR_CANCELLED, QW_MAX_SLOTS, QW_MAX_TOP_LOGPROBS,
    QW_SPEC_MAX_OUT, STOP_TOKEN_IDS, VISION_VRAM_RESERVE_BYTES,
};
use super::slots::{choose_best_slot_ex, should_use_b1_radix_prefix};
use super::telemetry::EngineTelemetry;
use super::types::{
    CachedImageSpan, EngineErr, PreparePromptOut, PreppedImage, SamplingExt, SpecStepOut,
};
use super::QwenEngine;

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

    fn prefill_text_suffix_b1(
        &mut self,
        prompt_tokens: &[i32],
        suffix_start: usize,
        system_prefix_len: usize,
        allow_split: bool,
        cancel_flag: &AtomicI32,
        tel: &EngineTelemetry,
    ) -> Result<(), EngineErr> {
        let split_sys = allow_split
            && system_prefix_len >= 64
            && suffix_start < system_prefix_len
            && system_prefix_len < prompt_tokens.len();
        let pf_res = if split_sys {
            self.prefill_cancellable(&prompt_tokens[suffix_start..system_prefix_len], cancel_flag)
                .and_then(|()| {
                    self.prefill_cancellable(&prompt_tokens[system_prefix_len..], cancel_flag)
                })
        } else {
            self.prefill_cancellable(&prompt_tokens[suffix_start..], cancel_flag)
        };
        if let Err(e) = pf_res {
            if !matches!(e, EngineErr::Cancelled) && self.truncate(suffix_start as i32).is_err() {
                let _ = self.truncate(0);
            }
            self.sync_slot_telemetry(tel);
            return Err(e);
        }
        Ok(())
    }

    fn prepare_prompt_from_radix(
        &mut self,
        prompt_tokens: &[i32],
        system_prefix_len: usize,
        prev_slot: usize,
        chosen_slot: usize,
        cancel_flag: &AtomicI32,
        tel: &EngineTelemetry,
    ) -> Result<Option<PreparePromptOut>, EngineErr> {
        if self.pos() > 0 && chosen_slot != prev_slot {
            self.park_active_slot_for_batch(tel)?;
        }
        let seq0 = self.batch_alloc_seq()?;
        let radix_pos = match self.batch_load_radix_prefix(seq0, prompt_tokens) {
            Ok(p) if p > 0 => p.min(prompt_tokens.len()),
            Ok(_) => {
                let _ = self.batch_free_seq(seq0);
                return Ok(None);
            }
            Err(e) => {
                let _ = self.batch_free_seq(seq0);
                return Err(EngineErr::Msg(e));
            }
        };
        tel.store_radix_stats(&self.radix_stats());
        let suffix = &prompt_tokens[radix_pos..];
        let slot_out = if seq0 == 0 && self.batch_can_use_b1_fast(0) {
            let active = self.batch_release_to_b1_fast(chosen_slot)?;
            self.cached_images[active].clear();
            if !suffix.is_empty() {
                self.prefill_text_suffix_b1(
                    prompt_tokens,
                    radix_pos,
                    system_prefix_len,
                    true,
                    cancel_flag,
                    tel,
                )?;
                self.save_snapshot()?;
            }
            active
        } else {
            // Non-identity Radix blocks (e.g. from prior batch seq 1..3): prefill suffix in
            // batch seq0 so runner_b1 hands off directly to Batched(B=1) with zero KV host copy.
            if !suffix.is_empty() {
                let split_sys = system_prefix_len >= 64
                    && radix_pos < system_prefix_len
                    && system_prefix_len < prompt_tokens.len();
                let pf_res = if split_sys {
                    self.batch_prefill_chunk(seq0, &prompt_tokens[radix_pos..system_prefix_len], true, cancel_flag)
                        .and_then(|()| {
                            self.batch_prefill_chunk(seq0, &prompt_tokens[system_prefix_len..], true, cancel_flag)
                        })
                } else {
                    self.batch_prefill_chunk(seq0, suffix, true, cancel_flag)
                };
                if let Err(e) = pf_res {
                    let _ = self.batch_free_seq(seq0);
                    self.sync_slot_telemetry(tel);
                    return Err(e);
                }
            }
            chosen_slot
        };

        self.slot_clock += 1;
        self.slot_stamp[slot_out] = self.slot_clock;
        self.sync_slot_telemetry(tel);
        tel.last_prefix_reused
            .store(radix_pos as u64, Ordering::Relaxed);
        tel.last_prefilled
            .store(suffix.len() as u64, Ordering::Relaxed);
        Ok(Some(PreparePromptOut {
            cached_tokens: radix_pos,
            prefilled_tokens: suffix.len(),
            slot_id: slot_out,
            switched_from: (slot_out != prev_slot).then_some(prev_slot),
        }))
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
        let (mut cands, mut n_slots) = self.eval_slot_candidates(prompt_tokens, images_meta)?;
        let mut chosen_slot = choose_best_slot_ex(&cands[..n_slots], prev_slot, &[]).unwrap_or(0);
        let best_slot_lcp = cands[..n_slots].iter().map(|c| c.lcp).max().unwrap_or(0);
        let live_pos0 = self.pos().max(0) as usize;
        let best_slot_is_live = chosen_slot == prev_slot
            && cands[chosen_slot].pos > 0
            && live_pos0 == cands[chosen_slot].pos;

        let batch_ok = self.batch_max() > 1;
        let radix_avail = if images_meta.is_empty() && batch_ok {
            self.radix_match_len(prompt_tokens)
        } else {
            0
        };
        if should_use_b1_radix_prefix(
            images_meta.is_empty(),
            batch_ok,
            best_slot_is_live,
            radix_avail,
            best_slot_lcp,
        )
        {
            if let Some(out) = self.prepare_prompt_from_radix(
                prompt_tokens,
                system_prefix_len,
                prev_slot,
                chosen_slot,
                cancel_flag,
                tel,
            )? {
                return Ok(out);
            }
            // Refresh candidates if radix load defensively fell back to 0 after slot parking.
            let refreshed = self.eval_slot_candidates(prompt_tokens, images_meta)?;
            cands = refreshed.0;
            n_slots = refreshed.1;
            chosen_slot = choose_best_slot_ex(&cands[..n_slots], self.slot_active(), &[]).unwrap_or(0);
        }

        let prev_slot = self.slot_active();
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
                self.prefill_text_suffix_b1(
                    prompt_tokens,
                    suffix_start,
                    system_prefix_len,
                    images_meta.is_empty(),
                    cancel_flag,
                    tel,
                )?;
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
}

impl Drop for QwenEngine {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { qw_close(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}
