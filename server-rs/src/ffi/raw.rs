use std::ffi::{c_char, c_float, c_int, c_void};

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

pub(super) type QwSpecMaskCb = extern "C" fn(
    ctx: *mut c_void,
    draft_tokens: *const i32,
    n_draft: c_int,
    out_masks: *mut *const u32,
    out_mask_ids: *mut u64,
) -> c_int;

pub(super) extern "C" fn spec_mask_trampoline(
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
    pub(super) fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> c_int;
    pub(super) fn qw_weights_prefetch_vision_start(weights_dir: *const c_char);
    pub(super) fn qw_weights_prefetch_vision_discard();
    pub(super) fn qw_open(weights_dir: *const c_char, opt: *const QwOptions) -> *mut QwEngineOpaque;
    pub(super) fn qw_close(e: *mut QwEngineOpaque);
    pub(super) fn qw_pos(e: *const QwEngineOpaque) -> c_int;
    pub(super) fn qw_truncate(e: *mut QwEngineOpaque, n_tokens: c_int) -> c_int;
    pub(super) fn qw_save_snapshot(e: *mut QwEngineOpaque) -> c_int;
    pub(super) fn qw_slot_count(e: *const QwEngineOpaque) -> c_int;
    pub(super) fn qw_slot_active(e: *const QwEngineOpaque) -> c_int;
    pub(super) fn qw_slot_pos(e: *const QwEngineOpaque, slot_id: c_int) -> c_int;
    pub(super) fn qw_slot_prefix_match(
        e: *const QwEngineOpaque,
        slot_id: c_int,
        tokens: *const i32,
        n: c_int,
    ) -> c_int;
    pub(super) fn qw_slot_snapshot_pos_le(
        e: *const QwEngineOpaque,
        slot_id: c_int,
        pos: c_int,
    ) -> c_int;
    pub(super) fn qw_slot_switch(e: *mut QwEngineOpaque, slot_id: c_int) -> c_int;
    pub(super) fn qw_slot_clear(e: *mut QwEngineOpaque, slot_id: c_int) -> c_int;
    pub(super) fn qw_slot_set_ram_budget(e: *mut QwEngineOpaque, max_bytes: usize) -> c_int;
    pub(super) fn qw_slot_ram_info(
        e: *const QwEngineOpaque,
        used_bytes: *mut usize,
        budget_bytes: *mut usize,
    ) -> c_int;
    pub(super) fn qw_slot_info(
        e: *const QwEngineOpaque,
        slot_id: c_int,
        out_occupied: *mut c_int,
        out_pos: *mut c_int,
        out_is_active: *mut c_int,
        out_lru: *mut u64,
        out_ram_bytes: *mut usize,
    ) -> c_int;
    pub(super) fn qw_radix_stats(
        e: *const QwEngineOpaque,
        out_nodes: *mut c_int,
        out_cached_blocks: *mut c_int,
        out_shared_blocks: *mut c_int,
        out_hits: *mut u64,
        out_hit_tokens: *mut u64,
    ) -> c_int;
    pub(super) fn qw_radix_clear(e: *mut QwEngineOpaque) -> c_int;
    pub(super) fn qw_radix_match_len(
        e: *const QwEngineOpaque,
        tokens: *const i32,
        n: c_int,
    ) -> c_int;
    pub(super) fn qw_batch_radix_insert(e: *mut QwEngineOpaque, seq_id: c_int) -> c_int;
    pub(super) fn qw_batch_load_radix_prefix(
        e: *mut QwEngineOpaque,
        seq_id: c_int,
        tokens: *const i32,
        n: c_int,
    ) -> c_int;
    pub(super) fn qw_prefill_cancellable(
        e: *mut QwEngineOpaque,
        tokens: *const i32,
        n: c_int,
        cancel_flag: *const c_int,
    ) -> c_int;
    pub(super) fn qw_decode(e: *mut QwEngineOpaque, token: i32) -> c_int;
    pub(super) fn qw_sample_masked(
        e: *mut QwEngineOpaque,
        s: *const QwSampling,
        allowed_mask: *const u32,
        token: *mut i32,
    ) -> c_int;
    pub(super) fn qw_sample_masked_cached(
        e: *mut QwEngineOpaque,
        s: *const QwSampling,
        allowed_mask: *const u32,
        mask_id: u64,
        token: *mut i32,
    ) -> c_int;
    pub(super) fn qw_sample_ext_cached(
        e: *mut QwEngineOpaque,
        s: *const QwSampling,
        ext: *const QwSamplingExt,
        allowed_mask: *const u32,
        mask_id: u64,
        top_logprobs: c_int,
        token: *mut i32,
        out_lp: *mut QwTokenLogprobs,
    ) -> c_int;
    pub(super) fn qw_compute_logprobs(
        e: *mut QwEngineOpaque,
        seq_id: c_int,
        allowed_mask: *const u32,
        mask_id: u64,
        chosen_token: i32,
        top_logprobs: c_int,
        out_lp: *mut QwTokenLogprobs,
    ) -> c_int;
    pub(super) fn qw_reset_presence(e: *mut QwEngineOpaque) -> c_int;
    pub(super) fn qw_mem_info(
        e: *const QwEngineOpaque,
        vram_used_bytes: *mut usize,
        vram_total_bytes: *mut usize,
        host_rss_bytes: *mut usize,
        n_snapshots: *mut c_int,
    ) -> c_int;
    pub(super) fn qw_spec_step(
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
    pub(super) fn qw_spec_step_masked(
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
    pub(super) fn qw_set_mtp_adaptive(
        e: *mut QwEngineOpaque,
        max_draft_steps: c_int,
        min_top1_prob: c_float,
    ) -> c_int;
    pub(super) fn qw_get_spec_stats(e: *const QwEngineOpaque, out: *mut QwSpecStats) -> c_int;
    pub(super) fn qw_set_prompt_lookup(e: *mut QwEngineOpaque, enable: c_int) -> c_int;
    pub(super) fn qw_set_mtp_shortlist(e: *mut QwEngineOpaque, v_short: c_int) -> c_int;
    pub(super) fn qw_enable_vision(e: *mut QwEngineOpaque, weights_dir: *const c_char) -> c_int;
    pub(super) fn qw_rope_delta(e: *const QwEngineOpaque) -> c_int;
    pub(super) fn qw_encode_image(
        e: *mut QwEngineOpaque,
        patches_bf16: *const u16,
        grid_h: c_int,
        grid_w: c_int,
        out_embeds_bf16: *mut u16,
    ) -> c_int;
    pub(super) fn qw_prefill_multimodal_cancellable(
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
    pub(super) fn qw_batch_max(e: *const QwEngineOpaque) -> c_int;
    pub(super) fn qw_batch_active_count(e: *const QwEngineOpaque) -> c_int;
    pub(super) fn qw_batch_adopt_active(e: *mut QwEngineOpaque) -> c_int;
    pub(super) fn qw_batch_alloc_seq(e: *mut QwEngineOpaque) -> c_int;
    pub(super) fn qw_batch_free_seq(e: *mut QwEngineOpaque, seq_id: c_int) -> c_int;
    pub(super) fn qw_batch_seq_pos(e: *const QwEngineOpaque, seq_id: c_int) -> c_int;
    pub(super) fn qw_batch_seq_rope_delta(e: *const QwEngineOpaque, seq_id: c_int) -> c_int;
    pub(super) fn qw_batch_seq_reset_presence(e: *mut QwEngineOpaque, seq_id: c_int) -> c_int;
    pub(super) fn qw_batch_can_use_b1_fast(e: *const QwEngineOpaque, seq_id: c_int) -> c_int;
    pub(super) fn qw_batch_release_to_b1_fast(e: *mut QwEngineOpaque) -> c_int;
    pub(super) fn qw_batch_promote_seq_to_b1_fast(
        e: *mut QwEngineOpaque,
        seq_id: c_int,
        slot_id: c_int,
    ) -> c_int;
    pub(super) fn qw_batch_load_slot(
        e: *mut QwEngineOpaque,
        seq_id: c_int,
        slot_id: c_int,
        max_pos: c_int,
    ) -> c_int;
    pub(super) fn qw_batch_save_to_slot(
        e: *mut QwEngineOpaque,
        seq_id: c_int,
        slot_id: c_int,
    ) -> c_int;
    pub(super) fn qw_batch_prefill_chunk(
        e: *mut QwEngineOpaque,
        seq_id: c_int,
        tokens: *const i32,
        n: c_int,
        compute_logits: c_int,
        cancel_flag: *const c_int,
    ) -> c_int;
    pub(super) fn qw_batch_prefill_multimodal_chunk(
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
    pub(super) fn qw_batch_sample_seq(
        e: *mut QwEngineOpaque,
        seq_id: c_int,
        s: *const QwSampling,
        allowed_mask: *const u32,
        out_token: *mut i32,
    ) -> c_int;
    pub(super) fn qw_batch_sample_seq_cached(
        e: *mut QwEngineOpaque,
        seq_id: c_int,
        s: *const QwSampling,
        allowed_mask: *const u32,
        mask_id: u64,
        out_token: *mut i32,
    ) -> c_int;
    pub(super) fn qw_batch_sample_seq_ext_cached(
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
    pub(super) fn qw_batch_force_tokens(
        e: *mut QwEngineOpaque,
        seq_id: c_int,
        tokens: *const i32,
        n_tokens: c_int,
    ) -> c_int;
    pub(super) fn qw_batch_decode_step(
        e: *mut QwEngineOpaque,
        items: *const QwBatchStepItem,
        n_items: c_int,
        out_tokens: *mut i32,
    ) -> c_int;
    pub(super) fn qw_batch_decode_step_cached(
        e: *mut QwEngineOpaque,
        items: *const QwBatchStepItem,
        mask_ids: *const u64,
        n_items: c_int,
        out_tokens: *mut i32,
    ) -> c_int;
}
