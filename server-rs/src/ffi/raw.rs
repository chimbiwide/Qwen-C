use std::ffi::{c_char, c_float, c_int, c_void};
use std::ptr;
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::grammar::ConstrainedDecoder;
use crate::tokenizer::THINK_END_ID;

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
#[derive(Debug, Clone, Copy)]
pub struct QwBatchSpecItem {
    pub seq_id: c_int,
    pub token: i32,
    pub max_new: c_int,
    pub sampling: QwSampling,
    pub mask_row0: *const u32,
    pub mask_id_row0: u64,
}

pub(super) type QwBatchSpecMaskCb = extern "C" fn(
    ctx: *mut c_void,
    n_items: c_int,
    draft_tokens: *const i32,
    out_masks_r1: *mut *const u32,
    out_mask_ids_r1: *mut u64,
) -> c_int;

const MASK_POOL_WORKERS: usize = 3;

struct MaskPoolState {
    generation: u64,
    job_fn: Option<unsafe fn(*mut u8, usize)>,
    job_ctx: *mut u8,
    n_workers_active: usize,
    completed: usize,
    panicked: bool,
}

// SAFETY: `MaskPoolState` is only accessed under `MaskPoolShared::state`, and `run_indexed`
// joins all active workers before returning or unwinding, keeping `job_ctx` valid throughout.
unsafe impl Send for MaskPoolState {}

struct MaskPoolShared {
    state: Mutex<MaskPoolState>,
    work_cv: Condvar,
    done_cv: Condvar,
}

struct MaskWorkerPool {
    call_lock: Mutex<()>,
    shared: Arc<MaskPoolShared>,
    n_workers: usize,
}

impl MaskWorkerPool {
    fn new() -> Self {
        let shared = Arc::new(MaskPoolShared {
            state: Mutex::new(MaskPoolState {
                generation: 0,
                job_fn: None,
                job_ctx: ptr::null_mut(),
                n_workers_active: 0,
                completed: 0,
                panicked: false,
            }),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
        });
        let mut n_workers = 0usize;
        for worker_idx in 0..MASK_POOL_WORKERS {
            let sh = Arc::clone(&shared);
            let spawn_res = std::thread::Builder::new()
                .name(format!("qwen-mask-{}", worker_idx + 1))
                .spawn(move || {
                    let mut last_gen = 0u64;
                    loop {
                        let (f, ctx, task_idx) = {
                            let mut st = sh.state.lock().unwrap_or_else(|e| e.into_inner());
                            while st.generation == last_gen || worker_idx >= st.n_workers_active {
                                st = sh.work_cv.wait(st).unwrap_or_else(|e| e.into_inner());
                            }
                            last_gen = st.generation;
                            (st.job_fn.unwrap(), st.job_ctx, worker_idx + 1)
                        };
                        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                            f(ctx, task_idx);
                        }));
                        let mut st = sh.state.lock().unwrap_or_else(|e| e.into_inner());
                        if res.is_err() {
                            st.panicked = true;
                        }
                        st.completed += 1;
                        if st.completed == st.n_workers_active {
                            sh.done_cv.notify_one();
                        }
                    }
                });
            if spawn_res.is_ok() {
                n_workers += 1;
            } else {
                break;
            }
        }
        Self {
            call_lock: Mutex::new(()),
            shared,
            n_workers,
        }
    }

    fn run_indexed<F: Fn(usize) + Sync>(&self, n_tasks: usize, f: F) {
        if n_tasks == 0 {
            return;
        }
        if n_tasks == 1 || self.n_workers == 0 {
            for idx in 0..n_tasks {
                f(idx);
            }
            return;
        }
        unsafe fn trampoline<F: Fn(usize) + Sync>(ctx: *mut u8, idx: usize) {
            let func = &*(ctx as *const F);
            func(idx);
        }

        let n_bg = (n_tasks - 1).min(self.n_workers);
        let _call_guard = self.call_lock.lock().unwrap_or_else(|e| e.into_inner());

        struct JoinGuard<'a> {
            shared: &'a MaskPoolShared,
            n_bg: usize,
            finished: bool,
        }
        impl JoinGuard<'_> {
            fn wait_and_clear(&mut self) -> bool {
                if self.finished {
                    return false;
                }
                let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
                while st.completed < self.n_bg {
                    st = self.shared.done_cv.wait(st).unwrap_or_else(|e| e.into_inner());
                }
                let panicked = st.panicked;
                st.job_fn = None;
                st.job_ctx = ptr::null_mut();
                st.n_workers_active = 0;
                self.finished = true;
                panicked
            }
        }
        impl Drop for JoinGuard<'_> {
            fn drop(&mut self) {
                let _ = self.wait_and_clear();
            }
        }

        {
            let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            st.job_fn = Some(trampoline::<F>);
            st.job_ctx = (&f as *const F) as *mut u8;
            st.n_workers_active = n_bg;
            st.completed = 0;
            st.panicked = false;
            st.generation = st.generation.wrapping_add(1);
            self.shared.work_cv.notify_all();
        }

        let mut join_guard = JoinGuard {
            shared: &self.shared,
            n_bg,
            finished: false,
        };
        f(0);
        for idx in (n_bg + 1)..n_tasks {
            f(idx);
        }
        if join_guard.wait_and_clear() {
            panic!("mask worker thread panicked");
        }
    }
}

fn mask_pool() -> &'static MaskWorkerPool {
    static POOL: OnceLock<MaskWorkerPool> = OnceLock::new();
    POOL.get_or_init(MaskWorkerPool::new)
}

/// Runs `f(&mut items[i])` across the caller thread plus up to 3 persistent worker threads
/// without spawning OS threads or heap-allocating per step.
pub(crate) fn run_parallel_mut<T: Send, F: Fn(&mut T) + Sync>(items: &mut [T], f: F) {
    let n = items.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        f(&mut items[0]);
        return;
    }
    struct SlicePtr<T>(*mut T);
    impl<T> SlicePtr<T> {
        #[inline]
        fn ptr(&self) -> *mut T {
            self.0
        }
    }
    // SAFETY: `items` is exclusively borrowed for the synchronous duration of `run_indexed`,
    // `T: Send`, and each task index `i in 0..n` mutates strictly disjoint `&mut items[i]`.
    unsafe impl<T: Send> Sync for SlicePtr<T> {}
    let base = SlicePtr(items.as_mut_ptr());
    let f_ref = &f;
    mask_pool().run_indexed(n, move |i| {
        let elem = unsafe { &mut *base.ptr().add(i) };
        f_ref(elem);
    });
}

pub(super) struct BatchSpecMaskCtx {
    pub(super) decs: [Option<*mut ConstrainedDecoder>; QW_MAX_BATCH],
    pub(super) n_items: usize,
}

pub(super) extern "C" fn batch_spec_mask_trampoline(
    ctx: *mut c_void,
    n_items: c_int,
    draft_tokens: *const i32,
    out_masks_r1: *mut *const u32,
    out_mask_ids_r1: *mut u64,
) -> c_int {
    if ctx.is_null() || out_masks_r1.is_null() || n_items < 0 || (n_items as usize) > QW_MAX_BATCH {
        return -1;
    }
    let cb_ctx = unsafe { &mut *(ctx as *mut BatchSpecMaskCtx) };
    let n = n_items as usize;
    if n > cb_ctx.n_items {
        return -1;
    }
    let masks_out = unsafe { std::slice::from_raw_parts_mut(out_masks_r1, n) };
    let mut local_ids = [0u64; QW_MAX_BATCH];
    let ids_out = if out_mask_ids_r1.is_null() {
        &mut local_ids[..n]
    } else {
        unsafe { std::slice::from_raw_parts_mut(out_mask_ids_r1, n) }
    };
    for k in 0..n {
        masks_out[k] = ptr::null();
        ids_out[k] = 0;
    }
    if n == 0 || draft_tokens.is_null() {
        return 0;
    }
    let drafts = unsafe { std::slice::from_raw_parts(draft_tokens, n) };

    #[derive(Clone, Copy)]
    struct DynWork {
        idx: usize,
        dec: *mut ConstrainedDecoder,
        draft: i32,
        mask: *const u32,
        mask_id: u64,
    }
    // SAFETY: Each `DynWork` points to a distinct `ConstrainedDecoder` mutably borrowed across
    // `qw_batch_spec_step_cached`, and `ConstrainedDecoder: Send`.
    unsafe impl Send for DynWork {}

    let mut dyn_jobs = [DynWork {
        idx: 0,
        dec: ptr::null_mut(),
        draft: -1,
        mask: ptr::null(),
        mask_id: 0,
    }; QW_MAX_BATCH];
    let mut n_dyn = 0usize;

    for b in 0..n {
        let dtok = drafts[b];
        if dtok < 0 {
            continue;
        }
        let Some(dec_ptr) = cb_ctx.decs[b] else {
            continue;
        };
        let dec = unsafe { &mut *dec_ptr };
        if dec.is_unconstrained() {
            continue;
        }
        if dec.is_in_thinking() && dtok != THINK_END_ID {
            let mut m = [ptr::null(); 2];
            let mut ids = [0u64; 2];
            dec.fill_spec_masks(&[dtok], &mut m, &mut ids);
            masks_out[b] = m[1];
            ids_out[b] = ids[1];
        } else {
            dyn_jobs[n_dyn] = DynWork {
                idx: b,
                dec: dec_ptr,
                draft: dtok,
                mask: ptr::null(),
                mask_id: 0,
            };
            n_dyn += 1;
        }
    }

    if n_dyn > 0 {
        run_parallel_mut(&mut dyn_jobs[..n_dyn], |job| {
            let dec = unsafe { &mut *job.dec };
            let mut m = [ptr::null(); 2];
            let mut ids = [0u64; 2];
            dec.fill_spec_masks(&[job.draft], &mut m, &mut ids);
            job.mask = m[1];
            job.mask_id = ids[1];
        });
        for job in &dyn_jobs[..n_dyn] {
            masks_out[job.idx] = job.mask;
            ids_out[job.idx] = job.mask_id;
        }
    }
    0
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
    pub(super) fn qw_batch_spec_step_cached(
        e: *mut QwEngineOpaque,
        items: *const QwBatchSpecItem,
        n_items: c_int,
        stop_ids: *const i32,
        n_stop_ids: c_int,
        mask_cb: Option<QwBatchSpecMaskCb>,
        mask_ctx: *mut c_void,
        out_tokens: *mut i32,
        out_counts: *mut c_int,
    ) -> c_int;
}
