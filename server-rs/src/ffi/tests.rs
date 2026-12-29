use std::collections::HashSet;
use std::ffi::{c_int, c_void};
use std::mem::{align_of, offset_of, size_of};
use std::ptr;
use std::sync::Arc;
use std::thread::ThreadId;

use super::raw::{
    batch_spec_mask_trampoline, run_parallel_mut, BatchSpecMaskCtx, QwBatchSpecItem, QwSampling,
    QW_MAX_BATCH,
};
use super::slots::{
    choose_best_slot, choose_best_slot_ex, choose_prefix_load_source, clamp_slot_lcp,
    should_clear_parked_slot_before_b1_release, should_use_b1_radix_prefix, PrefixLoadSource,
    SlotCandidate, B1_RADIX_MIN_ADVANTAGE,
};
use super::types::{CachedImageSpan, PreppedImage};
use super::QwenEngine;
use crate::grammar::{
    ConstrainedDecoder, ConstraintMode, SpecialTokenIds, VocabGrammarIndex, MASK_ID_THINKING,
};
use crate::tokenizer::THINK_END_ID;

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

#[test]
fn test_batch_spec_item_c_abi_layout() {
    assert_eq!(align_of::<QwSampling>(), 8);
    assert_eq!(size_of::<QwSampling>(), 32);
    assert_eq!(align_of::<QwBatchSpecItem>(), 8);
    assert_eq!(size_of::<QwBatchSpecItem>(), 64);
    assert_eq!(offset_of!(QwBatchSpecItem, seq_id), 0);
    assert_eq!(offset_of!(QwBatchSpecItem, token), 4);
    assert_eq!(offset_of!(QwBatchSpecItem, max_new), 8);
    assert_eq!(offset_of!(QwBatchSpecItem, sampling), 16);
    assert_eq!(offset_of!(QwBatchSpecItem, mask_row0), 48);
    assert_eq!(offset_of!(QwBatchSpecItem, mask_id_row0), 56);
}

#[test]
fn test_choose_prefix_load_source_eliminates_double_restore() {
    // Text-only tie prefers zero-copy GPU Radix over host-RAM slot copy.
    assert_eq!(
        choose_prefix_load_source(true, 85_000, 85_000),
        PrefixLoadSource::Radix(85_000)
    );
    // Text-only Radix strictly deeper -> Radix.
    assert_eq!(
        choose_prefix_load_source(true, 85_000, 2_000),
        PrefixLoadSource::Radix(85_000)
    );
    // Text-only parked slot strictly deeper -> directly Slot (never loads & discards Radix).
    assert_eq!(
        choose_prefix_load_source(true, 2_000, 85_000),
        PrefixLoadSource::Slot(85_000)
    );
    // Multimodal prompts never use text-only Radix cache even when radix_avail is larger.
    assert_eq!(
        choose_prefix_load_source(false, 85_000, 4_000),
        PrefixLoadSource::Slot(4_000)
    );
    assert_eq!(
        choose_prefix_load_source(false, 85_000, 0),
        PrefixLoadSource::Fresh
    );
    // Cold start -> Fresh.
    assert_eq!(choose_prefix_load_source(true, 0, 0), PrefixLoadSource::Fresh);
}

#[test]
fn test_should_use_b1_radix_prefix_threshold() {
    assert_eq!(B1_RADIX_MIN_ADVANTAGE, 64);
    // Live GPU slot (`best_slot_is_live = true`): requires >= 64-token advantage over live slot.
    assert!(should_use_b1_radix_prefix(true, true, true, 64, 0));
    assert!(!should_use_b1_radix_prefix(true, true, true, 63, 0));
    assert!(should_use_b1_radix_prefix(true, true, true, 1064, 1000));
    assert!(!should_use_b1_radix_prefix(true, true, true, 1063, 1000));
    assert!(!should_use_b1_radix_prefix(true, true, true, 1164, 1164));
    // Parked host-RAM or empty slots (`best_slot_is_live = false`): prefers zero-copy GPU Radix
    // whenever radix_avail >= 24 and radix_avail >= best_slot_lcp (including exact ties!).
    assert!(should_use_b1_radix_prefix(true, true, false, 1164, 1164));
    assert!(should_use_b1_radix_prefix(true, true, false, 24, 0));
    assert!(!should_use_b1_radix_prefix(true, true, false, 23, 0));
    assert!(!should_use_b1_radix_prefix(true, true, false, 1000, 1001));
    // Multimodal or non-batch (BF16) never triggers B=1 radix path.
    assert!(!should_use_b1_radix_prefix(false, true, false, 85_000, 0));
    assert!(!should_use_b1_radix_prefix(true, false, false, 85_000, 0));
    // Overflow guard against saturating_add wraparound.
    assert!(!should_use_b1_radix_prefix(true, true, true, usize::MAX, usize::MAX));
}

#[test]
fn test_should_clear_parked_slot_before_b1_release_guards_live_state() {
    // Parked host-RAM slot (`occupied && !is_active`) MUST be cleared before B=1 release.
    assert!(should_clear_parked_slot_before_b1_release(true, false));
    // Live active GPU slot (`is_active == true`) MUST NEVER be cleared (would trigger qw_engine_reset).
    assert!(!should_clear_parked_slot_before_b1_release(true, true));
    assert!(!should_clear_parked_slot_before_b1_release(false, true));
    // Empty unoccupied slot needs no clear.
    assert!(!should_clear_parked_slot_before_b1_release(false, false));
}

#[test]
fn test_persistent_mask_worker_pool_parallel_and_thread_reuse() {
    // Edge sizes: 0, 1, 2, 3, 4, and >4 overflow items.
    for len in [0usize, 1, 2, 3, 4, 8] {
        let mut vals: Vec<usize> = (0..len).collect();
        run_parallel_mut(&mut vals, |v| *v = (*v + 1) * 7);
        let expect: Vec<usize> = (0..len).map(|i| (i + 1) * 7).collect();
        assert_eq!(vals, expect);
    }

    // Repeated 4-way calls must reuse the same persistent workers (never spawn OS threads per step).
    let mut seen_tids: HashSet<ThreadId> = HashSet::new();
    for iter in 0..120usize {
        let mut slots: [(usize, Option<ThreadId>); 4] =
            [(iter, None), (iter + 1, None), (iter + 2, None), (iter + 3, None)];
        run_parallel_mut(&mut slots, |(v, tid)| {
            *v = v.wrapping_mul(3).wrapping_add(1);
            *tid = Some(std::thread::current().id());
        });
        for (i, &(v, tid)) in slots.iter().enumerate() {
            assert_eq!(v, (iter + i) * 3 + 1);
            seen_tids.insert(tid.unwrap());
        }
    }
    assert!(
        seen_tids.len() <= QW_MAX_BATCH,
        "expected <= {QW_MAX_BATCH} persistent threads across 120 runs, saw {}",
        seen_tids.len()
    );

    // Concurrent callers serialize cleanly via `call_lock`.
    std::thread::scope(|sc| {
        for base in [100usize, 200] {
            sc.spawn(move || {
                for r in 0..40usize {
                    let mut arr = [base + r, base + r + 1, base + r + 2, base + r + 3];
                    run_parallel_mut(&mut arr, |x| *x += 10);
                    assert_eq!(arr, [base + r + 10, base + r + 11, base + r + 12, base + r + 13]);
                }
            });
        }
    });
}

#[test]
fn test_warm_batch_masks_and_spec_mask_trampoline_end_to_end() {
    let mut tokens: Vec<Vec<u8>> = (0u8..=255).map(|b| vec![b]).collect();
    let base_vocab_end = tokens.len();
    let eos0 = tokens.len() as i32;
    tokens.push(b"<|endoftext|>".to_vec());
    let eos1 = tokens.len() as i32;
    tokens.push(b"<|im_end|>".to_vec());
    let tc_open = tokens.len() as i32;
    tokens.push(b"<tool_call>".to_vec());
    let tc_close = tokens.len() as i32;
    tokens.push(b"</tool_call>".to_vec());
    let th_start = tokens.len() as i32;
    tokens.push(b"<think>".to_vec());
    let th_end = tokens.len() as i32;
    tokens.push(b"</think>".to_vec());
    let specials = SpecialTokenIds {
        base_vocab_end,
        eos_ids: [eos0, eos1],
        think_start_id: th_start,
        think_end_id: th_end,
        tool_call_open_id: tc_open,
        tool_call_close_id: tc_close,
    };
    let vocab = Arc::new(VocabGrammarIndex::from_token_fn(
        tokens.len(),
        specials,
        |i| tokens[i].as_slice(),
    ));
    let mask_words = vocab.mask_words();

    let mut d0 = ConstrainedDecoder::new(vocab.clone(), ConstraintMode::JsonObject, false, false)
        .expect("d0");
    let mut d1 = ConstrainedDecoder::new(vocab.clone(), ConstraintMode::JsonObject, false, false)
        .expect("d1");
    let mut d2 = ConstrainedDecoder::new(vocab.clone(), ConstraintMode::JsonObject, true, true)
        .expect("d2");
    assert!(d0.needs_mask_rebuild() && d1.needs_mask_rebuild());

    // Parallel warm-up via persistent pool clears dirty flags on d0 & d1.
    let mut slots: [Option<&mut ConstrainedDecoder>; 4] =
        [Some(&mut d0), Some(&mut d1), Some(&mut d2), None];
    QwenEngine::warm_batch_masks(&mut slots);
    assert!(!d0.needs_mask_rebuild() && !d1.needs_mask_rebuild());
    let (m0_r0, id0_r0) = d0.allowed_mask_with_id().unwrap();
    let (m1_r0, id1_r0) = d1.allowed_mask_with_id().unwrap();
    assert_ne!(id0_r0, 0);
    assert_ne!(id1_r0, 0);
    assert_eq!(m0_r0, m1_r0);

    // Invoke row-1 trampoline: d0 & d1 draft '{', d2 in thinking drafts 'x', slot 3 unconstrained.
    let mut ctx = BatchSpecMaskCtx {
        decs: [
            Some(&mut d0 as *mut ConstrainedDecoder),
            Some(&mut d1 as *mut ConstrainedDecoder),
            Some(&mut d2 as *mut ConstrainedDecoder),
            None,
        ],
        n_items: 4,
    };
    let drafts = [b'{' as i32, b'{' as i32, b'x' as i32, b'a' as i32];
    let mut out_masks = [ptr::null::<u32>(); 4];
    let mut out_ids = [0u64; 4];
    let rc = batch_spec_mask_trampoline(
        (&mut ctx as *mut BatchSpecMaskCtx).cast::<c_void>(),
        4,
        drafts.as_ptr(),
        out_masks.as_mut_ptr(),
        out_ids.as_mut_ptr(),
    );
    assert_eq!(rc, 0);
    assert!(!out_masks[0].is_null() && !out_masks[1].is_null());
    assert_ne!(out_ids[0], 0);
    assert_ne!(out_ids[1], 0);
    assert_eq!(out_ids[2], MASK_ID_THINKING);
    assert!(!out_masks[2].is_null());
    assert!(out_masks[3].is_null() && out_ids[3] == 0);

    // After '{', '"' and '}' must be allowed while 'a' must be forbidden; d0 & d1 match identically.
    let r1_slice = unsafe { std::slice::from_raw_parts(out_masks[0], mask_words) };
    let r1_slice_1 = unsafe { std::slice::from_raw_parts(out_masks[1], mask_words) };
    assert_eq!(r1_slice, r1_slice_1);
    let bit = |b: u8| (r1_slice[(b as usize) >> 5] >> ((b as usize) & 31)) & 1 == 1;
    assert!(bit(b'"'));
    assert!(bit(b'}'));
    assert!(!bit(b'a'));

    // Mixed no-draft (-1) + </think> transition + null out_mask_ids_r1 guard.
    let drafts2 = [-1, b'{' as i32, th_end, THINK_END_ID];
    let mut out_masks2 = [ptr::null::<u32>(); 4];
    let mut out_ids2 = [0u64; 4];
    let rc2 = batch_spec_mask_trampoline(
        (&mut ctx as *mut BatchSpecMaskCtx).cast::<c_void>(),
        4,
        drafts2.as_ptr(),
        out_masks2.as_mut_ptr(),
        out_ids2.as_mut_ptr(),
    );
    assert_eq!(rc2, 0);
    assert!(out_masks2[0].is_null() && out_ids2[0] == 0);
    assert!(!out_masks2[1].is_null() && out_ids2[1] != 0);
    assert!(!out_masks2[2].is_null() && out_ids2[2] != MASK_ID_THINKING);
    let r1_after_think = unsafe { std::slice::from_raw_parts(out_masks2[2], mask_words) };
    let bit_th = |b: u8| (r1_after_think[(b as usize) >> 5] >> ((b as usize) & 31)) & 1 == 1;
    assert!(bit_th(b'{'));
    assert!(!bit_th(b'a'));
    // Committed state of d2 must still be in_thinking (fill_spec_masks is non-mutating!).
    assert!(d2.is_in_thinking());

    // Error & nullable out_mask_ids_r1 checks.
    assert_eq!(
        batch_spec_mask_trampoline(ptr::null_mut(), 1, drafts.as_ptr(), out_masks.as_mut_ptr(), out_ids.as_mut_ptr()),
        -1
    );
    assert_eq!(
        batch_spec_mask_trampoline((&mut ctx as *mut BatchSpecMaskCtx).cast::<c_void>(), 5, drafts.as_ptr(), out_masks.as_mut_ptr(), out_ids.as_mut_ptr()),
        -1
    );
    assert_eq!(
        batch_spec_mask_trampoline(
            (&mut ctx as *mut BatchSpecMaskCtx).cast::<c_void>(),
            4 as c_int,
            drafts.as_ptr(),
            out_masks.as_mut_ptr(),
            ptr::null_mut(),
        ),
        0
    );
}
