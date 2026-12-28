use super::slots::{choose_best_slot, choose_best_slot_ex, clamp_slot_lcp, SlotCandidate};
use super::types::{CachedImageSpan, PreppedImage};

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
