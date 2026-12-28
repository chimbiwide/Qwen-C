/// PDA-state -> bitmask LRU cache and non-mutating speculative draft mask helpers.

use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use super::mask::fill_mask_for_json_state;
use super::pda::JsonPdaState;
use super::schema::CompiledGrammar;
use super::tool_choice::{ToolChoiceSpecCompiled, ToolChoiceState};
use super::trie::{get_bit, set_bit};
use super::vocab::VocabGrammarIndex;
use super::{step_json_outer_token, JsonOuterState, MASK_ID_THINKING};

pub(super) const MASK_LRU_CAP: usize = 32;
static NEXT_MASK_ID: AtomicU64 = AtomicU64::new(2);

#[derive(Clone, PartialEq, Eq, Hash)]
pub(super) enum MaskCacheKey {
    Json {
        states: Vec<JsonPdaState>,
        allow_think_entry: bool,
    },
    Tool(ToolChoiceState),
}

#[inline]
fn hash_json_key(states: &[JsonPdaState], allow_think_entry: bool) -> u64 {
    let mut h = rustc_hash::FxHasher::default();
    0u8.hash(&mut h);
    states.hash(&mut h);
    allow_think_entry.hash(&mut h);
    h.finish()
}

#[inline]
fn hash_tool_key(state: &ToolChoiceState) -> u64 {
    let mut h = rustc_hash::FxHasher::default();
    1u8.hash(&mut h);
    state.hash(&mut h);
    h.finish()
}

#[inline]
fn hash_cache_key(k: &MaskCacheKey) -> u64 {
    match k {
        MaskCacheKey::Json {
            states,
            allow_think_entry,
        } => hash_json_key(states, *allow_think_entry),
        MaskCacheKey::Tool(state) => hash_tool_key(state),
    }
}

struct MaskLruEntry {
    hash: u64,
    key: MaskCacheKey,
    mask_id: u64,
    mask: Arc<Vec<u32>>,
}

pub(super) struct MaskLruCache {
    entries: Vec<MaskLruEntry>,
    cap: usize,
}

impl MaskLruCache {
    pub(super) fn new(cap: usize) -> Self {
        Self {
            entries: Vec::with_capacity(cap),
            cap,
        }
    }

    #[inline]
    fn promote_and_get(&mut self, pos: usize) -> (u64, Arc<Vec<u32>>) {
        if pos != 0 {
            // Promote to MRU (front) via tiny rotate_right(1) over [0..=pos].
            self.entries[..=pos].rotate_right(1);
        }
        let e = &self.entries[0];
        (e.mask_id, e.mask.clone())
    }

    /// Zero-allocation LRU lookup for JSON PDA state slices.
    pub(super) fn get_json(
        &mut self,
        states: &[JsonPdaState],
        allow_think_entry: bool,
    ) -> Option<(u64, Arc<Vec<u32>>)> {
        let h = hash_json_key(states, allow_think_entry);
        let pos = self.entries.iter().position(|e| {
            e.hash == h
                && matches!(
                    &e.key,
                    MaskCacheKey::Json {
                        states: ks,
                        allow_think_entry: kat,
                    } if *kat == allow_think_entry && ks.as_slice() == states
                )
        })?;
        Some(self.promote_and_get(pos))
    }

    /// Zero-allocation LRU lookup for tool-choice states.
    pub(super) fn get_tool(&mut self, state: &ToolChoiceState) -> Option<(u64, Arc<Vec<u32>>)> {
        let h = hash_tool_key(state);
        let pos = self.entries.iter().position(|e| {
            e.hash == h && matches!(&e.key, MaskCacheKey::Tool(ks) if ks == state)
        })?;
        Some(self.promote_and_get(pos))
    }

    pub(super) fn insert(&mut self, key: MaskCacheKey, mask: Vec<u32>) -> (u64, Arc<Vec<u32>>) {
        let h = hash_cache_key(&key);
        let mask_id = NEXT_MASK_ID.fetch_add(1, Ordering::Relaxed);
        let arc = Arc::new(mask);
        if self.entries.len() >= self.cap {
            self.entries.pop();
        }
        self.entries.insert(
            0,
            MaskLruEntry {
                hash: h,
                key,
                mask_id,
                mask: arc.clone(),
            },
        );
        (mask_id, arc)
    }

    /// Reclaims a 31 KB mask buffer from the LRU tail if full & uniquely owned, avoiding heap alloc.
    pub(super) fn take_recycled_buf(&mut self, mask_words: usize) -> Vec<u32> {
        if self.entries.len() >= self.cap {
            if let Some(old) = self.entries.pop() {
                if let Ok(mut v) = Arc::try_unwrap(old.mask) {
                    v.fill(0);
                    return v;
                }
            }
        }
        vec![0u32; mask_words]
    }
}

fn ensure_safety_nonempty_mask(vocab: &VocabGrammarIndex, buf: &mut [u32]) {
    if buf.iter().all(|&w| w == 0) {
        for &eid in &vocab.specials.eos_ids {
            if eid >= 0 {
                set_bit(buf, eid as u32);
            }
        }
    }
}

pub(super) fn resolve_json_mask(
    vocab: &VocabGrammarIndex,
    grammar: &CompiledGrammar,
    lru: &mut MaskLruCache,
    states: &[JsonPdaState],
    allow_think_entry: bool,
) -> (u64, Arc<Vec<u32>>) {
    if let Some(hit) = lru.get_json(states, allow_think_entry) {
        return hit;
    }
    let mut buf = lru.take_recycled_buf(vocab.mask_words());
    if allow_think_entry && vocab.specials.think_start_id >= 0 {
        set_bit(&mut buf, vocab.specials.think_start_id as u32);
    }
    for st in states {
        fill_mask_for_json_state(vocab, grammar, st, &mut buf);
    }
    ensure_safety_nonempty_mask(vocab, &mut buf);
    let key = MaskCacheKey::Json {
        states: states.to_vec(),
        allow_think_entry,
    };
    lru.insert(key, buf)
}

pub(super) fn resolve_tool_mask(
    vocab: &VocabGrammarIndex,
    spec: &ToolChoiceSpecCompiled,
    lru: &mut MaskLruCache,
    state: &ToolChoiceState,
) -> (u64, Arc<Vec<u32>>) {
    if let Some(hit) = lru.get_tool(state) {
        return hit;
    }
    let mut buf = lru.take_recycled_buf(vocab.mask_words());
    spec.compute_mask_for_state(state, vocab, &mut buf);
    ensure_safety_nonempty_mask(vocab, &mut buf);
    lru.insert(MaskCacheKey::Tool(state.clone()), buf)
}

pub(super) struct SpecMaskOut<'a> {
    pub(super) mask_words: usize,
    pub(super) row0_ptr: *const u32,
    pub(super) row0_id: u64,
    pub(super) lru: &'a mut MaskLruCache,
    pub(super) hold: &'a mut Vec<Arc<Vec<u32>>>,
    pub(super) out_masks: &'a mut [*const u32],
    pub(super) out_mask_ids: &'a mut [u64],
}

pub(super) fn fill_json_spec_masks(
    vocab: &VocabGrammarIndex,
    grammar: &CompiledGrammar,
    outer: &JsonOuterState,
    drafts: &[i32],
    out: &mut SpecMaskOut<'_>,
) {
    let mut sim = outer.clone();
    let mut prev_ptr = out.row0_ptr;
    let mut prev_id = out.row0_id;
    for (j, &dtok) in drafts.iter().enumerate() {
        // Check if dtok is allowed by row j's mask; if not, row j rejects with prob 1!
        let prev_slice = unsafe { std::slice::from_raw_parts(prev_ptr, out.mask_words) };
        if !get_bit(prev_slice, dtok) || vocab.specials.is_eos(dtok) {
            break;
        }
        let changed = step_json_outer_token(vocab, grammar, &mut sim, dtok);
        match &sim {
            JsonOuterState::Finished => break,
            JsonOuterState::Thinking => {
                prev_ptr = vocab.mask_thinking.as_ptr();
                prev_id = MASK_ID_THINKING;
                out.out_masks[j + 1] = prev_ptr;
                out.out_mask_ids[j + 1] = prev_id;
            }
            JsonOuterState::Active {
                states,
                allow_think_entry,
            } => {
                if !changed {
                    out.out_masks[j + 1] = prev_ptr;
                    out.out_mask_ids[j + 1] = prev_id;
                } else {
                    let (mid, arc) =
                        resolve_json_mask(vocab, grammar, out.lru, states, *allow_think_entry);
                    prev_ptr = arc.as_ptr();
                    prev_id = mid;
                    out.hold.push(arc);
                    out.out_masks[j + 1] = prev_ptr;
                    out.out_mask_ids[j + 1] = prev_id;
                }
            }
        }
    }
}

pub(super) fn fill_tool_spec_masks(
    vocab: &VocabGrammarIndex,
    spec: &ToolChoiceSpecCompiled,
    initial_state: &ToolChoiceState,
    drafts: &[i32],
    out: &mut SpecMaskOut<'_>,
) {
    let mut sim = initial_state.clone();
    let mut prev_ptr = out.row0_ptr;
    let mut prev_id = out.row0_id;
    for (j, &dtok) in drafts.iter().enumerate() {
        let prev_slice = unsafe { std::slice::from_raw_parts(prev_ptr, out.mask_words) };
        if !get_bit(prev_slice, dtok) || vocab.specials.is_eos(dtok) {
            break;
        }
        let changed = spec.advance_state_token(&mut sim, vocab, dtok);
        match &sim {
            ToolChoiceState::Released => break,
            ToolChoiceState::Thinking => {
                prev_ptr = vocab.mask_thinking.as_ptr();
                prev_id = MASK_ID_THINKING;
                out.out_masks[j + 1] = prev_ptr;
                out.out_mask_ids[j + 1] = prev_id;
            }
            _ => {
                if !changed {
                    out.out_masks[j + 1] = prev_ptr;
                    out.out_mask_ids[j + 1] = prev_id;
                } else {
                    let (mid, arc) = resolve_tool_mask(vocab, spec, out.lru, &sim);
                    prev_ptr = arc.as_ptr();
                    prev_id = mid;
                    out.hold.push(arc);
                    out.out_masks[j + 1] = prev_ptr;
                    out.out_mask_ids[j + 1] = prev_id;
                }
            }
        }
    }
}
