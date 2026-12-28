/// JSON Pushdown Automaton (PDA) state representation, stack, and first-byte filter types.

use std::hash::{Hash, Hasher};

use rustc_hash::FxHashSet;

use super::aux_tries::PropBitSet;
use super::lexers::{NumState, StrEsc, Utf8Expect};
use super::schema::{CompiledGrammar, ScalarLit, SchemaId, SchemaNode};

const INLINE_FRAMES: usize = 8;

pub(super) const MAX_NESTING_DEPTH: usize = 64;
pub(super) const MAX_ACTIVE_STATES: usize = 64;
pub(super) const MAX_OPEN_KEY_BYTES: usize = 4096;
pub(super) const MAX_ROOT_LEADING_WS_BYTES: u8 = 4;
pub(super) const MAX_CONSECUTIVE_WS_BYTES: u8 = 8;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum Frame {
    Object { schema: SchemaId, seen: PropBitSet },
    Array { schema: SchemaId, count: usize },
}

#[inline]
fn dummy_frame() -> Frame {
    Frame::Array {
        schema: SchemaId(0),
        count: 0,
    }
}

/// Small-vector stack for `JsonPdaState`: zero heap allocations up to nesting depth 8.
#[derive(Debug)]
pub(super) enum FrameStack {
    Inline {
        len: u8,
        items: [Frame; INLINE_FRAMES],
    },
    Heap(Vec<Frame>),
}

impl FrameStack {
    #[inline]
    pub(super) fn new() -> Self {
        FrameStack::Inline {
            len: 0,
            items: std::array::from_fn(|_| dummy_frame()),
        }
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        match self {
            FrameStack::Inline { len, .. } => *len as usize,
            FrameStack::Heap(v) => v.len(),
        }
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    fn as_slice(&self) -> &[Frame] {
        match self {
            FrameStack::Inline { len, items } => &items[..(*len as usize)],
            FrameStack::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    pub(super) fn last(&self) -> Option<&Frame> {
        match self {
            FrameStack::Inline { len, items } => {
                let n = *len as usize;
                if n == 0 {
                    None
                } else {
                    Some(&items[n - 1])
                }
            }
            FrameStack::Heap(v) => v.last(),
        }
    }

    #[inline]
    pub(super) fn last_mut(&mut self) -> Option<&mut Frame> {
        match self {
            FrameStack::Inline { len, items } => {
                let n = *len as usize;
                if n == 0 {
                    None
                } else {
                    Some(&mut items[n - 1])
                }
            }
            FrameStack::Heap(v) => v.last_mut(),
        }
    }

    #[inline]
    pub(super) fn push(&mut self, frame: Frame) {
        match self {
            FrameStack::Inline { len, items } => {
                let n = *len as usize;
                if n < INLINE_FRAMES {
                    items[n] = frame;
                    *len = (n + 1) as u8;
                } else {
                    let mut v = Vec::with_capacity(INLINE_FRAMES * 2);
                    for slot in items.iter_mut() {
                        v.push(std::mem::replace(slot, dummy_frame()));
                    }
                    v.push(frame);
                    *self = FrameStack::Heap(v);
                }
            }
            FrameStack::Heap(v) => v.push(frame),
        }
    }

    #[inline]
    pub(super) fn pop(&mut self) -> Option<Frame> {
        match self {
            FrameStack::Inline { len, items } => {
                let n = *len as usize;
                if n == 0 {
                    None
                } else {
                    *len = (n - 1) as u8;
                    Some(std::mem::replace(&mut items[n - 1], dummy_frame()))
                }
            }
            FrameStack::Heap(v) => v.pop(),
        }
    }
}

impl Clone for FrameStack {
    #[inline]
    fn clone(&self) -> Self {
        match self {
            FrameStack::Inline { len, items } => {
                let n = *len as usize;
                FrameStack::Inline {
                    len: *len,
                    items: std::array::from_fn(|i| {
                        if i < n {
                            items[i].clone()
                        } else {
                            dummy_frame()
                        }
                    }),
                }
            }
            FrameStack::Heap(v) => FrameStack::Heap(v.clone()),
        }
    }
}

impl PartialEq for FrameStack {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for FrameStack {}

impl Hash for FrameStack {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_slice().hash(state);
    }
}

/// Zero-allocation visited bitset for bounded `SchemaId` traversals (replaces per-call `FxHashSet`).
pub(super) enum SchemaVisited {
    Bits64(u64),
    Bits256([u64; 4]),
    Set(FxHashSet<SchemaId>),
}

impl SchemaVisited {
    #[inline]
    pub(super) fn new(num_schemas: usize) -> Self {
        if num_schemas <= 64 {
            SchemaVisited::Bits64(0)
        } else if num_schemas <= 256 {
            SchemaVisited::Bits256([0; 4])
        } else {
            SchemaVisited::Set(FxHashSet::default())
        }
    }

    #[inline]
    pub(super) fn insert(&mut self, sid: SchemaId) -> bool {
        let idx = sid.0 as usize;
        match self {
            SchemaVisited::Bits64(m) => {
                let bit = 1u64 << idx;
                if (*m & bit) != 0 {
                    false
                } else {
                    *m |= bit;
                    true
                }
            }
            SchemaVisited::Bits256(w) => {
                let word = idx >> 6;
                let bit = 1u64 << (idx & 63);
                if (w[word] & bit) != 0 {
                    false
                } else {
                    w[word] |= bit;
                    true
                }
            }
            SchemaVisited::Set(s) => s.insert(sid),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum StrPurpose {
    Value,
    /// Open object with no listed properties (`json_object`): no key buffering needed.
    AnyObjKey { val_schema: SchemaId },
    /// Open object with listed properties + `additionalProperties != false`.
    OpenObjKey {
        obj_schema: SchemaId,
        key_bytes: Vec<u8>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum Phase {
    /// Before the root JSON value: allows bounded leading whitespace (<= MAX_ROOT_LEADING_WS_BYTES)
    /// so models can emit Qwen4's natural `</think>\n\n{` without looping on preamble whitespace.
    ExpectRootValue { schema: SchemaId, ws_used: u8 },
    ExpectValue(SchemaId),
    InString {
        esc: StrEsc,
        utf8: Utf8Expect,
        purpose: StrPurpose,
    },
    InScalarLit { lit: ScalarLit, pos: u8 },
    InEnum { enum_id: u32, node: u32 },
    InNumber {
        allow_frac_exp: bool,
        num_state: NumState,
    },
    ObjStart,
    ObjExpectKey,
    InListedKey { obj_schema: SchemaId, node: u32 },
    ObjExpectColon { val_schema: SchemaId },
    ObjAfterValue,
    ArrStart,
    ArrAfterValue,
    Complete,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct JsonPdaState {
    pub(super) stack: FrameStack,
    pub(super) phase: Phase,
    /// Consecutive JSON whitespace bytes emitted between structural tokens.
    /// Resets to 0 on every non-whitespace byte; capped at `MAX_CONSECUTIVE_WS_BYTES`.
    pub(super) ws_run: u8,
}

pub(super) enum StepOut {
    Dead,
    One(JsonPdaState),
    Many(Vec<JsonPdaState>),
}

#[inline]
pub(super) fn push_step_out(acc: &mut StepOut, s: JsonPdaState) {
    match acc {
        StepOut::Dead => *acc = StepOut::One(s),
        StepOut::One(_) => {
            let prev = match std::mem::replace(acc, StepOut::Dead) {
                StepOut::One(p) => p,
                _ => unreachable!(),
            };
            *acc = StepOut::Many(vec![prev, s]);
        }
        StepOut::Many(v) => v.push(s),
    }
}

/// Compact first-byte filter used to prune Radix Byte Trie edges in O(log deg) or O(1).
pub(super) enum AllowedBytes {
    None,
    Exact(u8),
    Small { buf: [u8; 16], len: u8 },
    Bitmap([u64; 4]),
}

impl AllowedBytes {
    pub(super) fn from_slice(bs: &[u8]) -> Self {
        let mut buf = [0u8; 16];
        let mut len = 0usize;
        for &b in bs {
            if !buf[..len].contains(&b) && len < 16 {
                buf[len] = b;
                len += 1;
            }
        }
        if len == 0 {
            AllowedBytes::None
        } else if len == 1 {
            AllowedBytes::Exact(buf[0])
        } else {
            AllowedBytes::Small {
                buf,
                len: len as u8,
            }
        }
    }

    #[inline]
    pub(super) fn set_bm(bm: &mut [u64; 4], b: u8) {
        bm[(b >> 6) as usize] |= 1u64 << (b & 63);
    }

    #[inline]
    pub(super) fn set_ws_bm(bm: &mut [u64; 4]) {
        Self::set_bm(bm, b' ');
        Self::set_bm(bm, b'\t');
        Self::set_bm(bm, b'\r');
        Self::set_bm(bm, b'\n');
    }

    #[inline]
    pub(super) fn add_to_bitmap(&self, bm: &mut [u64; 4]) {
        match *self {
            AllowedBytes::None => {}
            AllowedBytes::Exact(b) => Self::set_bm(bm, b),
            AllowedBytes::Small { buf, len } => {
                for &b in &buf[..len as usize] {
                    Self::set_bm(bm, b);
                }
            }
            AllowedBytes::Bitmap(other) => {
                for (dst, src) in bm.iter_mut().zip(other.iter()) {
                    *dst |= *src;
                }
            }
        }
    }
}

impl JsonPdaState {
    pub(super) fn initial(root: SchemaId) -> Self {
        Self {
            stack: FrameStack::new(),
            phase: Phase::ExpectRootValue {
                schema: root,
                ws_used: 0,
            },
            ws_run: 0,
        }
    }

    pub(super) fn initial_no_leading_ws(root: SchemaId) -> Self {
        Self {
            stack: FrameStack::new(),
            phase: Phase::ExpectRootValue {
                schema: root,
                ws_used: MAX_ROOT_LEADING_WS_BYTES,
            },
            ws_run: 0,
        }
    }

    #[inline]
    pub(super) fn clone_reset_ws(&self) -> Self {
        let mut next = self.clone();
        next.ws_run = 0;
        next
    }

    #[inline]
    pub(super) fn step_structural_ws(&self) -> StepOut {
        if self.ws_run < MAX_CONSECUTIVE_WS_BYTES {
            let mut next = self.clone();
            next.ws_run += 1;
            StepOut::One(next)
        } else {
            StepOut::Dead
        }
    }

    #[inline]
    pub(super) fn can_accept_eos(&self, grammar: &CompiledGrammar) -> bool {
        match &self.phase {
            Phase::Complete => true,
            Phase::InNumber { num_state, .. } => self.stack.is_empty() && num_state.can_finish(),
            Phase::InEnum { enum_id, node } => {
                self.stack.is_empty()
                    && grammar.enums[*enum_id as usize].nodes[*node as usize].is_terminal
            }
            _ => false,
        }
    }

    /// Transitions after a value finishes (either closing `"`, `}`, `]`, scalar literal, enum, or number).
    /// Saturates array `count` once past `max(min_items, prefix_items.len())` for unbounded arrays so
    /// all subsequent elements hit the same PDA-state -> mask LRU entry.
    pub(super) fn finish_value(&mut self, grammar: &CompiledGrammar) {
        self.ws_run = 0;
        match self.stack.last_mut() {
            None => {
                self.phase = Phase::Complete;
            }
            Some(Frame::Object { .. }) => {
                self.phase = Phase::ObjAfterValue;
            }
            Some(Frame::Array { schema, count }) => {
                let next_c = *count + 1;
                if let SchemaNode::Array(arr) = &grammar.schemas[schema.0 as usize] {
                    if arr.max_items.is_none() {
                        let cap = arr.min_items.max(arr.prefix_items.len());
                        *count = next_c.min(cap);
                    } else {
                        *count = next_c;
                    }
                } else {
                    *count = next_c;
                }
                self.phase = Phase::ArrAfterValue;
            }
        }
    }
}
