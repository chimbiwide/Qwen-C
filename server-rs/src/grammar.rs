use rustc_hash::{FxHashMap, FxHashSet};
use serde_json::Value;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

pub const MASK_ID_THINKING: u64 = 1;
static NEXT_MASK_ID: AtomicU64 = AtomicU64::new(2);
const MASK_LRU_CAP: usize = 32;
const INLINE_FRAMES: usize = 8;

use crate::tokenizer::{
    Qwen4Tokenizer, NUM_RESERVED_SPECIALS, THINK_END_ID, THINK_START_ID, TOOL_CALL_CLOSE_ID,
    TOOL_CALL_OPEN_ID,
};

const EOS_IDS: [i32; 2] = [248_044, 248_046]; // <|endoftext|>, <|im_end|>
const MAX_NESTING_DEPTH: usize = 64;
const MAX_ACTIVE_STATES: usize = 64;
const MAX_OPEN_KEY_BYTES: usize = 4096;
const MAX_ROOT_LEADING_WS_BYTES: u8 = 4;
const MAX_CONSECUTIVE_WS_BYTES: u8 = 8;
const MAX_TOOL_LEADING_WS_BYTES: u8 = 4;
const MAX_TOOL_LEADING_NEWLINES: u8 = 2;
const MAX_TOOL_PARAM_WS_BYTES: u8 = 4;
const MAX_STRICT_TOOL_PARAMS: usize = 64;
const PARAM_IDX_OPEN: u8 = u8::MAX;

const FLAG_SUBTREE_STR_SAFE: u16 = 1;
const FLAG_SUBTREE_XML_SAFE: u16 = 2;

#[inline]
fn set_bit(mask: &mut [u32], tok_id: u32) {
    let idx = (tok_id as usize) >> 5;
    if idx < mask.len() {
        mask[idx] |= 1u32 << (tok_id & 31);
    }
}

#[inline]
fn get_bit(mask: &[u32], tok_id: i32) -> bool {
    if tok_id < 0 {
        return false;
    }
    let t = tok_id as usize;
    let idx = t >> 5;
    if idx < mask.len() {
        ((mask[idx] >> (t & 31)) & 1) != 0
    } else {
        false
    }
}

#[inline]
fn is_json_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

#[inline]
fn is_tool_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n')
}

/// Checks if `bytes` consists exclusively of complete valid UTF-8 characters with no `"`, `\`, or `< 0x20`.
fn is_complete_safe_str_bytes(bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return true;
    }
    if bytes.iter().any(|&b| b < 0x20 || b == b'"' || b == b'\\') {
        return false;
    }
    std::str::from_utf8(bytes).is_ok()
}

/// Checks if `bytes` consists exclusively of complete valid UTF-8 characters with no `\n`, `<`, or `>`.
fn is_complete_xml_safe_bytes(bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return true;
    }
    if bytes.iter().any(|&b| b == b'\n' || b == b'<' || b == b'>') {
        return false;
    }
    std::str::from_utf8(bytes).is_ok()
}

/// Checks if `bytes` is a valid UTF-8 prefix starting from `Utf8Expect::Ready` (may end mid-codepoint).
fn is_valid_utf8_prefix(bytes: &[u8]) -> bool {
    let mut u = Utf8Expect::Ready;
    for &b in bytes {
        if !step_utf8(&mut u, b) {
            return false;
        }
    }
    true
}

// ============================================================================
// Compact Radix Byte Trie (over 248,320-token vocabulary or quote suffixes)
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct TrieNode {
    /// Range in `dfs_tok_ids` for tokens terminating at this exact node.
    term_start: u32,
    term_count: u16,
    flags: u16,
    /// Range in `dfs_tok_ids` for ALL tokens in this subtree (used for O(1)-per-token bulk mark).
    sub_start: u32,
    sub_end: u32,
    /// Range in `edges` (sorted by `first_byte`).
    edge_start: u32,
    edge_count: u16,
}

impl TrieNode {
    #[inline]
    fn is_subtree_str_safe(&self) -> bool {
        (self.flags & FLAG_SUBTREE_STR_SAFE) != 0
    }

    #[inline]
    fn is_subtree_xml_safe(&self) -> bool {
        (self.flags & FLAG_SUBTREE_XML_SAFE) != 0
    }
}

#[derive(Clone, Copy, Debug)]
struct TrieEdge {
    first_byte: u8,
    tail_len: u16,
    tail_off: u32,
    child: u32,
}

struct RadixByteTrie {
    nodes: Vec<TrieNode>,
    edges: Vec<TrieEdge>,
    edge_arena: Vec<u8>,
    dfs_tok_ids: Vec<u32>,
}

impl RadixByteTrie {
    fn build(mut entries: Vec<(u32, &[u8])>) -> Self {
        entries.sort_unstable_by(|a, b| a.1.cmp(b.1).then_with(|| a.0.cmp(&b.0)));
        let dfs_tok_ids: Vec<u32> = entries.iter().map(|&(tid, _)| tid).collect();

        if entries.is_empty() {
            return Self {
                nodes: vec![TrieNode {
                    term_start: 0,
                    term_count: 0,
                    flags: FLAG_SUBTREE_STR_SAFE | FLAG_SUBTREE_XML_SAFE,
                    sub_start: 0,
                    sub_end: 0,
                    edge_start: 0,
                    edge_count: 0,
                }],
                edges: Vec::new(),
                edge_arena: Vec::new(),
                dfs_tok_ids,
            };
        }

        let est_nodes = (entries.len() * 3) / 2 + 16;
        let mut nodes = Vec::with_capacity(est_nodes);
        let mut edges = Vec::with_capacity(est_nodes);
        let mut edge_arena = Vec::with_capacity(entries.len() * 4);

        fn build_rec(
            entries: &[(u32, &[u8])],
            lo: usize,
            hi: usize,
            depth: usize,
            nodes: &mut Vec<TrieNode>,
            edges: &mut Vec<TrieEdge>,
            edge_arena: &mut Vec<u8>,
        ) -> (u32, bool, bool) {
            let node_id = nodes.len() as u32;
            nodes.push(TrieNode {
                term_start: lo as u32,
                term_count: 0,
                flags: 0,
                sub_start: lo as u32,
                sub_end: hi as u32,
                edge_start: 0,
                edge_count: 0,
            });

            let mut cur = lo;
            while cur < hi && entries[cur].1.len() == depth {
                cur += 1;
            }
            let term_count = cur - lo;

            let mut local_edges: Vec<TrieEdge> = Vec::new();
            let mut all_children_safe = true;
            let mut all_children_xml_safe = true;

            while cur < hi {
                let first_byte = entries[cur].1[depth];
                let r_lo = cur;
                cur += 1;
                while cur < hi && entries[cur].1[depth] == first_byte {
                    cur += 1;
                }
                let r_hi = cur;

                // Because `entries` is sorted, LCP of [r_lo..r_hi) equals LCP of first and last.
                let a = &entries[r_lo].1[depth..];
                let b = &entries[r_hi - 1].1[depth..];
                let mut lcp = 1usize;
                let max_lcp = a.len().min(b.len()).min(u16::MAX as usize);
                while lcp < max_lcp && a[lcp] == b[lcp] {
                    lcp += 1;
                }

                let edge_bytes = &a[..lcp];
                let edge_safe = is_complete_safe_str_bytes(edge_bytes);
                let edge_xml_safe = is_complete_xml_safe_bytes(edge_bytes);
                let tail_off = edge_arena.len() as u32;
                let tail_len = (lcp - 1) as u16;
                if tail_len > 0 {
                    edge_arena.extend_from_slice(&edge_bytes[1..]);
                }

                let (child_id, child_safe, child_xml_safe) =
                    build_rec(entries, r_lo, r_hi, depth + lcp, nodes, edges, edge_arena);
                if !(edge_safe && child_safe) {
                    all_children_safe = false;
                }
                if !(edge_xml_safe && child_xml_safe) {
                    all_children_xml_safe = false;
                }
                local_edges.push(TrieEdge {
                    first_byte,
                    tail_len,
                    tail_off,
                    child: child_id,
                });
            }

            let edge_start = edges.len() as u32;
            let edge_count = local_edges.len() as u16;
            edges.extend_from_slice(&local_edges);

            let n = &mut nodes[node_id as usize];
            n.term_count = term_count.min(u16::MAX as usize) as u16;
            n.edge_start = edge_start;
            n.edge_count = edge_count;
            if all_children_safe {
                n.flags |= FLAG_SUBTREE_STR_SAFE;
            }
            if all_children_xml_safe {
                n.flags |= FLAG_SUBTREE_XML_SAFE;
            }
            (node_id, all_children_safe, all_children_xml_safe)
        }

        build_rec(
            &entries,
            0,
            entries.len(),
            0,
            &mut nodes,
            &mut edges,
            &mut edge_arena,
        );

        nodes.shrink_to_fit();
        edges.shrink_to_fit();
        edge_arena.shrink_to_fit();

        Self {
            nodes,
            edges,
            edge_arena,
            dfs_tok_ids,
        }
    }

    #[inline]
    fn node_edges(&self, node: &TrieNode) -> &[TrieEdge] {
        let s = node.edge_start as usize;
        &self.edges[s..s + (node.edge_count as usize)]
    }

    #[inline]
    fn edge_tail(&self, e: &TrieEdge) -> &[u8] {
        if e.tail_len == 0 {
            &[]
        } else {
            let s = e.tail_off as usize;
            &self.edge_arena[s..s + (e.tail_len as usize)]
        }
    }

    #[inline]
    fn mark_terminals(&self, node: &TrieNode, mask: &mut [u32]) {
        if node.term_count > 0 {
            let s = node.term_start as usize;
            let e = s + (node.term_count as usize);
            for &tid in &self.dfs_tok_ids[s..e] {
                set_bit(mask, tid);
            }
        }
    }

    #[inline]
    fn mark_subtree(&self, node: &TrieNode, mask: &mut [u32]) {
        let s = node.sub_start as usize;
        let e = node.sub_end as usize;
        for &tid in &self.dfs_tok_ids[s..e] {
            set_bit(mask, tid);
        }
    }
}

// ============================================================================
// Vocabulary Grammar Index (built once per server via OnceLock / Arc)
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub struct SpecialTokenIds {
    pub base_vocab_end: usize,
    pub eos_ids: [i32; 2],
    pub think_start_id: i32,
    pub think_end_id: i32,
    pub tool_call_open_id: i32,
    pub tool_call_close_id: i32,
}

impl SpecialTokenIds {
    pub fn qwen4(vocab_size: usize) -> Self {
        Self {
            base_vocab_end: vocab_size.saturating_sub(NUM_RESERVED_SPECIALS),
            eos_ids: EOS_IDS,
            think_start_id: THINK_START_ID,
            think_end_id: THINK_END_ID,
            tool_call_open_id: TOOL_CALL_OPEN_ID,
            tool_call_close_id: TOOL_CALL_CLOSE_ID,
        }
    }

    #[inline]
    fn is_eos(&self, tok_id: i32) -> bool {
        tok_id == self.eos_ids[0] || tok_id == self.eos_ids[1]
    }
}

/// Prebuilt vocabulary byte index + category bitmasks for sub-millisecond logit masking.
pub struct VocabGrammarIndex {
    vocab_size: usize,
    mask_words: usize,
    specials: SpecialTokenIds,
    tok_arena: Vec<u8>,
    tok_offs: Vec<(u32, u32)>,
    /// Precomputed static mask for `<think>...</think>` reasoning: all base tokens + `</think>`.
    mask_thinking: Vec<u32>,
    /// Full base-token Radix Byte Trie.
    full_trie: RadixByteTrie,
    /// Precomputed mask for base tokens valid from `InString { Normal, Ready }` with NO unescaped `"`.
    mask_str_normal_no_close: Vec<u32>,
    /// Radix trie over suffixes AFTER the first unescaped `"` for base tokens starting valid in `InString { Normal, Ready }`.
    quote_suffix_trie: RadixByteTrie,
    /// All token IDs present in `quote_suffix_trie` (used for `OpenObjKey` where prefix bytes matter).
    quote_tokens_all: Vec<u32>,
    /// Precomputed mask for base tokens valid from `InString { Backslash, Ready }` with NO unescaped `"`.
    mask_str_escape_no_close: Vec<u32>,
    /// Radix trie over suffixes AFTER the first unescaped `"` for base tokens starting valid in `InString { Backslash, Ready }`.
    escape_quote_suffix_trie: RadixByteTrie,
    /// All token IDs present in `escape_quote_suffix_trie`.
    escape_quote_tokens_all: Vec<u32>,
    /// Precomputed mask for base tokens that are complete valid UTF-8 with no `\n`, `<`, or `>`.
    mask_open_param_safe: Vec<u32>,
    /// Radix trie over valid-UTF8-prefix base tokens containing `\n`, `<`, `>`, or trailing incomplete UTF-8.
    open_param_special_trie: RadixByteTrie,
    /// Precomputed mask for base tokens whose every byte satisfies `is_valid_open_param_name_byte` (no `>`).
    mask_open_param_name_pure: Vec<u32>,
    /// Maximum byte length among all tokens set in `mask_open_param_name_pure`.
    max_open_param_name_pure_len: usize,
    /// Radix trie over base tokens containing `>` whose prefix before the first `>` is valid open param name bytes.
    open_param_name_gt_trie: RadixByteTrie,
}

/// Classification of a single token when starting inside a JSON string (`Normal` or `Backslash`, `utf8 == Ready`).
enum StrTokenClass {
    Invalid,
    StaysInString,
    /// Valid string content up to byte `quote_idx` (an unescaped `"`).
    ClosesAt(usize),
}

fn classify_str_token(bytes: &[u8], start_esc: StrEsc) -> StrTokenClass {
    if bytes.is_empty() {
        return StrTokenClass::Invalid;
    }
    let mut esc = start_esc;
    let mut utf8 = Utf8Expect::Ready;
    for (i, &b) in bytes.iter().enumerate() {
        match step_json_string_byte(&mut esc, &mut utf8, b) {
            StrByteStep::Continue => {}
            StrByteStep::CloseQuote => return StrTokenClass::ClosesAt(i),
            StrByteStep::Invalid => return StrTokenClass::Invalid,
        }
    }
    StrTokenClass::StaysInString
}

impl VocabGrammarIndex {
    /// Builds the compact trie and precomputed bitmasks from `Qwen4Tokenizer`.
    pub fn build(tok: &Qwen4Tokenizer) -> Self {
        let vocab_size = tok.vocab_size();
        let specials = SpecialTokenIds::qwen4(vocab_size);
        Self::from_token_fn(vocab_size, specials, |tid| tok.decode_token_bytes(tid as i32))
    }

    /// Builds from an arbitrary token byte callback (useful for fast synthetic-vocab unit tests).
    pub fn from_token_fn<'a, F>(vocab_size: usize, specials: SpecialTokenIds, mut get_bytes: F) -> Self
    where
        F: FnMut(usize) -> &'a [u8],
    {
        let mask_words = vocab_size.div_ceil(32);
        let mut tok_arena = Vec::with_capacity(vocab_size * 6);
        let mut tok_offs = vec![(0u32, 0u32); vocab_size];

        for tid in 0..vocab_size {
            let b = get_bytes(tid);
            let start = tok_arena.len() as u32;
            tok_arena.extend_from_slice(b);
            tok_offs[tid] = (start, b.len() as u32);
        }
        tok_arena.shrink_to_fit();

        let base_end = specials.base_vocab_end.min(vocab_size);

        let mut mask_thinking = vec![0u32; mask_words];
        for tid in 0..base_end {
            set_bit(&mut mask_thinking, tid as u32);
        }
        if specials.think_end_id >= 0 && (specials.think_end_id as usize) < vocab_size {
            set_bit(&mut mask_thinking, specials.think_end_id as u32);
        }

        let mut full_entries: Vec<(u32, &[u8])> = Vec::with_capacity(base_end);
        let mut mask_str_normal_no_close = vec![0u32; mask_words];
        let mut quote_suffix_entries: Vec<(u32, &[u8])> = Vec::new();
        let mut quote_tokens_all: Vec<u32> = Vec::new();

        let mut mask_str_escape_no_close = vec![0u32; mask_words];
        let mut escape_quote_suffix_entries: Vec<(u32, &[u8])> = Vec::new();
        let mut escape_quote_tokens_all: Vec<u32> = Vec::new();

        let mut mask_open_param_safe = vec![0u32; mask_words];
        let mut open_param_special_entries: Vec<(u32, &[u8])> = Vec::new();
        let mut mask_open_param_name_pure = vec![0u32; mask_words];
        let mut max_open_param_name_pure_len: usize = 0;
        let mut open_param_name_gt_entries: Vec<(u32, &[u8])> = Vec::new();

        for tid in 0..base_end {
            let (off, len) = tok_offs[tid];
            if len == 0 {
                continue;
            }
            let bytes = &tok_arena[off as usize..(off as usize) + (len as usize)];
            let tid32 = tid as u32;
            full_entries.push((tid32, bytes));

            if is_complete_xml_safe_bytes(bytes) {
                set_bit(&mut mask_open_param_safe, tid32);
            } else if is_valid_utf8_prefix(bytes) {
                open_param_special_entries.push((tid32, bytes));
            }

            if let Some(gt_pos) = bytes.iter().position(|&b| b == b'>') {
                if bytes[..gt_pos]
                    .iter()
                    .all(|&b| is_valid_open_param_name_byte(b))
                {
                    open_param_name_gt_entries.push((tid32, bytes));
                }
            } else if bytes.iter().all(|&b| is_valid_open_param_name_byte(b)) {
                set_bit(&mut mask_open_param_name_pure, tid32);
                if bytes.len() > max_open_param_name_pure_len {
                    max_open_param_name_pure_len = bytes.len();
                }
            }

            match classify_str_token(bytes, StrEsc::Normal) {
                StrTokenClass::Invalid => {}
                StrTokenClass::StaysInString => {
                    set_bit(&mut mask_str_normal_no_close, tid32);
                }
                StrTokenClass::ClosesAt(q) => {
                    quote_tokens_all.push(tid32);
                    quote_suffix_entries.push((tid32, &bytes[q + 1..]));
                }
            }

            match classify_str_token(bytes, StrEsc::Backslash) {
                StrTokenClass::Invalid => {}
                StrTokenClass::StaysInString => {
                    set_bit(&mut mask_str_escape_no_close, tid32);
                }
                StrTokenClass::ClosesAt(q) => {
                    escape_quote_tokens_all.push(tid32);
                    escape_quote_suffix_entries.push((tid32, &bytes[q + 1..]));
                }
            }
        }

        let full_trie = RadixByteTrie::build(full_entries);
        let quote_suffix_trie = RadixByteTrie::build(quote_suffix_entries);
        let escape_quote_suffix_trie = RadixByteTrie::build(escape_quote_suffix_entries);
        let open_param_special_trie = RadixByteTrie::build(open_param_special_entries);
        let open_param_name_gt_trie = RadixByteTrie::build(open_param_name_gt_entries);

        Self {
            vocab_size,
            mask_words,
            specials,
            tok_arena,
            tok_offs,
            mask_thinking,
            full_trie,
            mask_str_normal_no_close,
            quote_suffix_trie,
            quote_tokens_all,
            mask_str_escape_no_close,
            escape_quote_suffix_trie,
            escape_quote_tokens_all,
            mask_open_param_safe,
            open_param_special_trie,
            mask_open_param_name_pure,
            max_open_param_name_pure_len,
            open_param_name_gt_trie,
        }
    }

    #[inline]
    #[allow(dead_code)]
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    #[inline]
    #[allow(dead_code)]
    pub fn mask_words(&self) -> usize {
        self.mask_words
    }

    #[inline]
    fn token_bytes(&self, tok_id: i32) -> &[u8] {
        if tok_id < 0 {
            return &[];
        }
        let idx = tok_id as usize;
        if idx < self.tok_offs.len() {
            let (off, len) = self.tok_offs[idx];
            &self.tok_arena[off as usize..(off as usize) + (len as usize)]
        } else {
            &[]
        }
    }
}

/// Returns a lazily initialized process-wide `Arc<VocabGrammarIndex>` (0 ms startup & 0 bytes RSS
/// until the first constrained request arrives).
#[allow(dead_code)]
pub fn shared_vocab_index(tok: &Qwen4Tokenizer) -> Arc<VocabGrammarIndex> {
    static INDEX: OnceLock<Arc<VocabGrammarIndex>> = OnceLock::new();
    INDEX
        .get_or_init(|| Arc::new(VocabGrammarIndex::build(tok)))
        .clone()
}

// ============================================================================
// UTF-8 + JSON String & Number Low-Level FSMs
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Utf8Expect {
    Ready,
    Cont { rem: u8, min_next: u8, max_next: u8 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum StrEsc {
    Normal,
    Backslash,
    Hex(u8), // remaining hex digits: 4..=1
}

enum StrByteStep {
    Continue,
    CloseQuote,
    Invalid,
}

#[inline]
fn step_utf8(utf8: &mut Utf8Expect, b: u8) -> bool {
    match *utf8 {
        Utf8Expect::Ready => {
            if b < 0x80 {
                true
            } else if (0xC2..=0xDF).contains(&b) {
                *utf8 = Utf8Expect::Cont {
                    rem: 1,
                    min_next: 0x80,
                    max_next: 0xBF,
                };
                true
            } else if b == 0xE0 {
                *utf8 = Utf8Expect::Cont {
                    rem: 2,
                    min_next: 0xA0,
                    max_next: 0xBF,
                };
                true
            } else if (0xE1..=0xEC).contains(&b) || (0xEE..=0xEF).contains(&b) {
                *utf8 = Utf8Expect::Cont {
                    rem: 2,
                    min_next: 0x80,
                    max_next: 0xBF,
                };
                true
            } else if b == 0xED {
                *utf8 = Utf8Expect::Cont {
                    rem: 2,
                    min_next: 0x80,
                    max_next: 0x9F,
                };
                true
            } else if b == 0xF0 {
                *utf8 = Utf8Expect::Cont {
                    rem: 3,
                    min_next: 0x90,
                    max_next: 0xBF,
                };
                true
            } else if (0xF1..=0xF3).contains(&b) {
                *utf8 = Utf8Expect::Cont {
                    rem: 3,
                    min_next: 0x80,
                    max_next: 0xBF,
                };
                true
            } else if b == 0xF4 {
                *utf8 = Utf8Expect::Cont {
                    rem: 3,
                    min_next: 0x80,
                    max_next: 0x8F,
                };
                true
            } else {
                false
            }
        }
        Utf8Expect::Cont {
            rem,
            min_next,
            max_next,
        } => {
            if b < min_next || b > max_next {
                return false;
            }
            if rem == 1 {
                *utf8 = Utf8Expect::Ready;
            } else {
                *utf8 = Utf8Expect::Cont {
                    rem: rem - 1,
                    min_next: 0x80,
                    max_next: 0xBF,
                };
            }
            true
        }
    }
}

#[inline]
fn step_json_string_byte(esc: &mut StrEsc, utf8: &mut Utf8Expect, b: u8) -> StrByteStep {
    if !matches!(*utf8, Utf8Expect::Ready) {
        return if step_utf8(utf8, b) {
            StrByteStep::Continue
        } else {
            StrByteStep::Invalid
        };
    }
    match *esc {
        StrEsc::Normal => {
            if b == b'"' {
                StrByteStep::CloseQuote
            } else if b == b'\\' {
                *esc = StrEsc::Backslash;
                StrByteStep::Continue
            } else if b < 0x20 {
                StrByteStep::Invalid
            } else if step_utf8(utf8, b) {
                StrByteStep::Continue
            } else {
                StrByteStep::Invalid
            }
        }
        StrEsc::Backslash => match b {
            b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                *esc = StrEsc::Normal;
                StrByteStep::Continue
            }
            b'u' => {
                *esc = StrEsc::Hex(4);
                StrByteStep::Continue
            }
            _ => StrByteStep::Invalid,
        },
        StrEsc::Hex(rem) => {
            if b.is_ascii_hexdigit() {
                *esc = if rem == 1 {
                    StrEsc::Normal
                } else {
                    StrEsc::Hex(rem - 1)
                };
                StrByteStep::Continue
            } else {
                StrByteStep::Invalid
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum NumState {
    AfterMinus,
    AfterZero,
    InInt,
    AfterDot,
    InFrac,
    AfterExp,
    AfterExpSign,
    InExp,
}

impl NumState {
    #[inline]
    fn can_finish(self) -> bool {
        matches!(
            self,
            NumState::AfterZero | NumState::InInt | NumState::InFrac | NumState::InExp
        )
    }

    #[inline]
    fn step_digit_or_part(self, allow_frac_exp: bool, b: u8) -> Option<NumState> {
        match self {
            NumState::AfterMinus => match b {
                b'0' => Some(NumState::AfterZero),
                b'1'..=b'9' => Some(NumState::InInt),
                _ => None,
            },
            NumState::AfterZero => {
                if allow_frac_exp {
                    match b {
                        b'.' => Some(NumState::AfterDot),
                        b'e' | b'E' => Some(NumState::AfterExp),
                        _ => None,
                    }
                } else {
                    None
                }
            }
            NumState::InInt => match b {
                b'0'..=b'9' => Some(NumState::InInt),
                b'.' if allow_frac_exp => Some(NumState::AfterDot),
                b'e' | b'E' if allow_frac_exp => Some(NumState::AfterExp),
                _ => None,
            },
            NumState::AfterDot => match b {
                b'0'..=b'9' => Some(NumState::InFrac),
                _ => None,
            },
            NumState::InFrac => match b {
                b'0'..=b'9' => Some(NumState::InFrac),
                b'e' | b'E' => Some(NumState::AfterExp),
                _ => None,
            },
            NumState::AfterExp => match b {
                b'+' | b'-' => Some(NumState::AfterExpSign),
                b'0'..=b'9' => Some(NumState::InExp),
                _ => None,
            },
            NumState::AfterExpSign => match b {
                b'0'..=b'9' => Some(NumState::InExp),
                _ => None,
            },
            NumState::InExp => match b {
                b'0'..=b'9' => Some(NumState::InExp),
                _ => None,
            },
        }
    }
}

// ============================================================================
// Compact Property Bitset + Literal/Key Tries for JSON Schema & ToolChoice
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum PropBitSet {
    Inline(u64, u64),
    Heap(Box<[u64]>),
}

impl PropBitSet {
    fn empty(num_props: usize) -> Self {
        if num_props <= 128 {
            PropBitSet::Inline(0, 0)
        } else {
            PropBitSet::Heap(vec![0u64; num_props.div_ceil(64)].into_boxed_slice())
        }
    }

    fn all_n(num_props: usize) -> Self {
        let mut s = Self::empty(num_props);
        for i in 0..num_props {
            s.set(i);
        }
        s
    }

    #[inline]
    fn set(&mut self, i: usize) {
        match self {
            PropBitSet::Inline(lo, hi) => {
                if i < 64 {
                    *lo |= 1u64 << i;
                } else if i < 128 {
                    *hi |= 1u64 << (i - 64);
                }
            }
            PropBitSet::Heap(words) => {
                let w = i >> 6;
                if w < words.len() {
                    words[w] |= 1u64 << (i & 63);
                }
            }
        }
    }

    #[inline]
    fn contains(&self, i: usize) -> bool {
        match self {
            PropBitSet::Inline(lo, hi) => {
                if i < 64 {
                    ((*lo >> i) & 1) != 0
                } else if i < 128 {
                    ((*hi >> (i - 64)) & 1) != 0
                } else {
                    false
                }
            }
            PropBitSet::Heap(words) => {
                let w = i >> 6;
                if w < words.len() {
                    ((words[w] >> (i & 63)) & 1) != 0
                } else {
                    false
                }
            }
        }
    }

    #[inline]
    fn contains_all(&self, req: &PropBitSet) -> bool {
        match (self, req) {
            (PropBitSet::Inline(a0, a1), PropBitSet::Inline(r0, r1)) => {
                (a0 & r0) == *r0 && (a1 & r1) == *r1
            }
            (PropBitSet::Heap(a), PropBitSet::Heap(r)) => {
                a.iter().zip(r.iter()).all(|(&aw, &rw)| (aw & rw) == rw)
            }
            _ => false,
        }
    }

    #[inline]
    fn has_unseen_in(&self, reachable: &PropBitSet) -> bool {
        match (self, reachable) {
            (PropBitSet::Inline(s0, s1), PropBitSet::Inline(r0, r1)) => {
                (r0 & !s0) != 0 || (r1 & !s1) != 0
            }
            (PropBitSet::Heap(s), PropBitSet::Heap(r)) => {
                s.iter().zip(r.iter()).any(|(&sw, &rw)| (rw & !sw) != 0)
            }
            _ => false,
        }
    }
}

#[derive(Clone, Debug)]
struct KeyTrieNode {
    edges: Vec<(u8, u32)>, // sorted by byte
    reachable: PropBitSet,
    terminal_prop: Option<u32>,
}

#[derive(Clone, Debug)]
struct KeyTrie {
    nodes: Vec<KeyTrieNode>,
}

impl KeyTrie {
    fn build(keys_after_open_quote: &[Vec<u8>]) -> Self {
        let n_props = keys_after_open_quote.len();
        let mut nodes = vec![KeyTrieNode {
            edges: Vec::new(),
            reachable: PropBitSet::empty(n_props),
            terminal_prop: None,
        }];
        for (prop_idx, key_bytes) in keys_after_open_quote.iter().enumerate() {
            let mut cur = 0usize;
            nodes[cur].reachable.set(prop_idx);
            for &b in key_bytes {
                let next = match nodes[cur].edges.binary_search_by_key(&b, |&(eb, _)| eb) {
                    Ok(pos) => nodes[cur].edges[pos].1 as usize,
                    Err(pos) => {
                        let nid = nodes.len() as u32;
                        nodes.push(KeyTrieNode {
                            edges: Vec::new(),
                            reachable: PropBitSet::empty(n_props),
                            terminal_prop: None,
                        });
                        nodes[cur].edges.insert(pos, (b, nid));
                        nid as usize
                    }
                };
                cur = next;
                nodes[cur].reachable.set(prop_idx);
            }
            nodes[cur].terminal_prop = Some(prop_idx as u32);
        }
        Self { nodes }
    }

    #[inline]
    fn step(&self, node: u32, b: u8, seen: &PropBitSet) -> Option<u32> {
        let n = &self.nodes[node as usize];
        let pos = n.edges.binary_search_by_key(&b, |&(eb, _)| eb).ok()?;
        let child = n.edges[pos].1;
        if seen.has_unseen_in(&self.nodes[child as usize].reachable) {
            Some(child)
        } else {
            None
        }
    }
}

#[derive(Clone, Debug)]
struct LiteralTrieNode {
    edges: Vec<(u8, u32)>, // sorted by byte
    is_terminal: bool,
}

#[derive(Clone, Debug)]
struct LiteralTrie {
    nodes: Vec<LiteralTrieNode>,
}

impl LiteralTrie {
    fn build(literals: &[Vec<u8>]) -> Self {
        let mut nodes = vec![LiteralTrieNode {
            edges: Vec::new(),
            is_terminal: false,
        }];
        for lit in literals {
            let mut cur = 0usize;
            for &b in lit {
                let next = match nodes[cur].edges.binary_search_by_key(&b, |&(eb, _)| eb) {
                    Ok(pos) => nodes[cur].edges[pos].1 as usize,
                    Err(pos) => {
                        let nid = nodes.len() as u32;
                        nodes.push(LiteralTrieNode {
                            edges: Vec::new(),
                            is_terminal: false,
                        });
                        nodes[cur].edges.insert(pos, (b, nid));
                        nid as usize
                    }
                };
                cur = next;
            }
            nodes[cur].is_terminal = true;
        }
        Self { nodes }
    }

    #[inline]
    fn step(&self, node: u32, b: u8) -> Option<u32> {
        let n = &self.nodes[node as usize];
        let pos = n.edges.binary_search_by_key(&b, |&(eb, _)| eb).ok()?;
        Some(n.edges[pos].1)
    }
}

#[derive(Clone, Debug)]
struct TaggedTrieNode {
    edges: Vec<(u8, u32)>, // sorted by byte
    terminal_tag: Option<u32>,
}

#[derive(Clone, Debug)]
struct TaggedLiteralTrie {
    nodes: Vec<TaggedTrieNode>,
}

impl TaggedLiteralTrie {
    fn build(literals: &[(Vec<u8>, u32)]) -> Self {
        let mut nodes = vec![TaggedTrieNode {
            edges: Vec::new(),
            terminal_tag: None,
        }];
        for (lit, tag) in literals {
            let mut cur = 0usize;
            for &b in lit {
                let next = match nodes[cur].edges.binary_search_by_key(&b, |&(eb, _)| eb) {
                    Ok(pos) => nodes[cur].edges[pos].1 as usize,
                    Err(pos) => {
                        let nid = nodes.len() as u32;
                        nodes.push(TaggedTrieNode {
                            edges: Vec::new(),
                            terminal_tag: None,
                        });
                        nodes[cur].edges.insert(pos, (b, nid));
                        nid as usize
                    }
                };
                cur = next;
            }
            if nodes[cur].terminal_tag.is_none() {
                nodes[cur].terminal_tag = Some(*tag);
            }
        }
        Self { nodes }
    }

    #[inline]
    fn step(&self, node: u32, b: u8) -> Option<u32> {
        let n = &self.nodes[node as usize];
        let pos = n.edges.binary_search_by_key(&b, |&(eb, _)| eb).ok()?;
        Some(n.edges[pos].1)
    }
}

#[derive(Clone, Debug)]
struct ParamTrieNode {
    edges: Vec<(u8, u32)>, // sorted by byte
    reachable_mask: u64,
    terminal_param: Option<u8>,
}

#[derive(Clone, Debug)]
struct ParamKeyTrie {
    nodes: Vec<ParamTrieNode>,
}

impl ParamKeyTrie {
    fn build(param_names: &[String]) -> Self {
        let mut nodes = vec![ParamTrieNode {
            edges: Vec::new(),
            reachable_mask: 0,
            terminal_param: None,
        }];
        for (idx, name) in param_names.iter().enumerate() {
            debug_assert!(idx < MAX_STRICT_TOOL_PARAMS);
            let bit = 1u64 << idx;
            let mut cur = 0usize;
            nodes[cur].reachable_mask |= bit;
            for &b in name.as_bytes().iter().chain(std::iter::once(&b'>')) {
                let next = match nodes[cur].edges.binary_search_by_key(&b, |&(eb, _)| eb) {
                    Ok(pos) => nodes[cur].edges[pos].1 as usize,
                    Err(pos) => {
                        let nid = nodes.len() as u32;
                        nodes.push(ParamTrieNode {
                            edges: Vec::new(),
                            reachable_mask: 0,
                            terminal_param: None,
                        });
                        nodes[cur].edges.insert(pos, (b, nid));
                        nid as usize
                    }
                };
                cur = next;
                nodes[cur].reachable_mask |= bit;
            }
            nodes[cur].terminal_param = Some(idx as u8);
        }
        Self { nodes }
    }

    #[inline]
    fn step_unseen(&self, node: u32, b: u8, seen_mask: u64) -> Option<u32> {
        let n = &self.nodes[node as usize];
        let pos = n.edges.binary_search_by_key(&b, |&(eb, _)| eb).ok()?;
        let child = n.edges[pos].1;
        if (self.nodes[child as usize].reachable_mask & !seen_mask) != 0 {
            Some(child)
        } else {
            None
        }
    }

    #[inline]
    fn step_raw(&self, node: u32, b: u8) -> Option<u32> {
        let n = &self.nodes[node as usize];
        let pos = n.edges.binary_search_by_key(&b, |&(eb, _)| eb).ok()?;
        Some(n.edges[pos].1)
    }
}

// ============================================================================
// Compiled JSON Schema IR
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct SchemaId(u32);

#[derive(Clone, Debug)]
enum AdditionalProps {
    Forbid,
    Allow(SchemaId),
}

#[derive(Clone, Debug)]
struct ObjectSchema {
    prop_schemas: Vec<SchemaId>,
    required_mask: PropBitSet,
    all_props_mask: PropBitSet,
    additional: AdditionalProps,
    /// Built when `AdditionalProps::Forbid` and `!prop_schemas.is_empty()`.
    key_trie: Option<KeyTrie>,
    /// Built when `AdditionalProps::Allow(_)` and `!prop_schemas.is_empty()`.
    prop_lookup: FxHashMap<String, usize>,
}

impl ObjectSchema {
    #[inline]
    fn is_pure_open(&self) -> bool {
        self.prop_schemas.is_empty() && matches!(self.additional, AdditionalProps::Allow(_))
    }

    #[inline]
    fn additional_schema(&self) -> Option<SchemaId> {
        match self.additional {
            AdditionalProps::Forbid => None,
            AdditionalProps::Allow(sid) => Some(sid),
        }
    }

    #[inline]
    fn can_emit_more_keys(&self, seen: &PropBitSet) -> bool {
        matches!(self.additional, AdditionalProps::Allow(_))
            || seen.has_unseen_in(&self.all_props_mask)
    }

    #[inline]
    fn can_close(&self, seen: &PropBitSet) -> bool {
        seen.contains_all(&self.required_mask)
    }
}

#[derive(Clone, Debug)]
struct ArraySchema {
    prefix_items: Vec<SchemaId>,
    items: SchemaId,
    min_items: usize,
    max_items: Option<usize>,
}

impl ArraySchema {
    #[inline]
    fn schema_for_index(&self, idx: usize) -> SchemaId {
        if idx < self.prefix_items.len() {
            self.prefix_items[idx]
        } else {
            self.items
        }
    }
}

#[derive(Clone, Debug)]
enum SchemaNode {
    Never,
    AnyJson,
    Null,
    Boolean,
    Integer,
    Number,
    String,
    Enum(u32), // index into `CompiledGrammar::enums`
    Array(ArraySchema),
    Object(ObjectSchema),
    Union(Vec<SchemaId>),
}

struct CompiledGrammar {
    schemas: Vec<SchemaNode>,
    enums: Vec<LiteralTrie>,
    root: SchemaId,
    any_json_id: SchemaId,
    any_object_id: SchemaId,
    any_array_id: SchemaId,
    never_id: SchemaId,
}

const LIT_TRUE: &[u8] = b"true";
const LIT_FALSE: &[u8] = b"false";
const LIT_NULL: &[u8] = b"null";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum ScalarLit {
    True,
    False,
    Null,
}

impl ScalarLit {
    #[inline]
    fn bytes(self) -> &'static [u8] {
        match self {
            ScalarLit::True => LIT_TRUE,
            ScalarLit::False => LIT_FALSE,
            ScalarLit::Null => LIT_NULL,
        }
    }
}

impl CompiledGrammar {
    fn new_base() -> Self {
        let mut g = Self {
            schemas: Vec::new(),
            enums: Vec::new(),
            root: SchemaId(0),
            any_json_id: SchemaId(0),
            any_object_id: SchemaId(1),
            any_array_id: SchemaId(2),
            never_id: SchemaId(3),
        };
        g.schemas.push(SchemaNode::AnyJson); // 0
        g.schemas.push(SchemaNode::Object(ObjectSchema {
            prop_schemas: Vec::new(),
            required_mask: PropBitSet::empty(0),
            all_props_mask: PropBitSet::empty(0),
            additional: AdditionalProps::Allow(SchemaId(0)),
            key_trie: None,
            prop_lookup: FxHashMap::default(),
        })); // 1
        g.schemas.push(SchemaNode::Array(ArraySchema {
            prefix_items: Vec::new(),
            items: SchemaId(0),
            min_items: 0,
            max_items: None,
        })); // 2
        g.schemas.push(SchemaNode::Never); // 3
        g
    }

    fn json_object() -> Self {
        let mut g = Self::new_base();
        g.root = g.any_object_id;
        g
    }

    fn from_json_schema(root_val: &Value) -> Result<Self, String> {
        Self::from_json_schema_in_doc(root_val, root_val)
    }

    fn from_json_schema_in_doc(node_val: &Value, root_doc: &Value) -> Result<Self, String> {
        let mut g = Self::new_base();
        let mut ref_cache: FxHashMap<String, SchemaId> = FxHashMap::default();
        let root_id = g.compile_node(node_val, root_doc, &mut ref_cache)?;
        if matches!(g.schemas[root_id.0 as usize], SchemaNode::Never) {
            return Err("JSON schema root is unsatisfiable (false/empty enum)".to_string());
        }
        g.root = root_id;
        Ok(g)
    }

    fn alloc_schema(&mut self, node: SchemaNode) -> SchemaId {
        let id = SchemaId(self.schemas.len() as u32);
        self.schemas.push(node);
        id
    }

    fn alloc_enum(&mut self, literals: Vec<Vec<u8>>) -> SchemaId {
        if literals.is_empty() {
            return self.never_id;
        }
        let eid = self.enums.len() as u32;
        self.enums.push(LiteralTrie::build(&literals));
        self.alloc_schema(SchemaNode::Enum(eid))
    }

    fn resolve_pointer<'a>(root_doc: &'a Value, ptr: &str) -> Option<&'a Value> {
        if ptr == "#" || ptr == "#/" {
            return Some(root_doc);
        }
        let rest = ptr.strip_prefix("#/")?;
        let mut cur = root_doc;
        for raw_seg in rest.split('/') {
            let seg = if raw_seg.contains('~') {
                raw_seg.replace("~1", "/").replace("~0", "~")
            } else {
                raw_seg.to_string()
            };
            match cur {
                Value::Object(map) => cur = map.get(&seg)?,
                Value::Array(arr) => {
                    let idx: usize = seg.parse().ok()?;
                    cur = arr.get(idx)?;
                }
                _ => return None,
            }
        }
        Some(cur)
    }

    fn compile_const_value(&mut self, val: &Value) -> SchemaId {
        match val {
            Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => {
                let s = serde_json::to_string(val).unwrap_or_else(|_| "null".to_string());
                self.alloc_enum(vec![s.into_bytes()])
            }
            Value::Array(items) => {
                let mut prefix_items = Vec::with_capacity(items.len());
                for item in items {
                    prefix_items.push(self.compile_const_value(item));
                }
                self.alloc_schema(SchemaNode::Array(ArraySchema {
                    prefix_items,
                    items: self.never_id,
                    min_items: items.len(),
                    max_items: Some(items.len()),
                }))
            }
            Value::Object(map) => {
                let n = map.len();
                let mut prop_schemas = Vec::with_capacity(n);
                let mut key_bytes = Vec::with_capacity(n);
                for (k, v) in map {
                    prop_schemas.push(self.compile_const_value(v));
                    let enc = serde_json::to_string(k).unwrap();
                    key_bytes.push(enc.as_bytes()[1..].to_vec());
                }
                let all_mask = PropBitSet::all_n(n);
                let key_trie = if n > 0 {
                    Some(KeyTrie::build(&key_bytes))
                } else {
                    None
                };
                self.alloc_schema(SchemaNode::Object(ObjectSchema {
                    prop_schemas,
                    required_mask: all_mask.clone(),
                    all_props_mask: all_mask,
                    additional: AdditionalProps::Forbid,
                    key_trie,
                    prop_lookup: FxHashMap::default(),
                }))
            }
        }
    }

    fn compile_node(
        &mut self,
        node: &Value,
        root_doc: &Value,
        ref_cache: &mut FxHashMap<String, SchemaId>,
    ) -> Result<SchemaId, String> {
        match node {
            Value::Bool(true) => return Ok(self.any_json_id),
            Value::Bool(false) => return Ok(self.never_id),
            Value::Object(_) => {}
            _ => return Err(format!("JSON schema node must be object or bool, got {node}")),
        }
        let map = node.as_object().unwrap();

        // 1. `$ref` (cycle-safe via placeholder reservation in `ref_cache`).
        if let Some(ref_str) = map.get("$ref").and_then(|v| v.as_str()) {
            if let Some(&cached) = ref_cache.get(ref_str) {
                return Ok(cached);
            }
            let target = Self::resolve_pointer(root_doc, ref_str)
                .ok_or_else(|| format!("Unresolved JSON schema $ref: {ref_str}"))?;
            let slot = self.alloc_schema(SchemaNode::AnyJson);
            ref_cache.insert(ref_str.to_string(), slot);
            let compiled_id = self.compile_node(target, root_doc, ref_cache)?;
            if compiled_id != slot {
                let compiled_node = self.schemas[compiled_id.0 as usize].clone();
                self.schemas[slot.0 as usize] = compiled_node;
            }
            return Ok(slot);
        }

        // 2. `const`
        if let Some(cval) = map.get("const") {
            return Ok(self.compile_const_value(cval));
        }

        // 3. `enum`
        if let Some(en) = map.get("enum") {
            let arr = en
                .as_array()
                .ok_or_else(|| "'enum' in JSON schema must be an array".to_string())?;
            let mut scalar_lits: Vec<Vec<u8>> = Vec::new();
            let mut complex_ids: Vec<SchemaId> = Vec::new();
            for v in arr {
                match v {
                    Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => {
                        let s = serde_json::to_string(v).unwrap();
                        scalar_lits.push(s.into_bytes());
                    }
                    Value::Array(_) | Value::Object(_) => {
                        complex_ids.push(self.compile_const_value(v));
                    }
                }
            }
            if !scalar_lits.is_empty() {
                complex_ids.push(self.alloc_enum(scalar_lits));
            }
            return Ok(self.make_union(complex_ids));
        }

        // 4. `anyOf` / `oneOf`
        for union_kw in ["anyOf", "oneOf"] {
            if let Some(arr_val) = map.get(union_kw) {
                let arr = arr_val
                    .as_array()
                    .ok_or_else(|| format!("'{union_kw}' must be an array"))?;
                let mut branches = Vec::with_capacity(arr.len());
                for item in arr {
                    branches.push(self.compile_node(item, root_doc, ref_cache)?);
                }
                return Ok(self.make_union(branches));
            }
        }

        // 5. `allOf` (common Pydantic `$ref` wrapper or merged object schemas)
        if let Some(all_val) = map.get("allOf") {
            let arr = all_val
                .as_array()
                .ok_or_else(|| "'allOf' must be an array".to_string())?;
            if arr.len() == 1 {
                return self.compile_node(&arr[0], root_doc, ref_cache);
            }
            // Merge object `properties`/`required`/`additionalProperties` across allOf entries.
            let mut merged = serde_json::Map::new();
            let mut merged_props = serde_json::Map::new();
            let mut merged_req: Vec<Value> = Vec::new();
            let mut saw_obj = false;
            for item in arr {
                let resolved = if let Some(r) = item.get("$ref").and_then(|v| v.as_str()) {
                    Self::resolve_pointer(root_doc, r)
                        .ok_or_else(|| format!("Unresolved JSON schema $ref: {r}"))?
                } else {
                    item
                };
                if let Some(obj) = resolved.as_object() {
                    if let Some(props) = obj.get("properties").and_then(|v| v.as_object()) {
                        saw_obj = true;
                        for (k, v) in props {
                            merged_props.insert(k.clone(), v.clone());
                        }
                    }
                    if let Some(req) = obj.get("required").and_then(|v| v.as_array()) {
                        saw_obj = true;
                        for r in req {
                            if !merged_req.contains(r) {
                                merged_req.push(r.clone());
                            }
                        }
                    }
                    if let Some(ap) = obj.get("additionalProperties") {
                        merged.insert("additionalProperties".to_string(), ap.clone());
                    }
                }
            }
            if saw_obj {
                merged.insert("type".to_string(), Value::String("object".to_string()));
                merged.insert("properties".to_string(), Value::Object(merged_props));
                merged.insert("required".to_string(), Value::Array(merged_req));
                return self.compile_node(&Value::Object(merged), root_doc, ref_cache);
            }
            if let Some(first) = arr.first() {
                return self.compile_node(first, root_doc, ref_cache);
            }
        }

        // 6. `type` (string or list of strings, or inferred from properties/items)
        if let Some(type_val) = map.get("type") {
            if let Some(t_str) = type_val.as_str() {
                return self.compile_typed(t_str, map, root_doc, ref_cache);
            }
            if let Some(t_arr) = type_val.as_array() {
                let mut branches = Vec::with_capacity(t_arr.len());
                for item in t_arr {
                    let t_str = item
                        .as_str()
                        .ok_or_else(|| format!("Invalid element in 'type' array: {item}"))?;
                    branches.push(self.compile_typed(t_str, map, root_doc, ref_cache)?);
                }
                return Ok(self.make_union(branches));
            }
            return Err(format!("Unsupported 'type' value in JSON schema: {type_val}"));
        }

        if map.contains_key("properties")
            || map.contains_key("required")
            || map.contains_key("additionalProperties")
        {
            return self.compile_typed("object", map, root_doc, ref_cache);
        }
        if map.contains_key("items") || map.contains_key("prefixItems") {
            return self.compile_typed("array", map, root_doc, ref_cache);
        }

        Ok(self.any_json_id)
    }

    fn make_union(&mut self, branches: Vec<SchemaId>) -> SchemaId {
        let mut flat = Vec::new();
        for b in branches {
            if b == self.never_id || matches!(self.schemas[b.0 as usize], SchemaNode::Never) {
                continue;
            }
            if let SchemaNode::Union(inner) = &self.schemas[b.0 as usize] {
                for &x in inner {
                    if !flat.contains(&x) {
                        flat.push(x);
                    }
                }
            } else if !flat.contains(&b) {
                flat.push(b);
            }
        }
        match flat.len() {
            0 => self.never_id,
            1 => flat[0],
            _ => self.alloc_schema(SchemaNode::Union(flat)),
        }
    }

    fn compile_typed(
        &mut self,
        type_str: &str,
        map: &serde_json::Map<String, Value>,
        root_doc: &Value,
        ref_cache: &mut FxHashMap<String, SchemaId>,
    ) -> Result<SchemaId, String> {
        match type_str {
            "null" => Ok(self.alloc_schema(SchemaNode::Null)),
            "boolean" => Ok(self.alloc_schema(SchemaNode::Boolean)),
            "integer" => Ok(self.alloc_schema(SchemaNode::Integer)),
            "number" => Ok(self.alloc_schema(SchemaNode::Number)),
            "string" => Ok(self.alloc_schema(SchemaNode::String)),
            "array" => {
                let mut prefix_items = Vec::new();
                if let Some(pi) = map.get("prefixItems").and_then(|v| v.as_array()) {
                    for p in pi {
                        prefix_items.push(self.compile_node(p, root_doc, ref_cache)?);
                    }
                }
                let items = match map.get("items") {
                    None => self.any_json_id,
                    Some(v) => self.compile_node(v, root_doc, ref_cache)?,
                };
                let min_items = map
                    .get("minItems")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0) as usize;
                let max_items = map
                    .get("maxItems")
                    .and_then(|v| v.as_u64())
                    .map(|n| n as usize);
                Ok(self.alloc_schema(SchemaNode::Array(ArraySchema {
                    prefix_items,
                    items,
                    min_items,
                    max_items,
                })))
            }
            "object" => {
                let additional = match map.get("additionalProperties") {
                    None | Some(Value::Bool(true)) => AdditionalProps::Allow(self.any_json_id),
                    Some(Value::Bool(false)) => AdditionalProps::Forbid,
                    Some(sub) => AdditionalProps::Allow(self.compile_node(sub, root_doc, ref_cache)?),
                };

                let mut prop_names: Vec<String> = Vec::new();
                let mut prop_schemas: Vec<SchemaId> = Vec::new();
                let mut prop_lookup: FxHashMap<String, usize> = FxHashMap::default();

                if let Some(props) = map.get("properties").and_then(|v| v.as_object()) {
                    for (k, v) in props {
                        let sid = self.compile_node(v, root_doc, ref_cache)?;
                        let idx = prop_names.len();
                        prop_names.push(k.clone());
                        prop_schemas.push(sid);
                        prop_lookup.insert(k.clone(), idx);
                    }
                }

                let mut req_indices: Vec<usize> = Vec::new();
                if let Some(req) = map.get("required").and_then(|v| v.as_array()) {
                    for item in req {
                        let rname = item
                            .as_str()
                            .ok_or_else(|| format!("'required' item must be string, got {item}"))?;
                        if let Some(&idx) = prop_lookup.get(rname) {
                            req_indices.push(idx);
                        } else {
                            match additional {
                                AdditionalProps::Allow(add_sid) => {
                                    let idx = prop_names.len();
                                    prop_names.push(rname.to_string());
                                    prop_schemas.push(add_sid);
                                    prop_lookup.insert(rname.to_string(), idx);
                                    req_indices.push(idx);
                                }
                                AdditionalProps::Forbid => {
                                    return Err(format!(
                                        "Required property {rname:?} not in 'properties' with additionalProperties=false"
                                    ));
                                }
                            }
                        }
                    }
                }

                let n_props = prop_names.len();
                let mut required_mask = PropBitSet::empty(n_props);
                for idx in req_indices {
                    required_mask.set(idx);
                }
                let all_props_mask = PropBitSet::all_n(n_props);

                let (key_trie, final_lookup) = match additional {
                    AdditionalProps::Forbid => {
                        let trie = if n_props > 0 {
                            let mut key_bytes = Vec::with_capacity(n_props);
                            for k in &prop_names {
                                let enc = serde_json::to_string(k).unwrap();
                                // Strip leading `"`, keep trailing `"` so trie matches key content + close quote.
                                key_bytes.push(enc.as_bytes()[1..].to_vec());
                            }
                            Some(KeyTrie::build(&key_bytes))
                        } else {
                            None
                        };
                        (trie, FxHashMap::default())
                    }
                    AdditionalProps::Allow(_) => (None, prop_lookup),
                };

                Ok(self.alloc_schema(SchemaNode::Object(ObjectSchema {
                    prop_schemas,
                    required_mask,
                    all_props_mask,
                    additional,
                    key_trie,
                    prop_lookup: final_lookup,
                })))
            }
            other => Err(format!("Unsupported JSON schema type: {other:?}")),
        }
    }
}

// ============================================================================
// JSON Pushdown Automaton (PDA) State & Byte Stepper
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Frame {
    Object {
        schema: SchemaId,
        seen: PropBitSet,
    },
    Array {
        schema: SchemaId,
        count: usize,
    },
}

#[inline]
fn dummy_frame() -> Frame {
    Frame::Array {
        schema: SchemaId(0),
        count: 0,
    }
}

/// Small-vector stack for `JsonPdaState`: zero heap allocations up to nesting depth 8!
#[derive(Debug)]
enum FrameStack {
    Inline {
        len: u8,
        items: [Frame; INLINE_FRAMES],
    },
    Heap(Vec<Frame>),
}

impl FrameStack {
    #[inline]
    fn new() -> Self {
        FrameStack::Inline {
            len: 0,
            items: std::array::from_fn(|_| dummy_frame()),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            FrameStack::Inline { len, .. } => *len as usize,
            FrameStack::Heap(v) => v.len(),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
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
    fn last(&self) -> Option<&Frame> {
        match self {
            FrameStack::Inline { len, items } => {
                let n = *len as usize;
                if n == 0 { None } else { Some(&items[n - 1]) }
            }
            FrameStack::Heap(v) => v.last(),
        }
    }

    #[inline]
    fn last_mut(&mut self) -> Option<&mut Frame> {
        match self {
            FrameStack::Inline { len, items } => {
                let n = *len as usize;
                if n == 0 { None } else { Some(&mut items[n - 1]) }
            }
            FrameStack::Heap(v) => v.last_mut(),
        }
    }

    #[inline]
    fn push(&mut self, frame: Frame) {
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
    fn pop(&mut self) -> Option<Frame> {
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
enum SchemaVisited {
    Bits64(u64),
    Bits256([u64; 4]),
    Set(FxHashSet<SchemaId>),
}

impl SchemaVisited {
    #[inline]
    fn new(num_schemas: usize) -> Self {
        if num_schemas <= 64 {
            SchemaVisited::Bits64(0)
        } else if num_schemas <= 256 {
            SchemaVisited::Bits256([0; 4])
        } else {
            SchemaVisited::Set(FxHashSet::default())
        }
    }

    #[inline]
    fn insert(&mut self, sid: SchemaId) -> bool {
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
enum StrPurpose {
    Value,
    /// Open object with no listed properties (`json_object`): no key buffering needed.
    AnyObjKey {
        val_schema: SchemaId,
    },
    /// Open object with listed properties + `additionalProperties != false`.
    OpenObjKey {
        obj_schema: SchemaId,
        key_bytes: Vec<u8>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Phase {
    /// Before the root JSON value: allows bounded leading whitespace (<= MAX_ROOT_LEADING_WS_BYTES)
    /// so models can emit Qwen4's natural `</think>\n\n{` without looping on preamble whitespace.
    ExpectRootValue {
        schema: SchemaId,
        ws_used: u8,
    },
    ExpectValue(SchemaId),
    InString {
        esc: StrEsc,
        utf8: Utf8Expect,
        purpose: StrPurpose,
    },
    InScalarLit {
        lit: ScalarLit,
        pos: u8,
    },
    InEnum {
        enum_id: u32,
        node: u32,
    },
    InNumber {
        allow_frac_exp: bool,
        num_state: NumState,
    },
    ObjStart,
    ObjExpectKey,
    InListedKey {
        obj_schema: SchemaId,
        node: u32,
    },
    ObjExpectColon {
        val_schema: SchemaId,
    },
    ObjAfterValue,
    ArrStart,
    ArrAfterValue,
    Complete,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct JsonPdaState {
    stack: FrameStack,
    phase: Phase,
    /// Consecutive JSON whitespace bytes emitted between structural tokens.
    /// Resets to 0 on every non-whitespace byte; capped at `MAX_CONSECUTIVE_WS_BYTES`.
    ws_run: u8,
}

enum StepOut {
    Dead,
    One(JsonPdaState),
    Many(Vec<JsonPdaState>),
}

#[inline]
fn push_step_out(acc: &mut StepOut, s: JsonPdaState) {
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
enum AllowedBytes {
    None,
    Exact(u8),
    Small { buf: [u8; 16], len: u8 },
    Bitmap([u64; 4]),
}

impl AllowedBytes {
    fn from_slice(bs: &[u8]) -> Self {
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
    fn set_bm(bm: &mut [u64; 4], b: u8) {
        bm[(b >> 6) as usize] |= 1u64 << (b & 63);
    }

    #[inline]
    fn set_ws_bm(bm: &mut [u64; 4]) {
        Self::set_bm(bm, b' ');
        Self::set_bm(bm, b'\t');
        Self::set_bm(bm, b'\r');
        Self::set_bm(bm, b'\n');
    }

    #[inline]
    fn add_to_bitmap(&self, bm: &mut [u64; 4]) {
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
    fn initial(root: SchemaId) -> Self {
        Self {
            stack: FrameStack::new(),
            phase: Phase::ExpectRootValue {
                schema: root,
                ws_used: 0,
            },
            ws_run: 0,
        }
    }

    fn initial_no_leading_ws(root: SchemaId) -> Self {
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
    fn clone_reset_ws(&self) -> Self {
        let mut next = self.clone();
        next.ws_run = 0;
        next
    }

    #[inline]
    fn step_structural_ws(&self) -> StepOut {
        if self.ws_run < MAX_CONSECUTIVE_WS_BYTES {
            let mut next = self.clone();
            next.ws_run += 1;
            StepOut::One(next)
        } else {
            StepOut::Dead
        }
    }

    #[inline]
    fn can_accept_eos(&self, grammar: &CompiledGrammar) -> bool {
        match &self.phase {
            Phase::Complete => true,
            Phase::InNumber { num_state, .. } => self.stack.is_empty() && num_state.can_finish(),
            Phase::InEnum { enum_id, node } => {
                self.stack.is_empty() && grammar.enums[*enum_id as usize].nodes[*node as usize].is_terminal
            }
            _ => false,
        }
    }

    /// Transitions after a value finishes (either closing `"`, `}`, `]`, scalar literal, enum, or number).
    /// Saturates array `count` once past `max(min_items, prefix_items.len())` for unbounded arrays so
    /// all subsequent elements hit the same PDA-state -> mask LRU entry!
    fn finish_value(&mut self, grammar: &CompiledGrammar) {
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

    /// Computes a tight superset of allowed next bytes for Radix Trie edge pruning.
    fn allowed_next_bytes(&self, grammar: &CompiledGrammar) -> AllowedBytes {
        match &self.phase {
            // Root JSON value is complete: allow ONLY EOS (no trailing whitespace loop!).
            Phase::Complete => AllowedBytes::None,
            Phase::ObjExpectColon { .. } => {
                if self.ws_run < MAX_CONSECUTIVE_WS_BYTES {
                    AllowedBytes::from_slice(b" \t\r\n:")
                } else {
                    AllowedBytes::Exact(b':')
                }
            }
            Phase::ObjStart => {
                let Some(Frame::Object { schema, seen }) = self.stack.last() else {
                    return AllowedBytes::None;
                };
                let SchemaNode::Object(obj) = &grammar.schemas[schema.0 as usize] else {
                    return AllowedBytes::None;
                };
                let mut bs = [0u8; 6];
                let mut n = 0;
                if self.ws_run < MAX_CONSECUTIVE_WS_BYTES {
                    bs[0] = b' ';
                    bs[1] = b'\t';
                    bs[2] = b'\r';
                    bs[3] = b'\n';
                    n = 4;
                }
                if obj.can_close(seen) {
                    bs[n] = b'}';
                    n += 1;
                }
                if obj.can_emit_more_keys(seen) {
                    bs[n] = b'"';
                    n += 1;
                }
                AllowedBytes::from_slice(&bs[..n])
            }
            Phase::ObjExpectKey => {
                if self.ws_run < MAX_CONSECUTIVE_WS_BYTES {
                    AllowedBytes::from_slice(b" \t\r\n\"")
                } else {
                    AllowedBytes::Exact(b'"')
                }
            }
            Phase::ObjAfterValue => {
                let Some(Frame::Object { schema, seen }) = self.stack.last() else {
                    return AllowedBytes::None;
                };
                let SchemaNode::Object(obj) = &grammar.schemas[schema.0 as usize] else {
                    return AllowedBytes::None;
                };
                let mut bs = [0u8; 6];
                let mut n = 0;
                if self.ws_run < MAX_CONSECUTIVE_WS_BYTES {
                    bs[0] = b' ';
                    bs[1] = b'\t';
                    bs[2] = b'\r';
                    bs[3] = b'\n';
                    n = 4;
                }
                if obj.can_close(seen) {
                    bs[n] = b'}';
                    n += 1;
                }
                if obj.can_emit_more_keys(seen) {
                    bs[n] = b',';
                    n += 1;
                }
                AllowedBytes::from_slice(&bs[..n])
            }
            Phase::InListedKey { obj_schema, node } => {
                let Some(Frame::Object { seen, .. }) = self.stack.last() else {
                    return AllowedBytes::None;
                };
                let SchemaNode::Object(obj) = &grammar.schemas[obj_schema.0 as usize] else {
                    return AllowedBytes::None;
                };
                let Some(ref kt) = obj.key_trie else {
                    return AllowedBytes::None;
                };
                let kn = &kt.nodes[*node as usize];
                if kn.edges.len() <= 16 {
                    let mut buf = [0u8; 16];
                    let mut len = 0usize;
                    for &(b, ch) in &kn.edges {
                        if seen.has_unseen_in(&kt.nodes[ch as usize].reachable) {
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
                } else {
                    let mut bm = [0u64; 4];
                    for &(b, ch) in &kn.edges {
                        if seen.has_unseen_in(&kt.nodes[ch as usize].reachable) {
                            AllowedBytes::set_bm(&mut bm, b);
                        }
                    }
                    AllowedBytes::Bitmap(bm)
                }
            }
            Phase::InScalarLit { lit, pos } => {
                let bytes = lit.bytes();
                if (*pos as usize) < bytes.len() {
                    AllowedBytes::Exact(bytes[*pos as usize])
                } else {
                    AllowedBytes::None
                }
            }
            Phase::InEnum { enum_id, node } => {
                let trie = &grammar.enums[*enum_id as usize];
                let en = &trie.nodes[*node as usize];
                let mut bm = [0u64; 4];
                let mut count = 0usize;
                let mut single = 0u8;
                for &(b, _) in &en.edges {
                    AllowedBytes::set_bm(&mut bm, b);
                    single = b;
                    count += 1;
                }
                if en.is_terminal {
                    self.add_post_value_bytes_bm(grammar, &mut bm);
                    AllowedBytes::Bitmap(bm)
                } else if count == 0 {
                    AllowedBytes::None
                } else if count == 1 {
                    AllowedBytes::Exact(single)
                } else {
                    AllowedBytes::Bitmap(bm)
                }
            }
            Phase::InNumber {
                allow_frac_exp,
                num_state,
            } => {
                let mut bm = [0u64; 4];
                match num_state {
                    NumState::AfterMinus => {
                        for b in b'0'..=b'9' {
                            AllowedBytes::set_bm(&mut bm, b);
                        }
                    }
                    NumState::AfterZero => {
                        if *allow_frac_exp {
                            AllowedBytes::set_bm(&mut bm, b'.');
                            AllowedBytes::set_bm(&mut bm, b'e');
                            AllowedBytes::set_bm(&mut bm, b'E');
                        }
                        self.add_post_value_bytes_bm(grammar, &mut bm);
                    }
                    NumState::InInt => {
                        for b in b'0'..=b'9' {
                            AllowedBytes::set_bm(&mut bm, b);
                        }
                        if *allow_frac_exp {
                            AllowedBytes::set_bm(&mut bm, b'.');
                            AllowedBytes::set_bm(&mut bm, b'e');
                            AllowedBytes::set_bm(&mut bm, b'E');
                        }
                        self.add_post_value_bytes_bm(grammar, &mut bm);
                    }
                    NumState::AfterDot => {
                        for b in b'0'..=b'9' {
                            AllowedBytes::set_bm(&mut bm, b);
                        }
                    }
                    NumState::InFrac => {
                        for b in b'0'..=b'9' {
                            AllowedBytes::set_bm(&mut bm, b);
                        }
                        AllowedBytes::set_bm(&mut bm, b'e');
                        AllowedBytes::set_bm(&mut bm, b'E');
                        self.add_post_value_bytes_bm(grammar, &mut bm);
                    }
                    NumState::AfterExp => {
                        AllowedBytes::set_bm(&mut bm, b'+');
                        AllowedBytes::set_bm(&mut bm, b'-');
                        for b in b'0'..=b'9' {
                            AllowedBytes::set_bm(&mut bm, b);
                        }
                    }
                    NumState::AfterExpSign => {
                        for b in b'0'..=b'9' {
                            AllowedBytes::set_bm(&mut bm, b);
                        }
                    }
                    NumState::InExp => {
                        for b in b'0'..=b'9' {
                            AllowedBytes::set_bm(&mut bm, b);
                        }
                        self.add_post_value_bytes_bm(grammar, &mut bm);
                    }
                }
                AllowedBytes::Bitmap(bm)
            }
            Phase::ArrStart => {
                let Some(Frame::Array { schema, .. }) = self.stack.last() else {
                    return AllowedBytes::None;
                };
                let SchemaNode::Array(arr) = &grammar.schemas[schema.0 as usize] else {
                    return AllowedBytes::None;
                };
                let mut bm = [0u64; 4];
                if self.ws_run < MAX_CONSECUTIVE_WS_BYTES {
                    AllowedBytes::set_ws_bm(&mut bm);
                }
                if arr.min_items == 0 {
                    AllowedBytes::set_bm(&mut bm, b']');
                }
                if arr.max_items.map_or(true, |m| m > 0) {
                    let elem = arr.schema_for_index(0);
                    let mut visited = SchemaVisited::new(grammar.schemas.len());
                    add_schema_first_bytes(grammar, elem, self.stack.len(), &mut visited, &mut bm);
                }
                AllowedBytes::Bitmap(bm)
            }
            Phase::ArrAfterValue => {
                let Some(Frame::Array { schema, count }) = self.stack.last() else {
                    return AllowedBytes::None;
                };
                let SchemaNode::Array(arr) = &grammar.schemas[schema.0 as usize] else {
                    return AllowedBytes::None;
                };
                let mut bs = [0u8; 6];
                let mut n = 0;
                if self.ws_run < MAX_CONSECUTIVE_WS_BYTES {
                    bs[0] = b' ';
                    bs[1] = b'\t';
                    bs[2] = b'\r';
                    bs[3] = b'\n';
                    n = 4;
                }
                if *count >= arr.min_items {
                    bs[n] = b']';
                    n += 1;
                }
                if arr.max_items.map_or(true, |m| *count < m) {
                    let next_sid = arr.schema_for_index(*count);
                    if !matches!(grammar.schemas[next_sid.0 as usize], SchemaNode::Never) {
                        bs[n] = b',';
                        n += 1;
                    }
                }
                AllowedBytes::from_slice(&bs[..n])
            }
            Phase::ExpectRootValue { schema, ws_used } => {
                let mut bm = [0u64; 4];
                if *ws_used < MAX_ROOT_LEADING_WS_BYTES {
                    AllowedBytes::set_ws_bm(&mut bm);
                }
                let mut visited = SchemaVisited::new(grammar.schemas.len());
                add_schema_first_bytes(grammar, *schema, self.stack.len(), &mut visited, &mut bm);
                AllowedBytes::Bitmap(bm)
            }
            Phase::ExpectValue(sid) => {
                let mut bm = [0u64; 4];
                if self.ws_run < MAX_CONSECUTIVE_WS_BYTES {
                    AllowedBytes::set_ws_bm(&mut bm);
                }
                let mut visited = SchemaVisited::new(grammar.schemas.len());
                add_schema_first_bytes(grammar, *sid, self.stack.len(), &mut visited, &mut bm);
                AllowedBytes::Bitmap(bm)
            }
            Phase::InString { esc, utf8, .. } => {
                let mut bm = [0u64; 4];
                match *utf8 {
                    Utf8Expect::Cont {
                        min_next, max_next, ..
                    } => {
                        for b in min_next..=max_next {
                            AllowedBytes::set_bm(&mut bm, b);
                        }
                    }
                    Utf8Expect::Ready => match *esc {
                        StrEsc::Normal => {
                            for b in 0x20u8..=0x7F {
                                AllowedBytes::set_bm(&mut bm, b);
                            }
                            for b in 0xC2u8..=0xF4 {
                                AllowedBytes::set_bm(&mut bm, b);
                            }
                        }
                        StrEsc::Backslash => {
                            for &b in b"\"\\/bfnrtu" {
                                AllowedBytes::set_bm(&mut bm, b);
                            }
                        }
                        StrEsc::Hex(_) => {
                            for b in b'0'..=b'9' {
                                AllowedBytes::set_bm(&mut bm, b);
                            }
                            for b in b'a'..=b'f' {
                                AllowedBytes::set_bm(&mut bm, b);
                            }
                            for b in b'A'..=b'F' {
                                AllowedBytes::set_bm(&mut bm, b);
                            }
                        }
                    },
                }
                AllowedBytes::Bitmap(bm)
            }
        }
    }

    fn add_post_value_bytes_bm(&self, grammar: &CompiledGrammar, bm: &mut [u64; 4]) {
        match self.stack.last() {
            // Top-level value completes into `Phase::Complete`, which accepts ONLY EOS (no trailing ws).
            None => {}
            Some(Frame::Object { schema, seen }) => {
                AllowedBytes::set_ws_bm(bm);
                if let SchemaNode::Object(obj) = &grammar.schemas[schema.0 as usize] {
                    if obj.can_close(seen) {
                        AllowedBytes::set_bm(bm, b'}');
                    }
                    if obj.can_emit_more_keys(seen) {
                        AllowedBytes::set_bm(bm, b',');
                    }
                }
            }
            Some(Frame::Array { schema, count }) => {
                AllowedBytes::set_ws_bm(bm);
                if let SchemaNode::Array(arr) = &grammar.schemas[schema.0 as usize] {
                    let next_count = *count + 1;
                    if next_count >= arr.min_items {
                        AllowedBytes::set_bm(bm, b']');
                    }
                    if arr.max_items.map_or(true, |m| next_count < m) {
                        let next_sid = arr.schema_for_index(next_count);
                        if !matches!(grammar.schemas[next_sid.0 as usize], SchemaNode::Never) {
                            AllowedBytes::set_bm(bm, b',');
                        }
                    }
                }
            }
        }
    }

    /// Steps this PDA state by a single byte `b`.
    fn step_byte(&self, grammar: &CompiledGrammar, b: u8) -> StepOut {
        match &self.phase {
            // Root JSON value is complete: forbid trailing bytes so ONLY EOS is allowed!
            Phase::Complete => StepOut::Dead,
            Phase::InString { esc, utf8, purpose } => {
                let mut next_esc = *esc;
                let mut next_utf8 = *utf8;
                match step_json_string_byte(&mut next_esc, &mut next_utf8, b) {
                    StrByteStep::Invalid => StepOut::Dead,
                    StrByteStep::Continue => {
                        let mut next = self.clone();
                        if let Phase::InString {
                            esc: e,
                            utf8: u,
                            purpose: p,
                        } = &mut next.phase
                        {
                            *e = next_esc;
                            *u = next_utf8;
                            if let StrPurpose::OpenObjKey { key_bytes, .. } = p {
                                if key_bytes.len() >= MAX_OPEN_KEY_BYTES {
                                    return StepOut::Dead;
                                }
                                key_bytes.push(b);
                            }
                        }
                        StepOut::One(next)
                    }
                    StrByteStep::CloseQuote => {
                        let mut next = self.clone();
                        match purpose {
                            StrPurpose::Value => {
                                next.finish_value(grammar);
                                StepOut::One(next)
                            }
                            StrPurpose::AnyObjKey { val_schema } => {
                                next.phase = Phase::ObjExpectColon {
                                    val_schema: *val_schema,
                                };
                                StepOut::One(next)
                            }
                            StrPurpose::OpenObjKey {
                                obj_schema,
                                key_bytes,
                            } => {
                                let SchemaNode::Object(obj) = &grammar.schemas[obj_schema.0 as usize]
                                else {
                                    return StepOut::Dead;
                                };
                                let mut quoted = Vec::with_capacity(key_bytes.len() + 2);
                                quoted.push(b'"');
                                quoted.extend_from_slice(key_bytes);
                                quoted.push(b'"');
                                let Ok(decoded_key) = serde_json::from_slice::<String>(&quoted)
                                else {
                                    return StepOut::Dead;
                                };
                                if let Some(&prop_idx) = obj.prop_lookup.get(&decoded_key) {
                                    if let Some(Frame::Object { seen, .. }) = next.stack.last_mut() {
                                        if seen.contains(prop_idx) {
                                            return StepOut::Dead;
                                        }
                                        seen.set(prop_idx);
                                    } else {
                                        return StepOut::Dead;
                                    }
                                    next.phase = Phase::ObjExpectColon {
                                        val_schema: obj.prop_schemas[prop_idx],
                                    };
                                    StepOut::One(next)
                                } else if let Some(add_sid) = obj.additional_schema() {
                                    next.phase = Phase::ObjExpectColon {
                                        val_schema: add_sid,
                                    };
                                    StepOut::One(next)
                                } else {
                                    StepOut::Dead
                                }
                            }
                        }
                    }
                }
            }
            Phase::InScalarLit { lit, pos } => {
                let bytes = lit.bytes();
                let p = *pos as usize;
                if p < bytes.len() && bytes[p] == b {
                    let mut next = self.clone();
                    if p + 1 == bytes.len() {
                        next.finish_value(grammar);
                    } else {
                        next.phase = Phase::InScalarLit {
                            lit: *lit,
                            pos: (*pos) + 1,
                        };
                    }
                    StepOut::One(next)
                } else {
                    StepOut::Dead
                }
            }
            Phase::InEnum { enum_id, node } => {
                let trie = &grammar.enums[*enum_id as usize];
                let en = &trie.nodes[*node as usize];
                let mut acc = StepOut::Dead;
                if let Some(child) = trie.step(*node, b) {
                    let mut next = self.clone();
                    let cn = &trie.nodes[child as usize];
                    if cn.is_terminal && cn.edges.is_empty() {
                        next.finish_value(grammar);
                    } else {
                        next.phase = Phase::InEnum {
                            enum_id: *enum_id,
                            node: child,
                        };
                    }
                    push_step_out(&mut acc, next);
                }
                if en.is_terminal {
                    let mut fin = self.clone();
                    fin.finish_value(grammar);
                    match fin.step_byte(grammar, b) {
                        StepOut::Dead => {}
                        StepOut::One(s) => push_step_out(&mut acc, s),
                        StepOut::Many(v) => {
                            for s in v {
                                push_step_out(&mut acc, s);
                            }
                        }
                    }
                }
                acc
            }
            Phase::InNumber {
                allow_frac_exp,
                num_state,
            } => {
                if let Some(ns) = num_state.step_digit_or_part(*allow_frac_exp, b) {
                    let mut next = self.clone();
                    next.phase = Phase::InNumber {
                        allow_frac_exp: *allow_frac_exp,
                        num_state: ns,
                    };
                    StepOut::One(next)
                } else if num_state.can_finish() {
                    let mut next = self.clone();
                    next.finish_value(grammar);
                    next.step_byte(grammar, b)
                } else {
                    StepOut::Dead
                }
            }
            Phase::ObjStart => {
                if is_json_ws(b) {
                    return self.step_structural_ws();
                }
                let Some(Frame::Object { schema, seen }) = self.stack.last() else {
                    return StepOut::Dead;
                };
                let schema = *schema;
                let SchemaNode::Object(obj) = &grammar.schemas[schema.0 as usize] else {
                    return StepOut::Dead;
                };
                if b == b'}' && obj.can_close(seen) {
                    let mut next = self.clone_reset_ws();
                    next.stack.pop();
                    next.finish_value(grammar);
                    StepOut::One(next)
                } else if b == b'"' && obj.can_emit_more_keys(seen) {
                    self.enter_object_key(grammar, schema)
                } else {
                    StepOut::Dead
                }
            }
            Phase::ObjExpectKey => {
                if is_json_ws(b) {
                    return self.step_structural_ws();
                }
                let Some(Frame::Object { schema, seen }) = self.stack.last() else {
                    return StepOut::Dead;
                };
                let schema = *schema;
                let SchemaNode::Object(obj) = &grammar.schemas[schema.0 as usize] else {
                    return StepOut::Dead;
                };
                if b == b'"' && obj.can_emit_more_keys(seen) {
                    self.enter_object_key(grammar, schema)
                } else {
                    StepOut::Dead
                }
            }
            Phase::InListedKey { obj_schema, node } => {
                let Some(Frame::Object { seen, .. }) = self.stack.last() else {
                    return StepOut::Dead;
                };
                let SchemaNode::Object(obj) = &grammar.schemas[obj_schema.0 as usize] else {
                    return StepOut::Dead;
                };
                let Some(ref kt) = obj.key_trie else {
                    return StepOut::Dead;
                };
                let Some(child) = kt.step(*node, b, seen) else {
                    return StepOut::Dead;
                };
                let mut next = self.clone_reset_ws();
                if let Some(prop_idx) = kt.nodes[child as usize].terminal_prop {
                    if let Some(Frame::Object { seen: s, .. }) = next.stack.last_mut() {
                        s.set(prop_idx as usize);
                    }
                    next.phase = Phase::ObjExpectColon {
                        val_schema: obj.prop_schemas[prop_idx as usize],
                    };
                } else {
                    next.phase = Phase::InListedKey {
                        obj_schema: *obj_schema,
                        node: child,
                    };
                }
                StepOut::One(next)
            }
            Phase::ObjExpectColon { val_schema } => {
                if is_json_ws(b) {
                    self.step_structural_ws()
                } else if b == b':' {
                    let mut next = self.clone_reset_ws();
                    next.phase = Phase::ExpectValue(*val_schema);
                    StepOut::One(next)
                } else {
                    StepOut::Dead
                }
            }
            Phase::ObjAfterValue => {
                if is_json_ws(b) {
                    return self.step_structural_ws();
                }
                let Some(Frame::Object { schema, seen }) = self.stack.last() else {
                    return StepOut::Dead;
                };
                let SchemaNode::Object(obj) = &grammar.schemas[schema.0 as usize] else {
                    return StepOut::Dead;
                };
                if b == b'}' && obj.can_close(seen) {
                    let mut next = self.clone_reset_ws();
                    next.stack.pop();
                    next.finish_value(grammar);
                    StepOut::One(next)
                } else if b == b',' && obj.can_emit_more_keys(seen) {
                    let mut next = self.clone_reset_ws();
                    next.phase = Phase::ObjExpectKey;
                    StepOut::One(next)
                } else {
                    StepOut::Dead
                }
            }
            Phase::ArrStart => {
                if is_json_ws(b) {
                    return self.step_structural_ws();
                }
                let Some(Frame::Array { schema, .. }) = self.stack.last() else {
                    return StepOut::Dead;
                };
                let SchemaNode::Array(arr) = &grammar.schemas[schema.0 as usize] else {
                    return StepOut::Dead;
                };
                if b == b']' && arr.min_items == 0 {
                    let mut next = self.clone_reset_ws();
                    next.stack.pop();
                    next.finish_value(grammar);
                    return StepOut::One(next);
                }
                if arr.max_items.map_or(true, |m| m > 0) {
                    let elem_sid = arr.schema_for_index(0);
                    let mut next = self.clone_reset_ws();
                    next.phase = Phase::ExpectValue(elem_sid);
                    next.step_byte(grammar, b)
                } else {
                    StepOut::Dead
                }
            }
            Phase::ArrAfterValue => {
                if is_json_ws(b) {
                    return self.step_structural_ws();
                }
                let Some(Frame::Array { schema, count }) = self.stack.last() else {
                    return StepOut::Dead;
                };
                let SchemaNode::Array(arr) = &grammar.schemas[schema.0 as usize] else {
                    return StepOut::Dead;
                };
                if b == b']' && *count >= arr.min_items {
                    let mut next = self.clone_reset_ws();
                    next.stack.pop();
                    next.finish_value(grammar);
                    StepOut::One(next)
                } else if b == b',' && arr.max_items.map_or(true, |m| *count < m) {
                    let elem_sid = arr.schema_for_index(*count);
                    if matches!(grammar.schemas[elem_sid.0 as usize], SchemaNode::Never) {
                        return StepOut::Dead;
                    }
                    let mut next = self.clone_reset_ws();
                    next.phase = Phase::ExpectValue(elem_sid);
                    StepOut::One(next)
                } else {
                    StepOut::Dead
                }
            }
            Phase::ExpectRootValue { schema, ws_used } => {
                if is_json_ws(b) {
                    if *ws_used < MAX_ROOT_LEADING_WS_BYTES {
                        let mut next = self.clone_reset_ws();
                        next.phase = Phase::ExpectRootValue {
                            schema: *schema,
                            ws_used: *ws_used + 1,
                        };
                        return StepOut::One(next);
                    }
                    return StepOut::Dead;
                }
                let mut out = StepOut::Dead;
                let mut visited = SchemaVisited::new(grammar.schemas.len());
                self.step_expect_schema(grammar, *schema, b, &mut visited, &mut out);
                out
            }
            Phase::ExpectValue(sid) => {
                if is_json_ws(b) {
                    return self.step_structural_ws();
                }
                let mut out = StepOut::Dead;
                let mut visited = SchemaVisited::new(grammar.schemas.len());
                self.step_expect_schema(grammar, *sid, b, &mut visited, &mut out);
                out
            }
        }
    }

    fn enter_object_key(&self, grammar: &CompiledGrammar, obj_schema: SchemaId) -> StepOut {
        let SchemaNode::Object(obj) = &grammar.schemas[obj_schema.0 as usize] else {
            return StepOut::Dead;
        };
        let mut next = self.clone_reset_ws();
        if obj.key_trie.is_some() {
            next.phase = Phase::InListedKey {
                obj_schema,
                node: 0,
            };
        } else if obj.is_pure_open() {
            let val_schema = obj.additional_schema().unwrap_or(grammar.any_json_id);
            next.phase = Phase::InString {
                esc: StrEsc::Normal,
                utf8: Utf8Expect::Ready,
                purpose: StrPurpose::AnyObjKey { val_schema },
            };
        } else if obj.additional_schema().is_some() {
            next.phase = Phase::InString {
                esc: StrEsc::Normal,
                utf8: Utf8Expect::Ready,
                purpose: StrPurpose::OpenObjKey {
                    obj_schema,
                    key_bytes: Vec::new(),
                },
            };
        } else {
            return StepOut::Dead;
        }
        StepOut::One(next)
    }

    fn step_expect_schema(
        &self,
        grammar: &CompiledGrammar,
        sid: SchemaId,
        b: u8,
        visited: &mut SchemaVisited,
        out: &mut StepOut,
    ) {
        if !visited.insert(sid) {
            return;
        }
        match &grammar.schemas[sid.0 as usize] {
            SchemaNode::Never => {}
            SchemaNode::Union(branches) => {
                for &br in branches {
                    self.step_expect_schema(grammar, br, b, visited, out);
                }
            }
            SchemaNode::AnyJson => match b {
                b'{' if self.stack.len() < MAX_NESTING_DEPTH => {
                    let mut next = self.clone_reset_ws();
                    next.stack.push(Frame::Object {
                        schema: grammar.any_object_id,
                        seen: PropBitSet::empty(0),
                    });
                    next.phase = Phase::ObjStart;
                    push_step_out(out, next);
                }
                b'[' if self.stack.len() < MAX_NESTING_DEPTH => {
                    let mut next = self.clone_reset_ws();
                    next.stack.push(Frame::Array {
                        schema: grammar.any_array_id,
                        count: 0,
                    });
                    next.phase = Phase::ArrStart;
                    push_step_out(out, next);
                }
                b'"' => {
                    let mut next = self.clone_reset_ws();
                    next.phase = Phase::InString {
                        esc: StrEsc::Normal,
                        utf8: Utf8Expect::Ready,
                        purpose: StrPurpose::Value,
                    };
                    push_step_out(out, next);
                }
                b'-' => {
                    let mut next = self.clone_reset_ws();
                    next.phase = Phase::InNumber {
                        allow_frac_exp: true,
                        num_state: NumState::AfterMinus,
                    };
                    push_step_out(out, next);
                }
                b'0' => {
                    let mut next = self.clone_reset_ws();
                    next.phase = Phase::InNumber {
                        allow_frac_exp: true,
                        num_state: NumState::AfterZero,
                    };
                    push_step_out(out, next);
                }
                b'1'..=b'9' => {
                    let mut next = self.clone_reset_ws();
                    next.phase = Phase::InNumber {
                        allow_frac_exp: true,
                        num_state: NumState::InInt,
                    };
                    push_step_out(out, next);
                }
                b't' => {
                    let mut next = self.clone_reset_ws();
                    next.phase = Phase::InScalarLit {
                        lit: ScalarLit::True,
                        pos: 1,
                    };
                    push_step_out(out, next);
                }
                b'f' => {
                    let mut next = self.clone_reset_ws();
                    next.phase = Phase::InScalarLit {
                        lit: ScalarLit::False,
                        pos: 1,
                    };
                    push_step_out(out, next);
                }
                b'n' => {
                    let mut next = self.clone_reset_ws();
                    next.phase = Phase::InScalarLit {
                        lit: ScalarLit::Null,
                        pos: 1,
                    };
                    push_step_out(out, next);
                }
                _ => {}
            },
            SchemaNode::Null => {
                if b == b'n' {
                    let mut next = self.clone_reset_ws();
                    next.phase = Phase::InScalarLit {
                        lit: ScalarLit::Null,
                        pos: 1,
                    };
                    push_step_out(out, next);
                }
            }
            SchemaNode::Boolean => {
                if b == b't' {
                    let mut next = self.clone_reset_ws();
                    next.phase = Phase::InScalarLit {
                        lit: ScalarLit::True,
                        pos: 1,
                    };
                    push_step_out(out, next);
                } else if b == b'f' {
                    let mut next = self.clone_reset_ws();
                    next.phase = Phase::InScalarLit {
                        lit: ScalarLit::False,
                        pos: 1,
                    };
                    push_step_out(out, next);
                }
            }
            SchemaNode::Integer => {
                let ns = match b {
                    b'-' => Some(NumState::AfterMinus),
                    b'0' => Some(NumState::AfterZero),
                    b'1'..=b'9' => Some(NumState::InInt),
                    _ => None,
                };
                if let Some(num_state) = ns {
                    let mut next = self.clone_reset_ws();
                    next.phase = Phase::InNumber {
                        allow_frac_exp: false,
                        num_state,
                    };
                    push_step_out(out, next);
                }
            }
            SchemaNode::Number => {
                let ns = match b {
                    b'-' => Some(NumState::AfterMinus),
                    b'0' => Some(NumState::AfterZero),
                    b'1'..=b'9' => Some(NumState::InInt),
                    _ => None,
                };
                if let Some(num_state) = ns {
                    let mut next = self.clone_reset_ws();
                    next.phase = Phase::InNumber {
                        allow_frac_exp: true,
                        num_state,
                    };
                    push_step_out(out, next);
                }
            }
            SchemaNode::String => {
                if b == b'"' {
                    let mut next = self.clone_reset_ws();
                    next.phase = Phase::InString {
                        esc: StrEsc::Normal,
                        utf8: Utf8Expect::Ready,
                        purpose: StrPurpose::Value,
                    };
                    push_step_out(out, next);
                }
            }
            SchemaNode::Enum(enum_id) => {
                let trie = &grammar.enums[*enum_id as usize];
                if let Some(child) = trie.step(0, b) {
                    let mut next = self.clone_reset_ws();
                    let cn = &trie.nodes[child as usize];
                    if cn.is_terminal && cn.edges.is_empty() {
                        next.finish_value(grammar);
                    } else {
                        next.phase = Phase::InEnum {
                            enum_id: *enum_id,
                            node: child,
                        };
                    }
                    push_step_out(out, next);
                }
            }
            SchemaNode::Array(_) => {
                if b == b'[' && self.stack.len() < MAX_NESTING_DEPTH {
                    let mut next = self.clone_reset_ws();
                    next.stack.push(Frame::Array {
                        schema: sid,
                        count: 0,
                    });
                    next.phase = Phase::ArrStart;
                    push_step_out(out, next);
                }
            }
            SchemaNode::Object(obj) => {
                if b == b'{' && self.stack.len() < MAX_NESTING_DEPTH {
                    let mut next = self.clone_reset_ws();
                    next.stack.push(Frame::Object {
                        schema: sid,
                        seen: PropBitSet::empty(obj.prop_schemas.len()),
                    });
                    next.phase = Phase::ObjStart;
                    push_step_out(out, next);
                }
            }
        }
    }

    fn step_bytes(&self, grammar: &CompiledGrammar, bytes: &[u8]) -> StepOut {
        if bytes.is_empty() {
            return StepOut::One(self.clone());
        }
        let mut cur = match self.step_byte(grammar, bytes[0]) {
            StepOut::Dead => return StepOut::Dead,
            StepOut::One(s) => s,
            StepOut::Many(mut v) => {
                for &b in &bytes[1..] {
                    let mut next_v = Vec::new();
                    for st in &v {
                        match st.step_byte(grammar, b) {
                            StepOut::Dead => {}
                            StepOut::One(ns) => {
                                if !next_v.contains(&ns) && next_v.len() < MAX_ACTIVE_STATES {
                                    next_v.push(ns);
                                }
                            }
                            StepOut::Many(mv) => {
                                for ns in mv {
                                    if !next_v.contains(&ns) && next_v.len() < MAX_ACTIVE_STATES {
                                        next_v.push(ns);
                                    }
                                }
                            }
                        }
                    }
                    if next_v.is_empty() {
                        return StepOut::Dead;
                    }
                    v = next_v;
                }
                return if v.len() == 1 {
                    StepOut::One(v.pop().unwrap())
                } else {
                    StepOut::Many(v)
                };
            }
        };

        for (idx, &b) in bytes[1..].iter().enumerate() {
            match cur.step_byte(grammar, b) {
                StepOut::Dead => return StepOut::Dead,
                StepOut::One(s) => cur = s,
                StepOut::Many(mut v) => {
                    for &rb in &bytes[idx + 2..] {
                        let mut next_v = Vec::new();
                        for st in &v {
                            match st.step_byte(grammar, rb) {
                                StepOut::Dead => {}
                                StepOut::One(ns) => {
                                    if !next_v.contains(&ns) && next_v.len() < MAX_ACTIVE_STATES {
                                        next_v.push(ns);
                                    }
                                }
                                StepOut::Many(mv) => {
                                    for ns in mv {
                                        if !next_v.contains(&ns) && next_v.len() < MAX_ACTIVE_STATES
                                        {
                                            next_v.push(ns);
                                        }
                                    }
                                }
                            }
                        }
                        if next_v.is_empty() {
                            return StepOut::Dead;
                        }
                        v = next_v;
                    }
                    return if v.len() == 1 {
                        StepOut::One(v.pop().unwrap())
                    } else {
                        StepOut::Many(v)
                    };
                }
            }
        }
        StepOut::One(cur)
    }
}

fn add_schema_first_bytes(
    grammar: &CompiledGrammar,
    sid: SchemaId,
    depth: usize,
    visited: &mut SchemaVisited,
    bm: &mut [u64; 4],
) {
    if !visited.insert(sid) {
        return;
    }
    match &grammar.schemas[sid.0 as usize] {
        SchemaNode::Never => {}
        SchemaNode::Union(branches) => {
            for &br in branches {
                add_schema_first_bytes(grammar, br, depth, visited, bm);
            }
        }
        SchemaNode::AnyJson => {
            if depth < MAX_NESTING_DEPTH {
                AllowedBytes::set_bm(bm, b'{');
                AllowedBytes::set_bm(bm, b'[');
            }
            AllowedBytes::set_bm(bm, b'"');
            AllowedBytes::set_bm(bm, b'-');
            for b in b'0'..=b'9' {
                AllowedBytes::set_bm(bm, b);
            }
            AllowedBytes::set_bm(bm, b't');
            AllowedBytes::set_bm(bm, b'f');
            AllowedBytes::set_bm(bm, b'n');
        }
        SchemaNode::Null => AllowedBytes::set_bm(bm, b'n'),
        SchemaNode::Boolean => {
            AllowedBytes::set_bm(bm, b't');
            AllowedBytes::set_bm(bm, b'f');
        }
        SchemaNode::Integer | SchemaNode::Number => {
            AllowedBytes::set_bm(bm, b'-');
            for b in b'0'..=b'9' {
                AllowedBytes::set_bm(bm, b);
            }
        }
        SchemaNode::String => AllowedBytes::set_bm(bm, b'"'),
        SchemaNode::Enum(eid) => {
            for &(b, _) in &grammar.enums[*eid as usize].nodes[0].edges {
                AllowedBytes::set_bm(bm, b);
            }
        }
        SchemaNode::Array(_) => {
            if depth < MAX_NESTING_DEPTH {
                AllowedBytes::set_bm(bm, b'[');
            }
        }
        SchemaNode::Object(_) => {
            if depth < MAX_NESTING_DEPTH {
                AllowedBytes::set_bm(bm, b'{');
            }
        }
    }
}

// ============================================================================
// Fast Bitmask Generation via Precomputed Masks + Radix Byte Trie DFS
// ============================================================================

/// Zero-allocation trie DFS specialized for `Phase::InString { purpose: Value | AnyObjKey }`.
/// Avoids cloning `JsonPdaState.stack` across thousands of string-starting tokens (e.g. under `"`).
fn dfs_in_string_trie(
    trie: &RadixByteTrie,
    grammar: &CompiledGrammar,
    node_id: u32,
    esc: StrEsc,
    utf8: Utf8Expect,
    post_quote_state: Option<&JsonPdaState>,
    mask: &mut [u32],
    is_root: bool,
) {
    let node = &trie.nodes[node_id as usize];
    if !is_root {
        trie.mark_terminals(node, mask);
        if node.is_subtree_str_safe() && esc == StrEsc::Normal && utf8 == Utf8Expect::Ready {
            trie.mark_subtree(node, mask);
            return;
        }
    }

    let edges = trie.node_edges(node);
    if edges.is_empty() {
        return;
    }

    for e in edges {
        let mut cur_esc = esc;
        let mut cur_utf8 = utf8;
        match step_json_string_byte(&mut cur_esc, &mut cur_utf8, e.first_byte) {
            StrByteStep::Invalid => continue,
            StrByteStep::CloseQuote => {
                if let Some(pq) = post_quote_state {
                    let tail = trie.edge_tail(e);
                    let after_tail = if tail.is_empty() {
                        StepOut::One(pq.clone())
                    } else {
                        pq.step_bytes(grammar, tail)
                    };
                    match after_tail {
                        StepOut::Dead => {}
                        StepOut::One(ns) => dfs_radix_trie(trie, grammar, e.child, &ns, mask, false),
                        StepOut::Many(v) => {
                            for ns in &v {
                                dfs_radix_trie(trie, grammar, e.child, ns, mask, false);
                            }
                        }
                    }
                }
                continue;
            }
            StrByteStep::Continue => {}
        }

        let tail = trie.edge_tail(e);
        let mut closed_at: Option<usize> = None;
        let mut invalid = false;
        for (idx, &b) in tail.iter().enumerate() {
            match step_json_string_byte(&mut cur_esc, &mut cur_utf8, b) {
                StrByteStep::Continue => {}
                StrByteStep::CloseQuote => {
                    closed_at = Some(idx);
                    break;
                }
                StrByteStep::Invalid => {
                    invalid = true;
                    break;
                }
            }
        }
        if invalid {
            continue;
        }
        if let Some(q_idx) = closed_at {
            if let Some(pq) = post_quote_state {
                let rem = &tail[q_idx + 1..];
                let after_rem = if rem.is_empty() {
                    StepOut::One(pq.clone())
                } else {
                    pq.step_bytes(grammar, rem)
                };
                match after_rem {
                    StepOut::Dead => {}
                    StepOut::One(ns) => dfs_radix_trie(trie, grammar, e.child, &ns, mask, false),
                    StepOut::Many(v) => {
                        for ns in &v {
                            dfs_radix_trie(trie, grammar, e.child, ns, mask, false);
                        }
                    }
                }
            }
        } else {
            dfs_in_string_trie(
                trie,
                grammar,
                e.child,
                cur_esc,
                cur_utf8,
                post_quote_state,
                mask,
                false,
            );
        }
    }
}

fn dfs_radix_trie(
    trie: &RadixByteTrie,
    grammar: &CompiledGrammar,
    node_id: u32,
    state: &JsonPdaState,
    mask: &mut [u32],
    is_root: bool,
) {
    // Switch to zero-alloc `dfs_in_string_trie` immediately upon entering a free JSON string!
    if let Phase::InString {
        esc,
        utf8,
        purpose: StrPurpose::Value | StrPurpose::AnyObjKey { .. },
    } = &state.phase
    {
        let mut normal_state = state.clone();
        if let Phase::InString {
            esc: e,
            utf8: u,
            ..
        } = &mut normal_state.phase
        {
            *e = StrEsc::Normal;
            *u = Utf8Expect::Ready;
        }
        let pq = match normal_state.step_byte(grammar, b'"') {
            StepOut::One(s) => Some(s),
            _ => None,
        };
        dfs_in_string_trie(trie, grammar, node_id, *esc, *utf8, pq.as_ref(), mask, is_root);
        return;
    }

    let node = &trie.nodes[node_id as usize];
    if !is_root {
        trie.mark_terminals(node, mask);
    }

    let edges = trie.node_edges(node);
    if edges.is_empty() {
        return;
    }

    let step_edge = |e: &TrieEdge, mask: &mut [u32]| {
        let next_after_first = match state.step_byte(grammar, e.first_byte) {
            StepOut::Dead => return,
            StepOut::One(s) => {
                let tail = trie.edge_tail(e);
                if tail.is_empty() {
                    StepOut::One(s)
                } else {
                    s.step_bytes(grammar, tail)
                }
            }
            StepOut::Many(v) => {
                let tail = trie.edge_tail(e);
                if tail.is_empty() {
                    StepOut::Many(v)
                } else {
                    let mut surviving = Vec::new();
                    for s in v {
                        match s.step_bytes(grammar, tail) {
                            StepOut::Dead => {}
                            StepOut::One(ns) => {
                                if !surviving.contains(&ns) {
                                    surviving.push(ns);
                                }
                            }
                            StepOut::Many(mv) => {
                                for ns in mv {
                                    if !surviving.contains(&ns) {
                                        surviving.push(ns);
                                    }
                                }
                            }
                        }
                    }
                    match surviving.len() {
                        0 => StepOut::Dead,
                        1 => StepOut::One(surviving.pop().unwrap()),
                        _ => StepOut::Many(surviving),
                    }
                }
            }
        };
        match next_after_first {
            StepOut::Dead => {}
            StepOut::One(ns) => dfs_radix_trie(trie, grammar, e.child, &ns, mask, false),
            StepOut::Many(v) => {
                for ns in &v {
                    dfs_radix_trie(trie, grammar, e.child, ns, mask, false);
                }
            }
        }
    };

    match state.allowed_next_bytes(grammar) {
        AllowedBytes::None => {}
        AllowedBytes::Exact(b) => {
            if let Ok(pos) = edges.binary_search_by_key(&b, |e| e.first_byte) {
                step_edge(&edges[pos], mask);
            }
        }
        AllowedBytes::Small { buf, len } => {
            if edges.len() > (len as usize) * 3 {
                for &b in &buf[..len as usize] {
                    if let Ok(pos) = edges.binary_search_by_key(&b, |e| e.first_byte) {
                        step_edge(&edges[pos], mask);
                    }
                }
            } else {
                let allowed = &buf[..len as usize];
                for e in edges {
                    if allowed.contains(&e.first_byte) {
                        step_edge(e, mask);
                    }
                }
            }
        }
        AllowedBytes::Bitmap(bm) => {
            for e in edges {
                let b = e.first_byte;
                if ((bm[(b >> 6) as usize] >> (b & 63)) & 1) != 0 {
                    step_edge(e, mask);
                }
            }
        }
    }
}

fn or_mask(dst: &mut [u32], src: &[u32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d |= s;
    }
}

fn fill_mask_for_json_state(
    vocab: &VocabGrammarIndex,
    grammar: &CompiledGrammar,
    state: &JsonPdaState,
    mask: &mut [u32],
) {
    // Allow EOS if this state is complete (or top-level finished number/enum).
    if state.can_accept_eos(grammar) {
        for &eid in &vocab.specials.eos_ids {
            if eid >= 0 {
                set_bit(mask, eid as u32);
            }
        }
    }

    match &state.phase {
        // Root JSON value is complete: EOS bits were already set above; allow zero trailing tokens!
        Phase::Complete => {}
        // Ultra-fast O(7 us) path: inside a general JSON string (`Normal`, `Ready`).
        Phase::InString {
            esc: StrEsc::Normal,
            utf8: Utf8Expect::Ready,
            purpose: StrPurpose::Value | StrPurpose::AnyObjKey { .. },
        } => {
            or_mask(mask, &vocab.mask_str_normal_no_close);
            // Compute the single post-quote state and walk the tiny quote_suffix_trie!
            if let StepOut::One(post_quote) = state.step_byte(grammar, b'"') {
                // Tokens ending directly at `"` have empty suffix -> stored as terminals at root of quote_suffix_trie!
                vocab
                    .quote_suffix_trie
                    .mark_terminals(&vocab.quote_suffix_trie.nodes[0], mask);
                dfs_radix_trie(
                    &vocab.quote_suffix_trie,
                    grammar,
                    0,
                    &post_quote,
                    mask,
                    true,
                );
            }
        }
        // Ultra-fast O(5 us) path: inside a JSON string right after `\`.
        Phase::InString {
            esc: StrEsc::Backslash,
            utf8: Utf8Expect::Ready,
            purpose: StrPurpose::Value | StrPurpose::AnyObjKey { .. },
        } => {
            or_mask(mask, &vocab.mask_str_escape_no_close);
            // Compute post-quote state via closing quote on the normal string state!
            let mut normal_state = state.clone();
            if let Phase::InString { esc, .. } = &mut normal_state.phase {
                *esc = StrEsc::Normal;
            }
            if let StepOut::One(post_quote) = normal_state.step_byte(grammar, b'"') {
                vocab
                    .escape_quote_suffix_trie
                    .mark_terminals(&vocab.escape_quote_suffix_trie.nodes[0], mask);
                dfs_radix_trie(
                    &vocab.escape_quote_suffix_trie,
                    grammar,
                    0,
                    &post_quote,
                    mask,
                    true,
                );
            }
        }
        // Open object key (properties + additionalProperties): prefix matters at close quote.
        Phase::InString {
            esc: StrEsc::Normal,
            utf8: Utf8Expect::Ready,
            purpose: StrPurpose::OpenObjKey { .. },
        } => {
            or_mask(mask, &vocab.mask_str_normal_no_close);
            for &tid in &vocab.quote_tokens_all {
                let bytes = vocab.token_bytes(tid as i32);
                if !matches!(state.step_bytes(grammar, bytes), StepOut::Dead) {
                    set_bit(mask, tid);
                }
            }
        }
        Phase::InString {
            esc: StrEsc::Backslash,
            utf8: Utf8Expect::Ready,
            purpose: StrPurpose::OpenObjKey { .. },
        } => {
            or_mask(mask, &vocab.mask_str_escape_no_close);
            for &tid in &vocab.escape_quote_tokens_all {
                let bytes = vocab.token_bytes(tid as i32);
                if !matches!(state.step_bytes(grammar, bytes), StepOut::Dead) {
                    set_bit(mask, tid);
                }
            }
        }
        // All other states (Hex escapes, mid-UTF8 continuations, structural/numeric/literal/enum/key):
        // Radix Byte Trie DFS (with zero-alloc `dfs_in_string_trie` fast path for free strings)!
        _ => {
            dfs_radix_trie(&vocab.full_trie, grammar, 0, state, mask, true);
        }
    }
}

// ============================================================================
// Mode C: `tool_choice: "required"` & Forced Named Tool + Strict Argument FSM
// ============================================================================

const PARAM_OPEN_PREFIX: &[u8] = b"<parameter=";
const PARAM_CLOSE_TAG: &[u8] = b"</parameter>";
const NL_PARAM_CLOSE_TAG: &[u8] = b"\n</parameter>";
const FUNC_CLOSE_TAG: &[u8] = b"</function>";

#[derive(Debug, Clone)]
pub struct ToolConstraintSpec {
    pub name: String,
    /// JSON Schema of `function.parameters` (typically `{"type": "object", "properties": {...}, "required": [...]}`).
    pub parameters_schema: Option<Value>,
    /// When `true` (or when `parameters_schema` has properties), strictly constrain parameter names,
    /// required fields, typed values, and closing `</function>\n</tool_call>`.
    pub strict_args: bool,
}

#[inline]
fn add_seen_bit(seen_mask: u64, param_idx: u8) -> u64 {
    if (param_idx as usize) < MAX_STRICT_TOOL_PARAMS {
        seen_mask | (1u64 << param_idx)
    } else {
        seen_mask
    }
}

#[inline]
fn is_valid_open_param_name_byte(b: u8) -> bool {
    b.is_ascii_graphic() && b != b'>' && b != b'<'
}

#[inline]
fn is_valid_declared_param_name(name: &str) -> bool {
    !name.is_empty()
        && !name
            .as_bytes()
            .iter()
            .any(|&b| matches!(b, b'\n' | b'\r' | b'>' | b'<'))
}

enum ParamValueKind {
    OpenString,
    RawEnum(LiteralTrie),
    Json(CompiledGrammar),
}

struct CompiledToolArgs {
    params: Vec<ParamValueKind>,
    param_trie: ParamKeyTrie,
    required_mask: u64,
    all_props_mask: u64,
    additional_properties: bool,
}

impl CompiledToolArgs {
    #[inline]
    fn can_close(&self, seen_mask: u64) -> bool {
        (seen_mask & self.required_mask) == self.required_mask
    }

    #[inline]
    fn can_emit_more_params(&self, seen_mask: u64) -> bool {
        self.additional_properties || (seen_mask & self.all_props_mask) != self.all_props_mask
    }

    #[inline]
    fn param_allows_empty_immediate(&self, param_idx: u8) -> bool {
        if param_idx == PARAM_IDX_OPEN {
            return true;
        }
        match self.params.get(param_idx as usize) {
            Some(ParamValueKind::OpenString) => true,
            Some(ParamValueKind::RawEnum(trie)) => trie.nodes[0].is_terminal,
            Some(ParamValueKind::Json(_)) | None => false,
        }
    }

    #[inline]
    fn json_grammar(&self, param_idx: u8) -> Option<&CompiledGrammar> {
        match self.params.get(param_idx as usize) {
            Some(ParamValueKind::Json(g)) => Some(g),
            _ => None,
        }
    }

    #[inline]
    fn raw_enum_trie(&self, param_idx: u8) -> Option<&LiteralTrie> {
        match self.params.get(param_idx as usize) {
            Some(ParamValueKind::RawEnum(t)) => Some(t),
            _ => None,
        }
    }
}

fn resolve_param_schema<'a>(mut node: &'a Value, root_doc: &'a Value) -> &'a Value {
    for _ in 0..16 {
        let Some(map) = node.as_object() else { break };
        if let Some(ref_str) = map.get("$ref").and_then(|v| v.as_str()) {
            if let Some(target) = CompiledGrammar::resolve_pointer(root_doc, ref_str) {
                node = target;
                continue;
            }
        }
        if let Some(all_of) = map.get("allOf").and_then(|v| v.as_array()) {
            if all_of.len() == 1 {
                node = &all_of[0];
                continue;
            }
        }
        break;
    }
    node
}

fn has_raw_enum_conflict(trie: &LiteralTrie, lits: &[Vec<u8>]) -> bool {
    if lits.iter().any(|b| {
        b.windows(NL_PARAM_CLOSE_TAG.len())
            .any(|w| w == NL_PARAM_CLOSE_TAG)
            || b.windows(FUNC_CLOSE_TAG.len()).any(|w| w == FUNC_CLOSE_TAG)
    }) {
        return true;
    }
    for (idx, node) in trie.nodes.iter().enumerate() {
        if node.is_terminal {
            if node
                .edges
                .binary_search_by_key(&b'\n', |&(eb, _)| eb)
                .is_ok()
            {
                return true;
            }
            if idx == 0
                && node
                    .edges
                    .binary_search_by_key(&b'<', |&(eb, _)| eb)
                    .is_ok()
            {
                return true;
            }
        }
    }
    false
}

fn build_raw_enum_or_open(lits: Vec<Vec<u8>>) -> ParamValueKind {
    if lits.is_empty() {
        return ParamValueKind::OpenString;
    }
    let trie = LiteralTrie::build(&lits);
    if has_raw_enum_conflict(&trie, &lits) {
        ParamValueKind::OpenString
    } else {
        ParamValueKind::RawEnum(trie)
    }
}

fn schema_is_string_like(node: &Value, root_doc: &Value, depth: u8) -> bool {
    if depth >= 8 {
        return false;
    }
    let resolved = resolve_param_schema(node, root_doc);
    let Some(map) = resolved.as_object() else {
        return false;
    };
    if let Some(t) = map.get("type") {
        if let Some(ts) = t.as_str() {
            return ts.eq_ignore_ascii_case("string");
        }
        if let Some(arr) = t.as_array() {
            return arr
                .iter()
                .any(|v| v.as_str().map_or(false, |s| s.eq_ignore_ascii_case("string")));
        }
    }
    for kw in ["anyOf", "oneOf"] {
        if let Some(arr) = map.get(kw).and_then(|v| v.as_array()) {
            if arr
                .iter()
                .any(|b| schema_is_string_like(b, root_doc, depth + 1))
            {
                return true;
            }
        }
    }
    if let Some(c) = map.get("const") {
        return c.is_string();
    }
    if let Some(en) = map.get("enum").and_then(|v| v.as_array()) {
        let mut saw_str = false;
        let mut all_str_or_null = true;
        for v in en {
            if v.is_null() {
                continue;
            }
            if v.is_string() {
                saw_str = true;
            } else {
                all_str_or_null = false;
            }
        }
        return saw_str && all_str_or_null;
    }
    false
}

fn try_collect_union_string_literals(
    branches: &[Value],
    root_doc: &Value,
    out: &mut Vec<Vec<u8>>,
) -> bool {
    let mut saw_string = false;
    for b in branches {
        let r = resolve_param_schema(b, root_doc);
        let Some(m) = r.as_object() else {
            return false;
        };
        if let Some(c) = m.get("const") {
            if let Some(s) = c.as_str() {
                saw_string = true;
                out.push(s.as_bytes().to_vec());
            } else if c.is_null() {
                out.push(b"null".to_vec());
            } else {
                return false;
            }
        } else if let Some(en) = m.get("enum").and_then(|v| v.as_array()) {
            if en.is_empty() {
                return false;
            }
            for v in en {
                if let Some(s) = v.as_str() {
                    saw_string = true;
                    out.push(s.as_bytes().to_vec());
                } else if v.is_null() {
                    out.push(b"null".to_vec());
                } else {
                    return false;
                }
            }
        } else if m.get("type").and_then(|v| v.as_str()) == Some("null") {
            out.push(b"null".to_vec());
        } else {
            return false;
        }
    }
    saw_string
}

fn compile_param_value_kind(prop_schema: &Value, root_doc: &Value) -> ParamValueKind {
    let resolved = resolve_param_schema(prop_schema, root_doc);
    let Some(map) = resolved.as_object() else {
        return ParamValueKind::OpenString;
    };

    // 1. `const`
    if let Some(cval) = map.get("const") {
        if let Some(s) = cval.as_str() {
            return build_raw_enum_or_open(vec![s.as_bytes().to_vec()]);
        }
        return CompiledGrammar::from_json_schema_in_doc(prop_schema, root_doc)
            .map(ParamValueKind::Json)
            .unwrap_or(ParamValueKind::OpenString);
    }

    // 2. `enum`
    if let Some(arr) = map.get("enum").and_then(|v| v.as_array()) {
        if arr.is_empty() {
            return ParamValueKind::OpenString;
        }
        let mut saw_str = false;
        let mut all_str_or_null = true;
        for v in arr {
            if v.is_null() {
                continue;
            }
            if v.is_string() {
                saw_str = true;
            } else {
                all_str_or_null = false;
            }
        }
        if saw_str && all_str_or_null {
            let mut lits = Vec::with_capacity(arr.len());
            for v in arr {
                if let Some(s) = v.as_str() {
                    lits.push(s.as_bytes().to_vec());
                } else if v.is_null() {
                    lits.push(b"null".to_vec());
                }
            }
            return build_raw_enum_or_open(lits);
        }
        return CompiledGrammar::from_json_schema_in_doc(prop_schema, root_doc)
            .map(ParamValueKind::Json)
            .unwrap_or(ParamValueKind::OpenString);
    }

    // 3. `anyOf` / `oneOf`
    for kw in ["anyOf", "oneOf"] {
        if let Some(arr) = map.get(kw).and_then(|v| v.as_array()) {
            let mut lits = Vec::new();
            if try_collect_union_string_literals(arr, root_doc, &mut lits) {
                return build_raw_enum_or_open(lits);
            }
            if arr.iter().any(|b| schema_is_string_like(b, root_doc, 0)) {
                return ParamValueKind::OpenString;
            }
            return CompiledGrammar::from_json_schema_in_doc(prop_schema, root_doc)
                .map(ParamValueKind::Json)
                .unwrap_or(ParamValueKind::OpenString);
        }
    }

    // 4. Explicit `type`
    if let Some(t) = map.get("type") {
        if let Some(ts) = t.as_str() {
            if ts.eq_ignore_ascii_case("string") {
                return ParamValueKind::OpenString;
            }
            if ts.eq_ignore_ascii_case("integer")
                || ts.eq_ignore_ascii_case("number")
                || ts.eq_ignore_ascii_case("boolean")
                || ts.eq_ignore_ascii_case("null")
                || ts.eq_ignore_ascii_case("array")
                || ts.eq_ignore_ascii_case("object")
            {
                return CompiledGrammar::from_json_schema_in_doc(prop_schema, root_doc)
                    .map(ParamValueKind::Json)
                    .unwrap_or(ParamValueKind::OpenString);
            }
            return ParamValueKind::OpenString;
        }
        if let Some(arr) = t.as_array() {
            if arr
                .iter()
                .any(|v| v.as_str().map_or(false, |s| s.eq_ignore_ascii_case("string")))
            {
                return ParamValueKind::OpenString;
            }
            return CompiledGrammar::from_json_schema_in_doc(prop_schema, root_doc)
                .map(ParamValueKind::Json)
                .unwrap_or(ParamValueKind::OpenString);
        }
    }

    // 5. Inferred object/array/allOf
    if map.contains_key("properties")
        || map.contains_key("items")
        || map.contains_key("prefixItems")
        || map.contains_key("allOf")
    {
        return CompiledGrammar::from_json_schema_in_doc(prop_schema, root_doc)
            .map(ParamValueKind::Json)
            .unwrap_or(ParamValueKind::OpenString);
    }

    ParamValueKind::OpenString
}

fn compile_tool_args(spec: &ToolConstraintSpec) -> Option<CompiledToolArgs> {
    let schema_val = spec.parameters_schema.as_ref()?;
    let obj = schema_val.as_object()?;
    if let Some(t) = obj.get("type").and_then(|v| v.as_str()) {
        if !t.eq_ignore_ascii_case("object") {
            return None;
        }
    }

    let props_opt = obj.get("properties").and_then(|v| v.as_object());
    let has_props = props_opt.map_or(false, |m| !m.is_empty());
    if !has_props && !spec.strict_args {
        return None;
    }

    let additional_properties = if spec.strict_args {
        false
    } else {
        matches!(obj.get("additionalProperties"), Some(Value::Bool(true)))
    };

    let mut param_names: Vec<String> = Vec::new();
    let mut params: Vec<ParamValueKind> = Vec::new();
    let mut name_to_idx: FxHashMap<String, usize> = FxHashMap::default();

    if let Some(props) = props_opt {
        if props.len() > MAX_STRICT_TOOL_PARAMS {
            return None;
        }
        for (k, v) in props {
            if !is_valid_declared_param_name(k) {
                return None;
            }
            let idx = param_names.len();
            param_names.push(k.clone());
            params.push(compile_param_value_kind(v, schema_val));
            name_to_idx.insert(k.clone(), idx);
        }
    }

    let mut required_mask = 0u64;
    if let Some(req) = obj.get("required").and_then(|v| v.as_array()) {
        for item in req {
            let rname = item.as_str()?;
            if let Some(&idx) = name_to_idx.get(rname) {
                required_mask |= 1u64 << idx;
            } else if param_names.len() < MAX_STRICT_TOOL_PARAMS
                && obj.get("additionalProperties") != Some(&Value::Bool(false))
                && is_valid_declared_param_name(rname)
            {
                let idx = param_names.len();
                param_names.push(rname.to_string());
                params.push(ParamValueKind::OpenString);
                name_to_idx.insert(rname.to_string(), idx);
                required_mask |= 1u64 << idx;
            } else {
                return None;
            }
        }
    }

    let n = param_names.len();
    let all_props_mask = if n == 0 {
        0u64
    } else if n >= 64 {
        u64::MAX
    } else {
        (1u64 << n) - 1
    };
    let param_trie = ParamKeyTrie::build(&param_names);

    Some(CompiledToolArgs {
        params,
        param_trie,
        required_mask,
        all_props_mask,
        additional_properties,
    })
}

/// Exact KMP-style byte suffix tracker for open UTF-8 string parameter values:
/// detects `\n</parameter>` (or `</parameter>` at value start) and forbids `</function>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum OpenStrTagState {
    AtValueStart,
    Idle,
    StartLt,
    StartLtSlash,
    /// Matched `PARAM_CLOSE_TAG[..pos]` at value start (`pos` in `3..12`).
    StartParamClose(u8),
    /// Matched `NL_PARAM_CLOSE_TAG[..pos]` (`pos` in `1..13`; `pos == 2` is `\n<`, `pos == 3` is `\n</`).
    NlParamClose(u8),
    /// Matched `FUNC_CLOSE_TAG[..pos]` (`pos` in `1..11`).
    FuncClose(u8),
}

enum OpenStrTagStep {
    Continue(OpenStrTagState),
    CloseParam,
    Forbidden,
}

#[inline]
fn step_open_str_tag(tag: OpenStrTagState, b: u8) -> OpenStrTagStep {
    match tag {
        OpenStrTagState::AtValueStart => match b {
            b'\n' => OpenStrTagStep::Continue(OpenStrTagState::NlParamClose(1)),
            b'<' => OpenStrTagStep::Continue(OpenStrTagState::StartLt),
            _ => OpenStrTagStep::Continue(OpenStrTagState::Idle),
        },
        OpenStrTagState::Idle => match b {
            b'\n' => OpenStrTagStep::Continue(OpenStrTagState::NlParamClose(1)),
            b'<' => OpenStrTagStep::Continue(OpenStrTagState::FuncClose(1)),
            _ => OpenStrTagStep::Continue(OpenStrTagState::Idle),
        },
        OpenStrTagState::StartLt => match b {
            b'/' => OpenStrTagStep::Continue(OpenStrTagState::StartLtSlash),
            b'\n' => OpenStrTagStep::Continue(OpenStrTagState::NlParamClose(1)),
            b'<' => OpenStrTagStep::Continue(OpenStrTagState::FuncClose(1)),
            _ => OpenStrTagStep::Continue(OpenStrTagState::Idle),
        },
        OpenStrTagState::StartLtSlash => match b {
            b'p' => OpenStrTagStep::Continue(OpenStrTagState::StartParamClose(3)),
            b'f' => OpenStrTagStep::Continue(OpenStrTagState::FuncClose(3)),
            b'\n' => OpenStrTagStep::Continue(OpenStrTagState::NlParamClose(1)),
            b'<' => OpenStrTagStep::Continue(OpenStrTagState::FuncClose(1)),
            _ => OpenStrTagStep::Continue(OpenStrTagState::Idle),
        },
        OpenStrTagState::StartParamClose(pos) => {
            let p = pos as usize;
            if p < PARAM_CLOSE_TAG.len() && b == PARAM_CLOSE_TAG[p] {
                if p + 1 == PARAM_CLOSE_TAG.len() {
                    OpenStrTagStep::CloseParam
                } else {
                    OpenStrTagStep::Continue(OpenStrTagState::StartParamClose(pos + 1))
                }
            } else if b == b'\n' {
                OpenStrTagStep::Continue(OpenStrTagState::NlParamClose(1))
            } else if b == b'<' {
                OpenStrTagStep::Continue(OpenStrTagState::FuncClose(1))
            } else {
                OpenStrTagStep::Continue(OpenStrTagState::Idle)
            }
        }
        OpenStrTagState::NlParamClose(pos) => {
            if pos == 3 {
                match b {
                    b'p' => OpenStrTagStep::Continue(OpenStrTagState::NlParamClose(4)),
                    b'f' => OpenStrTagStep::Continue(OpenStrTagState::FuncClose(3)),
                    b'\n' => OpenStrTagStep::Continue(OpenStrTagState::NlParamClose(1)),
                    b'<' => OpenStrTagStep::Continue(OpenStrTagState::FuncClose(1)),
                    _ => OpenStrTagStep::Continue(OpenStrTagState::Idle),
                }
            } else {
                let p = pos as usize;
                if p < NL_PARAM_CLOSE_TAG.len() && b == NL_PARAM_CLOSE_TAG[p] {
                    if p + 1 == NL_PARAM_CLOSE_TAG.len() {
                        OpenStrTagStep::CloseParam
                    } else {
                        OpenStrTagStep::Continue(OpenStrTagState::NlParamClose(pos + 1))
                    }
                } else if b == b'\n' {
                    OpenStrTagStep::Continue(OpenStrTagState::NlParamClose(1))
                } else if b == b'<' {
                    OpenStrTagStep::Continue(OpenStrTagState::FuncClose(1))
                } else {
                    OpenStrTagStep::Continue(OpenStrTagState::Idle)
                }
            }
        }
        OpenStrTagState::FuncClose(pos) => {
            let p = pos as usize;
            if p < FUNC_CLOSE_TAG.len() && b == FUNC_CLOSE_TAG[p] {
                if p + 1 == FUNC_CLOSE_TAG.len() {
                    OpenStrTagStep::Forbidden
                } else {
                    OpenStrTagStep::Continue(OpenStrTagState::FuncClose(pos + 1))
                }
            } else if b == b'\n' {
                OpenStrTagStep::Continue(OpenStrTagState::NlParamClose(1))
            } else if b == b'<' {
                OpenStrTagStep::Continue(OpenStrTagState::FuncClose(1))
            } else {
                OpenStrTagStep::Continue(OpenStrTagState::Idle)
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum ToolChoiceState {
    Thinking,
    BeforeToolCall {
        ws_used: u8,
        nl_used: u8,
        allow_think_entry: bool,
    },
    /// Matching `(optional "\n") + "<function=" + NAME + ">"` via `header_trie`.
    MatchHeader { node: u32 },
    /// After `>` of `<function=NAME>` when the selected tool has no strict param schema.
    AfterFuncGtUnconstrained { spaces: u8 },
    /// After `>` of `<function=NAME>` when the selected tool has strict param constraints.
    AfterFuncGtStrict { tool_idx: u16, spaces: u8 },
    /// Inside `<function=NAME>...</function>` expecting `<parameter=KEY>` or `</function>`.
    BeforeParamOrClose {
        tool_idx: u16,
        seen_mask: u64,
        ws_run: u8,
    },
    /// Just saw `<` in `BeforeParamOrClose`; disambiguates `p` (`<parameter=`) vs `/` (`</function>`).
    AfterOpenLt { tool_idx: u16, seen_mask: u64 },
    /// Matching `PARAM_OPEN_PREFIX[pos..]` (`pos` in `2..11`).
    MatchParamPrefix {
        tool_idx: u16,
        seen_mask: u64,
        pos: u8,
    },
    /// Matching an unseen declared parameter name + `>` via `param_trie` (`additional_properties == false`).
    MatchParamName {
        tool_idx: u16,
        seen_mask: u64,
        node: u32,
    },
    /// Matching a parameter name + `>` when `additional_properties == true`.
    MatchOpenParamName {
        tool_idx: u16,
        seen_mask: u64,
        trie_node: Option<u32>,
        len: u8,
    },
    /// Just matched `>` of `<parameter=KEY>`: expects optional `[ \t]` + `\n` (or `</parameter>` for empty string).
    AfterParamHeaderGt {
        tool_idx: u16,
        seen_mask: u64,
        param_idx: u8,
        spaces: u8,
    },
    /// Inside a typed JSON parameter value.
    InJsonParam {
        tool_idx: u16,
        seen_mask: u64,
        param_idx: u8,
        states: Vec<JsonPdaState>,
    },
    /// Inside a raw unquoted string `enum` / `const` parameter value.
    InRawEnumParam {
        tool_idx: u16,
        seen_mask: u64,
        param_idx: u8,
        node: u32,
    },
    /// Inside an open UTF-8 string parameter value (or unlisted additional parameter).
    InOpenStringParam {
        tool_idx: u16,
        seen_mask: u64,
        param_idx: u8,
        utf8: Utf8Expect,
        tag: OpenStrTagState,
    },
    /// Matching `PARAM_CLOSE_TAG[pos..]` (`</parameter>`, `pos` in `0..12`).
    MatchParamClose {
        tool_idx: u16,
        next_seen_mask: u64,
        pos: u8,
    },
    /// Immediately after `</parameter>`: requires `\n` before next `<parameter=`, or allows `</function>` if all required seen.
    AfterParamClose {
        tool_idx: u16,
        seen_mask: u64,
        spaces: u8,
    },
    /// Matching `FUNC_CLOSE_TAG[pos..]` (`</function>`, `pos` in `1..11`).
    MatchFuncClose { pos: u8 },
    /// Immediately after `</function>`: allows optional bounded whitespace + `TOOL_CALL_CLOSE_ID` (`</tool_call>`).
    AfterFuncClose { ws_run: u8 },
    /// Immediately after `</tool_call>`: allows EOS; if `allow_multiple`, also bounded ws + `TOOL_CALL_OPEN_ID`.
    AfterToolCall { ws_run: u8, nl_used: u8 },
    /// Unconstrained (header-only tool release or post-EOS).
    Released,
}

struct ToolChoiceSpecCompiled {
    header_trie: TaggedLiteralTrie,
    compiled_tools: Vec<Option<CompiledToolArgs>>,
    allow_multiple: bool,
}

impl ToolChoiceSpecCompiled {
    #[inline]
    fn compiled_tool(&self, tool_idx: u16) -> Option<&CompiledToolArgs> {
        self.compiled_tools
            .get(tool_idx as usize)
            .and_then(|o| o.as_ref())
    }

    fn enter_param_value(
        &self,
        tool_idx: u16,
        seen_mask: u64,
        param_idx: u8,
    ) -> Option<ToolChoiceState> {
        if param_idx == PARAM_IDX_OPEN {
            return Some(ToolChoiceState::InOpenStringParam {
                tool_idx,
                seen_mask,
                param_idx,
                utf8: Utf8Expect::Ready,
                tag: OpenStrTagState::AtValueStart,
            });
        }
        let tool = self.compiled_tool(tool_idx)?;
        match tool.params.get(param_idx as usize)? {
            ParamValueKind::OpenString => Some(ToolChoiceState::InOpenStringParam {
                tool_idx,
                seen_mask,
                param_idx,
                utf8: Utf8Expect::Ready,
                tag: OpenStrTagState::AtValueStart,
            }),
            ParamValueKind::RawEnum(_) => Some(ToolChoiceState::InRawEnumParam {
                tool_idx,
                seen_mask,
                param_idx,
                node: 0,
            }),
            ParamValueKind::Json(grammar) => Some(ToolChoiceState::InJsonParam {
                tool_idx,
                seen_mask,
                param_idx,
                states: vec![JsonPdaState::initial_no_leading_ws(grammar.root)],
            }),
        }
    }

    fn allowed_next_bytes(&self, state: &ToolChoiceState) -> AllowedBytes {
        match state {
            ToolChoiceState::Thinking | ToolChoiceState::BeforeToolCall { .. } => {
                AllowedBytes::None
            }
            ToolChoiceState::Released => AllowedBytes::Bitmap([u64::MAX; 4]),
            ToolChoiceState::MatchHeader { node } => {
                let edges = &self.header_trie.nodes[*node as usize].edges;
                if edges.len() <= 16 {
                    let mut buf = [0u8; 16];
                    for (i, &(b, _)) in edges.iter().enumerate() {
                        buf[i] = b;
                    }
                    AllowedBytes::from_slice(&buf[..edges.len()])
                } else {
                    let mut bm = [0u64; 4];
                    for &(b, _) in edges {
                        AllowedBytes::set_bm(&mut bm, b);
                    }
                    AllowedBytes::Bitmap(bm)
                }
            }
            ToolChoiceState::AfterFuncGtUnconstrained { spaces }
            | ToolChoiceState::AfterFuncGtStrict { spaces, .. } => {
                if *spaces < 2 {
                    AllowedBytes::from_slice(b"\n< \t")
                } else {
                    AllowedBytes::from_slice(b"\n<")
                }
            }
            ToolChoiceState::BeforeParamOrClose { ws_run, .. } => {
                if *ws_run < MAX_TOOL_PARAM_WS_BYTES {
                    AllowedBytes::from_slice(b"\n \t<")
                } else {
                    AllowedBytes::Exact(b'<')
                }
            }
            ToolChoiceState::AfterOpenLt {
                tool_idx,
                seen_mask,
            } => {
                let Some(tool) = self.compiled_tool(*tool_idx) else {
                    return AllowedBytes::None;
                };
                match (
                    tool.can_emit_more_params(*seen_mask),
                    tool.can_close(*seen_mask),
                ) {
                    (true, true) => AllowedBytes::from_slice(b"p/"),
                    (true, false) => AllowedBytes::Exact(b'p'),
                    (false, true) => AllowedBytes::Exact(b'/'),
                    (false, false) => AllowedBytes::None,
                }
            }
            ToolChoiceState::MatchParamPrefix { pos, .. } => {
                let p = *pos as usize;
                if p < PARAM_OPEN_PREFIX.len() {
                    AllowedBytes::Exact(PARAM_OPEN_PREFIX[p])
                } else {
                    AllowedBytes::None
                }
            }
            ToolChoiceState::MatchParamName {
                tool_idx,
                seen_mask,
                node,
            } => {
                let Some(tool) = self.compiled_tool(*tool_idx) else {
                    return AllowedBytes::None;
                };
                let pn = &tool.param_trie.nodes[*node as usize];
                if pn.edges.len() <= 16 {
                    let mut buf = [0u8; 16];
                    let mut len = 0usize;
                    for &(b, ch) in &pn.edges {
                        if (tool.param_trie.nodes[ch as usize].reachable_mask & !seen_mask) != 0 {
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
                } else {
                    let mut bm = [0u64; 4];
                    for &(b, ch) in &pn.edges {
                        if (tool.param_trie.nodes[ch as usize].reachable_mask & !seen_mask) != 0 {
                            AllowedBytes::set_bm(&mut bm, b);
                        }
                    }
                    AllowedBytes::Bitmap(bm)
                }
            }
            ToolChoiceState::MatchOpenParamName {
                tool_idx,
                seen_mask,
                trie_node,
                len,
            } => {
                let Some(tool) = self.compiled_tool(*tool_idx) else {
                    return AllowedBytes::None;
                };
                let mut bm = [0u64; 4];
                if *len < 128 {
                    for b in 0x21u8..=0x7Eu8 {
                        if is_valid_open_param_name_byte(b) {
                            AllowedBytes::set_bm(&mut bm, b);
                        }
                    }
                }
                if *len > 0 {
                    let dup_known = trie_node
                        .and_then(|n| tool.param_trie.step_raw(n, b'>'))
                        .and_then(|c| tool.param_trie.nodes[c as usize].terminal_param)
                        .map_or(false, |p| (*seen_mask & (1u64 << p)) != 0);
                    if !dup_known {
                        AllowedBytes::set_bm(&mut bm, b'>');
                    }
                }
                AllowedBytes::Bitmap(bm)
            }
            ToolChoiceState::AfterParamHeaderGt {
                tool_idx,
                param_idx,
                spaces,
                ..
            } => {
                let Some(tool) = self.compiled_tool(*tool_idx) else {
                    return AllowedBytes::None;
                };
                let mut bs = [b'\n', 0, 0, 0];
                let mut n = 1;
                if *spaces < 2 {
                    bs[n] = b' ';
                    bs[n + 1] = b'\t';
                    n += 2;
                }
                if *spaces == 0 && tool.param_allows_empty_immediate(*param_idx) {
                    bs[n] = b'<';
                    n += 1;
                }
                AllowedBytes::from_slice(&bs[..n])
            }
            ToolChoiceState::InJsonParam {
                tool_idx,
                param_idx,
                states,
                ..
            } => {
                let Some(grammar) = self
                    .compiled_tool(*tool_idx)
                    .and_then(|t| t.json_grammar(*param_idx))
                else {
                    return AllowedBytes::None;
                };
                let can_close = states.iter().any(|s| s.can_accept_eos(grammar));
                if states.len() == 1 {
                    if !can_close {
                        return states[0].allowed_next_bytes(grammar);
                    }
                    if matches!(states[0].phase, Phase::Complete) {
                        return AllowedBytes::Exact(b'\n');
                    }
                }
                let mut bm = [0u64; 4];
                for st in states {
                    st.allowed_next_bytes(grammar).add_to_bitmap(&mut bm);
                }
                if can_close {
                    AllowedBytes::set_bm(&mut bm, b'\n');
                }
                AllowedBytes::Bitmap(bm)
            }
            ToolChoiceState::InRawEnumParam {
                tool_idx,
                param_idx,
                node,
                ..
            } => {
                let Some(trie) = self
                    .compiled_tool(*tool_idx)
                    .and_then(|t| t.raw_enum_trie(*param_idx))
                else {
                    return AllowedBytes::None;
                };
                let en = &trie.nodes[*node as usize];
                let allow_empty_lt = *node == 0 && en.is_terminal;
                let extra = (en.is_terminal as usize) + (allow_empty_lt as usize);
                if en.edges.len() + extra <= 16 {
                    let mut buf = [0u8; 16];
                    let mut len = 0usize;
                    for &(b, _) in &en.edges {
                        buf[len] = b;
                        len += 1;
                    }
                    if en.is_terminal {
                        buf[len] = b'\n';
                        len += 1;
                    }
                    if allow_empty_lt {
                        buf[len] = b'<';
                        len += 1;
                    }
                    AllowedBytes::from_slice(&buf[..len])
                } else {
                    let mut bm = [0u64; 4];
                    for &(b, _) in &en.edges {
                        AllowedBytes::set_bm(&mut bm, b);
                    }
                    if en.is_terminal {
                        AllowedBytes::set_bm(&mut bm, b'\n');
                    }
                    if allow_empty_lt {
                        AllowedBytes::set_bm(&mut bm, b'<');
                    }
                    AllowedBytes::Bitmap(bm)
                }
            }
            ToolChoiceState::InOpenStringParam { utf8, tag, .. } => {
                let mut bm = [0u64; 4];
                match *utf8 {
                    Utf8Expect::Cont {
                        min_next, max_next, ..
                    } => {
                        for b in min_next..=max_next {
                            AllowedBytes::set_bm(&mut bm, b);
                        }
                    }
                    Utf8Expect::Ready => {
                        for b in 0x00u8..=0x7F {
                            AllowedBytes::set_bm(&mut bm, b);
                        }
                        for b in 0xC2u8..=0xF4 {
                            AllowedBytes::set_bm(&mut bm, b);
                        }
                        if *tag == OpenStrTagState::FuncClose(10) {
                            bm[(b'>' >> 6) as usize] &= !(1u64 << (b'>' & 63));
                        }
                    }
                }
                AllowedBytes::Bitmap(bm)
            }
            ToolChoiceState::MatchParamClose { pos, .. } => {
                let p = *pos as usize;
                if p < PARAM_CLOSE_TAG.len() {
                    AllowedBytes::Exact(PARAM_CLOSE_TAG[p])
                } else {
                    AllowedBytes::None
                }
            }
            ToolChoiceState::AfterParamClose {
                tool_idx,
                seen_mask,
                spaces,
            } => {
                let Some(tool) = self.compiled_tool(*tool_idx) else {
                    return AllowedBytes::None;
                };
                let mut bs = [b'\n', 0, 0, 0];
                let mut n = 1;
                if *spaces < 2 {
                    bs[n] = b' ';
                    bs[n + 1] = b'\t';
                    n += 2;
                }
                if tool.can_close(*seen_mask) {
                    bs[n] = b'<';
                    n += 1;
                }
                AllowedBytes::from_slice(&bs[..n])
            }
            ToolChoiceState::MatchFuncClose { pos } => {
                let p = *pos as usize;
                if p < FUNC_CLOSE_TAG.len() {
                    AllowedBytes::Exact(FUNC_CLOSE_TAG[p])
                } else {
                    AllowedBytes::None
                }
            }
            ToolChoiceState::AfterFuncClose { ws_run } => {
                if *ws_run < MAX_TOOL_PARAM_WS_BYTES {
                    AllowedBytes::from_slice(b"\n \t")
                } else {
                    AllowedBytes::None
                }
            }
            ToolChoiceState::AfterToolCall { ws_run, nl_used } => {
                if self.allow_multiple && *ws_run < MAX_TOOL_LEADING_WS_BYTES {
                    if *nl_used < MAX_TOOL_LEADING_NEWLINES {
                        AllowedBytes::from_slice(b"\n \t")
                    } else {
                        AllowedBytes::from_slice(b" \t")
                    }
                } else {
                    AllowedBytes::None
                }
            }
        }
    }

    fn step_state_byte(&self, state: &ToolChoiceState, b: u8) -> Option<ToolChoiceState> {
        match state {
            ToolChoiceState::Thinking | ToolChoiceState::BeforeToolCall { .. } => None,
            ToolChoiceState::Released => Some(ToolChoiceState::Released),
            ToolChoiceState::MatchHeader { node } => {
                let child = self.header_trie.step(*node, b)?;
                if let Some(tag) = self.header_trie.nodes[child as usize].terminal_tag {
                    let tool_idx = tag as u16;
                    if self.compiled_tool(tool_idx).is_some() {
                        Some(ToolChoiceState::AfterFuncGtStrict {
                            tool_idx,
                            spaces: 0,
                        })
                    } else {
                        Some(ToolChoiceState::AfterFuncGtUnconstrained { spaces: 0 })
                    }
                } else {
                    Some(ToolChoiceState::MatchHeader { node: child })
                }
            }
            ToolChoiceState::AfterFuncGtUnconstrained { spaces } => {
                if b == b'\n' || b == b'<' {
                    Some(ToolChoiceState::Released)
                } else if (b == b' ' || b == b'\t') && *spaces < 2 {
                    Some(ToolChoiceState::AfterFuncGtUnconstrained { spaces: spaces + 1 })
                } else {
                    None
                }
            }
            ToolChoiceState::AfterFuncGtStrict { tool_idx, spaces } => {
                if b == b'\n' {
                    Some(ToolChoiceState::BeforeParamOrClose {
                        tool_idx: *tool_idx,
                        seen_mask: 0,
                        ws_run: 1,
                    })
                } else if b == b'<' {
                    Some(ToolChoiceState::AfterOpenLt {
                        tool_idx: *tool_idx,
                        seen_mask: 0,
                    })
                } else if (b == b' ' || b == b'\t') && *spaces < 2 {
                    Some(ToolChoiceState::AfterFuncGtStrict {
                        tool_idx: *tool_idx,
                        spaces: spaces + 1,
                    })
                } else {
                    None
                }
            }
            ToolChoiceState::BeforeParamOrClose {
                tool_idx,
                seen_mask,
                ws_run,
            } => {
                if is_tool_ws(b) {
                    if *ws_run < MAX_TOOL_PARAM_WS_BYTES {
                        Some(ToolChoiceState::BeforeParamOrClose {
                            tool_idx: *tool_idx,
                            seen_mask: *seen_mask,
                            ws_run: ws_run + 1,
                        })
                    } else {
                        None
                    }
                } else if b == b'<' {
                    Some(ToolChoiceState::AfterOpenLt {
                        tool_idx: *tool_idx,
                        seen_mask: *seen_mask,
                    })
                } else {
                    None
                }
            }
            ToolChoiceState::AfterOpenLt {
                tool_idx,
                seen_mask,
            } => {
                let tool = self.compiled_tool(*tool_idx)?;
                if b == b'p' && tool.can_emit_more_params(*seen_mask) {
                    Some(ToolChoiceState::MatchParamPrefix {
                        tool_idx: *tool_idx,
                        seen_mask: *seen_mask,
                        pos: 2,
                    })
                } else if b == b'/' && tool.can_close(*seen_mask) {
                    Some(ToolChoiceState::MatchFuncClose { pos: 2 })
                } else {
                    None
                }
            }
            ToolChoiceState::MatchParamPrefix {
                tool_idx,
                seen_mask,
                pos,
            } => {
                let p = *pos as usize;
                if p < PARAM_OPEN_PREFIX.len() && b == PARAM_OPEN_PREFIX[p] {
                    if p + 1 == PARAM_OPEN_PREFIX.len() {
                        let tool = self.compiled_tool(*tool_idx)?;
                        if tool.additional_properties {
                            Some(ToolChoiceState::MatchOpenParamName {
                                tool_idx: *tool_idx,
                                seen_mask: *seen_mask,
                                trie_node: Some(0),
                                len: 0,
                            })
                        } else {
                            Some(ToolChoiceState::MatchParamName {
                                tool_idx: *tool_idx,
                                seen_mask: *seen_mask,
                                node: 0,
                            })
                        }
                    } else {
                        Some(ToolChoiceState::MatchParamPrefix {
                            tool_idx: *tool_idx,
                            seen_mask: *seen_mask,
                            pos: pos + 1,
                        })
                    }
                } else {
                    None
                }
            }
            ToolChoiceState::MatchParamName {
                tool_idx,
                seen_mask,
                node,
            } => {
                let tool = self.compiled_tool(*tool_idx)?;
                let child = tool.param_trie.step_unseen(*node, b, *seen_mask)?;
                if let Some(param_idx) = tool.param_trie.nodes[child as usize].terminal_param {
                    Some(ToolChoiceState::AfterParamHeaderGt {
                        tool_idx: *tool_idx,
                        seen_mask: *seen_mask,
                        param_idx,
                        spaces: 0,
                    })
                } else {
                    Some(ToolChoiceState::MatchParamName {
                        tool_idx: *tool_idx,
                        seen_mask: *seen_mask,
                        node: child,
                    })
                }
            }
            ToolChoiceState::MatchOpenParamName {
                tool_idx,
                seen_mask,
                trie_node,
                len,
            } => {
                let tool = self.compiled_tool(*tool_idx)?;
                if b == b'>' {
                    if *len == 0 {
                        return None;
                    }
                    let known = trie_node
                        .and_then(|n| tool.param_trie.step_raw(n, b'>'))
                        .and_then(|c| tool.param_trie.nodes[c as usize].terminal_param);
                    if let Some(p) = known {
                        if (*seen_mask & (1u64 << p)) != 0 {
                            return None;
                        }
                        Some(ToolChoiceState::AfterParamHeaderGt {
                            tool_idx: *tool_idx,
                            seen_mask: *seen_mask,
                            param_idx: p,
                            spaces: 0,
                        })
                    } else {
                        Some(ToolChoiceState::AfterParamHeaderGt {
                            tool_idx: *tool_idx,
                            seen_mask: *seen_mask,
                            param_idx: PARAM_IDX_OPEN,
                            spaces: 0,
                        })
                    }
                } else if *len < 128 && is_valid_open_param_name_byte(b) {
                    let next_trie = trie_node.and_then(|n| tool.param_trie.step_raw(n, b));
                    Some(ToolChoiceState::MatchOpenParamName {
                        tool_idx: *tool_idx,
                        seen_mask: *seen_mask,
                        trie_node: next_trie,
                        len: len + 1,
                    })
                } else {
                    None
                }
            }
            ToolChoiceState::AfterParamHeaderGt {
                tool_idx,
                seen_mask,
                param_idx,
                spaces,
            } => {
                let tool = self.compiled_tool(*tool_idx)?;
                if b == b'\n' {
                    self.enter_param_value(*tool_idx, *seen_mask, *param_idx)
                } else if (b == b' ' || b == b'\t') && *spaces < 2 {
                    Some(ToolChoiceState::AfterParamHeaderGt {
                        tool_idx: *tool_idx,
                        seen_mask: *seen_mask,
                        param_idx: *param_idx,
                        spaces: spaces + 1,
                    })
                } else if *spaces == 0 && b == b'<' && tool.param_allows_empty_immediate(*param_idx)
                {
                    Some(ToolChoiceState::MatchParamClose {
                        tool_idx: *tool_idx,
                        next_seen_mask: add_seen_bit(*seen_mask, *param_idx),
                        pos: 1,
                    })
                } else {
                    None
                }
            }
            ToolChoiceState::InJsonParam {
                tool_idx,
                seen_mask,
                param_idx,
                states,
            } => {
                let grammar = self.compiled_tool(*tool_idx)?.json_grammar(*param_idx)?;
                if b == b'\n' && states.iter().any(|s| s.can_accept_eos(grammar)) {
                    return Some(ToolChoiceState::MatchParamClose {
                        tool_idx: *tool_idx,
                        next_seen_mask: add_seen_bit(*seen_mask, *param_idx),
                        pos: 0,
                    });
                }
                let mut next_states: Vec<JsonPdaState> = Vec::with_capacity(states.len());
                for st in states {
                    match st.step_byte(grammar, b) {
                        StepOut::Dead => {}
                        StepOut::One(ns) => {
                            if !next_states.contains(&ns) && next_states.len() < MAX_ACTIVE_STATES {
                                next_states.push(ns);
                            }
                        }
                        StepOut::Many(mv) => {
                            for ns in mv {
                                if !next_states.contains(&ns)
                                    && next_states.len() < MAX_ACTIVE_STATES
                                {
                                    next_states.push(ns);
                                }
                            }
                        }
                    }
                }
                if next_states.is_empty() {
                    None
                } else {
                    Some(ToolChoiceState::InJsonParam {
                        tool_idx: *tool_idx,
                        seen_mask: *seen_mask,
                        param_idx: *param_idx,
                        states: next_states,
                    })
                }
            }
            ToolChoiceState::InRawEnumParam {
                tool_idx,
                seen_mask,
                param_idx,
                node,
            } => {
                let trie = self.compiled_tool(*tool_idx)?.raw_enum_trie(*param_idx)?;
                let en = &trie.nodes[*node as usize];
                if en.is_terminal && b == b'\n' {
                    return Some(ToolChoiceState::MatchParamClose {
                        tool_idx: *tool_idx,
                        next_seen_mask: add_seen_bit(*seen_mask, *param_idx),
                        pos: 0,
                    });
                }
                if *node == 0 && en.is_terminal && b == b'<' {
                    return Some(ToolChoiceState::MatchParamClose {
                        tool_idx: *tool_idx,
                        next_seen_mask: add_seen_bit(*seen_mask, *param_idx),
                        pos: 1,
                    });
                }
                let child = trie.step(*node, b)?;
                Some(ToolChoiceState::InRawEnumParam {
                    tool_idx: *tool_idx,
                    seen_mask: *seen_mask,
                    param_idx: *param_idx,
                    node: child,
                })
            }
            ToolChoiceState::InOpenStringParam {
                tool_idx,
                seen_mask,
                param_idx,
                utf8,
                tag,
            } => {
                let mut next_utf8 = *utf8;
                if !step_utf8(&mut next_utf8, b) {
                    return None;
                }
                match step_open_str_tag(*tag, b) {
                    OpenStrTagStep::Forbidden => None,
                    OpenStrTagStep::CloseParam => Some(ToolChoiceState::AfterParamClose {
                        tool_idx: *tool_idx,
                        seen_mask: add_seen_bit(*seen_mask, *param_idx),
                        spaces: 0,
                    }),
                    OpenStrTagStep::Continue(next_tag) => Some(ToolChoiceState::InOpenStringParam {
                        tool_idx: *tool_idx,
                        seen_mask: *seen_mask,
                        param_idx: *param_idx,
                        utf8: next_utf8,
                        tag: next_tag,
                    }),
                }
            }
            ToolChoiceState::MatchParamClose {
                tool_idx,
                next_seen_mask,
                pos,
            } => {
                let p = *pos as usize;
                if p < PARAM_CLOSE_TAG.len() && b == PARAM_CLOSE_TAG[p] {
                    if p + 1 == PARAM_CLOSE_TAG.len() {
                        Some(ToolChoiceState::AfterParamClose {
                            tool_idx: *tool_idx,
                            seen_mask: *next_seen_mask,
                            spaces: 0,
                        })
                    } else {
                        Some(ToolChoiceState::MatchParamClose {
                            tool_idx: *tool_idx,
                            next_seen_mask: *next_seen_mask,
                            pos: pos + 1,
                        })
                    }
                } else {
                    None
                }
            }
            ToolChoiceState::AfterParamClose {
                tool_idx,
                seen_mask,
                spaces,
            } => {
                let tool = self.compiled_tool(*tool_idx)?;
                if b == b'\n' {
                    Some(ToolChoiceState::BeforeParamOrClose {
                        tool_idx: *tool_idx,
                        seen_mask: *seen_mask,
                        ws_run: 1,
                    })
                } else if (b == b' ' || b == b'\t') && *spaces < 2 {
                    Some(ToolChoiceState::AfterParamClose {
                        tool_idx: *tool_idx,
                        seen_mask: *seen_mask,
                        spaces: spaces + 1,
                    })
                } else if b == b'<' && tool.can_close(*seen_mask) {
                    Some(ToolChoiceState::MatchFuncClose { pos: 1 })
                } else {
                    None
                }
            }
            ToolChoiceState::MatchFuncClose { pos } => {
                let p = *pos as usize;
                if p < FUNC_CLOSE_TAG.len() && b == FUNC_CLOSE_TAG[p] {
                    if p + 1 == FUNC_CLOSE_TAG.len() {
                        Some(ToolChoiceState::AfterFuncClose { ws_run: 0 })
                    } else {
                        Some(ToolChoiceState::MatchFuncClose { pos: pos + 1 })
                    }
                } else {
                    None
                }
            }
            ToolChoiceState::AfterFuncClose { ws_run } => {
                if is_tool_ws(b) && *ws_run < MAX_TOOL_PARAM_WS_BYTES {
                    Some(ToolChoiceState::AfterFuncClose { ws_run: ws_run + 1 })
                } else {
                    None
                }
            }
            ToolChoiceState::AfterToolCall { ws_run, nl_used } => {
                if self.allow_multiple && is_tool_ws(b) && *ws_run < MAX_TOOL_LEADING_WS_BYTES {
                    if b == b'\n' {
                        if *nl_used < MAX_TOOL_LEADING_NEWLINES {
                            Some(ToolChoiceState::AfterToolCall {
                                ws_run: ws_run + 1,
                                nl_used: nl_used + 1,
                            })
                        } else {
                            None
                        }
                    } else {
                        Some(ToolChoiceState::AfterToolCall {
                            ws_run: ws_run + 1,
                            nl_used: *nl_used,
                        })
                    }
                } else {
                    None
                }
            }
        }
    }

    fn step_state_bytes(&self, state: &ToolChoiceState, bytes: &[u8]) -> Option<ToolChoiceState> {
        if bytes.is_empty() {
            return Some(state.clone());
        }
        let mut cur = self.step_state_byte(state, bytes[0])?;
        for &b in &bytes[1..] {
            cur = self.step_state_byte(&cur, b)?;
        }
        Some(cur)
    }

    fn fill_mask_for_tool_json_state(
        &self,
        vocab: &VocabGrammarIndex,
        tool_idx: u16,
        seen_mask: u64,
        param_idx: u8,
        grammar: &CompiledGrammar,
        st: &JsonPdaState,
        mask: &mut [u32],
    ) {
        match &st.phase {
            Phase::InString {
                esc: StrEsc::Normal,
                utf8: Utf8Expect::Ready,
                purpose: StrPurpose::Value | StrPurpose::AnyObjKey { .. },
            } => {
                or_mask(mask, &vocab.mask_str_normal_no_close);
                if let StepOut::One(post_quote) = st.step_byte(grammar, b'"') {
                    vocab
                        .quote_suffix_trie
                        .mark_terminals(&vocab.quote_suffix_trie.nodes[0], mask);
                    let pq_state = ToolChoiceState::InJsonParam {
                        tool_idx,
                        seen_mask,
                        param_idx,
                        states: vec![post_quote],
                    };
                    dfs_tool_trie(&vocab.quote_suffix_trie, self, 0, &pq_state, mask, true);
                }
            }
            Phase::InString {
                esc: StrEsc::Backslash,
                utf8: Utf8Expect::Ready,
                purpose: StrPurpose::Value | StrPurpose::AnyObjKey { .. },
            } => {
                or_mask(mask, &vocab.mask_str_escape_no_close);
                let mut normal_state = st.clone();
                if let Phase::InString { esc, .. } = &mut normal_state.phase {
                    *esc = StrEsc::Normal;
                }
                if let StepOut::One(post_quote) = normal_state.step_byte(grammar, b'"') {
                    vocab
                        .escape_quote_suffix_trie
                        .mark_terminals(&vocab.escape_quote_suffix_trie.nodes[0], mask);
                    let pq_state = ToolChoiceState::InJsonParam {
                        tool_idx,
                        seen_mask,
                        param_idx,
                        states: vec![post_quote],
                    };
                    dfs_tool_trie(
                        &vocab.escape_quote_suffix_trie,
                        self,
                        0,
                        &pq_state,
                        mask,
                        true,
                    );
                }
            }
            Phase::InString {
                esc: StrEsc::Normal,
                utf8: Utf8Expect::Ready,
                purpose: StrPurpose::OpenObjKey { .. },
            } => {
                or_mask(mask, &vocab.mask_str_normal_no_close);
                let single = ToolChoiceState::InJsonParam {
                    tool_idx,
                    seen_mask,
                    param_idx,
                    states: vec![st.clone()],
                };
                for &tid in &vocab.quote_tokens_all {
                    let bytes = vocab.token_bytes(tid as i32);
                    if self.step_state_bytes(&single, bytes).is_some() {
                        set_bit(mask, tid);
                    }
                }
            }
            Phase::InString {
                esc: StrEsc::Backslash,
                utf8: Utf8Expect::Ready,
                purpose: StrPurpose::OpenObjKey { .. },
            } => {
                or_mask(mask, &vocab.mask_str_escape_no_close);
                let single = ToolChoiceState::InJsonParam {
                    tool_idx,
                    seen_mask,
                    param_idx,
                    states: vec![st.clone()],
                };
                for &tid in &vocab.escape_quote_tokens_all {
                    let bytes = vocab.token_bytes(tid as i32);
                    if self.step_state_bytes(&single, bytes).is_some() {
                        set_bit(mask, tid);
                    }
                }
            }
            _ => {
                let single = ToolChoiceState::InJsonParam {
                    tool_idx,
                    seen_mask,
                    param_idx,
                    states: vec![st.clone()],
                };
                dfs_tool_trie(&vocab.full_trie, self, 0, &single, mask, true);
            }
        }
    }

    fn compute_mask_for_state(
        &self,
        state: &ToolChoiceState,
        vocab: &VocabGrammarIndex,
        mask: &mut [u32],
    ) {
        mask.fill(0);
        match state {
            ToolChoiceState::Thinking => {
                mask.copy_from_slice(&vocab.mask_thinking);
            }
            ToolChoiceState::BeforeToolCall {
                ws_used,
                nl_used,
                allow_think_entry,
            } => {
                if vocab.specials.tool_call_open_id >= 0 {
                    set_bit(mask, vocab.specials.tool_call_open_id as u32);
                }
                if *allow_think_entry && *ws_used == 0 && vocab.specials.think_start_id >= 0 {
                    set_bit(mask, vocab.specials.think_start_id as u32);
                }
                dfs_leading_ws(&vocab.full_trie, 0, *ws_used, *nl_used, mask, true);
            }
            ToolChoiceState::MatchOpenParamName { len, .. }
                if (*len as usize) + vocab.max_open_param_name_pure_len <= 128 =>
            {
                or_mask(mask, &vocab.mask_open_param_name_pure);
                dfs_tool_trie(&vocab.open_param_name_gt_trie, self, 0, state, mask, true);
            }
            ToolChoiceState::InOpenStringParam {
                utf8: Utf8Expect::Ready,
                ..
            } => {
                or_mask(mask, &vocab.mask_open_param_safe);
                dfs_tool_trie(&vocab.open_param_special_trie, self, 0, state, mask, true);
            }
            ToolChoiceState::InJsonParam {
                tool_idx,
                seen_mask,
                param_idx,
                states,
            } => {
                if let Some(grammar) = self
                    .compiled_tool(*tool_idx)
                    .and_then(|t| t.json_grammar(*param_idx))
                {
                    for st in states {
                        self.fill_mask_for_tool_json_state(
                            vocab,
                            *tool_idx,
                            *seen_mask,
                            *param_idx,
                            grammar,
                            st,
                            mask,
                        );
                    }
                }
            }
            ToolChoiceState::AfterFuncClose { ws_run } => {
                if vocab.specials.tool_call_close_id >= 0 {
                    set_bit(mask, vocab.specials.tool_call_close_id as u32);
                }
                if *ws_run < MAX_TOOL_PARAM_WS_BYTES {
                    dfs_tool_trie(&vocab.full_trie, self, 0, state, mask, true);
                }
            }
            ToolChoiceState::AfterToolCall { ws_run, .. } => {
                for &eid in &vocab.specials.eos_ids {
                    if eid >= 0 {
                        set_bit(mask, eid as u32);
                    }
                }
                if self.allow_multiple {
                    if vocab.specials.tool_call_open_id >= 0 {
                        set_bit(mask, vocab.specials.tool_call_open_id as u32);
                    }
                    if *ws_run < MAX_TOOL_LEADING_WS_BYTES {
                        dfs_tool_trie(&vocab.full_trie, self, 0, state, mask, true);
                    }
                }
            }
            ToolChoiceState::Released => {
                mask.fill(u32::MAX);
            }
            _ => {
                dfs_tool_trie(&vocab.full_trie, self, 0, state, mask, true);
            }
        }
    }

    fn advance_state_token(
        &self,
        state: &mut ToolChoiceState,
        vocab: &VocabGrammarIndex,
        tok_id: i32,
    ) -> bool {
        if vocab.specials.is_eos(tok_id) {
            let changed = !matches!(*state, ToolChoiceState::Released);
            *state = ToolChoiceState::Released;
            return changed;
        }
        match state {
            ToolChoiceState::Released => false,
            ToolChoiceState::Thinking => {
                if tok_id == vocab.specials.think_end_id {
                    *state = ToolChoiceState::BeforeToolCall {
                        ws_used: 0,
                        nl_used: 0,
                        allow_think_entry: false,
                    };
                    true
                } else {
                    false
                }
            }
            ToolChoiceState::BeforeToolCall {
                ws_used,
                nl_used,
                allow_think_entry,
            } => {
                if tok_id == vocab.specials.think_start_id && *allow_think_entry {
                    *state = ToolChoiceState::Thinking;
                    true
                } else if tok_id == vocab.specials.tool_call_open_id {
                    *state = ToolChoiceState::MatchHeader { node: 0 };
                    true
                } else {
                    let old_ws = *ws_used;
                    let old_nl = *nl_used;
                    let old_at = *allow_think_entry;
                    let bytes = vocab.token_bytes(tok_id);
                    for &b in bytes {
                        if is_json_ws(b) {
                            *ws_used = ws_used.saturating_add(1);
                            if b == b'\n' {
                                *nl_used = nl_used.saturating_add(1);
                            }
                            *allow_think_entry = false;
                        }
                    }
                    *ws_used != old_ws || *nl_used != old_nl || *allow_think_entry != old_at
                }
            }
            ToolChoiceState::AfterFuncClose { .. } => {
                if tok_id == vocab.specials.tool_call_close_id {
                    *state = ToolChoiceState::AfterToolCall {
                        ws_run: 0,
                        nl_used: 0,
                    };
                    return true;
                }
                let bytes = vocab.token_bytes(tok_id);
                match self.step_state_bytes(state, bytes) {
                    Some(ns) => {
                        let changed = ns != *state;
                        if changed {
                            *state = ns;
                        }
                        changed
                    }
                    None => {
                        *state = ToolChoiceState::Released;
                        true
                    }
                }
            }
            ToolChoiceState::AfterToolCall { .. } => {
                if self.allow_multiple && tok_id == vocab.specials.tool_call_open_id {
                    *state = ToolChoiceState::MatchHeader { node: 0 };
                    return true;
                }
                let bytes = vocab.token_bytes(tok_id);
                match self.step_state_bytes(state, bytes) {
                    Some(ns) => {
                        let changed = ns != *state;
                        if changed {
                            *state = ns;
                        }
                        changed
                    }
                    None => {
                        *state = ToolChoiceState::Released;
                        true
                    }
                }
            }
            _ => {
                if tok_id == vocab.specials.tool_call_close_id {
                    *state = ToolChoiceState::Released;
                    return true;
                }
                let bytes = vocab.token_bytes(tok_id);
                match self.step_state_bytes(state, bytes) {
                    Some(ns) => {
                        let changed = ns != *state;
                        if changed {
                            *state = ns;
                        }
                        changed
                    }
                    None => {
                        *state = ToolChoiceState::Released;
                        true
                    }
                }
            }
        }
    }
}

fn dfs_tool_in_json_string_trie(
    trie: &RadixByteTrie,
    spec: &ToolChoiceSpecCompiled,
    tool_idx: u16,
    seen_mask: u64,
    param_idx: u8,
    node_id: u32,
    esc: StrEsc,
    utf8: Utf8Expect,
    post_quote_state: Option<&JsonPdaState>,
    mask: &mut [u32],
    is_root: bool,
) {
    let node = &trie.nodes[node_id as usize];
    if !is_root {
        trie.mark_terminals(node, mask);
        if node.is_subtree_str_safe() && esc == StrEsc::Normal && utf8 == Utf8Expect::Ready {
            trie.mark_subtree(node, mask);
            return;
        }
    }

    let edges = trie.node_edges(node);
    if edges.is_empty() {
        return;
    }

    for e in edges {
        let mut cur_esc = esc;
        let mut cur_utf8 = utf8;
        match step_json_string_byte(&mut cur_esc, &mut cur_utf8, e.first_byte) {
            StrByteStep::Invalid => continue,
            StrByteStep::CloseQuote => {
                if let Some(pq) = post_quote_state {
                    let tail = trie.edge_tail(e);
                    let pq_tool = ToolChoiceState::InJsonParam {
                        tool_idx,
                        seen_mask,
                        param_idx,
                        states: vec![pq.clone()],
                    };
                    let after_tail = if tail.is_empty() {
                        Some(pq_tool)
                    } else {
                        spec.step_state_bytes(&pq_tool, tail)
                    };
                    if let Some(ns) = after_tail {
                        dfs_tool_trie(trie, spec, e.child, &ns, mask, false);
                    }
                }
                continue;
            }
            StrByteStep::Continue => {}
        }

        let tail = trie.edge_tail(e);
        let mut closed_at: Option<usize> = None;
        let mut invalid = false;
        for (idx, &b) in tail.iter().enumerate() {
            match step_json_string_byte(&mut cur_esc, &mut cur_utf8, b) {
                StrByteStep::Continue => {}
                StrByteStep::CloseQuote => {
                    closed_at = Some(idx);
                    break;
                }
                StrByteStep::Invalid => {
                    invalid = true;
                    break;
                }
            }
        }
        if invalid {
            continue;
        }
        if let Some(q_idx) = closed_at {
            if let Some(pq) = post_quote_state {
                let rem = &tail[q_idx + 1..];
                let pq_tool = ToolChoiceState::InJsonParam {
                    tool_idx,
                    seen_mask,
                    param_idx,
                    states: vec![pq.clone()],
                };
                let after_rem = if rem.is_empty() {
                    Some(pq_tool)
                } else {
                    spec.step_state_bytes(&pq_tool, rem)
                };
                if let Some(ns) = after_rem {
                    dfs_tool_trie(trie, spec, e.child, &ns, mask, false);
                }
            }
        } else {
            dfs_tool_in_json_string_trie(
                trie,
                spec,
                tool_idx,
                seen_mask,
                param_idx,
                e.child,
                cur_esc,
                cur_utf8,
                post_quote_state,
                mask,
                false,
            );
        }
    }
}

fn dfs_tool_trie(
    vocab_trie: &RadixByteTrie,
    spec: &ToolChoiceSpecCompiled,
    node_id: u32,
    state: &ToolChoiceState,
    mask: &mut [u32],
    is_root: bool,
) {
    // Zero-alloc fast path when entering a free JSON string inside a typed JSON tool parameter.
    if let ToolChoiceState::InJsonParam {
        tool_idx,
        seen_mask,
        param_idx,
        states,
    } = state
    {
        if states.len() == 1 {
            if let Phase::InString {
                esc,
                utf8,
                purpose: StrPurpose::Value | StrPurpose::AnyObjKey { .. },
            } = &states[0].phase
            {
                if let Some(grammar) = spec
                    .compiled_tool(*tool_idx)
                    .and_then(|t| t.json_grammar(*param_idx))
                {
                    let mut normal_state = states[0].clone();
                    if let Phase::InString {
                        esc: e,
                        utf8: u,
                        ..
                    } = &mut normal_state.phase
                    {
                        *e = StrEsc::Normal;
                        *u = Utf8Expect::Ready;
                    }
                    let pq = match normal_state.step_byte(grammar, b'"') {
                        StepOut::One(s) => Some(s),
                        _ => None,
                    };
                    dfs_tool_in_json_string_trie(
                        vocab_trie,
                        spec,
                        *tool_idx,
                        *seen_mask,
                        *param_idx,
                        node_id,
                        *esc,
                        *utf8,
                        pq.as_ref(),
                        mask,
                        is_root,
                    );
                    return;
                }
            }
        }
    }

    let node = &vocab_trie.nodes[node_id as usize];
    if !is_root {
        vocab_trie.mark_terminals(node, mask);
        if matches!(state, ToolChoiceState::Released) {
            vocab_trie.mark_subtree(node, mask);
            return;
        }
        if node.is_subtree_xml_safe()
            && matches!(
                state,
                ToolChoiceState::InOpenStringParam {
                    utf8: Utf8Expect::Ready,
                    ..
                }
            )
        {
            vocab_trie.mark_subtree(node, mask);
            return;
        }
    }

    let edges = vocab_trie.node_edges(node);
    if edges.is_empty() {
        return;
    }

    let step_edge = |e: &TrieEdge, mask: &mut [u32]| {
        let Some(mut cur) = spec.step_state_byte(state, e.first_byte) else {
            return;
        };
        for &b in vocab_trie.edge_tail(e) {
            match spec.step_state_byte(&cur, b) {
                Some(ns) => cur = ns,
                None => return,
            }
        }
        dfs_tool_trie(vocab_trie, spec, e.child, &cur, mask, false);
    };

    match spec.allowed_next_bytes(state) {
        AllowedBytes::None => {}
        AllowedBytes::Exact(b) => {
            if let Ok(pos) = edges.binary_search_by_key(&b, |e| e.first_byte) {
                step_edge(&edges[pos], mask);
            }
        }
        AllowedBytes::Small { buf, len } => {
            let allowed = &buf[..len as usize];
            if edges.len() > (len as usize) * 3 {
                for &b in allowed {
                    if let Ok(pos) = edges.binary_search_by_key(&b, |e| e.first_byte) {
                        step_edge(&edges[pos], mask);
                    }
                }
            } else {
                for e in edges {
                    if allowed.contains(&e.first_byte) {
                        step_edge(e, mask);
                    }
                }
            }
        }
        AllowedBytes::Bitmap(bm) => {
            for e in edges {
                let b = e.first_byte;
                if ((bm[(b >> 6) as usize] >> (b & 63)) & 1) != 0 {
                    step_edge(e, mask);
                }
            }
        }
    }
}

fn dfs_leading_ws(
    vocab_trie: &RadixByteTrie,
    node_id: u32,
    ws_used: u8,
    nl_used: u8,
    mask: &mut [u32],
    is_root: bool,
) {
    let node = &vocab_trie.nodes[node_id as usize];
    if !is_root {
        vocab_trie.mark_terminals(node, mask);
    }
    if ws_used >= MAX_TOOL_LEADING_WS_BYTES {
        return;
    }
    let edges = vocab_trie.node_edges(node);
    for &b in b" \t\r\n" {
        if let Ok(pos) = edges.binary_search_by_key(&b, |e| e.first_byte) {
            let e = &edges[pos];
            let mut w = ws_used;
            let mut nl = nl_used;
            let mut ok = true;
            for &ch in std::iter::once(&e.first_byte).chain(vocab_trie.edge_tail(e).iter()) {
                if !is_json_ws(ch) || w >= MAX_TOOL_LEADING_WS_BYTES {
                    ok = false;
                    break;
                }
                w += 1;
                if ch == b'\n' {
                    nl += 1;
                    if nl > MAX_TOOL_LEADING_NEWLINES {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                dfs_leading_ws(vocab_trie, e.child, w, nl, mask, false);
            }
        }
    }
}

struct ToolChoiceEngine {
    spec: ToolChoiceSpecCompiled,
    state: ToolChoiceState,
}

impl ToolChoiceEngine {
    fn new(
        allowed_tools: &[String],
        in_thinking: bool,
        allow_thinking: bool,
    ) -> Result<Self, String> {
        let specs: Vec<ToolConstraintSpec> = allowed_tools
            .iter()
            .map(|name| ToolConstraintSpec {
                name: name.clone(),
                parameters_schema: None,
                strict_args: false,
            })
            .collect();
        Self::new_strict(&specs, false, in_thinking, allow_thinking)
    }

    fn new_strict(
        tools: &[ToolConstraintSpec],
        allow_multiple: bool,
        in_thinking: bool,
        allow_thinking: bool,
    ) -> Result<Self, String> {
        if tools.is_empty() {
            return Err("tool_choice constraint requires at least one active tool".to_string());
        }
        let mut headers: Vec<(Vec<u8>, u32)> = Vec::with_capacity(tools.len() * 2);
        let mut compiled_tools: Vec<Option<CompiledToolArgs>> = Vec::with_capacity(tools.len());
        let mut seen_names: FxHashSet<&str> = FxHashSet::default();

        for spec in tools {
            let name = spec.name.trim();
            if name.is_empty() || !seen_names.insert(name) {
                continue;
            }
            let idx = compiled_tools.len() as u32;
            headers.push((format!("\n<function={name}>").into_bytes(), idx));
            headers.push((format!("<function={name}>").into_bytes(), idx));
            compiled_tools.push(compile_tool_args(spec));
        }
        if headers.is_empty() {
            return Err("tool_choice constraint requires non-empty tool names".to_string());
        }
        let state = if in_thinking {
            ToolChoiceState::Thinking
        } else {
            ToolChoiceState::BeforeToolCall {
                ws_used: 0,
                nl_used: 0,
                allow_think_entry: allow_thinking,
            }
        };
        Ok(Self {
            spec: ToolChoiceSpecCompiled {
                header_trie: TaggedLiteralTrie::build(&headers),
                compiled_tools,
                allow_multiple,
            },
            state,
        })
    }

    #[inline]
    fn is_unconstrained(&self) -> bool {
        matches!(self.state, ToolChoiceState::Released)
    }

    #[inline]
    fn is_in_thinking(&self) -> bool {
        matches!(self.state, ToolChoiceState::Thinking)
    }

    fn advance_token(&mut self, vocab: &VocabGrammarIndex, tok_id: i32) -> bool {
        self.spec.advance_state_token(&mut self.state, vocab, tok_id)
    }
}

// ============================================================================
// Public ConstrainedDecoder API + PDA-State -> Mask LRU Cache
// ============================================================================

#[derive(Debug, Clone)]
pub enum ConstraintMode {
    /// Mode A: `response_format: {"type": "json_object"}`
    JsonObject,
    /// Mode B: `response_format: {"type": "json_schema", "json_schema": {"schema": ...}}`
    JsonSchema(Value),
    /// Mode C (header-only): `tool_choice: "required"` (any active tool name) or forced single tool (`vec![name]`).
    ToolChoice { allowed_tools: Vec<String> },
    /// Mode C (full tool-argument constrained decoding): constrains `<tool_call>`, `<function=NAME>`,
    /// parameter names, required fields, typed parameter values, and closing `</function>\n</tool_call>`.
    ToolChoiceStrict {
        tools: Vec<ToolConstraintSpec>,
        allow_multiple: bool,
    },
}

#[derive(Clone, PartialEq, Eq, Hash)]
enum JsonOuterState {
    Thinking,
    Active {
        states: Vec<JsonPdaState>,
        allow_think_entry: bool,
    },
    Finished,
}

enum DecoderInner {
    Json {
        grammar: CompiledGrammar,
        outer: JsonOuterState,
    },
    ToolChoice(ToolChoiceEngine),
}

#[derive(Clone, PartialEq, Eq, Hash)]
enum MaskCacheKey {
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

struct MaskLruCache {
    entries: Vec<MaskLruEntry>,
    cap: usize,
}

impl MaskLruCache {
    fn new(cap: usize) -> Self {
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
    fn get_json(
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
    fn get_tool(&mut self, state: &ToolChoiceState) -> Option<(u64, Arc<Vec<u32>>)> {
        let h = hash_tool_key(state);
        let pos = self.entries.iter().position(|e| {
            e.hash == h && matches!(&e.key, MaskCacheKey::Tool(ks) if ks == state)
        })?;
        Some(self.promote_and_get(pos))
    }

    fn insert(&mut self, key: MaskCacheKey, mask: Vec<u32>) -> (u64, Arc<Vec<u32>>) {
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
    fn take_recycled_buf(&mut self, mask_words: usize) -> Vec<u32> {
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

/// Per-request constrained decoding engine generating `[ceil(vocab_size / 32)] u32` allowed-token bitmasks.
pub struct ConstrainedDecoder {
    vocab: Arc<VocabGrammarIndex>,
    inner: DecoderInner,
    cur_mask: Option<Arc<Vec<u32>>>,
    cur_mask_id: u64,
    mask_dirty: bool,
    lru: MaskLruCache,
    /// Keeps `Arc<Vec<u32>>` masks alive across a `qw_spec_step_masked` verify call.
    spec_mask_hold: Vec<Arc<Vec<u32>>>,
}

fn step_json_outer_token(
    vocab: &VocabGrammarIndex,
    grammar: &CompiledGrammar,
    outer: &mut JsonOuterState,
    tok_id: i32,
) -> bool {
    if vocab.specials.is_eos(tok_id) {
        let changed = !matches!(*outer, JsonOuterState::Finished);
        *outer = JsonOuterState::Finished;
        return changed;
    }
    match outer {
        JsonOuterState::Finished => false,
        JsonOuterState::Thinking => {
            if tok_id == vocab.specials.think_end_id {
                *outer = JsonOuterState::Active {
                    states: vec![JsonPdaState::initial(grammar.root)],
                    allow_think_entry: false,
                };
                true
            } else {
                false
            }
        }
        JsonOuterState::Active {
            states,
            allow_think_entry,
        } => {
            if tok_id == vocab.specials.think_start_id && *allow_think_entry {
                *outer = JsonOuterState::Thinking;
                return true;
            }
            let old_at = *allow_think_entry;
            let bytes = vocab.token_bytes(tok_id);
            if bytes.iter().any(|&b| !is_json_ws(b)) {
                *allow_think_entry = false;
            }
            let mut next_states: Vec<JsonPdaState> = Vec::with_capacity(states.len());
            for st in states.iter() {
                match st.step_bytes(grammar, bytes) {
                    StepOut::Dead => {}
                    StepOut::One(ns) => {
                        if !next_states.contains(&ns) && next_states.len() < MAX_ACTIVE_STATES {
                            next_states.push(ns);
                        }
                    }
                    StepOut::Many(mv) => {
                        for ns in mv {
                            if !next_states.contains(&ns) && next_states.len() < MAX_ACTIVE_STATES {
                                next_states.push(ns);
                            }
                        }
                    }
                }
            }
            if !next_states.is_empty() {
                let changed = *allow_think_entry != old_at || next_states != *states;
                if changed {
                    *states = next_states;
                }
                changed
            } else {
                *outer = JsonOuterState::Finished;
                true
            }
        }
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

fn extract_tool_specs(tools: &[Value], filter_name: Option<&str>) -> Vec<ToolConstraintSpec> {
    let mut out: Vec<ToolConstraintSpec> = Vec::new();
    for t in tools {
        let Some(obj) = t.as_object() else { continue };
        let fn_obj = if let Some(f) = obj.get("function").and_then(|v| v.as_object()) {
            f
        } else {
            obj
        };
        let Some(name) = fn_obj
            .get("name")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        if let Some(target) = filter_name {
            if name != target {
                continue;
            }
        }
        if out.iter().any(|existing| existing.name == name) {
            continue;
        }
        let parameters_schema = fn_obj
            .get("parameters")
            .filter(|v| v.is_object())
            .cloned();
        let strict_args = fn_obj
            .get("strict")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        out.push(ToolConstraintSpec {
            name: name.to_string(),
            parameters_schema,
            strict_args,
        });
    }
    out
}

impl ConstrainedDecoder {
    /// Constructs a constrained decoder for an explicit `ConstraintMode`.
    pub fn new(
        vocab: Arc<VocabGrammarIndex>,
        mode: ConstraintMode,
        in_thinking: bool,
        allow_thinking: bool,
    ) -> Result<Self, String> {
        let inner = match mode {
            ConstraintMode::JsonObject => {
                let grammar = CompiledGrammar::json_object();
                let outer = if in_thinking {
                    JsonOuterState::Thinking
                } else {
                    JsonOuterState::Active {
                        states: vec![JsonPdaState::initial(grammar.root)],
                        allow_think_entry: allow_thinking,
                    }
                };
                DecoderInner::Json { grammar, outer }
            }
            ConstraintMode::JsonSchema(schema_val) => {
                let grammar = CompiledGrammar::from_json_schema(&schema_val)?;
                let outer = if in_thinking {
                    JsonOuterState::Thinking
                } else {
                    JsonOuterState::Active {
                        states: vec![JsonPdaState::initial(grammar.root)],
                        allow_think_entry: allow_thinking,
                    }
                };
                DecoderInner::Json { grammar, outer }
            }
            ConstraintMode::ToolChoice { allowed_tools } => {
                let tc = ToolChoiceEngine::new(&allowed_tools, in_thinking, allow_thinking)?;
                DecoderInner::ToolChoice(tc)
            }
            ConstraintMode::ToolChoiceStrict {
                tools,
                allow_multiple,
            } => {
                let tc =
                    ToolChoiceEngine::new_strict(&tools, allow_multiple, in_thinking, allow_thinking)?;
                DecoderInner::ToolChoice(tc)
            }
        };

        let _ = &vocab.mask_words;
        Ok(Self {
            vocab,
            inner,
            cur_mask: None,
            cur_mask_id: 0,
            mask_dirty: true,
            lru: MaskLruCache::new(MASK_LRU_CAP),
            spec_mask_hold: Vec::with_capacity(8),
        })
    }

    /// Parses OpenAI `response_format` and `tool_choice` fields directly from a `/v1/chat/completions` body.
    /// - Returns `Ok(None)` when the request is unconstrained (0 ns overhead).
    /// - Returns `Ok(Some(decoder))` when a constraint applies.
    /// - Returns `Err(msg)` for malformed `response_format` or invalid `tool_choice` (HTTP 400).
    #[allow(dead_code)]
    pub fn from_request(
        vocab: Arc<VocabGrammarIndex>,
        response_format: Option<&Value>,
        tool_choice: Option<&Value>,
        tools_active: Option<&[Value]>,
        in_thinking: bool,
        allow_thinking: bool,
    ) -> Result<Option<Self>, String> {
        // 1. Check `tool_choice` ("required" or {"type":"function","function":{"name":"X"}})
        if let Some(tc) = tool_choice.filter(|v| !v.is_null()) {
            match tc {
                Value::String(s) if s == "auto" || s == "none" => {}
                Value::String(s) if s == "required" => {
                    let specs = tools_active
                        .map(|t| extract_tool_specs(t, None))
                        .unwrap_or_default();
                    if specs.is_empty() {
                        return Err(
                            "tool_choice='required' requires non-empty 'tools' with function names"
                                .to_string(),
                        );
                    }
                    let use_strict = specs
                        .iter()
                        .any(|sp| sp.strict_args || sp.parameters_schema.is_some());
                    let mode = if use_strict {
                        ConstraintMode::ToolChoiceStrict {
                            tools: specs,
                            allow_multiple: true,
                        }
                    } else {
                        ConstraintMode::ToolChoice {
                            allowed_tools: specs.into_iter().map(|sp| sp.name).collect(),
                        }
                    };
                    return Ok(Some(Self::new(vocab, mode, in_thinking, allow_thinking)?));
                }
                Value::Object(obj) => {
                    let forced_name = obj
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .or_else(|| obj.get("name"))
                        .and_then(|v| v.as_str())
                        .map(|s| s.trim())
                        .filter(|s| !s.is_empty());
                    if let Some(fname) = forced_name {
                        let mut specs = tools_active
                            .map(|t| extract_tool_specs(t, Some(fname)))
                            .unwrap_or_default();
                        let mode = if let Some(sp) = specs.first() {
                            if sp.strict_args || sp.parameters_schema.is_some() {
                                ConstraintMode::ToolChoiceStrict {
                                    tools: specs,
                                    allow_multiple: false,
                                }
                            } else {
                                ConstraintMode::ToolChoice {
                                    allowed_tools: vec![specs.remove(0).name],
                                }
                            }
                        } else {
                            ConstraintMode::ToolChoice {
                                allowed_tools: vec![fname.to_string()],
                            }
                        };
                        return Ok(Some(Self::new(vocab, mode, in_thinking, allow_thinking)?));
                    }
                    return Err(
                        "object 'tool_choice' must specify 'function.name' as a non-empty string"
                            .to_string(),
                    );
                }
                other => {
                    return Err(format!("Unsupported 'tool_choice': {other}"));
                }
            }
        }

        // 2. Check `response_format` ("text", "json_object", "json_schema")
        if let Some(rf) = response_format.filter(|v| !v.is_null()) {
            let obj = rf
                .as_object()
                .ok_or_else(|| "'response_format' must be a JSON object".to_string())?;
            let rtype = obj
                .get("type")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "'response_format.type' must be a string".to_string())?;
            match rtype {
                "text" => return Ok(None),
                "json_object" => {
                    return Ok(Some(Self::new(
                        vocab,
                        ConstraintMode::JsonObject,
                        in_thinking,
                        allow_thinking,
                    )?));
                }
                "json_schema" => {
                    let schema = obj
                        .get("json_schema")
                        .and_then(|js| js.get("schema"))
                        .or_else(|| obj.get("schema"))
                        .ok_or_else(|| {
                            "'response_format' with type='json_schema' requires 'json_schema.schema'"
                                .to_string()
                        })?;
                    return Ok(Some(Self::new(
                        vocab,
                        ConstraintMode::JsonSchema(schema.clone()),
                        in_thinking,
                        allow_thinking,
                    )?));
                }
                other => {
                    return Err(format!("Unsupported response_format.type: {other:?}"));
                }
            }
        }

        Ok(None)
    }

    /// Fast path: returns `true` when no constraint is currently active (e.g. Mode C after
    /// `<tool_call>\n<function=NAME>\n` has been emitted, or after EOS).
    #[inline]
    pub fn is_unconstrained(&self) -> bool {
        match &self.inner {
            DecoderInner::Json { outer, .. } => matches!(outer, JsonOuterState::Finished),
            DecoderInner::ToolChoice(tc) => tc.is_unconstrained(),
        }
    }

    /// Returns `true` when currently inside `<think>...</think>` (static thinking mask active).
    #[inline]
    pub fn is_in_thinking(&self) -> bool {
        match &self.inner {
            DecoderInner::Json { outer, .. } => matches!(outer, JsonOuterState::Thinking),
            DecoderInner::ToolChoice(tc) => tc.is_in_thinking(),
        }
    }

    /// Returns `true` if `allowed_mask_with_id()` will need to compute or look up a mask.
    #[inline]
    pub fn needs_mask_rebuild(&self) -> bool {
        !self.is_unconstrained() && !self.is_in_thinking() && self.mask_dirty
    }

    #[inline]
    #[allow(dead_code)]
    pub fn mask_words(&self) -> usize {
        self.vocab.mask_words
    }

    fn resolve_json_mask(
        vocab: &VocabGrammarIndex,
        grammar: &CompiledGrammar,
        lru: &mut MaskLruCache,
        states: &[JsonPdaState],
        allow_think_entry: bool,
    ) -> (u64, Arc<Vec<u32>>) {
        if let Some(hit) = lru.get_json(states, allow_think_entry) {
            return hit;
        }
        let mut buf = lru.take_recycled_buf(vocab.mask_words);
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

    fn resolve_tool_mask(
        vocab: &VocabGrammarIndex,
        spec: &ToolChoiceSpecCompiled,
        lru: &mut MaskLruCache,
        state: &ToolChoiceState,
    ) -> (u64, Arc<Vec<u32>>) {
        if let Some(hit) = lru.get_tool(state) {
            return hit;
        }
        let mut buf = lru.take_recycled_buf(vocab.mask_words);
        spec.compute_mask_for_state(state, vocab, &mut buf);
        ensure_safety_nonempty_mask(vocab, &mut buf);
        lru.insert(MaskCacheKey::Tool(state.clone()), buf)
    }

    /// Returns `(allowed_mask_slice, monotonic_mask_id)` where `mask_id != 0` uniquely identifies
    /// the bitmask contents (allowing `engine.c` to skip redundant 31 KB H2D copies!).
    pub fn allowed_mask_with_id(&mut self) -> Option<(&[u32], u64)> {
        if self.is_unconstrained() {
            return None;
        }
        if self.is_in_thinking() {
            return Some((&self.vocab.mask_thinking, MASK_ID_THINKING));
        }

        if self.mask_dirty || self.cur_mask.is_none() {
            let (mid, arc) = match &self.inner {
                DecoderInner::Json { grammar, outer } => match outer {
                    JsonOuterState::Active {
                        states,
                        allow_think_entry,
                    } => Self::resolve_json_mask(
                        &self.vocab,
                        grammar,
                        &mut self.lru,
                        states,
                        *allow_think_entry,
                    ),
                    JsonOuterState::Thinking => {
                        return Some((&self.vocab.mask_thinking, MASK_ID_THINKING));
                    }
                    JsonOuterState::Finished => return None,
                },
                DecoderInner::ToolChoice(tc) => {
                    Self::resolve_tool_mask(&self.vocab, &tc.spec, &mut self.lru, &tc.state)
                }
            };
            self.cur_mask_id = mid;
            self.cur_mask = Some(arc);
            self.mask_dirty = false;
        }
        self.cur_mask
            .as_deref()
            .map(|v| (v.as_slice(), self.cur_mask_id))
    }

    /// Returns the allowed-token bitmask (`len == vocab_size.div_ceil(32)`, bit `t == 1` allowed),
    /// or `None` if `self.is_unconstrained()`.
    /// Inside `<think>`, returns a zero-copy reference to the precomputed static thinking bitmask!
    pub fn allowed_mask(&mut self) -> Option<&[u32]> {
        self.allowed_mask_with_id().map(|(m, _)| m)
    }

    /// Non-mutating speculative mask generator for `qw_spec_step_masked` (runs overlapped behind GPU `verify_graph[B]`!):
    /// Populates `out_masks[0..=drafts.len()]` and `out_mask_ids[0..=drafts.len()]` for verifying
    /// `drafts[0..n_draft]` without mutating committed grammar state. All returned pointers remain
    /// valid in `self.spec_mask_hold` (or `self.vocab.mask_thinking`) until the next call.
    pub fn fill_spec_masks(
        &mut self,
        drafts: &[i32],
        out_masks: &mut [*const u32],
        out_mask_ids: &mut [u64],
    ) {
        let n_draft = drafts.len();
        debug_assert!(out_masks.len() > n_draft && out_mask_ids.len() > n_draft);
        self.spec_mask_hold.clear();
        for i in 0..=n_draft {
            out_masks[i] = std::ptr::null();
            out_mask_ids[i] = 0;
        }
        if self.is_unconstrained() {
            return;
        }

        // Row 0: current committed state's mask (populates cur_mask / LRU if dirty).
        let (row0_ptr, row0_id, row0_arc_opt) = if self.is_in_thinking() {
            (self.vocab.mask_thinking.as_ptr(), MASK_ID_THINKING, None)
        } else {
            let _ = self.allowed_mask_with_id();
            match self.cur_mask.as_ref() {
                Some(arc) => (arc.as_ptr(), self.cur_mask_id, Some(arc.clone())),
                None => return,
            }
        };
        if let Some(a) = row0_arc_opt {
            self.spec_mask_hold.push(a);
        }
        out_masks[0] = row0_ptr;
        out_mask_ids[0] = row0_id;
        if n_draft == 0 {
            return;
        }

        let vocab = self.vocab.clone();
        match &self.inner {
            DecoderInner::Json { grammar, outer } => {
                let mut sim = outer.clone();
                let mut prev_ptr = row0_ptr;
                let mut prev_id = row0_id;
                for (j, &dtok) in drafts.iter().enumerate() {
                    // Check if dtok is allowed by row j's mask; if not, row j rejects with prob 1!
                    let prev_slice = unsafe { std::slice::from_raw_parts(prev_ptr, vocab.mask_words) };
                    if !get_bit(prev_slice, dtok) || vocab.specials.is_eos(dtok) {
                        break;
                    }
                    let changed = step_json_outer_token(&vocab, grammar, &mut sim, dtok);
                    match &sim {
                        JsonOuterState::Finished => break,
                        JsonOuterState::Thinking => {
                            prev_ptr = vocab.mask_thinking.as_ptr();
                            prev_id = MASK_ID_THINKING;
                            out_masks[j + 1] = prev_ptr;
                            out_mask_ids[j + 1] = prev_id;
                        }
                        JsonOuterState::Active {
                            states,
                            allow_think_entry,
                        } => {
                            if !changed {
                                out_masks[j + 1] = prev_ptr;
                                out_mask_ids[j + 1] = prev_id;
                            } else {
                                let (mid, arc) = Self::resolve_json_mask(
                                    &vocab,
                                    grammar,
                                    &mut self.lru,
                                    states,
                                    *allow_think_entry,
                                );
                                prev_ptr = arc.as_ptr();
                                prev_id = mid;
                                self.spec_mask_hold.push(arc);
                                out_masks[j + 1] = prev_ptr;
                                out_mask_ids[j + 1] = prev_id;
                            }
                        }
                    }
                }
            }
            DecoderInner::ToolChoice(tc) => {
                let mut sim = tc.state.clone();
                let mut prev_ptr = row0_ptr;
                let mut prev_id = row0_id;
                for (j, &dtok) in drafts.iter().enumerate() {
                    let prev_slice = unsafe { std::slice::from_raw_parts(prev_ptr, vocab.mask_words) };
                    if !get_bit(prev_slice, dtok) || vocab.specials.is_eos(dtok) {
                        break;
                    }
                    let changed = tc.spec.advance_state_token(&mut sim, &vocab, dtok);
                    match &sim {
                        ToolChoiceState::Released => break,
                        ToolChoiceState::Thinking => {
                            prev_ptr = vocab.mask_thinking.as_ptr();
                            prev_id = MASK_ID_THINKING;
                            out_masks[j + 1] = prev_ptr;
                            out_mask_ids[j + 1] = prev_id;
                        }
                        _ => {
                            if !changed {
                                out_masks[j + 1] = prev_ptr;
                                out_mask_ids[j + 1] = prev_id;
                            } else {
                                let (mid, arc) = Self::resolve_tool_mask(
                                    &vocab,
                                    &tc.spec,
                                    &mut self.lru,
                                    &sim,
                                );
                                prev_ptr = arc.as_ptr();
                                prev_id = mid;
                                self.spec_mask_hold.push(arc);
                                out_masks[j + 1] = prev_ptr;
                                out_mask_ids[j + 1] = prev_id;
                            }
                        }
                    }
                }
            }
        }
    }

    /// Returns `true` if `tok_id` is currently allowed (useful e.g. for thinking-budget `</think>\n` injection).
    #[allow(dead_code)]
    pub fn allows_token(&mut self, tok_id: i32) -> bool {
        match self.allowed_mask() {
            None => true,
            Some(mask) => get_bit(mask, tok_id),
        }
    }

    /// Advances the constraint state by one committed token ID (`tok_id`).
    /// Keeps the current cached mask and `mask_id` intact whenever the PDA state is unchanged!
    pub fn advance_token(&mut self, tok_id: i32) {
        let changed = match &mut self.inner {
            DecoderInner::ToolChoice(tc) => tc.advance_token(&self.vocab, tok_id),
            DecoderInner::Json { grammar, outer } => {
                step_json_outer_token(&self.vocab, grammar, outer, tok_id)
            }
        };
        if changed {
            self.mask_dirty = true;
            self.cur_mask = None;
            self.cur_mask_id = 0;
        }
    }
}

// ============================================================================
// Comprehensive Unit Tests & Sub-Millisecond Performance Benchmark Assert
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::path::Path;
    use std::time::Instant;

    struct SyntheticVocab {
        tokens: Vec<Vec<u8>>,
        specials: SpecialTokenIds,
        index: Arc<VocabGrammarIndex>,
    }

    impl SyntheticVocab {
        fn new(extra_multi: &[&[u8]]) -> Self {
            let mut tokens: Vec<Vec<u8>> = Vec::new();
            // All 256 single-byte base tokens (0..256)
            for b in 0u8..=255 {
                tokens.push(vec![b]);
            }
            // Common multi-byte JSON / XML / prose tokens
            let defaults: &[&[u8]] = &[
                b"{\"",
                b"\":",
                b"\": ",
                b"\":\"",
                b"\": \"",
                b"\",\"",
                b"\", \"",
                b"\"}",
                b"\"}\n",
                b"\"]",
                b"true",
                b"false",
                b"null",
                b"true,",
                b"false}",
                b"null]",
                b"  ",
                b"\n\n",
                b"hello",
                b"world",
                b"hello\",",
                b"\\n",
                b"\\\"",
                b"\\u0041",
                b"\"name\":\"Alice\",",
                b"\"age\":30}",
                b"\n<function=",
                b"<function=",
                b">\n",
                b">\n<parameter=",
                b"read_file",
                b"edit",
                b"bash",
                b"\" ",
                b"42,",
                b"3.14]",
                "🚀".as_bytes(),
                "你好".as_bytes(),
            ];
            for &s in defaults {
                tokens.push(s.to_vec());
            }
            for &s in extra_multi {
                tokens.push(s.to_vec());
            }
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
            let index = Arc::new(VocabGrammarIndex::from_token_fn(
                tokens.len(),
                specials,
                |tid| tokens[tid].as_slice(),
            ));
            Self {
                tokens,
                specials,
                index,
            }
        }

        fn find(&self, bytes: &[u8]) -> i32 {
            self.tokens
                .iter()
                .position(|t| t.as_slice() == bytes)
                .unwrap_or_else(|| panic!("token not found: {:?}", String::from_utf8_lossy(bytes)))
                as i32
        }

        /// Feeds exact bytes token-by-token (using 1-byte tokens), asserting every byte is allowed!
        fn feed_bytes_assert_allowed(&self, dec: &mut ConstrainedDecoder, bytes: &[u8]) {
            for (i, &b) in bytes.iter().enumerate() {
                let tid = b as i32;
                assert!(
                    dec.allows_token(tid),
                    "expected byte {:?} (0x{:02x}) at offset {i} of {:?} to be allowed",
                    b as char,
                    b,
                    String::from_utf8_lossy(bytes)
                );
                dec.advance_token(tid);
            }
        }
    }

    #[test]
    fn test_mode_a_json_object_and_thinking() {
        let sv = SyntheticVocab::new(&[]);
        // Thinking enabled (`in_thinking = true`)
        let mut dec = ConstrainedDecoder::new(
            sv.index.clone(),
            ConstraintMode::JsonObject,
            true,
            true,
        )
        .unwrap();

        // During `<think>`, normal text and `</think>` are allowed, EOS is forbidden!
        assert!(dec.allows_token(sv.find(b"hello")));
        assert!(dec.allows_token(sv.specials.think_end_id));
        assert!(!dec.allows_token(sv.specials.eos_ids[1]));
        assert!(!dec.allows_token(sv.specials.tool_call_open_id));

        dec.advance_token(sv.find(b"hello"));
        dec.advance_token(sv.specials.think_end_id);

        // Immediately after `</think>`, leading `\n\n` and `{` allowed; plain text & `[` & EOS forbidden!
        assert!(dec.allows_token(sv.find(b"\n\n")));
        assert!(dec.allows_token(b'{' as i32));
        assert!(dec.allows_token(sv.find(b"{\"")));
        assert!(!dec.allows_token(b'[' as i32));
        assert!(!dec.allows_token(sv.find(b"hello")));
        assert!(!dec.allows_token(sv.specials.eos_ids[1]));

        dec.advance_token(sv.find(b"\n\n"));
        // Stream complex nested JSON object using multi-byte & single-byte tokens + UTF-8 emoji!
        let json_sample = b"{\"a\":123,\"b\":-4.5e+2,\"c\":[true,false,null,{\"k\":\"hi\\n\\\"q\\\"\\u0041 \xF0\x9F\x9A\x80\"}]}";
        sv.feed_bytes_assert_allowed(&mut dec, json_sample);

        // After closing `}`, ONLY EOS is allowed — zero trailing whitespace so model stops immediately!
        assert!(dec.allows_token(sv.specials.eos_ids[1]));
        assert!(dec.allows_token(sv.specials.eos_ids[0]));
        assert!(!dec.allows_token(b'\n' as i32));
        assert!(!dec.allows_token(b' ' as i32));
        assert!(!dec.allows_token(sv.find(b"\n\n")));
        assert!(!dec.allows_token(sv.find(b"  ")));
        assert!(!dec.allows_token(b'{' as i32));
        assert!(!dec.allows_token(b',' as i32));
        assert!(!dec.allows_token(sv.find(b"hello")));
        let complete_popcount: u32 = dec.allowed_mask().unwrap().iter().map(|w| w.count_ones()).sum();
        assert_eq!(complete_popcount, 2, "Complete state must allow ONLY the 2 EOS tokens");

        // Verify bounded leading whitespace before `{`: cannot loop on whitespace before root JSON!
        let mut dec_ws = ConstrainedDecoder::new(
            sv.index.clone(),
            ConstraintMode::JsonObject,
            false,
            false,
        )
        .unwrap();
        assert!(dec_ws.allows_token(sv.find(b"\n\n")));
        dec_ws.advance_token(sv.find(b"\n\n"));
        assert!(dec_ws.allows_token(sv.find(b"  ")));
        dec_ws.advance_token(sv.find(b"  "));
        // 4 leading ws bytes consumed -> further whitespace FORBIDDEN, `{` required!
        assert!(!dec_ws.allows_token(b'\n' as i32));
        assert!(!dec_ws.allows_token(b' ' as i32));
        assert!(dec_ws.allows_token(b'{' as i32));
        assert!(dec_ws.allows_token(sv.find(b"{\"")));

        // Verify JSON is 100% valid
        let parsed: Value = serde_json::from_slice(json_sample).unwrap();
        assert!(parsed.is_object());
    }

    #[test]
    fn test_mode_a_rejects_invalid_json_escapes_and_controls_and_utf8() {
        let sv = SyntheticVocab::new(&[]);
        let mut dec = ConstrainedDecoder::new(
            sv.index.clone(),
            ConstraintMode::JsonObject,
            false,
            false,
        )
        .unwrap();

        sv.feed_bytes_assert_allowed(&mut dec, b"{\"s\":\"");
        // Inside string: unescaped control chars (< 0x20) forbidden; valid UTF-8 allowed; stray 0x80/0xFF forbidden!
        assert!(!dec.allows_token(b'\n' as i32));
        assert!(!dec.allows_token(b'\t' as i32));
        assert!(!dec.allows_token(0x00));
        assert!(!dec.allows_token(0x80));
        assert!(!dec.allows_token(0xFF));
        assert!(dec.allows_token(sv.find(b"\\n")));
        assert!(dec.allows_token(sv.find(b"\\\"")));
        assert!(dec.allows_token(sv.find(b"\\u0041")));
        assert!(dec.allows_token(sv.find("🚀".as_bytes())));
        assert!(dec.allows_token(sv.find(b"\"}")));

        // Split 4-byte emoji across individual bytes
        let rocket = "🚀".as_bytes();
        dec.advance_token(rocket[0] as i32); // F0
        assert!(!dec.allows_token(b'"' as i32)); // Cannot close string mid-UTF8!
        assert!(!dec.allows_token(b'a' as i32));
        assert!(!dec.allows_token(0x80)); // F0 requires 0x90..=0xBF!
        assert!(dec.allows_token(rocket[1] as i32)); // 9F
        dec.advance_token(rocket[1] as i32);
        dec.advance_token(rocket[2] as i32);
        dec.advance_token(rocket[3] as i32);

        // Invalid escape `\x` must be rejected after `\`
        dec.advance_token(b'\\' as i32);
        assert!(dec.allows_token(b'n' as i32));
        assert!(dec.allows_token(b'u' as i32));
        assert!(!dec.allows_token(b'x' as i32));
        assert!(!dec.allows_token(b'a' as i32));
        dec.advance_token(b'u' as i32);
        assert!(dec.allows_token(b'0' as i32));
        assert!(dec.allows_token(b'f' as i32));
        assert!(!dec.allows_token(b'g' as i32));
        sv.feed_bytes_assert_allowed(&mut dec, b"0041\"}");
        assert!(dec.allows_token(sv.specials.eos_ids[1]));
    }

    #[test]
    fn test_mode_b_nested_schema_required_additional_false_enum_const_anyof_refs() {
        let sv = SyntheticVocab::new(&[]);
        let schema = json!({
            "$defs": {
                "Tag": {
                    "type": "string",
                    "enum": ["bug", "feature", "chore"]
                },
                "Node": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "integer"},
                        "child": {
                            "anyOf": [
                                {"$ref": "#/$defs/Node"},
                                {"type": "null"}
                            ]
                        }
                    },
                    "required": ["id", "child"],
                    "additionalProperties": false
                }
            },
            "type": "object",
            "properties": {
                "status": {"const": "ok"},
                "tag": {"$ref": "#/$defs/Tag"},
                "scores": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "minItems": 1,
                    "maxItems": 3
                },
                "tree": {"$ref": "#/$defs/Node"},
                "note": {"type": ["string", "null"]}
            },
            "required": ["status", "tag", "scores", "tree"],
            "additionalProperties": false
        });

        let mut dec = ConstrainedDecoder::new(
            sv.index.clone(),
            ConstraintMode::JsonSchema(schema),
            false,
            false,
        )
        .unwrap();

        // Must start with `{`
        assert!(dec.allows_token(b'{' as i32));
        assert!(!dec.allows_token(b'[' as i32));
        dec.advance_token(b'{' as i32);

        // Cannot close `{}` because 4 required properties are missing!
        assert!(!dec.allows_token(b'}' as i32));
        assert!(dec.allows_token(b'"' as i32));
        dec.advance_token(b'"' as i32);

        // Only starting letters of listed properties (`s`, `t`, `n`) allowed; unlisted `x` forbidden!
        assert!(dec.allows_token(b's' as i32));
        assert!(dec.allows_token(b't' as i32));
        assert!(dec.allows_token(b'n' as i32));
        assert!(!dec.allows_token(b'x' as i32));

        // Emit `"status":"ok"` (const)
        sv.feed_bytes_assert_allowed(&mut dec, b"status\":");
        assert!(dec.allows_token(b'"' as i32));
        dec.advance_token(b'"' as i32);
        assert!(dec.allows_token(b'o' as i32));
        assert!(!dec.allows_token(b'e' as i32)); // Only "ok" allowed!
        sv.feed_bytes_assert_allowed(&mut dec, b"ok\"");

        // Still missing required fields -> `}` forbidden, `,` required!
        assert!(!dec.allows_token(b'}' as i32));
        assert!(dec.allows_token(b',' as i32));
        dec.advance_token(b',' as i32);

        // `"status"` already seen -> cannot emit `"status"` again, only `"scores"` starts with `s`!
        dec.advance_token(b'"' as i32);
        dec.advance_token(b's' as i32);
        assert!(dec.allows_token(b'c' as i32));
        assert!(!dec.allows_token(b't' as i32)); // duplicate `"status"` prevented!

        // `scores`: array with minItems=1, maxItems=3, items=integer
        sv.feed_bytes_assert_allowed(&mut dec, b"cores\":[");
        assert!(!dec.allows_token(b']' as i32)); // minItems=1!
        assert!(!dec.allows_token(b'"' as i32)); // items=integer!
        sv.feed_bytes_assert_allowed(&mut dec, b"10,-20,0");
        assert!(!dec.allows_token(b'.' as i32)); // integer, not float!
        assert!(!dec.allows_token(b',' as i32)); // maxItems=3 reached!
        assert!(dec.allows_token(b']' as i32));
        dec.advance_token(b']' as i32);

        // `tag`: enum ["bug", "feature", "chore"]
        sv.feed_bytes_assert_allowed(&mut dec, b",\"tag\":\"");
        assert!(dec.allows_token(b'b' as i32));
        assert!(dec.allows_token(b'f' as i32));
        assert!(dec.allows_token(b'c' as i32));
        assert!(!dec.allows_token(b'z' as i32));
        sv.feed_bytes_assert_allowed(&mut dec, b"feature\"");

        // `tree`: recursive `$ref` Node with `anyOf: [Node, null]`
        sv.feed_bytes_assert_allowed(&mut dec, b",\"tree\":{\"id\":1,\"child\":{\"id\":2,\"child\":null}}");

        // Now all 4 required fields are present! Both `}` and `,` (for optional `note`) are allowed!
        assert!(dec.allows_token(b'}' as i32));
        assert!(dec.allows_token(b',' as i32));

        // Emit optional `note` with type `["string", "null"]`
        sv.feed_bytes_assert_allowed(&mut dec, b",\"note\":null");

        // All 5 properties emitted and `additionalProperties: false` -> `,` FORBIDDEN, ONLY `}` allowed!
        assert!(!dec.allows_token(b',' as i32));
        assert!(dec.allows_token(b'}' as i32));
        dec.advance_token(b'}' as i32);

        assert!(dec.allows_token(sv.specials.eos_ids[1]));
    }

    #[test]
    fn test_mode_b_discriminated_oneof_and_allof_refs() {
        let sv = SyntheticVocab::new(&[]);
        let schema = json!({
            "$defs": {
                "Base": {
                    "type": "object",
                    "properties": {"version": {"const": 1}},
                    "required": ["version"]
                }
            },
            "oneOf": [
                {
                    "type": "object",
                    "properties": {
                        "kind": {"const": "circle"},
                        "radius": {"type": "number"}
                    },
                    "required": ["kind", "radius"],
                    "additionalProperties": false
                },
                {
                    "allOf": [
                        {"$ref": "#/$defs/Base"},
                        {
                            "type": "object",
                            "properties": {
                                "kind": {"const": "rect"},
                                "width": {"type": "integer"}
                            },
                            "required": ["kind", "width"],
                            "additionalProperties": false
                        }
                    ]
                }
            ]
        });

        // Branch 1: circle
        let mut d1 = ConstrainedDecoder::new(
            sv.index.clone(),
            ConstraintMode::JsonSchema(schema.clone()),
            false,
            false,
        )
        .unwrap();
        sv.feed_bytes_assert_allowed(&mut d1, b"{\"kind\":\"circle\",");
        // Now ONLY `radius` is valid (`width` and `version` must be rejected!)
        d1.advance_token(b'"' as i32);
        assert!(d1.allows_token(b'r' as i32));
        assert!(!d1.allows_token(b'w' as i32));
        assert!(!d1.allows_token(b'v' as i32));
        sv.feed_bytes_assert_allowed(&mut d1, b"radius\":3.5}");
        assert!(d1.allows_token(sv.specials.eos_ids[1]));

        // Branch 2: rect (with allOf merged `version: 1`!)
        let mut d2 = ConstrainedDecoder::new(
            sv.index.clone(),
            ConstraintMode::JsonSchema(schema),
            false,
            false,
        )
        .unwrap();
        sv.feed_bytes_assert_allowed(&mut d2, b"{\"kind\":\"rect\",\"width\":10");
        // Missing `version` from `allOf` -> cannot close `}` yet!
        assert!(!d2.allows_token(b'}' as i32));
        sv.feed_bytes_assert_allowed(&mut d2, b",\"version\":1}");
        assert!(d2.allows_token(sv.specials.eos_ids[1]));
    }

    #[test]
    fn test_mode_b_additional_properties_schema_and_numeric_enum_prefix() {
        let sv = SyntheticVocab::new(&[]);
        let schema = json!({
            "type": "object",
            "properties": {
                "code": {"enum": [1, 10, 100]}
            },
            "required": ["code"],
            "additionalProperties": {"type": "boolean"}
        });
        let mut dec = ConstrainedDecoder::new(
            sv.index.clone(),
            ConstraintMode::JsonSchema(schema),
            false,
            false,
        )
        .unwrap();

        // Emit an extra unlisted property first (must be boolean!)
        sv.feed_bytes_assert_allowed(&mut dec, b"{\"extra\":");
        assert!(dec.allows_token(sv.find(b"true")));
        assert!(dec.allows_token(sv.find(b"false")));
        assert!(!dec.allows_token(b'1' as i32)); // additionalProperties requires boolean!
        dec.advance_token(sv.find(b"true"));

        // Still cannot close because required `code` is missing!
        assert!(!dec.allows_token(b'}' as i32));
        sv.feed_bytes_assert_allowed(&mut dec, b",\"code\":1");
        // Both `0` (for `10`) and `}` (for `1`) are allowed!
        assert!(dec.allows_token(b'0' as i32));
        assert!(dec.allows_token(b'}' as i32));
        dec.advance_token(b'}' as i32);
        assert!(dec.allows_token(sv.specials.eos_ids[1]));
    }

    #[test]
    fn test_mode_c_tool_choice_required_and_forced_with_and_without_thinking() {
        let sv = SyntheticVocab::new(&[]);
        let tools = vec![
            json!({"type": "function", "function": {"name": "read_file"}}),
            json!({"type": "function", "function": {"name": "edit"}}),
        ];

        // 1. tool_choice: "required" WITH thinking (`in_thinking = true`)
        let mut dec = ConstrainedDecoder::from_request(
            sv.index.clone(),
            None,
            Some(&json!("required")),
            Some(&tools),
            true,
            true,
        )
        .unwrap()
        .unwrap();

        assert!(!dec.is_unconstrained());
        assert!(dec.allows_token(sv.find(b"hello")));
        assert!(dec.allows_token(sv.specials.think_end_id));
        assert!(!dec.allows_token(sv.specials.eos_ids[1]));
        dec.advance_token(sv.find(b"hello"));
        dec.advance_token(sv.specials.think_end_id);

        // After `</think>`: allows `\n` / `\n\n` and `<tool_call>`, forbids prose and EOS!
        assert!(dec.allows_token(sv.find(b"\n\n")));
        assert!(dec.allows_token(sv.specials.tool_call_open_id));
        assert!(!dec.allows_token(sv.find(b"hello")));
        assert!(!dec.allows_token(sv.specials.eos_ids[1]));

        dec.advance_token(sv.find(b"\n\n"));
        // After 2 newlines, only `<tool_call>` (or spaces up to 4 bytes, NOT a 3rd newline)!
        assert!(!dec.allows_token(b'\n' as i32));
        assert!(dec.allows_token(sv.specials.tool_call_open_id));
        dec.advance_token(sv.specials.tool_call_open_id);

        // Inside `<tool_call>`: must match `\n<function=(read_file|edit)>\n`!
        assert!(dec.allows_token(sv.find(b"\n<function=")));
        assert!(!dec.allows_token(sv.find(b"hello")));
        dec.advance_token(sv.find(b"\n<function="));

        // Only `read_file` or `edit` allowed, NOT `bash`!
        assert!(dec.allows_token(sv.find(b"read_file")));
        assert!(dec.allows_token(sv.find(b"edit")));
        assert!(!dec.allows_token(sv.find(b"bash")));
        dec.advance_token(sv.find(b"edit"));

        // Merged token `">\n<parameter="` must be allowed AND immediately release constraint!
        assert!(dec.allows_token(sv.find(b">\n<parameter=")));
        dec.advance_token(sv.find(b">\n<parameter="));
        assert!(dec.is_unconstrained());
        assert!(dec.allowed_mask().is_none());

        // 2. Forced named tool WITHOUT thinking (`in_thinking = false, allow_thinking = false`)
        let forced = json!({"type": "function", "function": {"name": "read_file"}});
        let mut dec2 = ConstrainedDecoder::from_request(
            sv.index.clone(),
            None,
            Some(&forced),
            Some(&tools),
            false,
            false,
        )
        .unwrap()
        .unwrap();

        assert!(!dec2.allows_token(sv.specials.think_start_id));
        assert!(!dec2.allows_token(sv.find(b"hello")));
        assert!(dec2.allows_token(sv.specials.tool_call_open_id));
        dec2.advance_token(sv.specials.tool_call_open_id);
        dec2.advance_token(sv.find(b"\n<function="));
        assert!(dec2.allows_token(sv.find(b"read_file")));
        assert!(!dec2.allows_token(sv.find(b"edit"))); // Forced to read_file ONLY!
        dec2.advance_token(sv.find(b"read_file"));
        dec2.advance_token(sv.find(b">\n"));
        assert!(dec2.is_unconstrained());

        // 3. Unconstrained requests return Ok(None)
        assert!(ConstrainedDecoder::from_request(
            sv.index.clone(),
            Some(&json!({"type": "text"})),
            Some(&json!("auto")),
            Some(&tools),
            false,
            false,
        )
        .unwrap()
        .is_none());
    }

    fn find_qwen4_tokenizer_dir() -> Option<String> {
        let candidates = [
            "/home/user/Qwen-C/weights",
            "../weights",
            "weights",
            "/home/user/models/Qwen4-35B",
        ];
        for dir in candidates {
            let p = Path::new(dir);
            if p.join("tiktoken.model").is_file() && p.join("tokenizer_config.json").is_file() {
                return Some(dir.to_string());
            }
        }
        None
    }

    fn brute_force_json_mask(
        vocab: &VocabGrammarIndex,
        grammar: &CompiledGrammar,
        states: &[JsonPdaState],
        allow_think_entry: bool,
    ) -> Vec<u32> {
        let mut mask = vec![0u32; vocab.mask_words];
        if allow_think_entry && vocab.specials.think_start_id >= 0 {
            set_bit(&mut mask, vocab.specials.think_start_id as u32);
        }
        for st in states {
            if st.can_accept_eos(grammar) {
                for &eid in &vocab.specials.eos_ids {
                    if eid >= 0 {
                        set_bit(&mut mask, eid as u32);
                    }
                }
            }
        }
        for tid in 0..vocab.specials.base_vocab_end {
            let bytes = vocab.token_bytes(tid as i32);
            if bytes.is_empty() {
                continue;
            }
            for st in states {
                if !matches!(st.step_bytes(grammar, bytes), StepOut::Dead) {
                    set_bit(&mut mask, tid as u32);
                    break;
                }
            }
        }
        mask
    }

    #[test]
    fn test_real_qwen4_vocab_correctness_oracle_and_sub_ms_perf() {
        let Some(model_dir) = find_qwen4_tokenizer_dir() else {
            panic!("Qwen4 tiktoken.model not found in expected directories");
        };
        let tok = Qwen4Tokenizer::load(&model_dir).expect("load Qwen4Tokenizer");
        let t_build = Instant::now();
        let vocab = Arc::new(VocabGrammarIndex::build(&tok));
        let build_ms = t_build.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(vocab.vocab_size(), 248_320);
        assert_eq!(vocab.mask_words(), 248_320 / 32);

        // 1. Differential oracle verification: compare fast bitmask vs 248,320-token brute-force oracle
        //    at EVERY single step across diverse JSON Schema states (object, string, escapes, emoji UTF-8,
        //    integer, number, enum, array, bool, null, additionalProperties, Complete)!
        let schema = json!({
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "count": {"type": "integer"},
                "tags": {"type": "array", "items": {"enum": ["fast", "exact", "rust"]}},
                "meta": {
                    "type": "object",
                    "properties": {
                        "ok": {"type": "boolean"},
                        "score": {"type": "number"},
                        "opt": {"anyOf": [{"type": "string"}, {"type": "null"}]}
                    },
                    "required": ["ok", "score"],
                    "additionalProperties": false
                }
            },
            "required": ["title", "count", "tags", "meta"],
            "additionalProperties": false
        });

        let sample_json = r#"{"title":"Hello \"Qwen4\"\n\u0041 🚀","count":42,"tags":["fast","rust"],"meta":{"ok":true,"score":99.5,"opt":null}}"#;
        let mut token_ids = Vec::new();
        tok.tokenize_segment(sample_json, false, &mut token_ids)
            .unwrap();

        let mut dec = ConstrainedDecoder::new(
            vocab.clone(),
            ConstraintMode::JsonSchema(schema.clone()),
            true,
            true,
        )
        .unwrap();

        // Thinking phase: 0 ns static mask
        let t_think = Instant::now();
        let m_think = dec.allowed_mask().unwrap();
        let think_us = t_think.elapsed().as_secs_f64() * 1e6;
        assert!(get_bit(m_think, THINK_END_ID));
        assert!(!get_bit(m_think, EOS_IDS[1]));
        dec.advance_token(THINK_END_ID);

        // Measure per-token bitmask latency AND verify bit-exact parity with brute-force oracle!
        let mut total_mask_ns = 0u128;
        let mut max_mask_ns = 0u128;
        for (i, &tid) in token_ids.iter().enumerate() {
            let t0 = Instant::now();
            let fast_mask = dec.allowed_mask().expect("constrained mask").to_vec();
            let dt = t0.elapsed().as_nanos();
            total_mask_ns += dt;
            if dt > max_mask_ns {
                max_mask_ns = dt;
            }
            assert_eq!(fast_mask.len(), 7760);
            assert!(
                get_bit(&fast_mask, tid),
                "real Qwen4 token #{i} (id={tid}, bytes={:?}) was unexpectedly masked out!",
                String::from_utf8_lossy(tok.decode_token_bytes(tid))
            );

            // Check exact 248,320-bit parity with brute-force oracle!
            if let DecoderInner::Json {
                ref grammar,
                outer: JsonOuterState::Active { ref states, allow_think_entry },
            } = dec.inner
            {
                let oracle = brute_force_json_mask(&vocab, grammar, states, allow_think_entry);
                if fast_mask != oracle {
                    // Find first disagreeing token for crisp diagnostics
                    for w in 0..fast_mask.len() {
                        let diff = fast_mask[w] ^ oracle[w];
                        if diff != 0 {
                            let bit = diff.trailing_zeros() as usize;
                            let bad_tid = (w * 32 + bit) as i32;
                            panic!(
                                "ORACLE MISMATCH at step #{i} (before tok={tid:?}) on vocab tid={bad_tid} bytes={:?}: fast={} oracle={} states={:?}",
                                String::from_utf8_lossy(tok.decode_token_bytes(bad_tid)),
                                get_bit(&fast_mask, bad_tid),
                                get_bit(&oracle, bad_tid),
                                states
                            );
                        }
                    }
                }
            }
            dec.advance_token(tid);
        }

        // Also check Complete state against brute-force oracle!
        let final_mask = dec.allowed_mask().unwrap().to_vec();
        assert!(get_bit(&final_mask, EOS_IDS[1]));
        if let DecoderInner::Json {
            ref grammar,
            outer: JsonOuterState::Active { ref states, allow_think_entry },
        } = dec.inner
        {
            let oracle = brute_force_json_mask(&vocab, grammar, states, allow_think_entry);
            assert_eq!(final_mask, oracle, "Complete state oracle mismatch");
        }

        // Also check OpenObjKey (properties + additionalProperties: true) & `\` escape & mid-UTF8 against oracle!
        let open_schema = json!({
            "type": "object",
            "properties": {"id": {"type": "integer"}},
            "required": ["id"],
            "additionalProperties": {"type": "string"}
        });
        let mut open_dec = ConstrainedDecoder::new(
            vocab.clone(),
            ConstraintMode::JsonSchema(open_schema),
            false,
            false,
        )
        .unwrap();
        let mut open_toks = Vec::new();
        tok.tokenize_segment(r#"{"ext":"val\"\\x\u0041","id":7}"#, false, &mut open_toks)
            .unwrap();
        for &tid in &open_toks {
            let fast_mask = open_dec.allowed_mask().unwrap().to_vec();
            if let DecoderInner::Json {
                ref grammar,
                outer: JsonOuterState::Active { ref states, allow_think_entry },
            } = open_dec.inner
            {
                let oracle = brute_force_json_mask(&vocab, grammar, states, allow_think_entry);
                assert_eq!(fast_mask, oracle, "OpenObjKey/escape oracle mismatch before tid={tid}");
            }
            open_dec.advance_token(tid);
        }

        let avg_ms = (total_mask_ns as f64) / (token_ids.len() as f64) / 1e6;
        let max_ms = (max_mask_ns as f64) / 1e6;
        eprintln!(
            "[grammar perf] vocab=248320 build={build_ms:.1}ms | think_mask={think_us:.2}us | {} JSON-schema tokens avg={avg_ms:.3}ms/tok max={max_ms:.3}ms",
            token_ids.len()
        );
        // Assert sub-millisecond average AND peak in release mode (and <5ms avg in unoptimized debug)!
        let avg_limit_ms = if cfg!(debug_assertions) { 5.0 } else { 0.5 };
        assert!(
            avg_ms < avg_limit_ms,
            "per-token bitmask generation too slow: avg={avg_ms:.3}ms/tok (limit {avg_limit_ms:.1}ms)"
        );
        if !cfg!(debug_assertions) {
            assert!(
                max_ms < 1.0,
                "peak per-token bitmask generation exceeded 1ms: max={max_ms:.3}ms"
            );
        }
    }

    #[test]
    fn test_real_qwen4_vocab_constrained_random_rollouts_100pct_valid() {
        let Some(model_dir) = find_qwen4_tokenizer_dir() else {
            panic!("Qwen4 tiktoken.model not found");
        };
        let tok = Qwen4Tokenizer::load(&model_dir).expect("load Qwen4Tokenizer");
        let vocab = shared_vocab_index(&tok);

        // Deterministic xorshift64 PRNG picking ONLY from tokens allowed by `ConstrainedDecoder`!
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let mut next_u64 = || -> u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let schema = json!({
            "type": "object",
            "properties": {
                "action": {"enum": ["read", "write", "delete"]},
                "count": {"type": "integer"},
                "ok": {"type": "boolean"},
                "nested": {
                    "type": "object",
                    "properties": {
                        "tag": {"const": "v1"},
                        "val": {"type": ["number", "null"]}
                    },
                    "required": ["tag", "val"],
                    "additionalProperties": false
                }
            },
            "required": ["action", "count", "ok", "nested"],
            "additionalProperties": false
        });

        // 1. Mode B (`json_schema`) constrained rollouts using real 248,320-token Qwen4 BPE tokens
        for trial in 0..8 {
            let mut dec = ConstrainedDecoder::new(
                vocab.clone(),
                ConstraintMode::JsonSchema(schema.clone()),
                false,
                false,
            )
            .unwrap();
            let mut out_bytes = Vec::new();
            let mut finished = false;
            for _step in 0..256 {
                let mask = dec.allowed_mask().unwrap();
                if get_bit(mask, EOS_IDS[1]) {
                    dec.advance_token(EOS_IDS[1]);
                    finished = true;
                    break;
                }
                let mut allowed: Vec<i32> = Vec::new();
                let mut short_allowed: Vec<i32> = Vec::new();
                for (w_idx, &word) in mask.iter().enumerate() {
                    let mut w = word;
                    while w != 0 {
                        let b = w.trailing_zeros() as usize;
                        let tid = (w_idx * 32 + b) as i32;
                        let tb = tok.decode_token_bytes(tid);
                        if !tb.is_empty() && tb.len() <= 3 && tb.is_ascii() {
                            short_allowed.push(tid);
                        }
                        if allowed.len() < 4096 {
                            allowed.push(tid);
                        }
                        w &= w - 1;
                    }
                }
                assert!(!allowed.is_empty(), "empty allowed mask on trial {trial}");
                let pool = if !short_allowed.is_empty() {
                    &short_allowed
                } else {
                    &allowed
                };
                let closing: Vec<i32> = pool
                    .iter()
                    .copied()
                    .filter(|&tid| {
                        let b = tok.decode_token_bytes(tid);
                        b.contains(&b'"') || b.contains(&b'}') || b.contains(&b',') || b.contains(&b':')
                    })
                    .collect();
                let chosen = if !closing.is_empty() && (next_u64() % 3 != 0) {
                    closing[(next_u64() as usize) % closing.len()]
                } else {
                    pool[(next_u64() as usize) % pool.len()]
                };
                out_bytes.extend_from_slice(tok.decode_token_bytes(chosen));
                dec.advance_token(chosen);
            }
            assert!(
                finished,
                "rollout trial {trial} did not reach valid JSON completion; partial={:?}",
                String::from_utf8_lossy(&out_bytes)
            );
            let parsed: Value = serde_json::from_slice(&out_bytes).unwrap_or_else(|e| {
                panic!(
                    "rollout trial {trial} produced invalid JSON ({e}): {:?}",
                    String::from_utf8_lossy(&out_bytes)
                )
            });
            let obj = parsed.as_object().unwrap();
            assert_eq!(obj.len(), 4);
            assert!(matches!(obj["action"].as_str(), Some("read" | "write" | "delete")));
            // RFC 8259 integer: may be i64/u64, or `-0` / >19-digit integer parsed by serde_json as exact integral f64
            let cnt = &obj["count"];
            assert!(
                cnt.is_i64() || cnt.is_u64() || cnt.as_f64().map_or(false, |f| f.is_finite() && f.fract() == 0.0),
                "count was not an integer: {cnt:?} in {:?}",
                String::from_utf8_lossy(&out_bytes)
            );
            assert!(obj["ok"].is_boolean());
            let nested = obj["nested"].as_object().unwrap();
            assert_eq!(nested.len(), 2);
            assert_eq!(nested["tag"], json!("v1"));
            assert!(nested["val"].is_number() || nested["val"].is_null());
        }

        // 2. Mode C (`tool_choice: "required"`) rollout on real Qwen4 248,320-token vocab with thinking!
        let tools = vec![
            json!({"type": "function", "function": {"name": "search_code"}}),
            json!({"type": "function", "function": {"name": "run_tests"}}),
        ];
        let mut tc_dec = ConstrainedDecoder::from_request(
            vocab.clone(),
            None,
            Some(&json!("required")),
            Some(&tools),
            true,
            true,
        )
        .unwrap()
        .unwrap();
        // Think for 2 tokens, then close `</think>`
        assert!(!tc_dec.allows_token(EOS_IDS[1]));
        tc_dec.advance_token(100);
        tc_dec.advance_token(THINK_END_ID);

        let mut tc_out = Vec::new();
        let mut saw_open = false;
        for _ in 0..64 {
            if tc_dec.is_unconstrained() {
                break;
            }
            let mask = tc_dec.allowed_mask().unwrap();
            if get_bit(mask, TOOL_CALL_OPEN_ID) {
                saw_open = true;
                tc_dec.advance_token(TOOL_CALL_OPEN_ID);
                continue;
            }
            let mut allowed = Vec::new();
            for (w_idx, &word) in mask.iter().enumerate() {
                let mut w = word;
                while w != 0 {
                    let b = w.trailing_zeros() as usize;
                    allowed.push((w_idx * 32 + b) as i32);
                    w &= w - 1;
                }
            }
            assert!(!allowed.is_empty());
            let chosen = allowed[(next_u64() as usize) % allowed.len()];
            tc_out.extend_from_slice(tok.decode_token_bytes(chosen));
            tc_dec.advance_token(chosen);
        }
        assert!(saw_open, "tool_choice=required never forced <tool_call>");
        assert!(tc_dec.is_unconstrained(), "tool_choice=required did not release after header");
        let hdr = String::from_utf8_lossy(&tc_out);
        assert!(
            hdr.contains("<function=search_code>") || hdr.contains("<function=run_tests>"),
            "unexpected forced tool header: {hdr:?}"
        );
    }

    #[test]
    fn test_lru_mask_id_stability_and_spec_masks_for_drafts() {
        let sv = SyntheticVocab::new(&[]);
        let schema = json!({
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": { "s": { "type": "string" } },
                        "required": ["s"],
                        "additionalProperties": false
                    }
                }
            },
            "required": ["items"],
            "additionalProperties": false
        });
        let mut dec = ConstrainedDecoder::new(
            sv.index.clone(),
            ConstraintMode::JsonSchema(schema),
            true,
            true,
        )
        .unwrap();

        // Inside <think>: static thinking mask ID stays constant across thinking tokens.
        assert!(dec.is_in_thinking());
        let (_, id_th0) = dec.allowed_mask_with_id().unwrap();
        assert_eq!(id_th0, MASK_ID_THINKING);
        dec.advance_token(sv.find(b"hello"));
        let (_, id_th1) = dec.allowed_mask_with_id().unwrap();
        assert_eq!(id_th1, MASK_ID_THINKING);
        dec.advance_token(sv.specials.think_end_id);
        assert!(!dec.is_in_thinking());

        // Enter first array element's string value: `"hello"` keeps exact same mask_id!
        sv.feed_bytes_assert_allowed(&mut dec, b"{\"items\":[{\"s\":\"");
        let (_, id_str0) = dec.allowed_mask_with_id().unwrap();
        assert!(id_str0 >= 2);
        dec.advance_token(sv.find(b"hello"));
        assert!(!dec.needs_mask_rebuild());
        let (_, id_str1) = dec.allowed_mask_with_id().unwrap();
        assert_eq!(id_str0, id_str1, "InString state must keep identical mask_id");

        // Test non-mutating fill_spec_masks with 2 drafts: valid string token + close+comma.
        let drafts = [sv.find(b"world"), sv.find(b"\"}")];
        let mut out_ptrs = [std::ptr::null(); 3];
        let mut out_ids = [0u64; 3];
        dec.fill_spec_masks(&drafts, &mut out_ptrs, &mut out_ids);
        assert!(!out_ptrs[0].is_null() && out_ids[0] == id_str0);
        assert_eq!(out_ids[1], id_str0, "after normal string draft, row 1 shares row 0 mask_id");
        assert!(!out_ptrs[2].is_null() && out_ids[2] != id_str0);
        // Verify committed state was NOT mutated by fill_spec_masks!
        assert_eq!(dec.allowed_mask_with_id().unwrap().1, id_str0);

        // Advance to second and third array elements: unbounded array count saturation must hit LRU!
        sv.feed_bytes_assert_allowed(&mut dec, b"\"},{\"s\":\"");
        let (_, id_elem2) = dec.allowed_mask_with_id().unwrap();
        sv.feed_bytes_assert_allowed(&mut dec, b"\"},{\"s\":\"");
        let (_, id_elem3) = dec.allowed_mask_with_id().unwrap();
        assert_eq!(id_elem2, id_elem3, "Unbounded array items must hit identical LRU mask_id");
        assert_eq!(id_str0, id_elem2, "Unbounded array with minItems=0 saturates at 0 -> hits elem 0 mask_id");
    }

    #[test]
    fn test_deep_nesting_beyond_inline_frame_stack() {
        let sv = SyntheticVocab::new(&[]);
        let mut dec = ConstrainedDecoder::new(
            sv.index.clone(),
            ConstraintMode::JsonObject,
            false,
            false,
        )
        .unwrap();
        // Nest 12 levels deep (> INLINE_FRAMES = 8) to exercise inline->heap spill and pop back!
        let mut s = String::new();
        for _ in 0..12 {
            s.push_str("{\"a\":");
        }
        s.push_str("1");
        for _ in 0..12 {
            s.push('}');
        }
        sv.feed_bytes_assert_allowed(&mut dec, s.as_bytes());
        assert!(dec.allows_token(sv.specials.eos_ids[1]));
    }

    #[test]
    fn test_json_schema_whitespace_loop_guard() {
        let sv = SyntheticVocab::new(&[]);
        let schema = json!({
            "type": "object",
            "properties": {
                "a": {"type": "integer"},
                "arr": {"type": "array", "items": {"type": "integer"}, "minItems": 1},
                "b": {"type": "string"}
            },
            "required": ["a", "arr", "b"],
            "additionalProperties": false
        });
        let mut dec = ConstrainedDecoder::new(
            sv.index.clone(),
            ConstraintMode::JsonSchema(schema.clone()),
            false,
            false,
        )
        .unwrap();

        // 1. ObjStart: up to MAX_CONSECUTIVE_WS_BYTES (8) ws bytes allowed, then ws MUST be masked OFF!
        sv.feed_bytes_assert_allowed(&mut dec, b"{\n       "); // 8 bytes ws
        assert!(!dec.allows_token(b' ' as i32));
        assert!(!dec.allows_token(b'\n' as i32));
        assert!(!dec.allows_token(b'\t' as i32));
        assert!(!dec.allows_token(sv.find(b"  ")));
        assert!(!dec.allows_token(sv.find(b"\n\n")));
        assert!(dec.allows_token(b'"' as i32)); // structural key start still allowed!

        // 2. Non-ws key resets ws_run = 0; ObjExpectColon allows up to 8 ws bytes, then forces `:`.
        sv.feed_bytes_assert_allowed(&mut dec, b"\"a\"        ");
        assert!(!dec.allows_token(b' ' as i32));
        assert!(!dec.allows_token(sv.find(b"  ")));
        assert!(dec.allows_token(b':' as i32));

        // 3. `:` resets ws_run = 0; ExpectValue allows up to 8 ws bytes, then forces integer start.
        sv.feed_bytes_assert_allowed(&mut dec, b":        ");
        assert!(!dec.allows_token(b' ' as i32));
        assert!(!dec.allows_token(b'\n' as i32));
        assert!(dec.allows_token(b'4' as i32));

        // 4. Number completes and resets ws_run = 0; ObjAfterValue caps ws at 8, forces `,` (`}` still forbidden).
        sv.feed_bytes_assert_allowed(&mut dec, b"42\n       ");
        assert!(!dec.allows_token(b' ' as i32));
        assert!(!dec.allows_token(b'\n' as i32));
        assert!(!dec.allows_token(b'}' as i32));
        assert!(dec.allows_token(b',' as i32));

        // 5. `,` resets ws_run = 0; ObjExpectKey caps ws at 8, forces `"`.
        sv.feed_bytes_assert_allowed(&mut dec, b",\n       ");
        assert!(!dec.allows_token(b' ' as i32));
        assert!(dec.allows_token(b'"' as i32));

        // 6. ArrStart and ArrAfterValue also enforce MAX_CONSECUTIVE_WS_BYTES.
        sv.feed_bytes_assert_allowed(&mut dec, b"\"arr\":[        ");
        assert!(!dec.allows_token(b' ' as i32));
        assert!(dec.allows_token(b'1' as i32));
        sv.feed_bytes_assert_allowed(&mut dec, b"1        ");
        assert!(!dec.allows_token(b' ' as i32));
        assert!(dec.allows_token(b']' as i32));
        assert!(dec.allows_token(b',' as i32));
        sv.feed_bytes_assert_allowed(&mut dec, b"],\"b\":\"");

        // 7. Inside a JSON string value, > 8 consecutive spaces MUST still be allowed!
        sv.feed_bytes_assert_allowed(&mut dec, b"            \"}");
        assert!(dec.allows_token(sv.specials.eos_ids[1]));

        // 8. Normal pretty-printed JSON with 6-space indentation (`\n      ` = 7 <= 8) passes cleanly!
        let mut pretty_dec = ConstrainedDecoder::new(
            sv.index.clone(),
            ConstraintMode::JsonSchema(schema),
            false,
            false,
        )
        .unwrap();
        let pretty = b"{\n  \"a\": 7,\n  \"arr\": [\n      1,\n      2\n  ],\n  \"b\": \"ok\"\n}";
        sv.feed_bytes_assert_allowed(&mut pretty_dec, pretty);
        assert!(pretty_dec.allows_token(sv.specials.eos_ids[1]));
        let parsed: Value = serde_json::from_slice(pretty).unwrap();
        assert_eq!(parsed["a"], json!(7));
    }

    #[test]
    fn test_mode_c_strict_tool_args_synthetic_edge_cases() {
        let sv = SyntheticVocab::new(&[
            b"<parameter=",
            b"</parameter>",
            b"\n</parameter>\n",
            b"</function>",
            b"</function>\n",
            b"\n</parameter>\n</function>\n",
            b"\n</parameter>\n<parameter=",
            b"deploy",
            b"ping",
        ]);

        // 1. Mixed tool list: `deploy` has strict schema; `ping` has NO parameters -> graceful fallback.
        let tools = vec![
            json!({
                "type": "function",
                "function": {
                    "name": "deploy",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "kind": {"type": "string", "enum": ["bug", "bugfix"]},
                            "ver": {"const": "v1"},
                            "count": {"type": "integer"},
                            "note": {"type": "string"}
                        },
                        "required": ["kind", "ver", "count"]
                    }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "ping"
                }
            }),
        ];

        // 1a. Selecting `ping` releases immediately after `<function=ping>\n`.
        let mut dec_ping = ConstrainedDecoder::from_request(
            sv.index.clone(),
            None,
            Some(&json!("required")),
            Some(&tools),
            false,
            false,
        )
        .unwrap()
        .unwrap();
        dec_ping.advance_token(sv.specials.tool_call_open_id);
        sv.feed_bytes_assert_allowed(&mut dec_ping, b"\n<function=ping>\n");
        assert!(dec_ping.is_unconstrained());

        // 1b. Selecting `deploy` enforces all strict parameter constraints + allow_multiple=true!
        let mut dec = ConstrainedDecoder::from_request(
            sv.index.clone(),
            None,
            Some(&json!("required")),
            Some(&tools),
            false,
            false,
        )
        .unwrap()
        .unwrap();
        dec.advance_token(sv.specials.tool_call_open_id);
        sv.feed_bytes_assert_allowed(&mut dec, b"\n<function=deploy>\n");
        assert!(!dec.is_unconstrained());

        // `</function>` forbidden while required params are missing!
        assert!(!dec.allows_token(sv.find(b"</function>")));
        assert!(dec.allows_token(sv.find(b"<parameter=")));
        dec.advance_token(sv.find(b"<parameter="));

        // Invalid param name `x` masked OFF; valid prefixes `k`, `v`, `c`, `n` allowed.
        assert!(!dec.allows_token(b'x' as i32));
        assert!(dec.allows_token(b'k' as i32));
        assert!(dec.allows_token(b'v' as i32));
        assert!(dec.allows_token(b'c' as i32));
        assert!(dec.allows_token(b'n' as i32));

        // Prefix-overlapping raw enum: `"bug"` allows both `'f'` (for `"bugfix"`) and `'\n'` (close `"bug"`).
        sv.feed_bytes_assert_allowed(&mut dec, b"kind>\nbug");
        assert!(dec.allows_token(b'f' as i32));
        assert!(dec.allows_token(b'\n' as i32));
        assert!(!dec.allows_token(b'x' as i32));
        sv.feed_bytes_assert_allowed(&mut dec, b"fix\n</parameter>\n");

        // Duplicate `kind` forbidden!
        dec.advance_token(sv.find(b"<parameter="));
        assert!(!dec.allows_token(b'k' as i32));
        sv.feed_bytes_assert_allowed(&mut dec, b"ver>\n");
        assert!(dec.allows_token(b'v' as i32));
        assert!(!dec.allows_token(b'"' as i32)); // raw unquoted const, NOT JSON quoted!
        sv.feed_bytes_assert_allowed(&mut dec, b"v1\n</parameter>\n");

        // Integer `count`: rejects float `.` and non-digits; merged `\n</parameter>\n</function>\n` IS allowed
        // because `count` is the final required parameter!
        sv.feed_bytes_assert_allowed(&mut dec, b"<parameter=count>\n");
        assert!(!dec.allows_token(b'"' as i32));
        assert!(!dec.allows_token(b'a' as i32));
        sv.feed_bytes_assert_allowed(&mut dec, b"42");
        assert!(!dec.allows_token(b'.' as i32));
        assert!(dec.allows_token(sv.find(b"\n</parameter>\n</function>\n")));
        assert!(dec.allows_token(sv.find(b"\n</parameter>\n<parameter=")));
        dec.advance_token(sv.find(b"\n</parameter>\n<parameter="));

        // Optional open string `note`: forbids `</function>`, `</tool_call>`, EOS; allows mid-line `</parameter>` & split emoji!
        sv.feed_bytes_assert_allowed(&mut dec, b"note>\n");
        assert!(!dec.allows_token(sv.find(b"</function>")));
        assert!(!dec.allows_token(sv.specials.tool_call_close_id));
        assert!(!dec.allows_token(sv.specials.eos_ids[1]));
        sv.feed_bytes_assert_allowed(&mut dec, b"inline </parameter> ok ");
        // Split 4-byte emoji byte-by-byte
        let rocket = "🚀".as_bytes();
        dec.advance_token(rocket[0] as i32);
        assert!(!dec.allows_token(b'\n' as i32)); // cannot break mid-UTF8!
        assert!(dec.allows_token(rocket[1] as i32));
        sv.feed_bytes_assert_allowed(&mut dec, &rocket[1..]);
        // Feeding `</function` is allowed until `>` (which MUST be forbidden!)
        sv.feed_bytes_assert_allowed(&mut dec, b"\n</function");
        assert!(!dec.allows_token(b'>' as i32));
        assert!(dec.allows_token(b'_' as i32));
        sv.feed_bytes_assert_allowed(&mut dec, b"_ok");
        // Merged close token finishes `note` + `</function>\n`!
        assert!(dec.allows_token(sv.find(b"\n</parameter>\n</function>\n")));
        dec.advance_token(sv.find(b"\n</parameter>\n</function>\n"));

        // After `</function>\n`: `</tool_call>` allowed, EOS still forbidden!
        assert!(dec.allows_token(sv.specials.tool_call_close_id));
        assert!(!dec.allows_token(sv.specials.eos_ids[1]));
        dec.advance_token(sv.specials.tool_call_close_id);

        // `allow_multiple == true`: BOTH EOS and `\n<tool_call>` allowed!
        assert!(dec.allows_token(sv.specials.eos_ids[1]));
        assert!(dec.allows_token(sv.specials.tool_call_open_id));
        assert!(dec.allows_token(b'\n' as i32));
        dec.advance_token(b'\n' as i32);
        dec.advance_token(sv.specials.tool_call_open_id);
        // Second constrained tool call works identically!
        sv.feed_bytes_assert_allowed(
            &mut dec,
            b"\n<function=deploy>\n<parameter=kind>\nbug\n</parameter>\n<parameter=ver>\nv1\n</parameter>\n<parameter=count>\n1\n</parameter>\n</function>\n",
        );
        dec.advance_token(sv.specials.tool_call_close_id);
        assert!(dec.allows_token(sv.specials.eos_ids[1]));

        // 2. Forced single tool (`allow_multiple == false`) + empty string parameter variants.
        let forced = json!({"type": "function", "function": {"name": "deploy"}});
        let mut dec_forced = ConstrainedDecoder::from_request(
            sv.index.clone(),
            None,
            Some(&forced),
            Some(&tools),
            false,
            false,
        )
        .unwrap()
        .unwrap();
        dec_forced.advance_token(sv.specials.tool_call_open_id);
        sv.feed_bytes_assert_allowed(
            &mut dec_forced,
            b"\n<function=deploy>\n<parameter=kind>\nbug\n</parameter>\n<parameter=ver>\nv1\n</parameter>\n<parameter=count>\n0\n</parameter>\n<parameter=note></parameter>\n</function>\n",
        );
        dec_forced.advance_token(sv.specials.tool_call_close_id);
        // `allow_multiple == false` -> ONLY EOS allowed, `<tool_call>` and `\n` forbidden!
        assert!(dec_forced.allows_token(sv.specials.eos_ids[1]));
        assert!(!dec_forced.allows_token(sv.specials.tool_call_open_id));
        assert!(!dec_forced.allows_token(b'\n' as i32));

        // 3. Zero-argument strict tool (`strict_args: true`, `properties: {}`) immediately forces `</function>`.
        let mut dec_zero = ConstrainedDecoder::new(
            sv.index.clone(),
            ConstraintMode::ToolChoiceStrict {
                tools: vec![ToolConstraintSpec {
                    name: "ping".to_string(),
                    parameters_schema: Some(json!({"type": "object", "properties": {}})),
                    strict_args: true,
                }],
                allow_multiple: false,
            },
            false,
            false,
        )
        .unwrap();
        dec_zero.advance_token(sv.specials.tool_call_open_id);
        sv.feed_bytes_assert_allowed(&mut dec_zero, b"\n<function=ping>\n");
        assert!(!dec_zero.allows_token(sv.find(b"<parameter=")));
        assert!(dec_zero.allows_token(sv.find(b"</function>\n")));
        dec_zero.advance_token(sv.find(b"</function>\n"));
        dec_zero.advance_token(sv.specials.tool_call_close_id);
        assert!(dec_zero.allows_token(sv.specials.eos_ids[1]));

        // 4. Explicit `additionalProperties: true` (`strict_args: false`) allows unlisted params
        //    while still preventing duplicate known params and enforcing required params.
        let mut dec_add = ConstrainedDecoder::new(
            sv.index.clone(),
            ConstraintMode::ToolChoiceStrict {
                tools: vec![ToolConstraintSpec {
                    name: "deploy".to_string(),
                    parameters_schema: Some(json!({
                        "type": "object",
                        "properties": {"count": {"type": "integer"}},
                        "required": ["count"],
                        "additionalProperties": true
                    })),
                    strict_args: false,
                }],
                allow_multiple: false,
            },
            false,
            false,
        )
        .unwrap();
        dec_add.advance_token(sv.specials.tool_call_open_id);
        sv.feed_bytes_assert_allowed(
            &mut dec_add,
            b"\n<function=deploy>\n<parameter=extra_flag>\nyes\n</parameter>\n",
        );
        // Required `count` still missing -> `</function>` forbidden!
        assert!(!dec_add.allows_token(sv.find(b"</function>")));
        sv.feed_bytes_assert_allowed(&mut dec_add, b"<parameter=count>\n5\n</parameter>\n");
        // Duplicate known `count` must be rejected at `>`!
        sv.feed_bytes_assert_allowed(&mut dec_add, b"<parameter=count");
        assert!(!dec_add.allows_token(b'>' as i32));
        // But `count2>` (distinct unknown key) IS allowed!
        sv.feed_bytes_assert_allowed(&mut dec_add, b"2>\nhello\n</parameter>\n</function>\n");
        dec_add.advance_token(sv.specials.tool_call_close_id);
        assert!(dec_add.allows_token(sv.specials.eos_ids[1]));
    }

    fn brute_force_tool_mask(
        vocab: &VocabGrammarIndex,
        spec: &ToolChoiceSpecCompiled,
        state: &ToolChoiceState,
    ) -> Vec<u32> {
        let mut mask = vec![0u32; vocab.mask_words];
        match state {
            ToolChoiceState::Thinking => {
                mask.copy_from_slice(&vocab.mask_thinking);
            }
            ToolChoiceState::Released => {
                mask.fill(u32::MAX);
            }
            ToolChoiceState::BeforeToolCall {
                ws_used,
                nl_used,
                allow_think_entry,
            } => {
                if vocab.specials.tool_call_open_id >= 0 {
                    set_bit(&mut mask, vocab.specials.tool_call_open_id as u32);
                }
                if *allow_think_entry && *ws_used == 0 && vocab.specials.think_start_id >= 0 {
                    set_bit(&mut mask, vocab.specials.think_start_id as u32);
                }
                for tid in 0..vocab.specials.base_vocab_end {
                    let bytes = vocab.token_bytes(tid as i32);
                    if bytes.is_empty() {
                        continue;
                    }
                    let mut w = *ws_used;
                    let mut nl = *nl_used;
                    let mut ok = true;
                    for &b in bytes {
                        if !is_json_ws(b) || w >= MAX_TOOL_LEADING_WS_BYTES {
                            ok = false;
                            break;
                        }
                        w += 1;
                        if b == b'\n' {
                            nl += 1;
                            if nl > MAX_TOOL_LEADING_NEWLINES {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok {
                        set_bit(&mut mask, tid as u32);
                    }
                }
            }
            _ => {
                if matches!(state, ToolChoiceState::AfterFuncClose { .. })
                    && vocab.specials.tool_call_close_id >= 0
                {
                    set_bit(&mut mask, vocab.specials.tool_call_close_id as u32);
                }
                if matches!(state, ToolChoiceState::AfterToolCall { .. }) {
                    for &eid in &vocab.specials.eos_ids {
                        if eid >= 0 {
                            set_bit(&mut mask, eid as u32);
                        }
                    }
                    if spec.allow_multiple && vocab.specials.tool_call_open_id >= 0 {
                        set_bit(&mut mask, vocab.specials.tool_call_open_id as u32);
                    }
                }
                for tid in 0..vocab.specials.base_vocab_end {
                    let bytes = vocab.token_bytes(tid as i32);
                    if bytes.is_empty() {
                        continue;
                    }
                    if spec.step_state_bytes(state, bytes).is_some() {
                        set_bit(&mut mask, tid as u32);
                    }
                }
            }
        }
        mask
    }

    fn find_exact_vocab_token(vocab: &VocabGrammarIndex, bytes: &[u8]) -> i32 {
        (0..vocab.specials.base_vocab_end as i32)
            .find(|&tid| vocab.token_bytes(tid) == bytes)
            .unwrap_or_else(|| {
                panic!(
                    "exact token not found in vocab: {:?}",
                    String::from_utf8_lossy(bytes)
                )
            })
    }

    fn feed_ascii_bytes_vocab(
        vocab: &VocabGrammarIndex,
        dec: &mut ConstrainedDecoder,
        bytes: &[u8],
    ) {
        for (i, &b) in bytes.iter().enumerate() {
            let tid = find_exact_vocab_token(vocab, &[b]);
            assert!(
                dec.allows_token(tid),
                "expected byte {:?} at offset {i} of {:?} to be allowed",
                b as char,
                String::from_utf8_lossy(bytes)
            );
            dec.advance_token(tid);
        }
    }

    #[test]
    fn test_real_qwen4_vocab_strict_tool_args_oracle_spec_and_sub_ms_perf() {
        let Some(model_dir) = find_qwen4_tokenizer_dir() else {
            panic!("Qwen4 tiktoken.model not found in expected directories");
        };
        let tok = Qwen4Tokenizer::load(&model_dir).expect("load Qwen4Tokenizer");
        let vocab = shared_vocab_index(&tok);

        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "deploy_service",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "service": {"type": "string"},
                        "replicas": {"type": "integer"},
                        "cpu_limit": {"type": "number"},
                        "dry_run": {"type": "boolean"},
                        "env": {"type": "string", "enum": ["dev", "staging", "prod"]},
                        "tags": {"type": "array", "items": {"type": "string"}},
                        "config": {
                            "type": "object",
                            "properties": {
                                "port": {"type": "integer"},
                                "tls": {"type": "boolean"}
                            },
                            "required": ["port"],
                            "additionalProperties": false
                        },
                        "notes": {"type": "string"}
                    },
                    "required": ["service", "replicas", "cpu_limit", "dry_run", "env", "tags", "config"],
                    "additionalProperties": false
                }
            }
        })];

        // 1. Negative constraint checks at exact real-vocab byte boundaries:
        let mut neg = ConstrainedDecoder::from_request(
            vocab.clone(),
            None,
            Some(&json!("required")),
            Some(&tools),
            false,
            false,
        )
        .unwrap()
        .unwrap();
        let tok_lt_slash = (0..vocab.specials.base_vocab_end as i32)
            .find(|&tid| vocab.token_bytes(tid).starts_with(b"</"))
            .expect("vocab contains '</' token");
        let tok_u = find_exact_vocab_token(&vocab, b"u");
        let tok_r = find_exact_vocab_token(&vocab, b"r");
        let tok_a = find_exact_vocab_token(&vocab, b"a");
        let tok_dot = find_exact_vocab_token(&vocab, b".");
        let tok_quote = find_exact_vocab_token(&vocab, b"\"");
        let tok_gt = find_exact_vocab_token(&vocab, b">");
        let tok_1 = find_exact_vocab_token(&vocab, b"1");
        let tok_q = find_exact_vocab_token(&vocab, b"q");
        let tok_y = find_exact_vocab_token(&vocab, b"y");

        assert!(neg.allows_token(TOOL_CALL_OPEN_ID));
        neg.advance_token(TOOL_CALL_OPEN_ID);
        feed_ascii_bytes_vocab(&vocab, &mut neg, b"\n<function=deploy_service>\n");

        // `</function>` masked OFF while required parameters are missing!
        assert!(!neg.allows_token(tok_lt_slash));

        // Invalid parameter name masked OFF right after `<parameter=`!
        feed_ascii_bytes_vocab(&vocab, &mut neg, b"<parameter=");
        assert!(!neg.allows_token(tok_u)); // no parameter starts with `u`
        assert!(neg.allows_token(tok_r)); // `replicas` is valid

        // Invalid integer values masked OFF for `replicas`!
        feed_ascii_bytes_vocab(&vocab, &mut neg, b"replicas>\n");
        assert!(!neg.allows_token(tok_a));
        assert!(!neg.allows_token(tok_quote));
        feed_ascii_bytes_vocab(&vocab, &mut neg, b"3");
        assert!(!neg.allows_token(tok_dot)); // integer, not float!
        feed_ascii_bytes_vocab(&vocab, &mut neg, b"\n</parameter>\n");

        // Still missing required params -> `</function>` STILL masked OFF!
        assert!(!neg.allows_token(tok_lt_slash));

        // Duplicate `replicas` masked OFF!
        feed_ascii_bytes_vocab(&vocab, &mut neg, b"<parameter=");
        assert!(!neg.allows_token(tok_r)); // `replicas` already seen!

        // Invalid boolean values masked OFF for `dry_run`!
        feed_ascii_bytes_vocab(&vocab, &mut neg, b"dry_run>\n");
        assert!(!neg.allows_token(tok_y)); // "yes" forbidden
        assert!(!neg.allows_token(tok_1)); // "1" forbidden
        feed_ascii_bytes_vocab(&vocab, &mut neg, b"false\n</parameter>\n");

        // Invalid enum values masked OFF for `env`!
        feed_ascii_bytes_vocab(&vocab, &mut neg, b"<parameter=env>\n");
        assert!(!neg.allows_token(tok_q)); // "qa" forbidden
        assert!(!neg.allows_token(tok_quote)); // JSON-quoted `"prod"` forbidden (raw enum!)
        feed_ascii_bytes_vocab(&vocab, &mut neg, b"prod\n</parameter>\n");

        // Invalid array item masked OFF for `tags` (`array` of `string`)!
        feed_ascii_bytes_vocab(&vocab, &mut neg, b"<parameter=tags>\n[");
        assert!(!neg.allows_token(tok_1)); // numbers forbidden in string array!
        assert!(neg.allows_token(tok_quote));
        feed_ascii_bytes_vocab(&vocab, &mut neg, b"\"edge\"]\n</parameter>\n");

        // Inside open `string` parameter `service`: `</tool_call>`, EOS, and `</function>` completion masked OFF!
        feed_ascii_bytes_vocab(&vocab, &mut neg, b"<parameter=service>\n");
        assert!(!neg.allows_token(TOOL_CALL_CLOSE_ID));
        assert!(!neg.allows_token(EOS_IDS[1]));
        feed_ascii_bytes_vocab(&vocab, &mut neg, b"api</function");
        assert!(!neg.allows_token(tok_gt)); // completing `</function>` forbidden!
        feed_ascii_bytes_vocab(&vocab, &mut neg, b"_v1\n</parameter>\n");

        // 2. Full end-to-end real Qwen4 BPE rollout + 248,320-bit brute-force oracle + sub-ms perf + tools.rs parse!
        let inner_text = "\n<function=deploy_service>\n\
            <parameter=service>\napi-gateway 🚀\n</parameter>\n\
            <parameter=replicas>\n3\n</parameter>\n\
            <parameter=cpu_limit>\n1.5\n</parameter>\n\
            <parameter=dry_run>\nfalse\n</parameter>\n\
            <parameter=env>\nprod\n</parameter>\n\
            <parameter=tags>\n[\"edge\", \"v2\"]\n</parameter>\n\
            <parameter=config>\n{\"port\": 8443, \"tls\": true}\n</parameter>\n\
            <parameter=notes>\nrollout ready\n</parameter>\n\
            </function>\n";

        let mut inner_toks = Vec::new();
        tok.tokenize_segment(inner_text, false, &mut inner_toks)
            .unwrap();

        let mut full_seq = Vec::with_capacity(inner_toks.len() + 3);
        full_seq.push(TOOL_CALL_OPEN_ID);
        full_seq.extend_from_slice(&inner_toks);
        full_seq.push(TOOL_CALL_CLOSE_ID);
        full_seq.push(EOS_IDS[1]);

        let mut dec = ConstrainedDecoder::from_request(
            vocab.clone(),
            None,
            Some(&json!("required")),
            Some(&tools),
            true,
            true,
        )
        .unwrap()
        .unwrap();

        // Exit `<think>` first
        assert!(dec.is_in_thinking());
        dec.advance_token(THINK_END_ID);

        // Speculative MTP `fill_spec_masks` check across multiple real-BPE draft windows WITHOUT mutating committed state!
        let mut total_mask_ns = 0u128;
        let mut max_mask_ns = 0u128;
        let mut spec_windows_checked = 0usize;

        for (i, &tid) in full_seq.iter().enumerate() {
            let t0 = Instant::now();
            let fast_mask = dec.allowed_mask().expect("strict tool mask").to_vec();
            let dt = t0.elapsed().as_nanos();
            total_mask_ns += dt;
            if dt > max_mask_ns {
                max_mask_ns = dt;
            }
            assert!(
                get_bit(&fast_mask, tid),
                "real Qwen4 tool token #{i} (id={tid}, bytes={:?}) was masked out!",
                String::from_utf8_lossy(tok.decode_token_bytes(tid))
            );

            // Bit-exact 248,320-token differential oracle verification!
            if let DecoderInner::ToolChoice(ref tc) = dec.inner {
                let oracle = brute_force_tool_mask(&vocab, &tc.spec, &tc.state);
                if fast_mask != oracle {
                    for w in 0..fast_mask.len() {
                        let diff = fast_mask[w] ^ oracle[w];
                        if diff != 0 {
                            let bit = diff.trailing_zeros() as usize;
                            let bad_tid = (w * 32 + bit) as i32;
                            panic!(
                                "TOOL ORACLE MISMATCH at step #{i} (before tok={tid}) on vocab tid={bad_tid} bytes={:?}: fast={} oracle={} state={:?}",
                                String::from_utf8_lossy(tok.decode_token_bytes(bad_tid)),
                                get_bit(&fast_mask, bad_tid),
                                get_bit(&oracle, bad_tid),
                                tc.state
                            );
                        }
                    }
                }
            }

            // Exercise `fill_spec_masks` across header, param headers, typed values, param close, `</function>`, `</tool_call>`!
            if i == 0 || i == 2 || i == inner_toks.len() / 2 || i == full_seq.len().saturating_sub(5)
            {
                let rem = &full_seq[i..full_seq.len().min(i + 5)];
                if rem.len() >= 2 {
                    let drafts = &rem[..rem.len() - 1];
                    let saved_id = dec.allowed_mask_with_id().unwrap().1;
                    let mut out_ptrs = vec![std::ptr::null(); drafts.len() + 1];
                    let mut out_ids = vec![0u64; drafts.len() + 1];
                    dec.fill_spec_masks(drafts, &mut out_ptrs, &mut out_ids);
                    for (j, &dtok) in rem.iter().enumerate() {
                        assert!(
                            !out_ptrs[j].is_null(),
                            "spec row {j} null at step {i} (dtok={dtok})"
                        );
                        let row_slice = unsafe {
                            std::slice::from_raw_parts(out_ptrs[j], vocab.mask_words())
                        };
                        assert!(
                            get_bit(row_slice, dtok),
                            "spec row {j} rejected valid real BPE draft token {dtok} ({:?}) at step {i}",
                            String::from_utf8_lossy(tok.decode_token_bytes(dtok))
                        );
                    }
                    // Verify committed state was NOT mutated by `fill_spec_masks`!
                    assert_eq!(dec.allowed_mask_with_id().unwrap().1, saved_id);
                    spec_windows_checked += 1;
                }
            }

            dec.advance_token(tid);
        }
        assert!(spec_windows_checked >= 3);
        assert!(dec.is_unconstrained());

        // 3. Parse emitted inner text with BOTH `crate::tools::parse_tool_call_inner` AND `StreamingToolCallParser`!
        let parsed = crate::tools::parse_tool_call_inner(inner_text, Some(&tools))
            .expect("parse_tool_call_inner must parse constrained output cleanly");
        assert_eq!(parsed.name, "deploy_service");
        let parsed_args: Value = serde_json::from_str(&parsed.arguments_json).unwrap();
        assert_eq!(
            parsed_args,
            json!({
                "service": "api-gateway 🚀",
                "replicas": 3,
                "cpu_limit": 1.5,
                "dry_run": false,
                "env": "prod",
                "tags": ["edge", "v2"],
                "config": {"port": 8443, "tls": true},
                "notes": "rollout ready"
            })
        );

        let mut stream_parser = crate::tools::StreamingToolCallParser::new(
            0,
            "call_strict_1".to_string(),
            Some(&tools),
        );
        let mut utf8_dec = crate::tokenizer::Utf8StreamDecoder::default();
        let mut scratch = String::new();
        for &tid in &inner_toks {
            let chunk = utf8_dec.push_str(tok.decode_token_bytes(tid), &mut scratch);
            let _ = stream_parser.push(chunk);
        }
        let tail = utf8_dec.flush_into(&mut scratch);
        if !tail.is_empty() {
            let _ = stream_parser.push(tail);
        }
        let finished = stream_parser
            .finish()
            .expect("StreamingToolCallParser must finish constrained output cleanly");
        assert_eq!(finished.name, "deploy_service");
        assert_eq!(
            serde_json::from_str::<Value>(&finished.arguments_json).unwrap(),
            parsed_args
        );

        let avg_ms = (total_mask_ns as f64) / (full_seq.len() as f64) / 1e6;
        let max_ms = (max_mask_ns as f64) / 1e6;
        eprintln!(
            "[grammar strict-tool perf] {} real Qwen4 tokens avg={avg_ms:.3}ms/tok max={max_ms:.3}ms",
            full_seq.len()
        );
        let avg_limit_ms = if cfg!(debug_assertions) { 5.0 } else { 0.5 };
        assert!(
            avg_ms < avg_limit_ms,
            "strict tool mask build too slow: avg={avg_ms:.3}ms/tok (limit {avg_limit_ms:.1}ms)"
        );
        if !cfg!(debug_assertions) {
            assert!(
                max_ms < 1.0,
                "strict tool peak mask build exceeded 1ms: max={max_ms:.3}ms"
            );
        }
    }
}
