/// Vocabulary Grammar Index (built once per server via `OnceLock` / `Arc`).

use std::sync::{Arc, OnceLock};

use crate::tokenizer::{
    Qwen4Tokenizer, NUM_RESERVED_SPECIALS, THINK_END_ID, THINK_START_ID, TOOL_CALL_CLOSE_ID,
    TOOL_CALL_OPEN_ID,
};

use super::lexers::{
    is_complete_xml_safe_bytes, is_valid_open_param_name_byte, is_valid_utf8_prefix,
    step_json_string_byte, StrByteStep, StrEsc, Utf8Expect,
};
use super::trie::{set_bit, RadixByteTrie};

pub(super) const EOS_IDS: [i32; 2] = [248_044, 248_046]; // <|endoftext|>, <|im_end|>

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
    pub(super) fn is_eos(&self, tok_id: i32) -> bool {
        tok_id == self.eos_ids[0] || tok_id == self.eos_ids[1]
    }
}

/// Prebuilt vocabulary byte index + category bitmasks for sub-millisecond logit masking.
pub struct VocabGrammarIndex {
    vocab_size: usize,
    pub(super) mask_words: usize,
    pub(super) specials: SpecialTokenIds,
    tok_arena: Vec<u8>,
    tok_offs: Vec<(u32, u32)>,
    /// Precomputed static mask for `<think>...</think>` reasoning: all base tokens + `</think>`.
    pub(super) mask_thinking: Vec<u32>,
    /// Full base-token Radix Byte Trie.
    pub(super) full_trie: RadixByteTrie,
    /// Precomputed mask for base tokens valid from `InString { Normal, Ready }` with NO unescaped `"`.
    pub(super) mask_str_normal_no_close: Vec<u32>,
    /// Radix trie over suffixes AFTER the first unescaped `"` for base tokens starting valid in `InString { Normal, Ready }`.
    pub(super) quote_suffix_trie: RadixByteTrie,
    /// All token IDs present in `quote_suffix_trie` (used for `OpenObjKey` where prefix bytes matter).
    pub(super) quote_tokens_all: Vec<u32>,
    /// Precomputed mask for base tokens valid from `InString { Backslash, Ready }` with NO unescaped `"`.
    pub(super) mask_str_escape_no_close: Vec<u32>,
    /// Radix trie over suffixes AFTER the first unescaped `"` for base tokens starting valid in `InString { Backslash, Ready }`.
    pub(super) escape_quote_suffix_trie: RadixByteTrie,
    /// All token IDs present in `escape_quote_suffix_trie`.
    pub(super) escape_quote_tokens_all: Vec<u32>,
    /// Precomputed mask for base tokens that are complete valid UTF-8 with no `\n`, `<`, or `>`.
    pub(super) mask_open_param_safe: Vec<u32>,
    /// Radix trie over valid-UTF8-prefix base tokens containing `\n`, `<`, `>`, or trailing incomplete UTF-8.
    pub(super) open_param_special_trie: RadixByteTrie,
    /// Precomputed mask for base tokens whose every byte satisfies `is_valid_open_param_name_byte` (no `>`).
    pub(super) mask_open_param_name_pure: Vec<u32>,
    /// Maximum byte length among all tokens set in `mask_open_param_name_pure`.
    pub(super) max_open_param_name_pure_len: usize,
    /// Radix trie over base tokens containing `>` whose prefix before the first `>` is valid open param name bytes.
    pub(super) open_param_name_gt_trie: RadixByteTrie,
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
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    #[inline]
    pub fn mask_words(&self) -> usize {
        self.mask_words
    }

    #[inline]
    pub(super) fn token_bytes(&self, tok_id: i32) -> &[u8] {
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
pub fn shared_vocab_index(tok: &Qwen4Tokenizer) -> Arc<VocabGrammarIndex> {
    static INDEX: OnceLock<Arc<VocabGrammarIndex>> = OnceLock::new();
    INDEX
        .get_or_init(|| Arc::new(VocabGrammarIndex::build(tok)))
        .clone()
}
