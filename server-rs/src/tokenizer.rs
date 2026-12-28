use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine;
use fancy_regex::Regex as FancyRegex;
use regex::Regex;
use rustc_hash::{FxHashMap, FxHasher};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::fs;
use std::hash::Hasher;
use std::path::Path;

pub const VOCAB_SIZE: usize = 248_320;
pub const NUM_RESERVED_SPECIALS: usize = 276;

pub const IMAGE_TOKEN_ID: i32 = 248_056;
pub const TOOL_CALL_OPEN_ID: i32 = 248_058;
pub const TOOL_CALL_CLOSE_ID: i32 = 248_059;
pub const FIM_PREFIX_ID: i32 = 248_060;
pub const FIM_MIDDLE_ID: i32 = 248_061;
pub const FIM_SUFFIX_ID: i32 = 248_062;
pub const THINK_START_ID: i32 = 248_068;
pub const THINK_END_ID: i32 = 248_069;

const QWEN4_PAT_STR: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+"
);

/// Power-of-two capacity for >=3-byte token open-addressed hash table (< 48% load factor).
const VOCAB_MAP_CAP: usize = 1 << 19;
const STACK_BPE_MAX: usize = 64;

#[derive(Clone, Copy)]
struct VocabSlot {
    rank: u32,
    off: u32,
    len: u32,
    hash_hi: u32,
}

impl VocabSlot {
    const EMPTY: Self = Self {
        rank: u32::MAX,
        off: 0,
        len: 0,
        hash_hi: 0,
    };
}

#[inline]
fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut h = FxHasher::default();
    h.write(bytes);
    h.finish()
}

pub struct Qwen4Tokenizer {
    /// Single contiguous byte arena holding all 248,320 token byte sequences (~1.6 MiB).
    arena: Vec<u8>,
    /// (offset, len) into `arena` indexed by token ID `0..VOCAB_SIZE`.
    decoder_offs: Vec<(u32, u32)>,
    /// O(1) direct lookup for 1-byte base tokens (`u32::MAX` if absent).
    byte1_rank: [u32; 256],
    /// O(1) L2-resident direct lookup for 2-byte base tokens (`u32::MAX` if absent).
    pair2_rank: Box<[u32; 65536]>,
    /// Flat open-addressed table for `>= 3`-byte base tokens.
    vocab_slots: Vec<VocabSlot>,
    special_encoder: FxHashMap<String, u32>,
    all_specials_lt: bool,
    pat_re: FancyRegex,
    special_re: Regex,
}

impl Qwen4Tokenizer {
    pub fn load(model_dir: &str) -> Result<Self, String> {
        let dir = Path::new(model_dir);
        let vocab_path = dir.join("tiktoken.model");
        let cfg_path = dir.join("tokenizer_config.json");

        let vocab_bytes = fs::read(&vocab_path)
            .map_err(|e| format!("failed to read {}: {e}", vocab_path.display()))?;
        let vocab_str = std::str::from_utf8(&vocab_bytes)
            .map_err(|e| format!("tiktoken.model is not valid UTF-8: {e}"))?;

        let mut arena: Vec<u8> = Vec::with_capacity(2 * 1024 * 1024);
        let mut decoder_offs: Vec<(u32, u32)> = vec![(0, 0); VOCAB_SIZE];
        let mut byte1_rank = [u32::MAX; 256];
        let mut pair2_vec = vec![u32::MAX; 65536];
        let mut vocab_slots = vec![VocabSlot::EMPTY; VOCAB_MAP_CAP];
        let slot_mask = VOCAB_MAP_CAP - 1;

        let mut num_base: usize = 0;
        let max_base_rank = VOCAB_SIZE - NUM_RESERVED_SPECIALS;
        let mut seen_rank = vec![false; max_base_rank];

        for line in vocab_str.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let (b64_tok, rank_str) = line
                .split_once(' ')
                .ok_or_else(|| format!("malformed tiktoken line: {line}"))?;
            let rank: u32 = rank_str
                .parse()
                .map_err(|e| format!("invalid rank {rank_str}: {e}"))?;
            let r_idx = rank as usize;
            if r_idx >= max_base_rank {
                return Err(format!("rank {rank} exceeds base vocab limit {max_base_rank}"));
            }
            if seen_rank[r_idx] {
                return Err(format!("duplicate rank {rank} in tiktoken.model"));
            }
            seen_rank[r_idx] = true;

            let start = arena.len();
            B64.decode_vec(b64_tok, &mut arena)
                .map_err(|e| format!("invalid base64 token at rank {rank}: {e}"))?;
            let raw_len = arena.len() - start;
            let off_u32 = u32::try_from(start)
                .map_err(|_| "tokenizer arena offset overflow".to_string())?;
            let len_u32 = u32::try_from(raw_len)
                .map_err(|_| "tokenizer token length overflow".to_string())?;
            decoder_offs[r_idx] = (off_u32, len_u32);

            let raw = &arena[start..start + raw_len];
            match raw_len {
                0 => {}
                1 => {
                    byte1_rank[raw[0] as usize] = rank;
                }
                2 => {
                    pair2_vec[((raw[0] as usize) << 8) | (raw[1] as usize)] = rank;
                }
                _ => {
                    let h = hash_bytes(raw);
                    let hi = (h >> 32) as u32;
                    let mut idx = (h as usize) & slot_mask;
                    loop {
                        let s = vocab_slots[idx];
                        if s.rank == u32::MAX {
                            vocab_slots[idx] = VocabSlot {
                                rank,
                                off: off_u32,
                                len: len_u32,
                                hash_hi: hi,
                            };
                            break;
                        }
                        if s.hash_hi == hi
                            && s.len == len_u32
                            && &arena[s.off as usize..(s.off as usize) + raw_len] == raw
                        {
                            vocab_slots[idx] = VocabSlot {
                                rank,
                                off: off_u32,
                                len: len_u32,
                                hash_hi: hi,
                            };
                            break;
                        }
                        idx = (idx + 1) & slot_mask;
                    }
                }
            }
            num_base += 1;
        }

        if num_base + NUM_RESERVED_SPECIALS != VOCAB_SIZE {
            return Err(format!(
                "unexpected vocab size: base={num_base} + reserved={NUM_RESERVED_SPECIALS} != {VOCAB_SIZE}"
            ));
        }

        let pair2_rank: Box<[u32; 65536]> = pair2_vec
            .into_boxed_slice()
            .try_into()
            .map_err(|_| "pair2_rank size mismatch".to_string())?;

        let cfg_raw = fs::read_to_string(&cfg_path)
            .map_err(|e| format!("failed to read {}: {e}", cfg_path.display()))?;
        let cfg_val: serde_json::Value = serde_json::from_str(&cfg_raw)
            .map_err(|e| format!("failed to parse tokenizer_config.json: {e}"))?;
        let mut known_specials: FxHashMap<usize, String> = FxHashMap::default();
        if let Some(atd) = cfg_val.get("added_tokens_decoder").and_then(|v| v.as_object()) {
            for (id_str, info) in atd {
                if let Ok(tid) = id_str.parse::<usize>() {
                    if let Some(content) = info.get("content").and_then(|v| v.as_str()) {
                        if !content.is_empty() {
                            known_specials.insert(tid, content.to_string());
                        }
                    }
                }
            }
        }

        let mut special_encoder: FxHashMap<String, u32> =
            FxHashMap::with_capacity_and_hasher(NUM_RESERVED_SPECIALS, Default::default());
        let mut special_list: Vec<String> = Vec::with_capacity(NUM_RESERVED_SPECIALS);

        for tid in num_base..VOCAB_SIZE {
            let text = known_specials
                .remove(&tid)
                .unwrap_or_else(|| format!("<|reserved_token_{tid}|>"));
            let start = arena.len();
            arena.extend_from_slice(text.as_bytes());
            let off_u32 = u32::try_from(start)
                .map_err(|_| "tokenizer arena offset overflow".to_string())?;
            let len_u32 = u32::try_from(text.len())
                .map_err(|_| "special token length overflow".to_string())?;
            decoder_offs[tid] = (off_u32, len_u32);
            special_encoder.insert(text.clone(), tid as u32);
            special_list.push(text);
        }

        for req in [
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
            "<|image_pad|>",
        ] {
            if !special_encoder.contains_key(req) {
                return Err(format!("tokenizer_config.json missing required special token {req}"));
            }
        }

        // Longest-first alternation ensures maximal special-token match.
        let all_specials_lt = !special_list.is_empty()
            && special_list
                .iter()
                .all(|s| s.as_bytes().first() == Some(&b'<'));
        special_list.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        let special_pat = special_list
            .iter()
            .map(|s| regex::escape(s))
            .collect::<Vec<_>>()
            .join("|");
        let special_re = Regex::new(&special_pat)
            .map_err(|e| format!("failed to compile special token regex: {e}"))?;
        let pat_re = FancyRegex::new(QWEN4_PAT_STR)
            .map_err(|e| format!("failed to compile Qwen4 pat_str regex: {e}"))?;

        arena.shrink_to_fit();

        Ok(Self {
            arena,
            decoder_offs,
            byte1_rank,
            pair2_rank,
            vocab_slots,
            special_encoder,
            all_specials_lt,
            pat_re,
            special_re,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.decoder_offs.len()
    }

    #[inline]
    pub fn decode_token_bytes(&self, tok_id: i32) -> &[u8] {
        let idx = tok_id as usize;
        if idx < self.decoder_offs.len() {
            let (off, len) = self.decoder_offs[idx];
            let start = off as usize;
            &self.arena[start..start + (len as usize)]
        } else {
            &[]
        }
    }

    pub fn decode_tokens_lossy(&self, tokens: &[i32]) -> String {
        let mut raw = Vec::with_capacity(tokens.len() * 4);
        for &tid in tokens {
            raw.extend_from_slice(self.decode_token_bytes(tid));
        }
        String::from_utf8_lossy(&raw).into_owned()
    }

    #[inline]
    fn lookup_rank(&self, slice: &[u8]) -> Option<u32> {
        let r = match slice.len() {
            0 => return None,
            1 => self.byte1_rank[slice[0] as usize],
            2 => self.pair2_rank[((slice[0] as usize) << 8) | (slice[1] as usize)],
            len => {
                let h = hash_bytes(slice);
                let hi = (h >> 32) as u32;
                let len32 = len as u32;
                let mask = self.vocab_slots.len() - 1;
                let mut idx = (h as usize) & mask;
                loop {
                    let s = self.vocab_slots[idx];
                    if s.rank == u32::MAX {
                        return None;
                    }
                    if s.hash_hi == hi && s.len == len32 {
                        let start = s.off as usize;
                        if &self.arena[start..start + len] == slice {
                            return Some(s.rank);
                        }
                    }
                    idx = (idx + 1) & mask;
                }
            }
        };
        if r == u32::MAX {
            None
        } else {
            Some(r)
        }
    }

    pub fn tokenize_segment(&self, text: &str, allow_special: bool, out: &mut Vec<i32>) -> Result<(), String> {
        if text.is_empty() {
            return Ok(());
        }
        if !allow_special {
            return self.encode_ordinary(text, out);
        }
        // Fast exact check for single special tokens ("<think>", "</think>", "<|im_end|>", etc.).
        if let Some(&tid) = self.special_encoder.get(text) {
            out.push(tid as i32);
            return Ok(());
        }
        // When all special tokens begin with '<', skip the 276-branch regex if '<' is absent.
        if self.all_specials_lt && !text.as_bytes().contains(&b'<') {
            return self.encode_ordinary(text, out);
        }
        let mut last = 0usize;
        for m in self.special_re.find_iter(text) {
            if m.start() > last {
                self.encode_ordinary(&text[last..m.start()], out)?;
            }
            if let Some(&tid) = self.special_encoder.get(m.as_str()) {
                out.push(tid as i32);
            }
            last = m.end();
        }
        if last < text.len() {
            self.encode_ordinary(&text[last..], out)?;
        }
        Ok(())
    }

    fn encode_ordinary(&self, text: &str, out: &mut Vec<i32>) -> Result<(), String> {
        for mat in self.pat_re.find_iter(text) {
            let m = mat.map_err(|e| format!("Tokenizer regex error: {e}"))?;
            let piece = m.as_str().as_bytes();
            if let Some(rank) = self.lookup_rank(piece) {
                out.push(rank as i32);
            } else {
                self.byte_pair_encode(piece, out);
            }
        }
        Ok(())
    }

    fn byte_pair_encode(&self, piece: &[u8], out: &mut Vec<i32>) {
        let len = piece.len();
        if len <= 1 {
            if len == 1 {
                let r = self.byte1_rank[piece[0] as usize];
                if r != u32::MAX {
                    out.push(r as i32);
                }
            }
            return;
        }

        if len <= STACK_BPE_MAX {
            // Zero-alloc stack-resident linear path for words <= 64 bytes.
            let mut parts = [(0u8, u32::MAX); STACK_BPE_MAX + 2];
            let mut n_parts = len + 1;
            let mut min_rank = (u32::MAX, usize::MAX);
            for i in 0..len - 1 {
                let rank = self.pair2_rank[((piece[i] as usize) << 8) | (piece[i + 1] as usize)];
                if rank < min_rank.0 {
                    min_rank = (rank, i);
                }
                parts[i] = (i as u8, rank);
            }
            parts[len - 1] = ((len - 1) as u8, u32::MAX);
            parts[len] = (len as u8, u32::MAX);

            let get_rank = |parts: &[(u8, u32)], n_parts: usize, i: usize| -> u32 {
                if i + 3 < n_parts {
                    self.lookup_rank(&piece[parts[i].0 as usize..parts[i + 3].0 as usize])
                        .unwrap_or(u32::MAX)
                } else {
                    u32::MAX
                }
            };

            while min_rank.0 != u32::MAX {
                let i = min_rank.1;
                if i > 0 {
                    parts[i - 1].1 = get_rank(&parts, n_parts, i - 1);
                }
                parts[i].1 = get_rank(&parts, n_parts, i);
                parts.copy_within(i + 2..n_parts, i + 1);
                n_parts -= 1;

                min_rank = (u32::MAX, usize::MAX);
                for (j, &(_, r)) in parts[..n_parts - 1].iter().enumerate() {
                    if r < min_rank.0 {
                        min_rank = (r, j);
                    }
                }
            }

            for i in 0..n_parts - 1 {
                let slice = &piece[parts[i].0 as usize..parts[i + 1].0 as usize];
                if let Some(rank) = self.lookup_rank(slice) {
                    out.push(rank as i32);
                }
            }
            return;
        }

        // O(L log L) min-heap + doubly-linked list preserving exact leftmost tie-breaking.
        let mut end: Vec<usize> = (1..=len).collect();
        let mut prev: Vec<usize> = (0..len)
            .map(|i| if i == 0 { usize::MAX } else { i - 1 })
            .collect();
        let mut next: Vec<usize> = (0..len)
            .map(|i| if i + 1 < len { i + 1 } else { usize::MAX })
            .collect();
        let mut alive = vec![true; len];
        let mut pair_rank = vec![u32::MAX; len];
        let mut heap: BinaryHeap<Reverse<(u32, usize)>> = BinaryHeap::with_capacity(len);

        for i in 0..len - 1 {
            let r = self.pair2_rank[((piece[i] as usize) << 8) | (piece[i + 1] as usize)];
            if r != u32::MAX {
                pair_rank[i] = r;
                heap.push(Reverse((r, i)));
            }
        }

        while let Some(Reverse((rank, i))) = heap.pop() {
            if !alive[i] || pair_rank[i] != rank {
                continue;
            }
            let j = next[i];
            if j == usize::MAX || !alive[j] {
                continue;
            }
            alive[j] = false;
            end[i] = end[j];
            let k = next[j];
            next[i] = k;
            if k != usize::MAX {
                prev[k] = i;
            }

            let r_ik = if k != usize::MAX {
                self.lookup_rank(&piece[i..end[k]]).unwrap_or(u32::MAX)
            } else {
                u32::MAX
            };
            pair_rank[i] = r_ik;
            if r_ik != u32::MAX {
                heap.push(Reverse((r_ik, i)));
            }

            let p = prev[i];
            if p != usize::MAX {
                let r_pi = self.lookup_rank(&piece[p..end[i]]).unwrap_or(u32::MAX);
                pair_rank[p] = r_pi;
                if r_pi != u32::MAX {
                    heap.push(Reverse((r_pi, p)));
                }
            }
        }

        let mut cur = 0usize;
        while cur != usize::MAX {
            if let Some(rank) = self.lookup_rank(&piece[cur..end[cur]]) {
                out.push(rank as i32);
            }
            cur = next[cur];
        }
    }
}

/// Zero-copy fast-path incremental UTF-8 decoder matching Python's codecs.getincrementaldecoder("utf-8")("replace").
#[derive(Default)]
pub struct Utf8StreamDecoder {
    buf: Vec<u8>,
}

impl Utf8StreamDecoder {
    /// Zero-copy fast path: borrows directly from `bytes` when no trailing partial UTF-8 is buffered
    /// and `bytes` is valid UTF-8 (99.5%+ of BPE tokens); otherwise decodes into `scratch`.
    #[inline]
    pub fn push_str<'a>(&mut self, bytes: &'a [u8], scratch: &'a mut String) -> &'a str {
        if bytes.is_empty() {
            return "";
        }
        if self.buf.is_empty() {
            if let Ok(valid) = std::str::from_utf8(bytes) {
                return valid;
            }
        }
        self.buf.extend_from_slice(bytes);
        scratch.clear();
        self.drain_into(false, scratch);
        scratch.as_str()
    }

    #[inline]
    pub fn flush_into<'a>(&mut self, scratch: &'a mut String) -> &'a str {
        scratch.clear();
        if !self.buf.is_empty() {
            self.drain_into(true, scratch);
        }
        scratch.as_str()
    }

    fn drain_into(&mut self, final_flush: bool, out: &mut String) {
        let mut offset = 0usize;
        while offset < self.buf.len() {
            match std::str::from_utf8(&self.buf[offset..]) {
                Ok(valid) => {
                    out.push_str(valid);
                    offset = self.buf.len();
                    break;
                }
                Err(e) => {
                    let valid_len = e.valid_up_to();
                    if valid_len > 0 {
                        let valid = unsafe {
                            std::str::from_utf8_unchecked(&self.buf[offset..offset + valid_len])
                        };
                        out.push_str(valid);
                        offset += valid_len;
                    }
                    if let Some(err_len) = e.error_len() {
                        out.push('\u{FFFD}');
                        offset += err_len;
                    } else if final_flush {
                        out.push('\u{FFFD}');
                        offset = self.buf.len();
                        break;
                    } else {
                        break;
                    }
                }
            }
        }
        if offset > 0 {
            self.buf.drain(..offset);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_utf8_stream_decoder_zero_copy_and_split_sequences() {
        let mut dec = Utf8StreamDecoder::default();
        let mut scratch = String::new();

        // Fast path: valid ASCII/UTF-8 returns slice directly into input bytes without touching scratch.
        let hello = b"hello world";
        let s = dec.push_str(hello, &mut scratch);
        assert_eq!(s, "hello world");
        assert_eq!(s.as_ptr(), hello.as_ptr());

        // Split 4-byte emoji 🚀 (F0 9F 9A 80) across 3 separate token chunks.
        let rocket = "🚀".as_bytes();
        assert_eq!(dec.push_str(&rocket[..1], &mut scratch), "");
        assert_eq!(dec.push_str(&rocket[1..3], &mut scratch), "");
        assert_eq!(dec.push_str(&rocket[3..], &mut scratch), "🚀");

        // Invalid byte 0xFF followed by valid ASCII, then trailing incomplete 2-byte prefix C3 at EOF.
        assert_eq!(dec.push_str(&[0xFF, b'o', b'k', 0xC3], &mut scratch), "\u{FFFD}ok");
        assert_eq!(dec.flush_into(&mut scratch), "\u{FFFD}");
        assert_eq!(dec.flush_into(&mut scratch), "");
    }
}
