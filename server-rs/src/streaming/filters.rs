pub struct StopStringFilter {
    stops: Vec<String>,
    hold_bytes: usize,
    pending: String,
    pub hit: bool,
    pub matched: Option<String>,
}

impl StopStringFilter {
    pub fn new(stops: Vec<String>) -> Self {
        let stops: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        let max_len = stops.iter().map(|s| s.len()).max().unwrap_or(0);
        Self {
            stops,
            hold_bytes: max_len.saturating_sub(1),
            pending: String::new(),
            hit: false,
            matched: None,
        }
    }

    #[inline]
    pub fn is_passthrough(&self) -> bool {
        self.stops.is_empty()
    }

    pub fn push_into(&mut self, text: &str, out: &mut String) {
        if self.hit || text.is_empty() {
            return;
        }
        if self.stops.is_empty() {
            out.push_str(text);
            return;
        }
        self.pending.push_str(text);
        if let Some((best, stop_idx)) = self.find_earliest() {
            self.hit = true;
            self.matched = Some(self.stops[stop_idx].clone());
            out.push_str(&self.pending[..best]);
            self.pending.clear();
            return;
        }
        if self.hold_bytes == 0 {
            out.push_str(&self.pending);
            self.pending.clear();
            return;
        }
        if self.pending.len() > self.hold_bytes {
            let mut cut = self.pending.len() - self.hold_bytes;
            while cut > 0 && !self.pending.is_char_boundary(cut) {
                cut -= 1;
            }
            if cut > 0 {
                out.push_str(&self.pending[..cut]);
                self.pending.drain(..cut);
            }
        }
    }

    pub fn flush_into(&mut self, out: &mut String) {
        if self.hit || self.pending.is_empty() {
            self.pending.clear();
            return;
        }
        if let Some((best, stop_idx)) = self.find_earliest() {
            self.hit = true;
            self.matched = Some(self.stops[stop_idx].clone());
            out.push_str(&self.pending[..best]);
        } else {
            out.push_str(&self.pending);
        }
        self.pending.clear();
    }

    fn find_earliest(&self) -> Option<(usize, usize)> {
        let mut best: Option<(usize, usize)> = None;
        for (si, s) in self.stops.iter().enumerate() {
            if let Some(idx) = self.pending.find(s.as_str()) {
                best = Some(match best {
                    Some((b, _)) if idx < b => (idx, si),
                    Some(prev) => prev,
                    None => (idx, si),
                });
            }
        }
        best
    }
}

const LOOP_GUARD_MIN_TOKENS: usize = 256;
const LOOP_GUARD_MIN_REPEATS: usize = 6;
const LOOP_GUARD_MAX_PERIOD: usize = 512;
const LOOP_GUARD_CHECK_STRIDE: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoopHit {
    pub period: usize,
    pub repeats: usize,
}

/// Conservative exact-cycle token-ID loop breaker (zero false positives on normal coding/tool output).
/// Triggers only when a repeating token cycle of period `P in 1..=512` repeats at least 6 consecutive
/// times AND spans at least 256 consecutive repeated tokens at the tail of generation.
pub struct RepetitionLoopGuard {
    enabled: bool,
    tokens: Vec<i32>,
    pub hit: Option<LoopHit>,
}

impl RepetitionLoopGuard {
    pub fn new(enabled: bool, cap_hint: usize) -> Self {
        Self {
            enabled,
            tokens: if enabled {
                Vec::with_capacity(cap_hint.min(256))
            } else {
                Vec::new()
            },
            hit: None,
        }
    }

    #[inline]
    pub fn triggered(&self) -> bool {
        self.hit.is_some()
    }

    #[inline]
    pub fn push(&mut self, tok_id: i32) -> Option<LoopHit> {
        if !self.enabled || self.hit.is_some() {
            return self.hit;
        }
        self.tokens.push(tok_id);
        let n = self.tokens.len();
        if n >= LOOP_GUARD_MIN_TOKENS && (n & (LOOP_GUARD_CHECK_STRIDE - 1)) == 0 {
            self.hit = detect_tail_cycle(&self.tokens);
        }
        self.hit
    }
}

fn detect_tail_cycle(toks: &[i32]) -> Option<LoopHit> {
    let n = toks.len();
    if n < LOOP_GUARD_MIN_TOKENS {
        return None;
    }
    let last = toks[n - 1];
    let prev = toks[n - 2];
    let max_p = LOOP_GUARD_MAX_PERIOD.min(n / LOOP_GUARD_MIN_REPEATS);
    for p in 1..=max_p {
        if toks[n - 1 - p] != last {
            continue;
        }
        if p > 1 && toks[n - 2 - p] != prev {
            continue;
        }
        let need_matches = LOOP_GUARD_MIN_TOKENS
            .saturating_sub(p)
            .max((LOOP_GUARD_MIN_REPEATS - 1) * p);
        let avail = n - p;
        if avail < need_matches {
            continue;
        }
        let mut matched = 0usize;
        let mut idx = n - 1;
        while matched < avail && toks[idx] == toks[idx - p] {
            matched += 1;
            if idx == p {
                break;
            }
            idx -= 1;
        }
        if matched >= need_matches {
            let repeats = 1 + matched / p;
            return Some(LoopHit { period: p, repeats });
        }
    }
    None
}
