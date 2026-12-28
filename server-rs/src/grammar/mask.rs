/// Fast JSON bitmask generation via first-byte pruning, precomputed masks, and Radix Byte Trie DFS.

use super::lexers::{step_json_string_byte, NumState, StrByteStep, StrEsc, Utf8Expect};
use super::pda::{
    AllowedBytes, Frame, JsonPdaState, Phase, SchemaVisited, StepOut, StrPurpose,
    MAX_CONSECUTIVE_WS_BYTES, MAX_NESTING_DEPTH, MAX_ROOT_LEADING_WS_BYTES,
};
use super::schema::{CompiledGrammar, SchemaId, SchemaNode};
use super::trie::{or_mask, set_bit, RadixByteTrie, TrieEdge};
use super::vocab::VocabGrammarIndex;

impl JsonPdaState {
    /// Computes a tight superset of allowed next bytes for Radix Trie edge pruning.
    pub(super) fn allowed_next_bytes(&self, grammar: &CompiledGrammar) -> AllowedBytes {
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
                        StepOut::One(ns) => {
                            dfs_radix_trie(trie, grammar, e.child, &ns, mask, false);
                        }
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
        dfs_in_string_trie(
            trie,
            grammar,
            node_id,
            *esc,
            *utf8,
            pq.as_ref(),
            mask,
            is_root,
        );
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

pub(super) fn fill_mask_for_json_state(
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
