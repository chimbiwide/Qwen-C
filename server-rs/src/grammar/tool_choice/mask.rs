/// Fast Mode C bitmask generation via precomputed masks + Radix Byte Trie DFS.

use super::super::lexers::{is_json_ws, step_json_string_byte, StrByteStep, StrEsc, Utf8Expect};
use super::super::pda::{AllowedBytes, JsonPdaState, Phase, StepOut, StrPurpose};
use super::super::schema::CompiledGrammar;
use super::super::trie::{or_mask, set_bit, RadixByteTrie, TrieEdge};
use super::super::vocab::VocabGrammarIndex;
use super::{
    ToolChoiceSpecCompiled, ToolChoiceState, MAX_TOOL_LEADING_NEWLINES, MAX_TOOL_LEADING_WS_BYTES,
    MAX_TOOL_PARAM_WS_BYTES,
};

impl ToolChoiceSpecCompiled {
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

    pub(in crate::grammar) fn compute_mask_for_state(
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
