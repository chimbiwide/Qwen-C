/// Byte and token transition stepper for `ToolChoiceSpecCompiled`.

use super::super::lexers::{is_json_ws, is_tool_ws, is_valid_open_param_name_byte, step_utf8};
use super::super::pda::{JsonPdaState, StepOut, MAX_ACTIVE_STATES};
use super::super::vocab::VocabGrammarIndex;
use super::compile::{add_seen_bit, PARAM_IDX_OPEN};
use super::{
    step_open_str_tag, OpenStrTagStep, ToolChoiceSpecCompiled, ToolChoiceState, FUNC_CLOSE_TAG,
    MAX_TOOL_LEADING_NEWLINES, MAX_TOOL_LEADING_WS_BYTES, MAX_TOOL_PARAM_WS_BYTES,
    PARAM_CLOSE_TAG, PARAM_OPEN_PREFIX,
};

impl ToolChoiceSpecCompiled {
    pub(super) fn step_state_byte(
        &self,
        state: &ToolChoiceState,
        b: u8,
    ) -> Option<ToolChoiceState> {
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
                    OpenStrTagStep::Continue(next_tag) => {
                        Some(ToolChoiceState::InOpenStringParam {
                            tool_idx: *tool_idx,
                            seen_mask: *seen_mask,
                            param_idx: *param_idx,
                            utf8: next_utf8,
                            tag: next_tag,
                        })
                    }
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

    pub(in crate::grammar) fn step_state_bytes(
        &self,
        state: &ToolChoiceState,
        bytes: &[u8],
    ) -> Option<ToolChoiceState> {
        if bytes.is_empty() {
            return Some(state.clone());
        }
        let mut cur = self.step_state_byte(state, bytes[0])?;
        for &b in &bytes[1..] {
            cur = self.step_state_byte(&cur, b)?;
        }
        Some(cur)
    }

    pub(in crate::grammar) fn advance_state_token(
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
