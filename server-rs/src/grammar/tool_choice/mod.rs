/// Mode C: `tool_choice: "required"` & forced named tool + strict argument FSM.

mod compile;
mod mask;
mod step;

pub use compile::ToolConstraintSpec;

use rustc_hash::FxHashSet;

use super::aux_tries::TaggedLiteralTrie;
use super::lexers::{is_valid_open_param_name_byte, Utf8Expect};
use super::pda::{AllowedBytes, JsonPdaState, Phase};
use super::vocab::VocabGrammarIndex;

use compile::{compile_tool_args, CompiledToolArgs, ParamValueKind, PARAM_IDX_OPEN};

pub(super) const MAX_TOOL_LEADING_WS_BYTES: u8 = 4;
pub(super) const MAX_TOOL_LEADING_NEWLINES: u8 = 2;
const MAX_TOOL_PARAM_WS_BYTES: u8 = 4;

const PARAM_OPEN_PREFIX: &[u8] = b"<parameter=";
const PARAM_CLOSE_TAG: &[u8] = b"</parameter>";
const NL_PARAM_CLOSE_TAG: &[u8] = b"\n</parameter>";
const FUNC_CLOSE_TAG: &[u8] = b"</function>";

/// Exact KMP-style byte suffix tracker for open UTF-8 string parameter values:
/// detects `\n</parameter>` (or `</parameter>` at value start) and forbids `</function>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum OpenStrTagState {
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
pub(super) enum ToolChoiceState {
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

pub(super) struct ToolChoiceSpecCompiled {
    header_trie: TaggedLiteralTrie,
    compiled_tools: Vec<Option<CompiledToolArgs>>,
    pub(super) allow_multiple: bool,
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
}

pub(super) struct ToolChoiceEngine {
    pub(super) spec: ToolChoiceSpecCompiled,
    pub(super) state: ToolChoiceState,
}

impl ToolChoiceEngine {
    pub(super) fn new(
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

    pub(super) fn new_strict(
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
    pub(super) fn is_unconstrained(&self) -> bool {
        matches!(self.state, ToolChoiceState::Released)
    }

    #[inline]
    pub(super) fn is_in_thinking(&self) -> bool {
        matches!(self.state, ToolChoiceState::Thinking)
    }

    pub(super) fn advance_token(&mut self, vocab: &VocabGrammarIndex, tok_id: i32) -> bool {
        self.spec
            .advance_state_token(&mut self.state, vocab, tok_id)
    }
}
