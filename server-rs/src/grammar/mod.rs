/// Constrained decoding facade: JSON Object, JSON Schema, and Tool Choice bitmask engines.

mod aux_tries;
mod cache;
mod lexers;
mod mask;
mod pda;
mod pda_step;
mod schema;
mod tool_choice;
mod trie;
mod vocab;

#[cfg(test)]
mod tests_json;
#[cfg(test)]
mod tests_oracle;
#[cfg(test)]
mod tests_tools;

pub use tool_choice::ToolConstraintSpec;
pub use vocab::{shared_vocab_index, SpecialTokenIds, VocabGrammarIndex};

use std::sync::Arc;

use serde_json::Value;

use cache::{
    fill_json_spec_masks, fill_tool_spec_masks, resolve_json_mask, resolve_tool_mask,
    MaskLruCache, SpecMaskOut, MASK_LRU_CAP,
};
use lexers::is_json_ws;
use pda::{JsonPdaState, StepOut, MAX_ACTIVE_STATES};
use schema::CompiledGrammar;
use tool_choice::ToolChoiceEngine;
use trie::get_bit;

pub const MASK_ID_THINKING: u64 = 1;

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
    let specials: &SpecialTokenIds = &vocab.specials;
    if specials.is_eos(tok_id) {
        let changed = !matches!(*outer, JsonOuterState::Finished);
        *outer = JsonOuterState::Finished;
        return changed;
    }
    match outer {
        JsonOuterState::Finished => false,
        JsonOuterState::Thinking => {
            if tok_id == specials.think_end_id {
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
            if tok_id == specials.think_start_id && *allow_think_entry {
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
                let tc = ToolChoiceEngine::new_strict(
                    &tools,
                    allow_multiple,
                    in_thinking,
                    allow_thinking,
                )?;
                DecoderInner::ToolChoice(tc)
            }
        };

        debug_assert_eq!(vocab.mask_words(), vocab.vocab_size().div_ceil(32));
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
                        .map(str::trim)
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
    pub fn mask_words(&self) -> usize {
        self.vocab.mask_words()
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
                    } => resolve_json_mask(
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
                    resolve_tool_mask(&self.vocab, &tc.spec, &mut self.lru, &tc.state)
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

        let mask_words = self.mask_words();
        let vocab = self.vocab.clone();
        let mut out = SpecMaskOut {
            mask_words,
            row0_ptr,
            row0_id,
            lru: &mut self.lru,
            hold: &mut self.spec_mask_hold,
            out_masks,
            out_mask_ids,
        };
        match &self.inner {
            DecoderInner::Json { grammar, outer } => {
                fill_json_spec_masks(&vocab, grammar, outer, drafts, &mut out);
            }
            DecoderInner::ToolChoice(tc) => {
                fill_tool_spec_masks(&vocab, &tc.spec, &tc.state, drafts, &mut out);
            }
        }
    }

    /// Returns `true` if `tok_id` is currently allowed (useful e.g. for thinking-budget `</think>\n` injection).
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
