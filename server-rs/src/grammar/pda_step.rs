/// Byte and multi-byte transition stepper for `JsonPdaState`.

use super::aux_tries::PropBitSet;
use super::lexers::{
    is_json_ws, step_json_string_byte, NumState, StrByteStep, StrEsc, Utf8Expect,
};
use super::pda::{
    push_step_out, Frame, JsonPdaState, Phase, SchemaVisited, StepOut, StrPurpose,
    MAX_ACTIVE_STATES, MAX_NESTING_DEPTH, MAX_OPEN_KEY_BYTES, MAX_ROOT_LEADING_WS_BYTES,
};
use super::schema::{CompiledGrammar, ScalarLit, SchemaId, SchemaNode};

impl JsonPdaState {
    /// Steps this PDA state by a single byte `b`.
    pub(super) fn step_byte(&self, grammar: &CompiledGrammar, b: u8) -> StepOut {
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
                                let SchemaNode::Object(obj) =
                                    &grammar.schemas[obj_schema.0 as usize]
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
                                    if let Some(Frame::Object { seen, .. }) = next.stack.last_mut()
                                    {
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

    pub(super) fn step_bytes(&self, grammar: &CompiledGrammar, bytes: &[u8]) -> StepOut {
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
