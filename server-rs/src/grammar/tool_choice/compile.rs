/// Tool parameter schema compilation for strict Mode C tool-call constrained decoding.

use rustc_hash::FxHashMap;
use serde_json::Value;

use super::super::aux_tries::{LiteralTrie, ParamKeyTrie, MAX_STRICT_TOOL_PARAMS};
use super::super::schema::CompiledGrammar;
use super::{FUNC_CLOSE_TAG, NL_PARAM_CLOSE_TAG};

pub(super) const PARAM_IDX_OPEN: u8 = u8::MAX;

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
pub(super) fn add_seen_bit(seen_mask: u64, param_idx: u8) -> u64 {
    if (param_idx as usize) < MAX_STRICT_TOOL_PARAMS {
        seen_mask | (1u64 << param_idx)
    } else {
        seen_mask
    }
}

#[inline]
fn is_valid_declared_param_name(name: &str) -> bool {
    !name.is_empty()
        && !name
            .as_bytes()
            .iter()
            .any(|&b| matches!(b, b'\n' | b'\r' | b'>' | b'<'))
}

pub(super) enum ParamValueKind {
    OpenString,
    RawEnum(LiteralTrie),
    Json(CompiledGrammar),
}

pub(super) struct CompiledToolArgs {
    pub(super) params: Vec<ParamValueKind>,
    pub(super) param_trie: ParamKeyTrie,
    required_mask: u64,
    all_props_mask: u64,
    pub(super) additional_properties: bool,
}

impl CompiledToolArgs {
    #[inline]
    pub(super) fn can_close(&self, seen_mask: u64) -> bool {
        (seen_mask & self.required_mask) == self.required_mask
    }

    #[inline]
    pub(super) fn can_emit_more_params(&self, seen_mask: u64) -> bool {
        self.additional_properties || (seen_mask & self.all_props_mask) != self.all_props_mask
    }

    #[inline]
    pub(super) fn param_allows_empty_immediate(&self, param_idx: u8) -> bool {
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
    pub(super) fn json_grammar(&self, param_idx: u8) -> Option<&CompiledGrammar> {
        match self.params.get(param_idx as usize) {
            Some(ParamValueKind::Json(g)) => Some(g),
            _ => None,
        }
    }

    #[inline]
    pub(super) fn raw_enum_trie(&self, param_idx: u8) -> Option<&LiteralTrie> {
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

pub(super) fn compile_tool_args(spec: &ToolConstraintSpec) -> Option<CompiledToolArgs> {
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
