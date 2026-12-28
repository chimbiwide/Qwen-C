/// Compiled JSON Schema Intermediate Representation (IR) & compiler.

use rustc_hash::FxHashMap;
use serde_json::Value;

use super::aux_tries::{KeyTrie, LiteralTrie, PropBitSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct SchemaId(pub(super) u32);

#[derive(Clone, Debug)]
pub(super) enum AdditionalProps {
    Forbid,
    Allow(SchemaId),
}

#[derive(Clone, Debug)]
pub(super) struct ObjectSchema {
    pub(super) prop_schemas: Vec<SchemaId>,
    pub(super) required_mask: PropBitSet,
    pub(super) all_props_mask: PropBitSet,
    pub(super) additional: AdditionalProps,
    /// Built when `AdditionalProps::Forbid` and `!prop_schemas.is_empty()`.
    pub(super) key_trie: Option<KeyTrie>,
    /// Built when `AdditionalProps::Allow(_)` and `!prop_schemas.is_empty()`.
    pub(super) prop_lookup: FxHashMap<String, usize>,
}

impl ObjectSchema {
    #[inline]
    pub(super) fn is_pure_open(&self) -> bool {
        self.prop_schemas.is_empty() && matches!(self.additional, AdditionalProps::Allow(_))
    }

    #[inline]
    pub(super) fn additional_schema(&self) -> Option<SchemaId> {
        match self.additional {
            AdditionalProps::Forbid => None,
            AdditionalProps::Allow(sid) => Some(sid),
        }
    }

    #[inline]
    pub(super) fn can_emit_more_keys(&self, seen: &PropBitSet) -> bool {
        matches!(self.additional, AdditionalProps::Allow(_))
            || seen.has_unseen_in(&self.all_props_mask)
    }

    #[inline]
    pub(super) fn can_close(&self, seen: &PropBitSet) -> bool {
        seen.contains_all(&self.required_mask)
    }
}

#[derive(Clone, Debug)]
pub(super) struct ArraySchema {
    pub(super) prefix_items: Vec<SchemaId>,
    pub(super) items: SchemaId,
    pub(super) min_items: usize,
    pub(super) max_items: Option<usize>,
}

impl ArraySchema {
    #[inline]
    pub(super) fn schema_for_index(&self, idx: usize) -> SchemaId {
        if idx < self.prefix_items.len() {
            self.prefix_items[idx]
        } else {
            self.items
        }
    }
}

#[derive(Clone, Debug)]
pub(super) enum SchemaNode {
    Never,
    AnyJson,
    Null,
    Boolean,
    Integer,
    Number,
    String,
    Enum(u32), // index into `CompiledGrammar::enums`
    Array(ArraySchema),
    Object(ObjectSchema),
    Union(Vec<SchemaId>),
}

pub(super) struct CompiledGrammar {
    pub(super) schemas: Vec<SchemaNode>,
    pub(super) enums: Vec<LiteralTrie>,
    pub(super) root: SchemaId,
    pub(super) any_json_id: SchemaId,
    pub(super) any_object_id: SchemaId,
    pub(super) any_array_id: SchemaId,
    pub(super) never_id: SchemaId,
}

const LIT_TRUE: &[u8] = b"true";
const LIT_FALSE: &[u8] = b"false";
const LIT_NULL: &[u8] = b"null";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum ScalarLit {
    True,
    False,
    Null,
}

impl ScalarLit {
    #[inline]
    pub(super) fn bytes(self) -> &'static [u8] {
        match self {
            ScalarLit::True => LIT_TRUE,
            ScalarLit::False => LIT_FALSE,
            ScalarLit::Null => LIT_NULL,
        }
    }
}

impl CompiledGrammar {
    fn new_base() -> Self {
        let mut g = Self {
            schemas: Vec::new(),
            enums: Vec::new(),
            root: SchemaId(0),
            any_json_id: SchemaId(0),
            any_object_id: SchemaId(1),
            any_array_id: SchemaId(2),
            never_id: SchemaId(3),
        };
        g.schemas.push(SchemaNode::AnyJson); // 0
        g.schemas.push(SchemaNode::Object(ObjectSchema {
            prop_schemas: Vec::new(),
            required_mask: PropBitSet::empty(0),
            all_props_mask: PropBitSet::empty(0),
            additional: AdditionalProps::Allow(SchemaId(0)),
            key_trie: None,
            prop_lookup: FxHashMap::default(),
        })); // 1
        g.schemas.push(SchemaNode::Array(ArraySchema {
            prefix_items: Vec::new(),
            items: SchemaId(0),
            min_items: 0,
            max_items: None,
        })); // 2
        g.schemas.push(SchemaNode::Never); // 3
        g
    }

    pub(super) fn json_object() -> Self {
        let mut g = Self::new_base();
        g.root = g.any_object_id;
        g
    }

    pub(super) fn from_json_schema(root_val: &Value) -> Result<Self, String> {
        Self::from_json_schema_in_doc(root_val, root_val)
    }

    pub(super) fn from_json_schema_in_doc(node_val: &Value, root_doc: &Value) -> Result<Self, String> {
        let mut g = Self::new_base();
        let mut ref_cache: FxHashMap<String, SchemaId> = FxHashMap::default();
        let root_id = g.compile_node(node_val, root_doc, &mut ref_cache)?;
        if matches!(g.schemas[root_id.0 as usize], SchemaNode::Never) {
            return Err("JSON schema root is unsatisfiable (false/empty enum)".to_string());
        }
        g.root = root_id;
        Ok(g)
    }

    fn alloc_schema(&mut self, node: SchemaNode) -> SchemaId {
        let id = SchemaId(self.schemas.len() as u32);
        self.schemas.push(node);
        id
    }

    fn alloc_enum(&mut self, literals: Vec<Vec<u8>>) -> SchemaId {
        if literals.is_empty() {
            return self.never_id;
        }
        let eid = self.enums.len() as u32;
        self.enums.push(LiteralTrie::build(&literals));
        self.alloc_schema(SchemaNode::Enum(eid))
    }

    pub(super) fn resolve_pointer<'a>(root_doc: &'a Value, ptr: &str) -> Option<&'a Value> {
        if ptr == "#" || ptr == "#/" {
            return Some(root_doc);
        }
        let rest = ptr.strip_prefix("#/")?;
        let mut cur = root_doc;
        for raw_seg in rest.split('/') {
            let seg = if raw_seg.contains('~') {
                raw_seg.replace("~1", "/").replace("~0", "~")
            } else {
                raw_seg.to_string()
            };
            match cur {
                Value::Object(map) => cur = map.get(&seg)?,
                Value::Array(arr) => {
                    let idx: usize = seg.parse().ok()?;
                    cur = arr.get(idx)?;
                }
                _ => return None,
            }
        }
        Some(cur)
    }

    fn compile_const_value(&mut self, val: &Value) -> SchemaId {
        match val {
            Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => {
                let s = serde_json::to_string(val).unwrap_or_else(|_| "null".to_string());
                self.alloc_enum(vec![s.into_bytes()])
            }
            Value::Array(items) => {
                let mut prefix_items = Vec::with_capacity(items.len());
                for item in items {
                    prefix_items.push(self.compile_const_value(item));
                }
                self.alloc_schema(SchemaNode::Array(ArraySchema {
                    prefix_items,
                    items: self.never_id,
                    min_items: items.len(),
                    max_items: Some(items.len()),
                }))
            }
            Value::Object(map) => {
                let n = map.len();
                let mut prop_schemas = Vec::with_capacity(n);
                let mut key_bytes = Vec::with_capacity(n);
                for (k, v) in map {
                    prop_schemas.push(self.compile_const_value(v));
                    let enc = serde_json::to_string(k).unwrap();
                    key_bytes.push(enc.as_bytes()[1..].to_vec());
                }
                let all_mask = PropBitSet::all_n(n);
                let key_trie = if n > 0 {
                    Some(KeyTrie::build(&key_bytes))
                } else {
                    None
                };
                self.alloc_schema(SchemaNode::Object(ObjectSchema {
                    prop_schemas,
                    required_mask: all_mask.clone(),
                    all_props_mask: all_mask,
                    additional: AdditionalProps::Forbid,
                    key_trie,
                    prop_lookup: FxHashMap::default(),
                }))
            }
        }
    }

    fn compile_node(
        &mut self,
        node: &Value,
        root_doc: &Value,
        ref_cache: &mut FxHashMap<String, SchemaId>,
    ) -> Result<SchemaId, String> {
        match node {
            Value::Bool(true) => return Ok(self.any_json_id),
            Value::Bool(false) => return Ok(self.never_id),
            Value::Object(_) => {}
            _ => return Err(format!("JSON schema node must be object or bool, got {node}")),
        }
        let map = node.as_object().unwrap();

        // 1. `$ref` (cycle-safe via placeholder reservation in `ref_cache`).
        if let Some(ref_str) = map.get("$ref").and_then(|v| v.as_str()) {
            if let Some(&cached) = ref_cache.get(ref_str) {
                return Ok(cached);
            }
            let target = Self::resolve_pointer(root_doc, ref_str)
                .ok_or_else(|| format!("Unresolved JSON schema $ref: {ref_str}"))?;
            let slot = self.alloc_schema(SchemaNode::AnyJson);
            ref_cache.insert(ref_str.to_string(), slot);
            let compiled_id = self.compile_node(target, root_doc, ref_cache)?;
            if compiled_id != slot {
                let compiled_node = self.schemas[compiled_id.0 as usize].clone();
                self.schemas[slot.0 as usize] = compiled_node;
            }
            return Ok(slot);
        }

        // 2. `const`
        if let Some(cval) = map.get("const") {
            return Ok(self.compile_const_value(cval));
        }

        // 3. `enum`
        if let Some(en) = map.get("enum") {
            let arr = en
                .as_array()
                .ok_or_else(|| "'enum' in JSON schema must be an array".to_string())?;
            let mut scalar_lits: Vec<Vec<u8>> = Vec::new();
            let mut complex_ids: Vec<SchemaId> = Vec::new();
            for v in arr {
                match v {
                    Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => {
                        let s = serde_json::to_string(v).unwrap();
                        scalar_lits.push(s.into_bytes());
                    }
                    Value::Array(_) | Value::Object(_) => {
                        complex_ids.push(self.compile_const_value(v));
                    }
                }
            }
            if !scalar_lits.is_empty() {
                complex_ids.push(self.alloc_enum(scalar_lits));
            }
            return Ok(self.make_union(complex_ids));
        }

        // 4. `anyOf` / `oneOf`
        for union_kw in ["anyOf", "oneOf"] {
            if let Some(arr_val) = map.get(union_kw) {
                let arr = arr_val
                    .as_array()
                    .ok_or_else(|| format!("'{union_kw}' must be an array"))?;
                let mut branches = Vec::with_capacity(arr.len());
                for item in arr {
                    branches.push(self.compile_node(item, root_doc, ref_cache)?);
                }
                return Ok(self.make_union(branches));
            }
        }

        // 5. `allOf` (common Pydantic `$ref` wrapper or merged object schemas)
        if let Some(all_val) = map.get("allOf") {
            let arr = all_val
                .as_array()
                .ok_or_else(|| "'allOf' must be an array".to_string())?;
            if arr.len() == 1 {
                return self.compile_node(&arr[0], root_doc, ref_cache);
            }
            // Merge object `properties`/`required`/`additionalProperties` across allOf entries.
            let mut merged = serde_json::Map::new();
            let mut merged_props = serde_json::Map::new();
            let mut merged_req: Vec<Value> = Vec::new();
            let mut saw_obj = false;
            for item in arr {
                let resolved = if let Some(r) = item.get("$ref").and_then(|v| v.as_str()) {
                    Self::resolve_pointer(root_doc, r)
                        .ok_or_else(|| format!("Unresolved JSON schema $ref: {r}"))?
                } else {
                    item
                };
                if let Some(obj) = resolved.as_object() {
                    if let Some(props) = obj.get("properties").and_then(|v| v.as_object()) {
                        saw_obj = true;
                        for (k, v) in props {
                            merged_props.insert(k.clone(), v.clone());
                        }
                    }
                    if let Some(req) = obj.get("required").and_then(|v| v.as_array()) {
                        saw_obj = true;
                        for r in req {
                            if !merged_req.contains(r) {
                                merged_req.push(r.clone());
                            }
                        }
                    }
                    if let Some(ap) = obj.get("additionalProperties") {
                        merged.insert("additionalProperties".to_string(), ap.clone());
                    }
                }
            }
            if saw_obj {
                merged.insert("type".to_string(), Value::String("object".to_string()));
                merged.insert("properties".to_string(), Value::Object(merged_props));
                merged.insert("required".to_string(), Value::Array(merged_req));
                return self.compile_node(&Value::Object(merged), root_doc, ref_cache);
            }
            if let Some(first) = arr.first() {
                return self.compile_node(first, root_doc, ref_cache);
            }
        }

        // 6. `type` (string or list of strings, or inferred from properties/items)
        if let Some(type_val) = map.get("type") {
            if let Some(t_str) = type_val.as_str() {
                return self.compile_typed(t_str, map, root_doc, ref_cache);
            }
            if let Some(t_arr) = type_val.as_array() {
                let mut branches = Vec::with_capacity(t_arr.len());
                for item in t_arr {
                    let t_str = item
                        .as_str()
                        .ok_or_else(|| format!("Invalid element in 'type' array: {item}"))?;
                    branches.push(self.compile_typed(t_str, map, root_doc, ref_cache)?);
                }
                return Ok(self.make_union(branches));
            }
            return Err(format!("Unsupported 'type' value in JSON schema: {type_val}"));
        }

        if map.contains_key("properties")
            || map.contains_key("required")
            || map.contains_key("additionalProperties")
        {
            return self.compile_typed("object", map, root_doc, ref_cache);
        }
        if map.contains_key("items") || map.contains_key("prefixItems") {
            return self.compile_typed("array", map, root_doc, ref_cache);
        }

        Ok(self.any_json_id)
    }

    fn make_union(&mut self, branches: Vec<SchemaId>) -> SchemaId {
        let mut flat = Vec::new();
        for b in branches {
            if b == self.never_id || matches!(self.schemas[b.0 as usize], SchemaNode::Never) {
                continue;
            }
            if let SchemaNode::Union(inner) = &self.schemas[b.0 as usize] {
                for &x in inner {
                    if !flat.contains(&x) {
                        flat.push(x);
                    }
                }
            } else if !flat.contains(&b) {
                flat.push(b);
            }
        }
        match flat.len() {
            0 => self.never_id,
            1 => flat[0],
            _ => self.alloc_schema(SchemaNode::Union(flat)),
        }
    }

    fn compile_typed(
        &mut self,
        type_str: &str,
        map: &serde_json::Map<String, Value>,
        root_doc: &Value,
        ref_cache: &mut FxHashMap<String, SchemaId>,
    ) -> Result<SchemaId, String> {
        match type_str {
            "null" => Ok(self.alloc_schema(SchemaNode::Null)),
            "boolean" => Ok(self.alloc_schema(SchemaNode::Boolean)),
            "integer" => Ok(self.alloc_schema(SchemaNode::Integer)),
            "number" => Ok(self.alloc_schema(SchemaNode::Number)),
            "string" => Ok(self.alloc_schema(SchemaNode::String)),
            "array" => {
                let mut prefix_items = Vec::new();
                if let Some(pi) = map.get("prefixItems").and_then(|v| v.as_array()) {
                    for p in pi {
                        prefix_items.push(self.compile_node(p, root_doc, ref_cache)?);
                    }
                }
                let items = match map.get("items") {
                    None => self.any_json_id,
                    Some(v) => self.compile_node(v, root_doc, ref_cache)?,
                };
                let min_items = map
                    .get("minItems")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0) as usize;
                let max_items = map
                    .get("maxItems")
                    .and_then(|v| v.as_u64())
                    .map(|n| n as usize);
                Ok(self.alloc_schema(SchemaNode::Array(ArraySchema {
                    prefix_items,
                    items,
                    min_items,
                    max_items,
                })))
            }
            "object" => {
                let additional = match map.get("additionalProperties") {
                    None | Some(Value::Bool(true)) => AdditionalProps::Allow(self.any_json_id),
                    Some(Value::Bool(false)) => AdditionalProps::Forbid,
                    Some(sub) => {
                        AdditionalProps::Allow(self.compile_node(sub, root_doc, ref_cache)?)
                    }
                };

                let mut prop_names: Vec<String> = Vec::new();
                let mut prop_schemas: Vec<SchemaId> = Vec::new();
                let mut prop_lookup: FxHashMap<String, usize> = FxHashMap::default();

                if let Some(props) = map.get("properties").and_then(|v| v.as_object()) {
                    for (k, v) in props {
                        let sid = self.compile_node(v, root_doc, ref_cache)?;
                        let idx = prop_names.len();
                        prop_names.push(k.clone());
                        prop_schemas.push(sid);
                        prop_lookup.insert(k.clone(), idx);
                    }
                }

                let mut req_indices: Vec<usize> = Vec::new();
                if let Some(req) = map.get("required").and_then(|v| v.as_array()) {
                    for item in req {
                        let rname = item
                            .as_str()
                            .ok_or_else(|| format!("'required' item must be string, got {item}"))?;
                        if let Some(&idx) = prop_lookup.get(rname) {
                            req_indices.push(idx);
                        } else {
                            match additional {
                                AdditionalProps::Allow(add_sid) => {
                                    let idx = prop_names.len();
                                    prop_names.push(rname.to_string());
                                    prop_schemas.push(add_sid);
                                    prop_lookup.insert(rname.to_string(), idx);
                                    req_indices.push(idx);
                                }
                                AdditionalProps::Forbid => {
                                    return Err(format!(
                                        "Required property {rname:?} not in 'properties' with additionalProperties=false"
                                    ));
                                }
                            }
                        }
                    }
                }

                let n_props = prop_names.len();
                let mut required_mask = PropBitSet::empty(n_props);
                for idx in req_indices {
                    required_mask.set(idx);
                }
                let all_props_mask = PropBitSet::all_n(n_props);

                let (key_trie, final_lookup) = match additional {
                    AdditionalProps::Forbid => {
                        let trie = if n_props > 0 {
                            let mut key_bytes = Vec::with_capacity(n_props);
                            for k in &prop_names {
                                let enc = serde_json::to_string(k).unwrap();
                                // Strip leading `"`, keep trailing `"` so trie matches key content + close quote.
                                key_bytes.push(enc.as_bytes()[1..].to_vec());
                            }
                            Some(KeyTrie::build(&key_bytes))
                        } else {
                            None
                        };
                        (trie, FxHashMap::default())
                    }
                    AdditionalProps::Allow(_) => (None, prop_lookup),
                };

                Ok(self.alloc_schema(SchemaNode::Object(ObjectSchema {
                    prop_schemas,
                    required_mask,
                    all_props_mask,
                    additional,
                    key_trie,
                    prop_lookup: final_lookup,
                })))
            }
            other => Err(format!("Unsupported JSON schema type: {other:?}")),
        }
    }
}
