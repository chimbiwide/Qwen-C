/// Synthetic-vocab unit tests for Mode A (json_object), Mode B (json_schema), LRU, & guards.

use std::path::Path;
use std::sync::Arc;

use serde_json::{json, Value};

use super::{
    ConstrainedDecoder, ConstraintMode, SpecialTokenIds, VocabGrammarIndex, MASK_ID_THINKING,
};

pub(super) struct SyntheticVocab {
    tokens: Vec<Vec<u8>>,
    pub(super) specials: SpecialTokenIds,
    pub(super) index: Arc<VocabGrammarIndex>,
}

impl SyntheticVocab {
    pub(super) fn new(extra_multi: &[&[u8]]) -> Self {
        let mut tokens: Vec<Vec<u8>> = Vec::new();
        // All 256 single-byte base tokens (0..256)
        for b in 0u8..=255 {
            tokens.push(vec![b]);
        }
        // Common multi-byte JSON / XML / prose tokens
        let defaults: &[&[u8]] = &[
            b"{\"",
            b"\":",
            b"\": ",
            b"\":\"",
            b"\": \"",
            b"\",\"",
            b"\", \"",
            b"\"}",
            b"\"}\n",
            b"\"]",
            b"true",
            b"false",
            b"null",
            b"true,",
            b"false}",
            b"null]",
            b"  ",
            b"\n\n",
            b"hello",
            b"world",
            b"hello\",",
            b"\\n",
            b"\\\"",
            b"\\u0041",
            b"\"name\":\"Alice\",",
            b"\"age\":30}",
            b"\n<function=",
            b"<function=",
            b">\n",
            b">\n<parameter=",
            b"read_file",
            b"edit",
            b"bash",
            b"\" ",
            b"42,",
            b"3.14]",
            "🚀".as_bytes(),
            "你好".as_bytes(),
        ];
        for &s in defaults {
            tokens.push(s.to_vec());
        }
        for &s in extra_multi {
            tokens.push(s.to_vec());
        }
        let base_vocab_end = tokens.len();
        let eos0 = tokens.len() as i32;
        tokens.push(b"<|endoftext|>".to_vec());
        let eos1 = tokens.len() as i32;
        tokens.push(b"<|im_end|>".to_vec());
        let tc_open = tokens.len() as i32;
        tokens.push(b"<tool_call>".to_vec());
        let tc_close = tokens.len() as i32;
        tokens.push(b"</tool_call>".to_vec());
        let th_start = tokens.len() as i32;
        tokens.push(b"<think>".to_vec());
        let th_end = tokens.len() as i32;
        tokens.push(b"</think>".to_vec());

        let specials = SpecialTokenIds {
            base_vocab_end,
            eos_ids: [eos0, eos1],
            think_start_id: th_start,
            think_end_id: th_end,
            tool_call_open_id: tc_open,
            tool_call_close_id: tc_close,
        };
        let index = Arc::new(VocabGrammarIndex::from_token_fn(
            tokens.len(),
            specials,
            |tid| tokens[tid].as_slice(),
        ));
        Self {
            tokens,
            specials,
            index,
        }
    }

    pub(super) fn find(&self, bytes: &[u8]) -> i32 {
        self.tokens
            .iter()
            .position(|t| t.as_slice() == bytes)
            .unwrap_or_else(|| panic!("token not found: {:?}", String::from_utf8_lossy(bytes)))
            as i32
    }

    /// Feeds exact bytes token-by-token (using 1-byte tokens), asserting every byte is allowed!
    pub(super) fn feed_bytes_assert_allowed(&self, dec: &mut ConstrainedDecoder, bytes: &[u8]) {
        for (i, &b) in bytes.iter().enumerate() {
            let tid = b as i32;
            assert!(
                dec.allows_token(tid),
                "expected byte {:?} (0x{:02x}) at offset {i} of {:?} to be allowed",
                b as char,
                b,
                String::from_utf8_lossy(bytes)
            );
            dec.advance_token(tid);
        }
    }
}

pub(super) fn find_qwen4_tokenizer_dir() -> Option<String> {
    let candidates = [
        "/home/user/Qwen-C/weights",
        "../weights",
        "weights",
        "/home/user/models/Qwen4-35B",
    ];
    for dir in candidates {
        let p = Path::new(dir);
        if p.join("tiktoken.model").is_file() && p.join("tokenizer_config.json").is_file() {
            return Some(dir.to_string());
        }
    }
    None
}

#[test]
fn test_mode_a_json_object_and_thinking() {
    let sv = SyntheticVocab::new(&[]);
    // Thinking enabled (`in_thinking = true`)
    let mut dec = ConstrainedDecoder::new(
        sv.index.clone(),
        ConstraintMode::JsonObject,
        true,
        true,
    )
    .unwrap();

    // During `<think>`, normal text and `</think>` are allowed, EOS is forbidden!
    assert!(dec.allows_token(sv.find(b"hello")));
    assert!(dec.allows_token(sv.specials.think_end_id));
    assert!(!dec.allows_token(sv.specials.eos_ids[1]));
    assert!(!dec.allows_token(sv.specials.tool_call_open_id));

    dec.advance_token(sv.find(b"hello"));
    dec.advance_token(sv.specials.think_end_id);

    // Immediately after `</think>`, leading `\n\n` and `{` allowed; plain text & `[` & EOS forbidden!
    assert!(dec.allows_token(sv.find(b"\n\n")));
    assert!(dec.allows_token(b'{' as i32));
    assert!(dec.allows_token(sv.find(b"{\"")));
    assert!(!dec.allows_token(b'[' as i32));
    assert!(!dec.allows_token(sv.find(b"hello")));
    assert!(!dec.allows_token(sv.specials.eos_ids[1]));

    dec.advance_token(sv.find(b"\n\n"));
    // Stream complex nested JSON object using multi-byte & single-byte tokens + UTF-8 emoji!
    let json_sample = b"{\"a\":123,\"b\":-4.5e+2,\"c\":[true,false,null,{\"k\":\"hi\\n\\\"q\\\"\\u0041 \xF0\x9F\x9A\x80\"}]}";
    sv.feed_bytes_assert_allowed(&mut dec, json_sample);

    // After closing `}`, ONLY EOS is allowed — zero trailing whitespace so model stops immediately!
    assert!(dec.allows_token(sv.specials.eos_ids[1]));
    assert!(dec.allows_token(sv.specials.eos_ids[0]));
    assert!(!dec.allows_token(b'\n' as i32));
    assert!(!dec.allows_token(b' ' as i32));
    assert!(!dec.allows_token(sv.find(b"\n\n")));
    assert!(!dec.allows_token(sv.find(b"  ")));
    assert!(!dec.allows_token(b'{' as i32));
    assert!(!dec.allows_token(b',' as i32));
    assert!(!dec.allows_token(sv.find(b"hello")));
    let complete_popcount: u32 = dec
        .allowed_mask()
        .unwrap()
        .iter()
        .map(|w| w.count_ones())
        .sum();
    assert_eq!(
        complete_popcount, 2,
        "Complete state must allow ONLY the 2 EOS tokens"
    );

    // Verify bounded leading whitespace before `{`: cannot loop on whitespace before root JSON!
    let mut dec_ws = ConstrainedDecoder::new(
        sv.index.clone(),
        ConstraintMode::JsonObject,
        false,
        false,
    )
    .unwrap();
    assert!(dec_ws.allows_token(sv.find(b"\n\n")));
    dec_ws.advance_token(sv.find(b"\n\n"));
    assert!(dec_ws.allows_token(sv.find(b"  ")));
    dec_ws.advance_token(sv.find(b"  "));
    // 4 leading ws bytes consumed -> further whitespace FORBIDDEN, `{` required!
    assert!(!dec_ws.allows_token(b'\n' as i32));
    assert!(!dec_ws.allows_token(b' ' as i32));
    assert!(dec_ws.allows_token(b'{' as i32));
    assert!(dec_ws.allows_token(sv.find(b"{\"")));

    // Verify JSON is 100% valid
    let parsed: Value = serde_json::from_slice(json_sample).unwrap();
    assert!(parsed.is_object());
}

#[test]
fn test_mode_a_rejects_invalid_json_escapes_and_controls_and_utf8() {
    let sv = SyntheticVocab::new(&[]);
    let mut dec = ConstrainedDecoder::new(
        sv.index.clone(),
        ConstraintMode::JsonObject,
        false,
        false,
    )
    .unwrap();

    sv.feed_bytes_assert_allowed(&mut dec, b"{\"s\":\"");
    // Inside string: unescaped control chars (< 0x20) forbidden; valid UTF-8 allowed; stray 0x80/0xFF forbidden!
    assert!(!dec.allows_token(b'\n' as i32));
    assert!(!dec.allows_token(b'\t' as i32));
    assert!(!dec.allows_token(0x00));
    assert!(!dec.allows_token(0x80));
    assert!(!dec.allows_token(0xFF));
    assert!(dec.allows_token(sv.find(b"\\n")));
    assert!(dec.allows_token(sv.find(b"\\\"")));
    assert!(dec.allows_token(sv.find(b"\\u0041")));
    assert!(dec.allows_token(sv.find("🚀".as_bytes())));
    assert!(dec.allows_token(sv.find(b"\"}")));

    // Split 4-byte emoji across individual bytes
    let rocket = "🚀".as_bytes();
    dec.advance_token(rocket[0] as i32); // F0
    assert!(!dec.allows_token(b'"' as i32)); // Cannot close string mid-UTF8!
    assert!(!dec.allows_token(b'a' as i32));
    assert!(!dec.allows_token(0x80)); // F0 requires 0x90..=0xBF!
    assert!(dec.allows_token(rocket[1] as i32)); // 9F
    dec.advance_token(rocket[1] as i32);
    dec.advance_token(rocket[2] as i32);
    dec.advance_token(rocket[3] as i32);

    // Invalid escape `\x` must be rejected after `\`
    dec.advance_token(b'\\' as i32);
    assert!(dec.allows_token(b'n' as i32));
    assert!(dec.allows_token(b'u' as i32));
    assert!(!dec.allows_token(b'x' as i32));
    assert!(!dec.allows_token(b'a' as i32));
    dec.advance_token(b'u' as i32);
    assert!(dec.allows_token(b'0' as i32));
    assert!(dec.allows_token(b'f' as i32));
    assert!(!dec.allows_token(b'g' as i32));
    sv.feed_bytes_assert_allowed(&mut dec, b"0041\"}");
    assert!(dec.allows_token(sv.specials.eos_ids[1]));
}

#[test]
fn test_mode_b_nested_schema_required_additional_false_enum_const_anyof_refs() {
    let sv = SyntheticVocab::new(&[]);
    let schema = json!({
        "$defs": {
            "Tag": {
                "type": "string",
                "enum": ["bug", "feature", "chore"]
            },
            "Node": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "child": {
                        "anyOf": [
                            {"$ref": "#/$defs/Node"},
                            {"type": "null"}
                        ]
                    }
                },
                "required": ["id", "child"],
                "additionalProperties": false
            }
        },
        "type": "object",
        "properties": {
            "status": {"const": "ok"},
            "tag": {"$ref": "#/$defs/Tag"},
            "scores": {
                "type": "array",
                "items": {"type": "integer"},
                "minItems": 1,
                "maxItems": 3
            },
            "tree": {"$ref": "#/$defs/Node"},
            "note": {"type": ["string", "null"]}
        },
        "required": ["status", "tag", "scores", "tree"],
        "additionalProperties": false
    });

    let mut dec = ConstrainedDecoder::new(
        sv.index.clone(),
        ConstraintMode::JsonSchema(schema),
        false,
        false,
    )
    .unwrap();

    // Must start with `{`
    assert!(dec.allows_token(b'{' as i32));
    assert!(!dec.allows_token(b'[' as i32));
    dec.advance_token(b'{' as i32);

    // Cannot close `{}` because 4 required properties are missing!
    assert!(!dec.allows_token(b'}' as i32));
    assert!(dec.allows_token(b'"' as i32));
    dec.advance_token(b'"' as i32);

    // Only starting letters of listed properties (`s`, `t`, `n`) allowed; unlisted `x` forbidden!
    assert!(dec.allows_token(b's' as i32));
    assert!(dec.allows_token(b't' as i32));
    assert!(dec.allows_token(b'n' as i32));
    assert!(!dec.allows_token(b'x' as i32));

    // Emit `"status":"ok"` (const)
    sv.feed_bytes_assert_allowed(&mut dec, b"status\":");
    assert!(dec.allows_token(b'"' as i32));
    dec.advance_token(b'"' as i32);
    assert!(dec.allows_token(b'o' as i32));
    assert!(!dec.allows_token(b'e' as i32)); // Only "ok" allowed!
    sv.feed_bytes_assert_allowed(&mut dec, b"ok\"");

    // Still missing required fields -> `}` forbidden, `,` required!
    assert!(!dec.allows_token(b'}' as i32));
    assert!(dec.allows_token(b',' as i32));
    dec.advance_token(b',' as i32);

    // `"status"` already seen -> cannot emit `"status"` again, only `"scores"` starts with `s`!
    dec.advance_token(b'"' as i32);
    dec.advance_token(b's' as i32);
    assert!(dec.allows_token(b'c' as i32));
    assert!(!dec.allows_token(b't' as i32)); // duplicate `"status"` prevented!

    // `scores`: array with minItems=1, maxItems=3, items=integer
    sv.feed_bytes_assert_allowed(&mut dec, b"cores\":[");
    assert!(!dec.allows_token(b']' as i32)); // minItems=1!
    assert!(!dec.allows_token(b'"' as i32)); // items=integer!
    sv.feed_bytes_assert_allowed(&mut dec, b"10,-20,0");
    assert!(!dec.allows_token(b'.' as i32)); // integer, not float!
    assert!(!dec.allows_token(b',' as i32)); // maxItems=3 reached!
    assert!(dec.allows_token(b']' as i32));
    dec.advance_token(b']' as i32);

    // `tag`: enum ["bug", "feature", "chore"]
    sv.feed_bytes_assert_allowed(&mut dec, b",\"tag\":\"");
    assert!(dec.allows_token(b'b' as i32));
    assert!(dec.allows_token(b'f' as i32));
    assert!(dec.allows_token(b'c' as i32));
    assert!(!dec.allows_token(b'z' as i32));
    sv.feed_bytes_assert_allowed(&mut dec, b"feature\"");

    // `tree`: recursive `$ref` Node with `anyOf: [Node, null]`
    sv.feed_bytes_assert_allowed(
        &mut dec,
        b",\"tree\":{\"id\":1,\"child\":{\"id\":2,\"child\":null}}",
    );

    // Now all 4 required fields are present! Both `}` and `,` (for optional `note`) are allowed!
    assert!(dec.allows_token(b'}' as i32));
    assert!(dec.allows_token(b',' as i32));

    // Emit optional `note` with type `["string", "null"]`
    sv.feed_bytes_assert_allowed(&mut dec, b",\"note\":null");

    // All 5 properties emitted and `additionalProperties: false` -> `,` FORBIDDEN, ONLY `}` allowed!
    assert!(!dec.allows_token(b',' as i32));
    assert!(dec.allows_token(b'}' as i32));
    dec.advance_token(b'}' as i32);

    assert!(dec.allows_token(sv.specials.eos_ids[1]));
}

#[test]
fn test_mode_b_discriminated_oneof_and_allof_refs() {
    let sv = SyntheticVocab::new(&[]);
    let schema = json!({
        "$defs": {
            "Base": {
                "type": "object",
                "properties": {"version": {"const": 1}},
                "required": ["version"]
            }
        },
        "oneOf": [
            {
                "type": "object",
                "properties": {
                    "kind": {"const": "circle"},
                    "radius": {"type": "number"}
                },
                "required": ["kind", "radius"],
                "additionalProperties": false
            },
            {
                "allOf": [
                    {"$ref": "#/$defs/Base"},
                    {
                        "type": "object",
                        "properties": {
                            "kind": {"const": "rect"},
                            "width": {"type": "integer"}
                        },
                        "required": ["kind", "width"],
                        "additionalProperties": false
                    }
                ]
            }
        ]
    });

    // Branch 1: circle
    let mut d1 = ConstrainedDecoder::new(
        sv.index.clone(),
        ConstraintMode::JsonSchema(schema.clone()),
        false,
        false,
    )
    .unwrap();
    sv.feed_bytes_assert_allowed(&mut d1, b"{\"kind\":\"circle\",");
    // Now ONLY `radius` is valid (`width` and `version` must be rejected!)
    d1.advance_token(b'"' as i32);
    assert!(d1.allows_token(b'r' as i32));
    assert!(!d1.allows_token(b'w' as i32));
    assert!(!d1.allows_token(b'v' as i32));
    sv.feed_bytes_assert_allowed(&mut d1, b"radius\":3.5}");
    assert!(d1.allows_token(sv.specials.eos_ids[1]));

    // Branch 2: rect (with allOf merged `version: 1`!)
    let mut d2 = ConstrainedDecoder::new(
        sv.index.clone(),
        ConstraintMode::JsonSchema(schema),
        false,
        false,
    )
    .unwrap();
    sv.feed_bytes_assert_allowed(&mut d2, b"{\"kind\":\"rect\",\"width\":10");
    // Missing `version` from `allOf` -> cannot close `}` yet!
    assert!(!d2.allows_token(b'}' as i32));
    sv.feed_bytes_assert_allowed(&mut d2, b",\"version\":1}");
    assert!(d2.allows_token(sv.specials.eos_ids[1]));
}

#[test]
fn test_mode_b_additional_properties_schema_and_numeric_enum_prefix() {
    let sv = SyntheticVocab::new(&[]);
    let schema = json!({
        "type": "object",
        "properties": {
            "code": {"enum": [1, 10, 100]}
        },
        "required": ["code"],
        "additionalProperties": {"type": "boolean"}
    });
    let mut dec = ConstrainedDecoder::new(
        sv.index.clone(),
        ConstraintMode::JsonSchema(schema),
        false,
        false,
    )
    .unwrap();

    // Emit an extra unlisted property first (must be boolean!)
    sv.feed_bytes_assert_allowed(&mut dec, b"{\"extra\":");
    assert!(dec.allows_token(sv.find(b"true")));
    assert!(dec.allows_token(sv.find(b"false")));
    assert!(!dec.allows_token(b'1' as i32)); // additionalProperties requires boolean!
    dec.advance_token(sv.find(b"true"));

    // Still cannot close because required `code` is missing!
    assert!(!dec.allows_token(b'}' as i32));
    sv.feed_bytes_assert_allowed(&mut dec, b",\"code\":1");
    // Both `0` (for `10`) and `}` (for `1`) are allowed!
    assert!(dec.allows_token(b'0' as i32));
    assert!(dec.allows_token(b'}' as i32));
    dec.advance_token(b'}' as i32);
    assert!(dec.allows_token(sv.specials.eos_ids[1]));
}

#[test]
fn test_lru_mask_id_stability_and_spec_masks_for_drafts() {
    let sv = SyntheticVocab::new(&[]);
    let schema = json!({
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": { "s": { "type": "string" } },
                    "required": ["s"],
                    "additionalProperties": false
                }
            }
        },
        "required": ["items"],
        "additionalProperties": false
    });
    let mut dec = ConstrainedDecoder::new(
        sv.index.clone(),
        ConstraintMode::JsonSchema(schema),
        true,
        true,
    )
    .unwrap();

    // Inside <think>: static thinking mask ID stays constant across thinking tokens.
    assert!(dec.is_in_thinking());
    let (_, id_th0) = dec.allowed_mask_with_id().unwrap();
    assert_eq!(id_th0, MASK_ID_THINKING);
    dec.advance_token(sv.find(b"hello"));
    let (_, id_th1) = dec.allowed_mask_with_id().unwrap();
    assert_eq!(id_th1, MASK_ID_THINKING);
    dec.advance_token(sv.specials.think_end_id);
    assert!(!dec.is_in_thinking());

    // Enter first array element's string value: `"hello"` keeps exact same mask_id!
    sv.feed_bytes_assert_allowed(&mut dec, b"{\"items\":[{\"s\":\"");
    let (_, id_str0) = dec.allowed_mask_with_id().unwrap();
    assert!(id_str0 >= 2);
    dec.advance_token(sv.find(b"hello"));
    assert!(!dec.needs_mask_rebuild());
    let (_, id_str1) = dec.allowed_mask_with_id().unwrap();
    assert_eq!(
        id_str0, id_str1,
        "InString state must keep identical mask_id"
    );

    // Test non-mutating fill_spec_masks with 2 drafts: valid string token + close+comma.
    let drafts = [sv.find(b"world"), sv.find(b"\"}")];
    let mut out_ptrs = [std::ptr::null(); 3];
    let mut out_ids = [0u64; 3];
    dec.fill_spec_masks(&drafts, &mut out_ptrs, &mut out_ids);
    assert!(!out_ptrs[0].is_null() && out_ids[0] == id_str0);
    assert_eq!(
        out_ids[1], id_str0,
        "after normal string draft, row 1 shares row 0 mask_id"
    );
    assert!(!out_ptrs[2].is_null() && out_ids[2] != id_str0);
    // Verify committed state was NOT mutated by fill_spec_masks!
    assert_eq!(dec.allowed_mask_with_id().unwrap().1, id_str0);

    // Advance to second and third array elements: unbounded array count saturation must hit LRU!
    sv.feed_bytes_assert_allowed(&mut dec, b"\"},{\"s\":\"");
    let (_, id_elem2) = dec.allowed_mask_with_id().unwrap();
    sv.feed_bytes_assert_allowed(&mut dec, b"\"},{\"s\":\"");
    let (_, id_elem3) = dec.allowed_mask_with_id().unwrap();
    assert_eq!(
        id_elem2, id_elem3,
        "Unbounded array items must hit identical LRU mask_id"
    );
    assert_eq!(
        id_str0, id_elem2,
        "Unbounded array with minItems=0 saturates at 0 -> hits elem 0 mask_id"
    );
}

#[test]
fn test_deep_nesting_beyond_inline_frame_stack() {
    let sv = SyntheticVocab::new(&[]);
    let mut dec = ConstrainedDecoder::new(
        sv.index.clone(),
        ConstraintMode::JsonObject,
        false,
        false,
    )
    .unwrap();
    // Nest 12 levels deep (> INLINE_FRAMES = 8) to exercise inline->heap spill and pop back!
    let mut s = String::new();
    for _ in 0..12 {
        s.push_str("{\"a\":");
    }
    s.push_str("1");
    for _ in 0..12 {
        s.push('}');
    }
    sv.feed_bytes_assert_allowed(&mut dec, s.as_bytes());
    assert!(dec.allows_token(sv.specials.eos_ids[1]));
}

#[test]
fn test_json_schema_whitespace_loop_guard() {
    let sv = SyntheticVocab::new(&[]);
    let schema = json!({
        "type": "object",
        "properties": {
            "a": {"type": "integer"},
            "arr": {"type": "array", "items": {"type": "integer"}, "minItems": 1},
            "b": {"type": "string"}
        },
        "required": ["a", "arr", "b"],
        "additionalProperties": false
    });
    let mut dec = ConstrainedDecoder::new(
        sv.index.clone(),
        ConstraintMode::JsonSchema(schema.clone()),
        false,
        false,
    )
    .unwrap();

    // 1. ObjStart: up to MAX_CONSECUTIVE_WS_BYTES (8) ws bytes allowed, then ws MUST be masked OFF!
    sv.feed_bytes_assert_allowed(&mut dec, b"{\n       "); // 8 bytes ws
    assert!(!dec.allows_token(b' ' as i32));
    assert!(!dec.allows_token(b'\n' as i32));
    assert!(!dec.allows_token(b'\t' as i32));
    assert!(!dec.allows_token(sv.find(b"  ")));
    assert!(!dec.allows_token(sv.find(b"\n\n")));
    assert!(dec.allows_token(b'"' as i32)); // structural key start still allowed!

    // 2. Non-ws key resets ws_run = 0; ObjExpectColon allows up to 8 ws bytes, then forces `:`.
    sv.feed_bytes_assert_allowed(&mut dec, b"\"a\"        ");
    assert!(!dec.allows_token(b' ' as i32));
    assert!(!dec.allows_token(sv.find(b"  ")));
    assert!(dec.allows_token(b':' as i32));

    // 3. `:` resets ws_run = 0; ExpectValue allows up to 8 ws bytes, then forces integer start.
    sv.feed_bytes_assert_allowed(&mut dec, b":        ");
    assert!(!dec.allows_token(b' ' as i32));
    assert!(!dec.allows_token(b'\n' as i32));
    assert!(dec.allows_token(b'4' as i32));

    // 4. Number completes and resets ws_run = 0; ObjAfterValue caps ws at 8, forces `,` (`}` still forbidden).
    sv.feed_bytes_assert_allowed(&mut dec, b"42\n       ");
    assert!(!dec.allows_token(b' ' as i32));
    assert!(!dec.allows_token(b'\n' as i32));
    assert!(!dec.allows_token(b'}' as i32));
    assert!(dec.allows_token(b',' as i32));

    // 5. `,` resets ws_run = 0; ObjExpectKey caps ws at 8, forces `"`.
    sv.feed_bytes_assert_allowed(&mut dec, b",\n       ");
    assert!(!dec.allows_token(b' ' as i32));
    assert!(dec.allows_token(b'"' as i32));

    // 6. ArrStart and ArrAfterValue also enforce MAX_CONSECUTIVE_WS_BYTES.
    sv.feed_bytes_assert_allowed(&mut dec, b"\"arr\":[        ");
    assert!(!dec.allows_token(b' ' as i32));
    assert!(dec.allows_token(b'1' as i32));
    sv.feed_bytes_assert_allowed(&mut dec, b"1        ");
    assert!(!dec.allows_token(b' ' as i32));
    assert!(dec.allows_token(b']' as i32));
    assert!(dec.allows_token(b',' as i32));
    sv.feed_bytes_assert_allowed(&mut dec, b"],\"b\":\"");

    // 7. Inside a JSON string value, > 8 consecutive spaces MUST still be allowed!
    sv.feed_bytes_assert_allowed(&mut dec, b"            \"}");
    assert!(dec.allows_token(sv.specials.eos_ids[1]));

    // 8. Normal pretty-printed JSON with 6-space indentation (`\n      ` = 7 <= 8) passes cleanly!
    let mut pretty_dec = ConstrainedDecoder::new(
        sv.index.clone(),
        ConstraintMode::JsonSchema(schema),
        false,
        false,
    )
    .unwrap();
    let pretty = b"{\n  \"a\": 7,\n  \"arr\": [\n      1,\n      2\n  ],\n  \"b\": \"ok\"\n}";
    sv.feed_bytes_assert_allowed(&mut pretty_dec, pretty);
    assert!(pretty_dec.allows_token(sv.specials.eos_ids[1]));
    let parsed: Value = serde_json::from_slice(pretty).unwrap();
    assert_eq!(parsed["a"], json!(7));
}
