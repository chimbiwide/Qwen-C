/// Mode C (`tool_choice`) synthetic edge-case, real-vocab oracle, spec-mask, and perf tests.

use std::time::Instant;

use serde_json::{json, Value};

use crate::tokenizer::{Qwen4Tokenizer, THINK_END_ID, TOOL_CALL_CLOSE_ID, TOOL_CALL_OPEN_ID};

use super::lexers::is_json_ws;
use super::tests_json::{find_qwen4_tokenizer_dir, SyntheticVocab};
use super::tool_choice::{
    ToolChoiceSpecCompiled, ToolChoiceState, MAX_TOOL_LEADING_NEWLINES, MAX_TOOL_LEADING_WS_BYTES,
};
use super::trie::{get_bit, set_bit};
use super::vocab::EOS_IDS;
use super::{
    shared_vocab_index, ConstrainedDecoder, ConstraintMode, DecoderInner, ToolConstraintSpec,
    VocabGrammarIndex,
};

#[test]
fn test_mode_c_tool_choice_required_and_forced_with_and_without_thinking() {
    let sv = SyntheticVocab::new(&[]);
    let tools = vec![
        json!({"type": "function", "function": {"name": "read_file"}}),
        json!({"type": "function", "function": {"name": "edit"}}),
    ];

    // 1. tool_choice: "required" WITH thinking (`in_thinking = true`)
    let mut dec = ConstrainedDecoder::from_request(
        sv.index.clone(),
        None,
        Some(&json!("required")),
        Some(&tools),
        true,
        true,
    )
    .unwrap()
    .unwrap();

    assert!(!dec.is_unconstrained());
    assert!(dec.allows_token(sv.find(b"hello")));
    assert!(dec.allows_token(sv.specials.think_end_id));
    assert!(!dec.allows_token(sv.specials.eos_ids[1]));
    dec.advance_token(sv.find(b"hello"));
    dec.advance_token(sv.specials.think_end_id);

    // After `</think>`: allows `\n` / `\n\n` and `<tool_call>`, forbids prose and EOS!
    assert!(dec.allows_token(sv.find(b"\n\n")));
    assert!(dec.allows_token(sv.specials.tool_call_open_id));
    assert!(!dec.allows_token(sv.find(b"hello")));
    assert!(!dec.allows_token(sv.specials.eos_ids[1]));

    dec.advance_token(sv.find(b"\n\n"));
    // After 2 newlines, only `<tool_call>` (or spaces up to 4 bytes, NOT a 3rd newline)!
    assert!(!dec.allows_token(b'\n' as i32));
    assert!(dec.allows_token(sv.specials.tool_call_open_id));
    dec.advance_token(sv.specials.tool_call_open_id);

    // Inside `<tool_call>`: must match `\n<function=(read_file|edit)>\n`!
    assert!(dec.allows_token(sv.find(b"\n<function=")));
    assert!(!dec.allows_token(sv.find(b"hello")));
    dec.advance_token(sv.find(b"\n<function="));

    // Only `read_file` or `edit` allowed, NOT `bash`!
    assert!(dec.allows_token(sv.find(b"read_file")));
    assert!(dec.allows_token(sv.find(b"edit")));
    assert!(!dec.allows_token(sv.find(b"bash")));
    dec.advance_token(sv.find(b"edit"));

    // Merged token `">\n<parameter="` must be allowed AND immediately release constraint!
    assert!(dec.allows_token(sv.find(b">\n<parameter=")));
    dec.advance_token(sv.find(b">\n<parameter="));
    assert!(dec.is_unconstrained());
    assert!(dec.allowed_mask().is_none());

    // 2. Forced named tool WITHOUT thinking (`in_thinking = false, allow_thinking = false`)
    let forced = json!({"type": "function", "function": {"name": "read_file"}});
    let mut dec2 = ConstrainedDecoder::from_request(
        sv.index.clone(),
        None,
        Some(&forced),
        Some(&tools),
        false,
        false,
    )
    .unwrap()
    .unwrap();

    assert!(!dec2.allows_token(sv.specials.think_start_id));
    assert!(!dec2.allows_token(sv.find(b"hello")));
    assert!(dec2.allows_token(sv.specials.tool_call_open_id));
    dec2.advance_token(sv.specials.tool_call_open_id);
    dec2.advance_token(sv.find(b"\n<function="));
    assert!(dec2.allows_token(sv.find(b"read_file")));
    assert!(!dec2.allows_token(sv.find(b"edit"))); // Forced to read_file ONLY!
    dec2.advance_token(sv.find(b"read_file"));
    dec2.advance_token(sv.find(b">\n"));
    assert!(dec2.is_unconstrained());

    // 3. Unconstrained requests return Ok(None)
    assert!(ConstrainedDecoder::from_request(
        sv.index.clone(),
        Some(&json!({"type": "text"})),
        Some(&json!("auto")),
        Some(&tools),
        false,
        false,
    )
    .unwrap()
    .is_none());
}

#[test]
fn test_mode_c_strict_tool_args_synthetic_edge_cases() {
    let sv = SyntheticVocab::new(&[
        b"<parameter=",
        b"</parameter>",
        b"\n</parameter>\n",
        b"</function>",
        b"</function>\n",
        b"\n</parameter>\n</function>\n",
        b"\n</parameter>\n<parameter=",
        b"deploy",
        b"ping",
    ]);

    // 1. Mixed tool list: `deploy` has strict schema; `ping` has NO parameters -> graceful fallback.
    let tools = vec![
        json!({
            "type": "function",
            "function": {
                "name": "deploy",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "kind": {"type": "string", "enum": ["bug", "bugfix"]},
                        "ver": {"const": "v1"},
                        "count": {"type": "integer"},
                        "note": {"type": "string"}
                    },
                    "required": ["kind", "ver", "count"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "ping"
            }
        }),
    ];

    // 1a. Selecting `ping` releases immediately after `<function=ping>\n`.
    let mut dec_ping = ConstrainedDecoder::from_request(
        sv.index.clone(),
        None,
        Some(&json!("required")),
        Some(&tools),
        false,
        false,
    )
    .unwrap()
    .unwrap();
    dec_ping.advance_token(sv.specials.tool_call_open_id);
    sv.feed_bytes_assert_allowed(&mut dec_ping, b"\n<function=ping>\n");
    assert!(dec_ping.is_unconstrained());

    // 1b. Selecting `deploy` enforces all strict parameter constraints + allow_multiple=true!
    let mut dec = ConstrainedDecoder::from_request(
        sv.index.clone(),
        None,
        Some(&json!("required")),
        Some(&tools),
        false,
        false,
    )
    .unwrap()
    .unwrap();
    dec.advance_token(sv.specials.tool_call_open_id);
    sv.feed_bytes_assert_allowed(&mut dec, b"\n<function=deploy>\n");
    assert!(!dec.is_unconstrained());

    // `</function>` forbidden while required params are missing!
    assert!(!dec.allows_token(sv.find(b"</function>")));
    assert!(dec.allows_token(sv.find(b"<parameter=")));
    dec.advance_token(sv.find(b"<parameter="));

    // Invalid param name `x` masked OFF; valid prefixes `k`, `v`, `c`, `n` allowed.
    assert!(!dec.allows_token(b'x' as i32));
    assert!(dec.allows_token(b'k' as i32));
    assert!(dec.allows_token(b'v' as i32));
    assert!(dec.allows_token(b'c' as i32));
    assert!(dec.allows_token(b'n' as i32));

    // Prefix-overlapping raw enum: `"bug"` allows both `'f'` (for `"bugfix"`) and `'\n'` (close `"bug"`).
    sv.feed_bytes_assert_allowed(&mut dec, b"kind>\nbug");
    assert!(dec.allows_token(b'f' as i32));
    assert!(dec.allows_token(b'\n' as i32));
    assert!(!dec.allows_token(b'x' as i32));
    sv.feed_bytes_assert_allowed(&mut dec, b"fix\n</parameter>\n");

    // Duplicate `kind` forbidden!
    dec.advance_token(sv.find(b"<parameter="));
    assert!(!dec.allows_token(b'k' as i32));
    sv.feed_bytes_assert_allowed(&mut dec, b"ver>\n");
    assert!(dec.allows_token(b'v' as i32));
    assert!(!dec.allows_token(b'"' as i32)); // raw unquoted const, NOT JSON quoted!
    sv.feed_bytes_assert_allowed(&mut dec, b"v1\n</parameter>\n");

    // Integer `count`: rejects float `.` and non-digits; merged `\n</parameter>\n</function>\n` IS allowed
    // because `count` is the final required parameter!
    sv.feed_bytes_assert_allowed(&mut dec, b"<parameter=count>\n");
    assert!(!dec.allows_token(b'"' as i32));
    assert!(!dec.allows_token(b'a' as i32));
    sv.feed_bytes_assert_allowed(&mut dec, b"42");
    assert!(!dec.allows_token(b'.' as i32));
    assert!(dec.allows_token(sv.find(b"\n</parameter>\n</function>\n")));
    assert!(dec.allows_token(sv.find(b"\n</parameter>\n<parameter=")));
    dec.advance_token(sv.find(b"\n</parameter>\n<parameter="));

    // Optional open string `note`: forbids `</function>`, `</tool_call>`, EOS; allows mid-line `</parameter>` & split emoji!
    sv.feed_bytes_assert_allowed(&mut dec, b"note>\n");
    assert!(!dec.allows_token(sv.find(b"</function>")));
    assert!(!dec.allows_token(sv.specials.tool_call_close_id));
    assert!(!dec.allows_token(sv.specials.eos_ids[1]));
    sv.feed_bytes_assert_allowed(&mut dec, b"inline </parameter> ok ");
    // Split 4-byte emoji byte-by-byte
    let rocket = "🚀".as_bytes();
    dec.advance_token(rocket[0] as i32);
    assert!(!dec.allows_token(b'\n' as i32)); // cannot break mid-UTF8!
    assert!(dec.allows_token(rocket[1] as i32));
    sv.feed_bytes_assert_allowed(&mut dec, &rocket[1..]);
    // Feeding `</function` is allowed until `>` (which MUST be forbidden!)
    sv.feed_bytes_assert_allowed(&mut dec, b"\n</function");
    assert!(!dec.allows_token(b'>' as i32));
    assert!(dec.allows_token(b'_' as i32));
    sv.feed_bytes_assert_allowed(&mut dec, b"_ok");
    // Merged close token finishes `note` + `</function>\n`!
    assert!(dec.allows_token(sv.find(b"\n</parameter>\n</function>\n")));
    dec.advance_token(sv.find(b"\n</parameter>\n</function>\n"));

    // After `</function>\n`: `</tool_call>` allowed, EOS still forbidden!
    assert!(dec.allows_token(sv.specials.tool_call_close_id));
    assert!(!dec.allows_token(sv.specials.eos_ids[1]));
    dec.advance_token(sv.specials.tool_call_close_id);

    // `allow_multiple == true`: BOTH EOS and `\n<tool_call>` allowed!
    assert!(dec.allows_token(sv.specials.eos_ids[1]));
    assert!(dec.allows_token(sv.specials.tool_call_open_id));
    assert!(dec.allows_token(b'\n' as i32));
    dec.advance_token(b'\n' as i32);
    dec.advance_token(sv.specials.tool_call_open_id);
    // Second constrained tool call works identically!
    sv.feed_bytes_assert_allowed(
        &mut dec,
        b"\n<function=deploy>\n<parameter=kind>\nbug\n</parameter>\n<parameter=ver>\nv1\n</parameter>\n<parameter=count>\n1\n</parameter>\n</function>\n",
    );
    dec.advance_token(sv.specials.tool_call_close_id);
    assert!(dec.allows_token(sv.specials.eos_ids[1]));

    // 2. Forced single tool (`allow_multiple == false`) + empty string parameter variants.
    let forced = json!({"type": "function", "function": {"name": "deploy"}});
    let mut dec_forced = ConstrainedDecoder::from_request(
        sv.index.clone(),
        None,
        Some(&forced),
        Some(&tools),
        false,
        false,
    )
    .unwrap()
    .unwrap();
    dec_forced.advance_token(sv.specials.tool_call_open_id);
    sv.feed_bytes_assert_allowed(
        &mut dec_forced,
        b"\n<function=deploy>\n<parameter=kind>\nbug\n</parameter>\n<parameter=ver>\nv1\n</parameter>\n<parameter=count>\n0\n</parameter>\n<parameter=note></parameter>\n</function>\n",
    );
    dec_forced.advance_token(sv.specials.tool_call_close_id);
    // `allow_multiple == false` -> ONLY EOS allowed, `<tool_call>` and `\n` forbidden!
    assert!(dec_forced.allows_token(sv.specials.eos_ids[1]));
    assert!(!dec_forced.allows_token(sv.specials.tool_call_open_id));
    assert!(!dec_forced.allows_token(b'\n' as i32));

    // 3. Zero-argument strict tool (`strict_args: true`, `properties: {}`) immediately forces `</function>`.
    let mut dec_zero = ConstrainedDecoder::new(
        sv.index.clone(),
        ConstraintMode::ToolChoiceStrict {
            tools: vec![ToolConstraintSpec {
                name: "ping".to_string(),
                parameters_schema: Some(json!({"type": "object", "properties": {}})),
                strict_args: true,
            }],
            allow_multiple: false,
        },
        false,
        false,
    )
    .unwrap();
    dec_zero.advance_token(sv.specials.tool_call_open_id);
    sv.feed_bytes_assert_allowed(&mut dec_zero, b"\n<function=ping>\n");
    assert!(!dec_zero.allows_token(sv.find(b"<parameter=")));
    assert!(dec_zero.allows_token(sv.find(b"</function>\n")));
    dec_zero.advance_token(sv.find(b"</function>\n"));
    dec_zero.advance_token(sv.specials.tool_call_close_id);
    assert!(dec_zero.allows_token(sv.specials.eos_ids[1]));

    // 4. Explicit `additionalProperties: true` (`strict_args: false`) allows unlisted params
    //    while still preventing duplicate known params and enforcing required params.
    let mut dec_add = ConstrainedDecoder::new(
        sv.index.clone(),
        ConstraintMode::ToolChoiceStrict {
            tools: vec![ToolConstraintSpec {
                name: "deploy".to_string(),
                parameters_schema: Some(json!({
                    "type": "object",
                    "properties": {"count": {"type": "integer"}},
                    "required": ["count"],
                    "additionalProperties": true
                })),
                strict_args: false,
            }],
            allow_multiple: false,
        },
        false,
        false,
    )
    .unwrap();
    dec_add.advance_token(sv.specials.tool_call_open_id);
    sv.feed_bytes_assert_allowed(
        &mut dec_add,
        b"\n<function=deploy>\n<parameter=extra_flag>\nyes\n</parameter>\n",
    );
    // Required `count` still missing -> `</function>` forbidden!
    assert!(!dec_add.allows_token(sv.find(b"</function>")));
    sv.feed_bytes_assert_allowed(&mut dec_add, b"<parameter=count>\n5\n</parameter>\n");
    // Duplicate known `count` must be rejected at `>`!
    sv.feed_bytes_assert_allowed(&mut dec_add, b"<parameter=count");
    assert!(!dec_add.allows_token(b'>' as i32));
    // But `count2>` (distinct unknown key) IS allowed!
    sv.feed_bytes_assert_allowed(&mut dec_add, b"2>\nhello\n</parameter>\n</function>\n");
    dec_add.advance_token(sv.specials.tool_call_close_id);
    assert!(dec_add.allows_token(sv.specials.eos_ids[1]));
}

fn brute_force_tool_mask(
    vocab: &VocabGrammarIndex,
    spec: &ToolChoiceSpecCompiled,
    state: &ToolChoiceState,
) -> Vec<u32> {
    let mut mask = vec![0u32; vocab.mask_words];
    match state {
        ToolChoiceState::Thinking => {
            mask.copy_from_slice(&vocab.mask_thinking);
        }
        ToolChoiceState::Released => {
            mask.fill(u32::MAX);
        }
        ToolChoiceState::BeforeToolCall {
            ws_used,
            nl_used,
            allow_think_entry,
        } => {
            if vocab.specials.tool_call_open_id >= 0 {
                set_bit(&mut mask, vocab.specials.tool_call_open_id as u32);
            }
            if *allow_think_entry && *ws_used == 0 && vocab.specials.think_start_id >= 0 {
                set_bit(&mut mask, vocab.specials.think_start_id as u32);
            }
            for tid in 0..vocab.specials.base_vocab_end {
                let bytes = vocab.token_bytes(tid as i32);
                if bytes.is_empty() {
                    continue;
                }
                let mut w = *ws_used;
                let mut nl = *nl_used;
                let mut ok = true;
                for &b in bytes {
                    if !is_json_ws(b) || w >= MAX_TOOL_LEADING_WS_BYTES {
                        ok = false;
                        break;
                    }
                    w += 1;
                    if b == b'\n' {
                        nl += 1;
                        if nl > MAX_TOOL_LEADING_NEWLINES {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    set_bit(&mut mask, tid as u32);
                }
            }
        }
        _ => {
            if matches!(state, ToolChoiceState::AfterFuncClose { .. })
                && vocab.specials.tool_call_close_id >= 0
            {
                set_bit(&mut mask, vocab.specials.tool_call_close_id as u32);
            }
            if matches!(state, ToolChoiceState::AfterToolCall { .. }) {
                for &eid in &vocab.specials.eos_ids {
                    if eid >= 0 {
                        set_bit(&mut mask, eid as u32);
                    }
                }
                if spec.allow_multiple && vocab.specials.tool_call_open_id >= 0 {
                    set_bit(&mut mask, vocab.specials.tool_call_open_id as u32);
                }
            }
            for tid in 0..vocab.specials.base_vocab_end {
                let bytes = vocab.token_bytes(tid as i32);
                if bytes.is_empty() {
                    continue;
                }
                if spec.step_state_bytes(state, bytes).is_some() {
                    set_bit(&mut mask, tid as u32);
                }
            }
        }
    }
    mask
}

fn find_exact_vocab_token(vocab: &VocabGrammarIndex, bytes: &[u8]) -> i32 {
    (0..vocab.specials.base_vocab_end as i32)
        .find(|&tid| vocab.token_bytes(tid) == bytes)
        .unwrap_or_else(|| {
            panic!(
                "exact token not found in vocab: {:?}",
                String::from_utf8_lossy(bytes)
            )
        })
}

fn feed_ascii_bytes_vocab(vocab: &VocabGrammarIndex, dec: &mut ConstrainedDecoder, bytes: &[u8]) {
    for (i, &b) in bytes.iter().enumerate() {
        let tid = find_exact_vocab_token(vocab, &[b]);
        assert!(
            dec.allows_token(tid),
            "expected byte {:?} at offset {i} of {:?} to be allowed",
            b as char,
            String::from_utf8_lossy(bytes)
        );
        dec.advance_token(tid);
    }
}

#[test]
fn test_real_qwen4_vocab_strict_tool_args_oracle_spec_and_sub_ms_perf() {
    let Some(model_dir) = find_qwen4_tokenizer_dir() else {
        panic!("Qwen4 tiktoken.model not found in expected directories");
    };
    let tok = Qwen4Tokenizer::load(&model_dir).expect("load Qwen4Tokenizer");
    let vocab = shared_vocab_index(&tok);

    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "deploy_service",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string"},
                    "replicas": {"type": "integer"},
                    "cpu_limit": {"type": "number"},
                    "dry_run": {"type": "boolean"},
                    "env": {"type": "string", "enum": ["dev", "staging", "prod"]},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "config": {
                        "type": "object",
                        "properties": {
                            "port": {"type": "integer"},
                            "tls": {"type": "boolean"}
                        },
                        "required": ["port"],
                        "additionalProperties": false
                    },
                    "notes": {"type": "string"}
                },
                "required": ["service", "replicas", "cpu_limit", "dry_run", "env", "tags", "config"],
                "additionalProperties": false
            }
        }
    })];

    // 1. Negative constraint checks at exact real-vocab byte boundaries:
    let mut neg = ConstrainedDecoder::from_request(
        vocab.clone(),
        None,
        Some(&json!("required")),
        Some(&tools),
        false,
        false,
    )
    .unwrap()
    .unwrap();
    let tok_lt_slash = (0..vocab.specials.base_vocab_end as i32)
        .find(|&tid| vocab.token_bytes(tid).starts_with(b"</"))
        .expect("vocab contains '</' token");
    let tok_u = find_exact_vocab_token(&vocab, b"u");
    let tok_r = find_exact_vocab_token(&vocab, b"r");
    let tok_a = find_exact_vocab_token(&vocab, b"a");
    let tok_dot = find_exact_vocab_token(&vocab, b".");
    let tok_quote = find_exact_vocab_token(&vocab, b"\"");
    let tok_gt = find_exact_vocab_token(&vocab, b">");
    let tok_1 = find_exact_vocab_token(&vocab, b"1");
    let tok_q = find_exact_vocab_token(&vocab, b"q");
    let tok_y = find_exact_vocab_token(&vocab, b"y");

    assert!(neg.allows_token(TOOL_CALL_OPEN_ID));
    neg.advance_token(TOOL_CALL_OPEN_ID);
    feed_ascii_bytes_vocab(&vocab, &mut neg, b"\n<function=deploy_service>\n");

    // `</function>` masked OFF while required parameters are missing!
    assert!(!neg.allows_token(tok_lt_slash));

    // Invalid parameter name masked OFF right after `<parameter=`!
    feed_ascii_bytes_vocab(&vocab, &mut neg, b"<parameter=");
    assert!(!neg.allows_token(tok_u)); // no parameter starts with `u`
    assert!(neg.allows_token(tok_r)); // `replicas` is valid

    // Invalid integer values masked OFF for `replicas`!
    feed_ascii_bytes_vocab(&vocab, &mut neg, b"replicas>\n");
    assert!(!neg.allows_token(tok_a));
    assert!(!neg.allows_token(tok_quote));
    feed_ascii_bytes_vocab(&vocab, &mut neg, b"3");
    assert!(!neg.allows_token(tok_dot)); // integer, not float!
    feed_ascii_bytes_vocab(&vocab, &mut neg, b"\n</parameter>\n");

    // Still missing required params -> `</function>` STILL masked OFF!
    assert!(!neg.allows_token(tok_lt_slash));

    // Duplicate `replicas` masked OFF!
    feed_ascii_bytes_vocab(&vocab, &mut neg, b"<parameter=");
    assert!(!neg.allows_token(tok_r)); // `replicas` already seen!

    // Invalid boolean values masked OFF for `dry_run`!
    feed_ascii_bytes_vocab(&vocab, &mut neg, b"dry_run>\n");
    assert!(!neg.allows_token(tok_y)); // "yes" forbidden
    assert!(!neg.allows_token(tok_1)); // "1" forbidden
    feed_ascii_bytes_vocab(&vocab, &mut neg, b"false\n</parameter>\n");

    // Invalid enum values masked OFF for `env`!
    feed_ascii_bytes_vocab(&vocab, &mut neg, b"<parameter=env>\n");
    assert!(!neg.allows_token(tok_q)); // "qa" forbidden
    assert!(!neg.allows_token(tok_quote)); // JSON-quoted `"prod"` forbidden (raw enum!)
    feed_ascii_bytes_vocab(&vocab, &mut neg, b"prod\n</parameter>\n");

    // Invalid array item masked OFF for `tags` (`array` of `string`)!
    feed_ascii_bytes_vocab(&vocab, &mut neg, b"<parameter=tags>\n[");
    assert!(!neg.allows_token(tok_1)); // numbers forbidden in string array!
    assert!(neg.allows_token(tok_quote));
    feed_ascii_bytes_vocab(&vocab, &mut neg, b"\"edge\"]\n</parameter>\n");

    // Inside open `string` parameter `service`: `</tool_call>`, EOS, and `</function>` completion masked OFF!
    feed_ascii_bytes_vocab(&vocab, &mut neg, b"<parameter=service>\n");
    assert!(!neg.allows_token(TOOL_CALL_CLOSE_ID));
    assert!(!neg.allows_token(EOS_IDS[1]));
    feed_ascii_bytes_vocab(&vocab, &mut neg, b"api</function");
    assert!(!neg.allows_token(tok_gt)); // completing `</function>` forbidden!
    feed_ascii_bytes_vocab(&vocab, &mut neg, b"_v1\n</parameter>\n");

    // 2. Full end-to-end real Qwen4 BPE rollout + 248,320-bit brute-force oracle + sub-ms perf + tools.rs parse!
    let inner_text = "\n<function=deploy_service>\n\
        <parameter=service>\napi-gateway 🚀\n</parameter>\n\
        <parameter=replicas>\n3\n</parameter>\n\
        <parameter=cpu_limit>\n1.5\n</parameter>\n\
        <parameter=dry_run>\nfalse\n</parameter>\n\
        <parameter=env>\nprod\n</parameter>\n\
        <parameter=tags>\n[\"edge\", \"v2\"]\n</parameter>\n\
        <parameter=config>\n{\"port\": 8443, \"tls\": true}\n</parameter>\n\
        <parameter=notes>\nrollout ready\n</parameter>\n\
        </function>\n";

    let mut inner_toks = Vec::new();
    tok.tokenize_segment(inner_text, false, &mut inner_toks)
        .unwrap();

    let mut full_seq = Vec::with_capacity(inner_toks.len() + 3);
    full_seq.push(TOOL_CALL_OPEN_ID);
    full_seq.extend_from_slice(&inner_toks);
    full_seq.push(TOOL_CALL_CLOSE_ID);
    full_seq.push(EOS_IDS[1]);

    let mut dec = ConstrainedDecoder::from_request(
        vocab.clone(),
        None,
        Some(&json!("required")),
        Some(&tools),
        true,
        true,
    )
    .unwrap()
    .unwrap();

    // Exit `<think>` first
    assert!(dec.is_in_thinking());
    dec.advance_token(THINK_END_ID);

    // Speculative MTP `fill_spec_masks` check across multiple real-BPE draft windows WITHOUT mutating committed state!
    let mut total_mask_ns = 0u128;
    let mut max_mask_ns = 0u128;
    let mut spec_windows_checked = 0usize;

    for (i, &tid) in full_seq.iter().enumerate() {
        let t0 = Instant::now();
        let fast_mask = dec.allowed_mask().expect("strict tool mask").to_vec();
        let dt = t0.elapsed().as_nanos();
        total_mask_ns += dt;
        if dt > max_mask_ns {
            max_mask_ns = dt;
        }
        assert!(
            get_bit(&fast_mask, tid),
            "real Qwen4 tool token #{i} (id={tid}, bytes={:?}) was masked out!",
            String::from_utf8_lossy(tok.decode_token_bytes(tid))
        );

        // Bit-exact 248,320-token differential oracle verification!
        if let DecoderInner::ToolChoice(ref tc) = dec.inner {
            let oracle = brute_force_tool_mask(&vocab, &tc.spec, &tc.state);
            if fast_mask != oracle {
                for w in 0..fast_mask.len() {
                    let diff = fast_mask[w] ^ oracle[w];
                    if diff != 0 {
                        let bit = diff.trailing_zeros() as usize;
                        let bad_tid = (w * 32 + bit) as i32;
                        panic!(
                            "TOOL ORACLE MISMATCH at step #{i} (before tok={tid}) on vocab tid={bad_tid} bytes={:?}: fast={} oracle={} state={:?}",
                            String::from_utf8_lossy(tok.decode_token_bytes(bad_tid)),
                            get_bit(&fast_mask, bad_tid),
                            get_bit(&oracle, bad_tid),
                            tc.state
                        );
                    }
                }
            }
        }

        // Exercise `fill_spec_masks` across header, param headers, typed values, param close, `</function>`, `</tool_call>`!
        if i == 0 || i == 2 || i == inner_toks.len() / 2 || i == full_seq.len().saturating_sub(5) {
            let rem = &full_seq[i..full_seq.len().min(i + 5)];
            if rem.len() >= 2 {
                let drafts = &rem[..rem.len() - 1];
                let saved_id = dec.allowed_mask_with_id().unwrap().1;
                let mut out_ptrs = vec![std::ptr::null(); drafts.len() + 1];
                let mut out_ids = vec![0u64; drafts.len() + 1];
                dec.fill_spec_masks(drafts, &mut out_ptrs, &mut out_ids);
                for (j, &dtok) in rem.iter().enumerate() {
                    assert!(
                        !out_ptrs[j].is_null(),
                        "spec row {j} null at step {i} (dtok={dtok})"
                    );
                    let row_slice =
                        unsafe { std::slice::from_raw_parts(out_ptrs[j], vocab.mask_words()) };
                    assert!(
                        get_bit(row_slice, dtok),
                        "spec row {j} rejected valid real BPE draft token {dtok} ({:?}) at step {i}",
                        String::from_utf8_lossy(tok.decode_token_bytes(dtok))
                    );
                }
                // Verify committed state was NOT mutated by `fill_spec_masks`!
                assert_eq!(dec.allowed_mask_with_id().unwrap().1, saved_id);
                spec_windows_checked += 1;
            }
        }

        dec.advance_token(tid);
    }
    assert!(spec_windows_checked >= 3);
    assert!(dec.is_unconstrained());

    // 3. Parse emitted inner text with BOTH `crate::tools::parse_tool_call_inner` AND `StreamingToolCallParser`!
    let parsed = crate::tools::parse_tool_call_inner(inner_text, Some(&tools))
        .expect("parse_tool_call_inner must parse constrained output cleanly");
    assert_eq!(parsed.name, "deploy_service");
    let parsed_args: Value = serde_json::from_str(&parsed.arguments_json).unwrap();
    assert_eq!(
        parsed_args,
        json!({
            "service": "api-gateway 🚀",
            "replicas": 3,
            "cpu_limit": 1.5,
            "dry_run": false,
            "env": "prod",
            "tags": ["edge", "v2"],
            "config": {"port": 8443, "tls": true},
            "notes": "rollout ready"
        })
    );

    let mut stream_parser = crate::tools::StreamingToolCallParser::new(
        0,
        "call_strict_1".to_string(),
        Some(&tools),
    );
    let mut utf8_dec = crate::tokenizer::Utf8StreamDecoder::default();
    let mut scratch = String::new();
    for &tid in &inner_toks {
        let chunk = utf8_dec.push_str(tok.decode_token_bytes(tid), &mut scratch);
        let _ = stream_parser.push(chunk);
    }
    let tail = utf8_dec.flush_into(&mut scratch);
    if !tail.is_empty() {
        let _ = stream_parser.push(tail);
    }
    let finished = stream_parser
        .finish()
        .expect("StreamingToolCallParser must finish constrained output cleanly");
    assert_eq!(finished.name, "deploy_service");
    assert_eq!(
        serde_json::from_str::<Value>(&finished.arguments_json).unwrap(),
        parsed_args
    );

    let avg_ms = (total_mask_ns as f64) / (full_seq.len() as f64) / 1e6;
    let max_ms = (max_mask_ns as f64) / 1e6;
    eprintln!(
        "[grammar strict-tool perf] {} real Qwen4 tokens avg={avg_ms:.3}ms/tok max={max_ms:.3}ms",
        full_seq.len()
    );
    let avg_limit_ms = if cfg!(debug_assertions) { 5.0 } else { 0.5 };
    assert!(
        avg_ms < avg_limit_ms,
        "strict tool mask build too slow: avg={avg_ms:.3}ms/tok (limit {avg_limit_ms:.1}ms)"
    );
    if !cfg!(debug_assertions) {
        assert!(
            max_ms < 1.0,
            "strict tool peak mask build exceeded 1ms: max={max_ms:.3}ms"
        );
    }
}
