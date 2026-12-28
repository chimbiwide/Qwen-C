/// Real Qwen4 248,320-token vocabulary differential oracle, rollout, and sub-ms perf tests.

use std::sync::Arc;
use std::time::Instant;

use serde_json::{json, Value};

use crate::tokenizer::{Qwen4Tokenizer, THINK_END_ID, TOOL_CALL_OPEN_ID};

use super::pda::{JsonPdaState, StepOut};
use super::schema::CompiledGrammar;
use super::tests_json::find_qwen4_tokenizer_dir;
use super::trie::{get_bit, set_bit};
use super::vocab::EOS_IDS;
use super::{
    shared_vocab_index, ConstrainedDecoder, ConstraintMode, DecoderInner, JsonOuterState,
    VocabGrammarIndex,
};

fn brute_force_json_mask(
    vocab: &VocabGrammarIndex,
    grammar: &CompiledGrammar,
    states: &[JsonPdaState],
    allow_think_entry: bool,
) -> Vec<u32> {
    let mut mask = vec![0u32; vocab.mask_words];
    if allow_think_entry && vocab.specials.think_start_id >= 0 {
        set_bit(&mut mask, vocab.specials.think_start_id as u32);
    }
    for st in states {
        if st.can_accept_eos(grammar) {
            for &eid in &vocab.specials.eos_ids {
                if eid >= 0 {
                    set_bit(&mut mask, eid as u32);
                }
            }
        }
    }
    for tid in 0..vocab.specials.base_vocab_end {
        let bytes = vocab.token_bytes(tid as i32);
        if bytes.is_empty() {
            continue;
        }
        for st in states {
            if !matches!(st.step_bytes(grammar, bytes), StepOut::Dead) {
                set_bit(&mut mask, tid as u32);
                break;
            }
        }
    }
    mask
}

#[test]
fn test_real_qwen4_vocab_correctness_oracle_and_sub_ms_perf() {
    let Some(model_dir) = find_qwen4_tokenizer_dir() else {
        panic!("Qwen4 tiktoken.model not found in expected directories");
    };
    let tok = Qwen4Tokenizer::load(&model_dir).expect("load Qwen4Tokenizer");
    let t_build = Instant::now();
    let vocab = Arc::new(VocabGrammarIndex::build(&tok));
    let build_ms = t_build.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(vocab.vocab_size(), 248_320);
    assert_eq!(vocab.mask_words(), 248_320 / 32);

    // 1. Differential oracle verification: compare fast bitmask vs 248,320-token brute-force oracle
    //    at EVERY single step across diverse JSON Schema states (object, string, escapes, emoji UTF-8,
    //    integer, number, enum, array, bool, null, additionalProperties, Complete)!
    let schema = json!({
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "count": {"type": "integer"},
            "tags": {"type": "array", "items": {"enum": ["fast", "exact", "rust"]}},
            "meta": {
                "type": "object",
                "properties": {
                    "ok": {"type": "boolean"},
                    "score": {"type": "number"},
                    "opt": {"anyOf": [{"type": "string"}, {"type": "null"}]}
                },
                "required": ["ok", "score"],
                "additionalProperties": false
            }
        },
        "required": ["title", "count", "tags", "meta"],
        "additionalProperties": false
    });

    let sample_json = r#"{"title":"Hello \"Qwen4\"\n\u0041 🚀","count":42,"tags":["fast","rust"],"meta":{"ok":true,"score":99.5,"opt":null}}"#;
    let mut token_ids = Vec::new();
    tok.tokenize_segment(sample_json, false, &mut token_ids)
        .unwrap();

    let mut dec = ConstrainedDecoder::new(
        vocab.clone(),
        ConstraintMode::JsonSchema(schema.clone()),
        true,
        true,
    )
    .unwrap();

    // Thinking phase: 0 ns static mask
    let t_think = Instant::now();
    let m_think = dec.allowed_mask().unwrap();
    let think_us = t_think.elapsed().as_secs_f64() * 1e6;
    assert!(get_bit(m_think, THINK_END_ID));
    assert!(!get_bit(m_think, EOS_IDS[1]));
    dec.advance_token(THINK_END_ID);

    // Measure per-token bitmask latency AND verify bit-exact parity with brute-force oracle!
    let mut total_mask_ns = 0u128;
    let mut max_mask_ns = 0u128;
    for (i, &tid) in token_ids.iter().enumerate() {
        let t0 = Instant::now();
        let fast_mask = dec.allowed_mask().expect("constrained mask").to_vec();
        let dt = t0.elapsed().as_nanos();
        total_mask_ns += dt;
        if dt > max_mask_ns {
            max_mask_ns = dt;
        }
        assert_eq!(fast_mask.len(), 7760);
        assert!(
            get_bit(&fast_mask, tid),
            "real Qwen4 token #{i} (id={tid}, bytes={:?}) was unexpectedly masked out!",
            String::from_utf8_lossy(tok.decode_token_bytes(tid))
        );

        // Check exact 248,320-bit parity with brute-force oracle!
        if let DecoderInner::Json {
            ref grammar,
            outer:
                JsonOuterState::Active {
                    ref states,
                    allow_think_entry,
                },
        } = dec.inner
        {
            let oracle = brute_force_json_mask(&vocab, grammar, states, allow_think_entry);
            if fast_mask != oracle {
                // Find first disagreeing token for crisp diagnostics
                for w in 0..fast_mask.len() {
                    let diff = fast_mask[w] ^ oracle[w];
                    if diff != 0 {
                        let bit = diff.trailing_zeros() as usize;
                        let bad_tid = (w * 32 + bit) as i32;
                        panic!(
                            "ORACLE MISMATCH at step #{i} (before tok={tid:?}) on vocab tid={bad_tid} bytes={:?}: fast={} oracle={} states={:?}",
                            String::from_utf8_lossy(tok.decode_token_bytes(bad_tid)),
                            get_bit(&fast_mask, bad_tid),
                            get_bit(&oracle, bad_tid),
                            states
                        );
                    }
                }
            }
        }
        dec.advance_token(tid);
    }

    // Also check Complete state against brute-force oracle!
    let final_mask = dec.allowed_mask().unwrap().to_vec();
    assert!(get_bit(&final_mask, EOS_IDS[1]));
    if let DecoderInner::Json {
        ref grammar,
        outer:
            JsonOuterState::Active {
                ref states,
                allow_think_entry,
            },
    } = dec.inner
    {
        let oracle = brute_force_json_mask(&vocab, grammar, states, allow_think_entry);
        assert_eq!(final_mask, oracle, "Complete state oracle mismatch");
    }

    // Also check OpenObjKey (properties + additionalProperties: true) & `\` escape & mid-UTF8 against oracle!
    let open_schema = json!({
        "type": "object",
        "properties": {"id": {"type": "integer"}},
        "required": ["id"],
        "additionalProperties": {"type": "string"}
    });
    let mut open_dec = ConstrainedDecoder::new(
        vocab.clone(),
        ConstraintMode::JsonSchema(open_schema),
        false,
        false,
    )
    .unwrap();
    let mut open_toks = Vec::new();
    tok.tokenize_segment(r#"{"ext":"val\"\\x\u0041","id":7}"#, false, &mut open_toks)
        .unwrap();
    for &tid in &open_toks {
        let fast_mask = open_dec.allowed_mask().unwrap().to_vec();
        if let DecoderInner::Json {
            ref grammar,
            outer:
                JsonOuterState::Active {
                    ref states,
                    allow_think_entry,
                },
        } = open_dec.inner
        {
            let oracle = brute_force_json_mask(&vocab, grammar, states, allow_think_entry);
            assert_eq!(
                fast_mask, oracle,
                "OpenObjKey/escape oracle mismatch before tid={tid}"
            );
        }
        open_dec.advance_token(tid);
    }

    let avg_ms = (total_mask_ns as f64) / (token_ids.len() as f64) / 1e6;
    let max_ms = (max_mask_ns as f64) / 1e6;
    eprintln!(
        "[grammar perf] vocab=248320 build={build_ms:.1}ms | think_mask={think_us:.2}us | {} JSON-schema tokens avg={avg_ms:.3}ms/tok max={max_ms:.3}ms",
        token_ids.len()
    );
    // Assert sub-millisecond average AND peak in release mode (and <5ms avg in unoptimized debug)!
    let avg_limit_ms = if cfg!(debug_assertions) { 5.0 } else { 0.5 };
    assert!(
        avg_ms < avg_limit_ms,
        "per-token bitmask generation too slow: avg={avg_ms:.3}ms/tok (limit {avg_limit_ms:.1}ms)"
    );
    if !cfg!(debug_assertions) {
        assert!(
            max_ms < 1.0,
            "peak per-token bitmask generation exceeded 1ms: max={max_ms:.3}ms"
        );
    }
}

#[test]
fn test_real_qwen4_vocab_constrained_random_rollouts_100pct_valid() {
    let Some(model_dir) = find_qwen4_tokenizer_dir() else {
        panic!("Qwen4 tiktoken.model not found");
    };
    let tok = Qwen4Tokenizer::load(&model_dir).expect("load Qwen4Tokenizer");
    let vocab = shared_vocab_index(&tok);

    // Deterministic xorshift64 PRNG picking ONLY from tokens allowed by `ConstrainedDecoder`!
    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    let mut next_u64 = || -> u64 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    let schema = json!({
        "type": "object",
        "properties": {
            "action": {"enum": ["read", "write", "delete"]},
            "count": {"type": "integer"},
            "ok": {"type": "boolean"},
            "nested": {
                "type": "object",
                "properties": {
                    "tag": {"const": "v1"},
                    "val": {"type": ["number", "null"]}
                },
                "required": ["tag", "val"],
                "additionalProperties": false
            }
        },
        "required": ["action", "count", "ok", "nested"],
        "additionalProperties": false
    });

    // 1. Mode B (`json_schema`) constrained rollouts using real 248,320-token Qwen4 BPE tokens
    for trial in 0..8 {
        let mut dec = ConstrainedDecoder::new(
            vocab.clone(),
            ConstraintMode::JsonSchema(schema.clone()),
            false,
            false,
        )
        .unwrap();
        let mut out_bytes = Vec::new();
        let mut finished = false;
        for _step in 0..256 {
            let mask = dec.allowed_mask().unwrap();
            if get_bit(mask, EOS_IDS[1]) {
                dec.advance_token(EOS_IDS[1]);
                finished = true;
                break;
            }
            let mut allowed: Vec<i32> = Vec::new();
            let mut short_allowed: Vec<i32> = Vec::new();
            for (w_idx, &word) in mask.iter().enumerate() {
                let mut w = word;
                while w != 0 {
                    let b = w.trailing_zeros() as usize;
                    let tid = (w_idx * 32 + b) as i32;
                    let tb = tok.decode_token_bytes(tid);
                    if !tb.is_empty() && tb.len() <= 3 && tb.is_ascii() {
                        short_allowed.push(tid);
                    }
                    if allowed.len() < 4096 {
                        allowed.push(tid);
                    }
                    w &= w - 1;
                }
            }
            assert!(!allowed.is_empty(), "empty allowed mask on trial {trial}");
            let pool = if !short_allowed.is_empty() {
                &short_allowed
            } else {
                &allowed
            };
            let closing: Vec<i32> = pool
                .iter()
                .copied()
                .filter(|&tid| {
                    let b = tok.decode_token_bytes(tid);
                    b.contains(&b'"') || b.contains(&b'}') || b.contains(&b',') || b.contains(&b':')
                })
                .collect();
            let chosen = if !closing.is_empty() && (next_u64() % 3 != 0) {
                closing[(next_u64() as usize) % closing.len()]
            } else {
                pool[(next_u64() as usize) % pool.len()]
            };
            out_bytes.extend_from_slice(tok.decode_token_bytes(chosen));
            dec.advance_token(chosen);
        }
        assert!(
            finished,
            "rollout trial {trial} did not reach valid JSON completion; partial={:?}",
            String::from_utf8_lossy(&out_bytes)
        );
        let parsed: Value = serde_json::from_slice(&out_bytes).unwrap_or_else(|e| {
            panic!(
                "rollout trial {trial} produced invalid JSON ({e}): {:?}",
                String::from_utf8_lossy(&out_bytes)
            )
        });
        let obj = parsed.as_object().unwrap();
        assert_eq!(obj.len(), 4);
        assert!(matches!(
            obj["action"].as_str(),
            Some("read" | "write" | "delete")
        ));
        // RFC 8259 integer: may be i64/u64, or `-0` / >19-digit integer parsed by serde_json as exact integral f64
        let cnt = &obj["count"];
        assert!(
            cnt.is_i64()
                || cnt.is_u64()
                || cnt
                    .as_f64()
                    .map_or(false, |f| f.is_finite() && f.fract() == 0.0),
            "count was not an integer: {cnt:?} in {:?}",
            String::from_utf8_lossy(&out_bytes)
        );
        assert!(obj["ok"].is_boolean());
        let nested = obj["nested"].as_object().unwrap();
        assert_eq!(nested.len(), 2);
        assert_eq!(nested["tag"], json!("v1"));
        assert!(nested["val"].is_number() || nested["val"].is_null());
    }

    // 2. Mode C (`tool_choice: "required"`) rollout on real Qwen4 248,320-token vocab with thinking!
    let tools = vec![
        json!({"type": "function", "function": {"name": "search_code"}}),
        json!({"type": "function", "function": {"name": "run_tests"}}),
    ];
    let mut tc_dec = ConstrainedDecoder::from_request(
        vocab.clone(),
        None,
        Some(&json!("required")),
        Some(&tools),
        true,
        true,
    )
    .unwrap()
    .unwrap();
    // Think for 2 tokens, then close `</think>`
    assert!(!tc_dec.allows_token(EOS_IDS[1]));
    tc_dec.advance_token(100);
    tc_dec.advance_token(THINK_END_ID);

    let mut tc_out = Vec::new();
    let mut saw_open = false;
    for _ in 0..64 {
        if tc_dec.is_unconstrained() {
            break;
        }
        let mask = tc_dec.allowed_mask().unwrap();
        if get_bit(mask, TOOL_CALL_OPEN_ID) {
            saw_open = true;
            tc_dec.advance_token(TOOL_CALL_OPEN_ID);
            continue;
        }
        let mut allowed = Vec::new();
        for (w_idx, &word) in mask.iter().enumerate() {
            let mut w = word;
            while w != 0 {
                let b = w.trailing_zeros() as usize;
                allowed.push((w_idx * 32 + b) as i32);
                w &= w - 1;
            }
        }
        assert!(!allowed.is_empty());
        let chosen = allowed[(next_u64() as usize) % allowed.len()];
        tc_out.extend_from_slice(tok.decode_token_bytes(chosen));
        tc_dec.advance_token(chosen);
    }
    assert!(saw_open, "tool_choice=required never forced <tool_call>");
    assert!(
        tc_dec.is_unconstrained(),
        "tool_choice=required did not release after header"
    );
    let hdr = String::from_utf8_lossy(&tc_out);
    assert!(
        hdr.contains("<function=search_code>") || hdr.contains("<function=run_tests>"),
        "unexpected forced tool header: {hdr:?}"
    );
}
