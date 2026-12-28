use serde_json::Value;
use std::sync::atomic::{AtomicU64, Ordering};

use super::router::unix_micros;
use crate::chat::{
    encode_chat_tokens_with_sys_prefix, extract_image_parts_in_order, normalize_messages,
    normalize_thinking_controls,
};
use crate::ffi::{PreppedImage, QwSampling, SamplingExt, QW_MAX_LOGIT_BIAS, QW_MAX_TOP_LOGPROBS};
use crate::tokenizer::{Qwen4Tokenizer, IMAGE_TOKEN_ID, VOCAB_SIZE};
use crate::vision::{load_image_bytes, preprocess_images_parallel, VISION_MAX_IMAGES_PER_REQ};

fn next_random_seed(counter: &AtomicU64) -> u64 {
    let mut z = (unix_micros() as u64)
        ^ counter
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    let out = z ^ (z >> 31);
    if out == 0 {
        1
    } else {
        out
    }
}

pub fn next_call_id(counter: &AtomicU64) -> String {
    let a = next_random_seed(counter);
    let b = next_random_seed(counter);
    format!("call_{a:016x}{:08x}", b & 0xFFFF_FFFF)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum OptField<T> {
    Missing,
    Null,
    Value(T),
}

#[derive(Debug, Clone)]
pub(super) struct RawSampling {
    pub temperature: OptField<f32>,
    pub top_p: OptField<f32>,
    pub top_k: OptField<i32>,
    pub min_p: OptField<f32>,
    pub presence_penalty: OptField<f32>,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub bias_ids: Vec<i32>,
    pub bias_vals: Vec<f32>,
    pub seed: u64,
}

impl RawSampling {
    /// Resolves omitted sampling parameters using official Qwen4-35B-A3B mode-aware defaults:
    /// - Non-thinking (`off`): `temperature=0.7, top_p=0.80, top_k=20, min_p=0.0, presence_penalty=1.5`
    /// - Thinking (`low`/`high`/`xhigh`): `temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.5`
    /// Explicit caller values (including `presence_penalty=0.0`) always win; when `temperature <= 0.0`
    /// (greedy decoding), omitted `presence_penalty` stays `0.0` so greedy argmax is never perturbed.
    pub(super) fn resolve(&self, effective_effort: &str) -> QwSampling {
        let is_off = effective_effort == "off";
        let temperature = match self.temperature {
            OptField::Value(v) => v,
            OptField::Missing | OptField::Null => {
                if is_off {
                    0.7
                } else {
                    1.0
                }
            }
        };
        let top_p = match self.top_p {
            OptField::Value(v) => v,
            OptField::Missing => {
                if is_off {
                    0.80
                } else {
                    0.95
                }
            }
            OptField::Null => 1.0,
        };
        let top_k = match self.top_k {
            OptField::Value(v) => v,
            OptField::Missing => 20,
            OptField::Null => 0,
        };
        let min_p = match self.min_p {
            OptField::Value(v) => v,
            OptField::Missing | OptField::Null => 0.0,
        };
        let presence_penalty = match self.presence_penalty {
            OptField::Value(v) => v,
            OptField::Null => 0.0,
            OptField::Missing => {
                if temperature > 0.0 {
                    if is_off {
                        1.5
                    } else {
                        0.5
                    }
                } else {
                    0.0
                }
            }
        };
        QwSampling {
            temperature,
            top_p,
            top_k,
            min_p,
            presence_penalty,
            seed: self.seed,
        }
    }

    pub(super) fn into_ext(self) -> SamplingExt {
        SamplingExt {
            frequency_penalty: self.frequency_penalty,
            repetition_penalty: self.repetition_penalty,
            bias_ids: self.bias_ids,
            bias_vals: self.bias_vals,
        }
    }
}

pub(super) fn parse_raw_sampling(
    body: &Value,
    rng_counter: &AtomicU64,
) -> Result<RawSampling, String> {
    let get_f32 = |k: &str| -> Result<OptField<f32>, String> {
        match body.get(k) {
            None => Ok(OptField::Missing),
            Some(Value::Null) => Ok(OptField::Null),
            Some(v) => {
                let x = v
                    .as_f64()
                    .ok_or_else(|| format!("'{k}' must be a number"))? as f32;
                if !x.is_finite() {
                    return Err(format!("'{k}' must be a finite number"));
                }
                Ok(OptField::Value(x))
            }
        }
    };
    let temperature = get_f32("temperature")?;
    let top_p = get_f32("top_p")?;
    let min_p = get_f32("min_p")?;
    let presence_penalty = get_f32("presence_penalty")?;
    let frequency_penalty = match get_f32("frequency_penalty")? {
        OptField::Value(v) => v,
        OptField::Missing | OptField::Null => 0.0,
    };
    let repetition_penalty = match get_f32("repetition_penalty")? {
        OptField::Value(v) => {
            if v < 0.0 {
                return Err("'repetition_penalty' must be >= 0".to_string());
            }
            v
        }
        OptField::Missing | OptField::Null => 1.0,
    };
    let mut bias_ids = Vec::new();
    let mut bias_vals = Vec::new();
    if let Some(lb_val) = body.get("logit_bias").filter(|v| !v.is_null()) {
        let lb_obj = lb_val.as_object().ok_or_else(|| {
            "'logit_bias' must be a JSON object mapping token_id -> float".to_string()
        })?;
        if lb_obj.len() > QW_MAX_LOGIT_BIAS {
            return Err(format!(
                "'logit_bias' supports at most {QW_MAX_LOGIT_BIAS} entries, got {}",
                lb_obj.len()
            ));
        }
        for (k, v) in lb_obj {
            let tid: i32 = k
                .parse()
                .map_err(|_| format!("invalid token ID in 'logit_bias': {k:?}"))?;
            if tid < 0 || (tid as usize) >= VOCAB_SIZE {
                return Err(format!(
                    "'logit_bias' token ID {tid} out of range [0, {VOCAB_SIZE})"
                ));
            }
            let bv = v
                .as_f64()
                .ok_or_else(|| format!("'logit_bias[{k}]' must be a finite number"))?
                as f32;
            if !bv.is_finite() {
                return Err(format!("'logit_bias[{k}]' must be finite"));
            }
            bias_ids.push(tid);
            bias_vals.push(bv.clamp(-100.0, 100.0));
        }
    }
    let top_k = match body.get("top_k") {
        None => OptField::Missing,
        Some(Value::Null) => OptField::Null,
        Some(v) => {
            let x = v
                .as_i64()
                .ok_or_else(|| "'top_k' must be an integer".to_string())?;
            let k = i32::try_from(x)
                .map_err(|_| "'top_k' out of 32-bit integer range".to_string())?;
            OptField::Value(k)
        }
    };
    let seed = match body.get("seed") {
        None | Some(Value::Null) => next_random_seed(rng_counter),
        Some(v) => {
            let s = v
                .as_i64()
                .map(|x| x as u64)
                .or_else(|| v.as_u64())
                .ok_or_else(|| "'seed' must be an integer".to_string())?;
            if s == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                s
            }
        }
    };
    Ok(RawSampling {
        temperature,
        top_p,
        top_k,
        min_p,
        presence_penalty,
        frequency_penalty,
        repetition_penalty,
        bias_ids,
        bias_vals,
        seed,
    })
}

pub(super) fn parse_logprobs_request(
    body: &Value,
    legacy_completions: bool,
) -> Result<Option<i32>, String> {
    if legacy_completions {
        return match body.get("logprobs") {
            None | Some(Value::Null) | Some(Value::Bool(false)) => Ok(None),
            Some(Value::Bool(true)) => Ok(Some(1)),
            Some(v) => {
                let n = v.as_i64().ok_or_else(|| {
                    "'logprobs' must be an integer in 0..=20 or null".to_string()
                })?;
                if n < 0 || n > QW_MAX_TOP_LOGPROBS as i64 {
                    return Err(format!(
                        "'logprobs' must be in 0..={QW_MAX_TOP_LOGPROBS}, got {n}"
                    ));
                }
                Ok(Some(n as i32))
            }
        };
    }

    let top_lp: Option<i32> = match body.get("top_logprobs") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let n = v
                .as_i64()
                .ok_or_else(|| "'top_logprobs' must be an integer in 0..=20".to_string())?;
            if n < 0 || n > QW_MAX_TOP_LOGPROBS as i64 {
                return Err(format!(
                    "'top_logprobs' must be in 0..={QW_MAX_TOP_LOGPROBS}, got {n}"
                ));
            }
            Some(n as i32)
        }
    };
    match body.get("logprobs") {
        None | Some(Value::Null) => Ok(top_lp),
        Some(Value::Bool(false)) => Ok(None),
        Some(Value::Bool(true)) => Ok(Some(top_lp.unwrap_or(0))),
        Some(_) => Err("'logprobs' must be a boolean".to_string()),
    }
}

/// Resolves per-request thinking token budget from (in priority order):
/// 1. `thinking_budget`
/// 2. `reasoning.max_tokens`
/// 3. `chat_template_kwargs.thinking_budget`
/// 4. `thinking.budget_tokens`
/// 5. CLI default `--max-thinking-tokens` (`0` = unlimited).
pub(super) fn parse_thinking_budget(body: &Value, default_budget: usize) -> Result<usize, String> {
    let parse_non_neg = |v: &Value, field: &str| -> Result<usize, String> {
        let n = v
            .as_i64()
            .ok_or_else(|| format!("'{field}' must be an integer"))?;
        if n < 0 {
            return Err(format!("'{field}' must be >= 0"));
        }
        Ok(n as usize)
    };

    if let Some(v) = body.get("thinking_budget").filter(|v| !v.is_null()) {
        return parse_non_neg(v, "thinking_budget");
    }
    if let Some(v) = body
        .get("reasoning")
        .and_then(|r| r.as_object())
        .and_then(|m| m.get("max_tokens"))
        .filter(|v| !v.is_null())
    {
        return parse_non_neg(v, "reasoning.max_tokens");
    }
    if let Some(v) = body
        .get("chat_template_kwargs")
        .and_then(|r| r.as_object())
        .and_then(|m| m.get("thinking_budget"))
        .filter(|v| !v.is_null())
    {
        return parse_non_neg(v, "chat_template_kwargs.thinking_budget");
    }
    if let Some(v) = body
        .get("thinking")
        .and_then(|r| r.as_object())
        .and_then(|m| m.get("budget_tokens"))
        .filter(|v| !v.is_null())
    {
        return parse_non_neg(v, "thinking.budget_tokens");
    }
    Ok(default_budget)
}

pub(super) fn request_may_need_constraint(
    response_format: Option<&Value>,
    tool_choice: Option<&Value>,
) -> bool {
    let rf_active = match response_format {
        None | Some(Value::Null) => false,
        Some(Value::Object(m)) if m.get("type").and_then(|v| v.as_str()) == Some("text") => false,
        Some(_) => true,
    };
    let tc_active = match tool_choice {
        None | Some(Value::Null) => false,
        Some(Value::String(s)) if s == "auto" || s == "none" => false,
        Some(_) => true,
    };
    rf_active || tc_active
}

pub struct ParsedChatInput {
    pub prompt_tokens: Vec<i32>,
    pub system_prefix_len: usize,
    pub images_meta: Vec<PreppedImage>,
    pub tools_active: Option<Vec<Value>>,
    pub effective_effort: &'static str,
    pub response_format: Option<Value>,
    pub tool_choice: Option<Value>,
    pub is_raw_completion: bool,
}

pub fn prepare_chat_input(
    tok: &Qwen4Tokenizer,
    mut body: Value,
    vision_enabled: bool,
    allowed_media_dir: Option<&str>,
) -> Result<ParsedChatInput, String> {
    let messages = match body.as_object_mut().and_then(|m| m.remove("messages")) {
        Some(Value::Array(arr)) if !arr.is_empty() => arr,
        _ => return Err("'messages' must be a non-empty list".to_string()),
    };

    let raw_tools: Option<Vec<Value>> = match body.as_object_mut().and_then(|m| m.remove("tools")) {
        None | Some(Value::Null) => None,
        Some(Value::Array(arr)) if arr.is_empty() => None,
        Some(Value::Array(arr)) => Some(arr),
        Some(_) => return Err("'tools' must be a list".to_string()),
    };

    let response_format = body
        .get("response_format")
        .filter(|v| !v.is_null())
        .cloned();
    let tool_choice = body.get("tool_choice").filter(|v| !v.is_null()).cloned();

    let ctk = body.get("chat_template_kwargs").and_then(|v| v.as_object());

    let mut enable_thinking: Option<bool> = ctk
        .and_then(|m| m.get("enable_thinking"))
        .filter(|v| !v.is_null())
        .or_else(|| body.get("enable_thinking").filter(|v| !v.is_null()))
        .and_then(|v| v.as_bool());

    // Support Anthropic/ZAI/DeepSeek-style `thinking: {"type": "enabled" | "disabled"}` if sent.
    if enable_thinking.is_none() {
        if let Some(t) = body.get("thinking").and_then(|v| v.as_object()) {
            match t.get("type").and_then(|v| v.as_str()) {
                Some("enabled") => enable_thinking = Some(true),
                Some("disabled") => enable_thinking = Some(false),
                _ => {}
            }
        }
    }

    let raw_effort = ctk
        .and_then(|m| m.get("reasoning_effort"))
        .filter(|v| !v.is_null())
        .or_else(|| body.get("reasoning_effort").filter(|v| !v.is_null()))
        .or_else(|| {
            body.get("reasoning")
                .and_then(|r| r.get("effort"))
                .filter(|v| !v.is_null())
        });
    let reasoning_effort: Option<&str> = match raw_effort {
        None => None,
        Some(Value::String(s)) => Some(s.as_str()),
        Some(other) => {
            return Err(format!("Unsupported reasoning_effort: {other}"));
        }
    };

    let preserve_thinking = ctk
        .and_then(|m| m.get("preserve_thinking"))
        .filter(|v| !v.is_null())
        .or_else(|| body.get("preserve_thinking").filter(|v| !v.is_null()))
        .and_then(|v| v.as_bool())
        .unwrap_or(true);

    let effective_effort = normalize_thinking_controls(enable_thinking, reasoning_effort)?;

    // Resolve tools & tool_choice ("none", "auto", "required", or {"type":"function","function":{"name":...}}).
    let tools_active: Option<Vec<Value>> = match tool_choice.as_ref() {
        Some(Value::String(s)) if s == "none" => None,
        Some(Value::Object(obj)) => {
            let forced_name = obj
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(|v| v.as_str());
            match (raw_tools, forced_name) {
                (Some(list), Some(fname)) if !fname.is_empty() => {
                    let filtered: Vec<Value> = list
                        .iter()
                        .filter(|t| {
                            t.get("function")
                                .and_then(|f| f.get("name"))
                                .or_else(|| t.get("name"))
                                .and_then(|v| v.as_str())
                                == Some(fname)
                        })
                        .cloned()
                        .collect();
                    if filtered.is_empty() {
                        Some(list)
                    } else {
                        Some(filtered)
                    }
                }
                (other, _) => other,
            }
        }
        _ => raw_tools,
    };

    let norm_msgs = normalize_messages(messages, preserve_thinking)?;
    let img_parts = extract_image_parts_in_order(&norm_msgs);
    if !img_parts.is_empty() && !vision_enabled {
        return Err(
            "Image input received, but server was started without --enable-vision".to_string(),
        );
    }
    if img_parts.len() > VISION_MAX_IMAGES_PER_REQ {
        return Err(format!(
            "Too many images in request ({} > {VISION_MAX_IMAGES_PER_REQ})",
            img_parts.len()
        ));
    }

    let mut raw_images = Vec::with_capacity(img_parts.len());
    for p in &img_parts {
        raw_images.push(load_image_bytes(p, allowed_media_dir)?);
    }

    let (base_ids, system_prefix_len) = encode_chat_tokens_with_sys_prefix(
        tok,
        &norm_msgs,
        tools_active.as_deref(),
        true,
        effective_effort,
    )?;

    if raw_images.is_empty() {
        return Ok(ParsedChatInput {
            prompt_tokens: base_ids,
            system_prefix_len,
            images_meta: Vec::new(),
            tools_active,
            effective_effort,
            response_format,
            tool_choice,
            is_raw_completion: false,
        });
    }

    // Parallel multi-image decode/resize/BF16-pack across CPU cores.
    let prepped = preprocess_images_parallel(&raw_images)?;

    let n_expected_imgs = prepped.len();
    let mut expanded = Vec::with_capacity(base_ids.len() + n_expected_imgs * 256);
    let mut images_meta = Vec::with_capacity(n_expected_imgs);
    let mut prepped_iter = prepped.into_iter();
    for tok_id in base_ids {
        if tok_id == IMAGE_TOKEN_ID {
            let (patches, gh, gw, digest) = prepped_iter
                .next()
                .ok_or_else(|| "More <|image_pad|> tokens than extracted images".to_string())?;
            let n_vis = ((gh as usize) * (gw as usize)) / 4;
            let start = expanded.len();
            expanded.resize(start + n_vis, IMAGE_TOKEN_ID);
            images_meta.push(PreppedImage {
                start,
                end: start + n_vis,
                grid_h: gh,
                grid_w: gw,
                patches,
                hash: digest,
            });
        } else {
            expanded.push(tok_id);
        }
    }
    if prepped_iter.next().is_some() {
        return Err(format!(
            "Expected {n_expected_imgs} <|image_pad|> placeholders, found {}",
            images_meta.len()
        ));
    }
    Ok(ParsedChatInput {
        prompt_tokens: expanded,
        system_prefix_len: 0,
        images_meta,
        tools_active,
        effective_effort,
        response_format,
        tool_choice,
        is_raw_completion: false,
    })
}
