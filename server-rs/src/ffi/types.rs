use std::ffi::c_int;
use std::fmt;
use std::ptr;

use super::raw::{QwSamplingExt, QW_MAX_LOGIT_BIAS, QW_SPEC_MAX_OUT};

#[derive(Debug, Clone)]
pub enum EngineErr {
    Cancelled,
    Msg(String),
}

impl fmt::Display for EngineErr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EngineErr::Cancelled => write!(f, "cancelled"),
            EngineErr::Msg(s) => write!(f, "{s}"),
        }
    }
}

impl From<String> for EngineErr {
    fn from(s: String) -> Self {
        EngineErr::Msg(s)
    }
}

#[derive(Debug, Clone)]
pub struct SamplingExt {
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub bias_ids: Vec<i32>,
    pub bias_vals: Vec<f32>,
}

impl Default for SamplingExt {
    fn default() -> Self {
        Self {
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            bias_ids: Vec::new(),
            bias_vals: Vec::new(),
        }
    }
}

impl SamplingExt {
    #[inline]
    pub fn is_active(&self) -> bool {
        self.frequency_penalty != 0.0
            || (self.repetition_penalty > 0.0 && (self.repetition_penalty - 1.0).abs() > 1e-6)
            || !self.bias_ids.is_empty()
    }

    #[inline]
    pub fn as_ffi(&self) -> QwSamplingExt {
        let n = self
            .bias_ids
            .len()
            .min(self.bias_vals.len())
            .min(QW_MAX_LOGIT_BIAS);
        QwSamplingExt {
            frequency_penalty: self.frequency_penalty,
            repetition_penalty: self.repetition_penalty,
            bias_ids: if n > 0 {
                self.bias_ids.as_ptr()
            } else {
                ptr::null()
            },
            bias_vals: if n > 0 {
                self.bias_vals.as_ptr()
            } else {
                ptr::null()
            },
            n_bias: n as c_int,
        }
    }
}

#[derive(Debug, Default, Clone, Copy, serde::Serialize)]
pub struct RadixStats {
    pub nodes: i32,
    pub cached_blocks: i32,
    pub shared_blocks: i32,
    pub hits: u64,
    pub hit_tokens: u64,
}

#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct SlotDetail {
    pub id: usize,
    pub occupied: bool,
    pub pos: i32,
    pub is_active: bool,
    pub lru_stamp: u64,
    pub ram_bytes: usize,
}

#[derive(Debug, Clone)]
pub struct CachedImageSpan {
    pub start: usize,
    pub end: usize,
    pub hash: String,
}

#[derive(Debug, Clone)]
pub struct PreppedImage {
    pub start: usize,
    pub end: usize,
    pub grid_h: i32,
    pub grid_w: i32,
    pub patches: std::sync::Arc<Vec<u16>>,
    pub hash: String,
}

/// Zero-heap-alloc stack result for `qw_spec_step` (B=1..8 verify).
#[derive(Debug, Clone, Copy)]
pub struct SpecStepOut {
    pub tokens: [i32; QW_SPEC_MAX_OUT],
    pub n_tokens: usize,
}

impl SpecStepOut {
    #[inline]
    pub fn as_slice(&self) -> &[i32] {
        &self.tokens[..self.n_tokens]
    }
}

#[derive(Debug, Clone, Copy)]
pub struct PreparePromptOut {
    pub cached_tokens: usize,
    pub prefilled_tokens: usize,
    pub slot_id: usize,
    pub switched_from: Option<usize>,
}
