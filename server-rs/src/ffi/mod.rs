mod batch;
mod engine;
mod raw;
mod slots;
mod telemetry;
mod types;

#[cfg(test)]
mod tests;

pub use raw::{
    QwBatchStepItem, QwSampling, QwSpecStats, QwTokenLogprobs, QW_KV_BF16, QW_KV_INT8,
    QW_MAX_BATCH, QW_MAX_LOGIT_BIAS, QW_MAX_SLOTS, QW_MAX_TOP_LOGPROBS, STOP_AND_THINK_END_IDS,
    STOP_TOKEN_IDS,
};
pub use telemetry::{live_mem_info, read_host_rss_bytes, EngineTelemetry, MemInfo};
pub use types::{
    CachedImageSpan, EngineErr, PreppedImage, RadixStats, SamplingExt, SlotDetail,
};

use raw::QwEngineOpaque;

pub struct QwenEngine {
    pub(super) ptr: *mut QwEngineOpaque,
    pub max_context: i32,
    pub use_mtp: bool,
    pub mtp_draft_steps: i32,
    pub vision_enabled: bool,
    pub cached_images: [Vec<CachedImageSpan>; QW_MAX_SLOTS],
    pub seq_cached_images: [Vec<CachedImageSpan>; QW_MAX_BATCH],
    pub(super) slot_stamp: [u64; QW_MAX_SLOTS],
    pub(super) slot_clock: u64,
}

// Engine handle is exclusively owned by the dedicated GPU scheduler thread.
unsafe impl Send for QwenEngine {}
