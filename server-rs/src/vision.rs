use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine;
use image::imageops::FilterType;
use image::{GenericImageView, Limits};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
use std::fs::{self, OpenOptions};
use std::io::Read;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::tokenizer::IMAGE_TOKEN_ID;

pub type PreprocessedImage = (Arc<Vec<u16>>, i32, i32, String);

pub const VISION_MAX_PIXELS: usize = 8_388_608;
pub const VISION_MIN_PIXELS: usize = 65_536;
pub const VISION_MAX_IMAGE_BYTES: usize = 32 * 1024 * 1024;
pub const VISION_MAX_IMAGES_PER_REQ: usize = 16;
pub const VISION_MAX_RAW_PIXELS: u64 = 40_000_000;

const PREP_CACHE_MAX_ENTRIES: usize = 32;
const PREP_CACHE_MAX_BYTES: usize = 1 << 30;

#[derive(Clone)]
struct PrepEntry {
    patches: Arc<Vec<u16>>,
    grid_h: i32,
    grid_w: i32,
}

// Bounded LRU of preprocessed images keyed by SHA-256 hex of the raw image bytes.
#[derive(Default)]
struct PrepCache {
    map: HashMap<String, PrepEntry>,
    order: VecDeque<String>,
    bytes: usize,
}

impl PrepCache {
    fn get(&mut self, key: &str) -> Option<PrepEntry> {
        let e = self.map.get(key)?.clone();
        if let Some(i) = self.order.iter().position(|k| k == key) {
            if let Some(k) = self.order.remove(i) {
                self.order.push_back(k);
            }
        }
        Some(e)
    }

    fn remove(&mut self, key: &str) {
        if let Some(old) = self.map.remove(key) {
            self.bytes = self.bytes.saturating_sub(old.patches.len() * 2);
        }
        if let Some(i) = self.order.iter().position(|k| k == key) {
            self.order.remove(i);
        }
    }

    fn insert(&mut self, key: String, e: PrepEntry) {
        let sz = e.patches.len() * 2;
        if sz > PREP_CACHE_MAX_BYTES {
            return;
        }
        self.remove(&key);
        while self.order.len() >= PREP_CACHE_MAX_ENTRIES || self.bytes + sz > PREP_CACHE_MAX_BYTES {
            match self.order.pop_front() {
                Some(k) => {
                    if let Some(old) = self.map.remove(&k) {
                        self.bytes = self.bytes.saturating_sub(old.patches.len() * 2);
                    }
                }
                None => {
                    self.map.clear();
                    self.bytes = 0;
                    break;
                }
            }
        }
        self.bytes += sz;
        self.order.push_back(key.clone());
        self.map.insert(key, e);
    }
}

fn prep_cache() -> &'static Mutex<PrepCache> {
    static CACHE: OnceLock<Mutex<PrepCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(PrepCache::default()))
}

/// Exact Python round-half-to-even (matching Python `round(x)`).
fn round_half_even(x: f64) -> i64 {
    let f = x.floor();
    let frac = x - f;
    if frac < 0.5 {
        f as i64
    } else if frac > 0.5 {
        (f + 1.0) as i64
    } else {
        let fi = f as i64;
        if fi % 2 == 0 { fi } else { fi + 1 }
    }
}

pub fn smart_resize(h: usize, w: usize, factor: usize, min_pixels: usize, max_pixels: usize) -> Result<(usize, usize), String> {
    if factor == 0 {
        return Err("Invalid smart_resize factor: 0".to_string());
    }
    if h == 0 || w == 0 {
        return Err(format!("Invalid image dimensions: {w}x{h}"));
    }
    let hi = h.max(w) as f64;
    let lo = h.min(w) as f64;
    if hi / lo > 200.0 {
        return Err(format!("Extreme image aspect ratio unsupported: {w}x{h}"));
    }
    let f = factor as f64;
    let mut h_bar = factor.max((round_half_even(h as f64 / f) as usize).saturating_mul(factor));
    let mut w_bar = factor.max((round_half_even(w as f64 / f) as usize).saturating_mul(factor));

    if h_bar.saturating_mul(w_bar) > max_pixels {
        let beta = (((h_bar as f64) * (w_bar as f64)) / (max_pixels as f64)).sqrt().max(1.0);
        h_bar = factor.max((((h as f64) / beta / f).floor() as usize).saturating_mul(factor));
        w_bar = factor.max((((w as f64) / beta / f).floor() as usize).saturating_mul(factor));
        while h_bar.saturating_mul(w_bar) > max_pixels && (h_bar > factor || w_bar > factor) {
            if h_bar >= w_bar && h_bar > factor {
                h_bar -= factor;
            } else if w_bar > factor {
                w_bar -= factor;
            }
        }
    } else if h_bar.saturating_mul(w_bar) < min_pixels {
        let beta = ((min_pixels as f64) / ((h as f64) * (w as f64))).sqrt();
        h_bar = factor.max((((h as f64) * beta / f).ceil() as usize).saturating_mul(factor));
        w_bar = factor.max((((w as f64) * beta / f).ceil() as usize).saturating_mul(factor));
    }
    Ok((h_bar, w_bar))
}

#[inline]
fn f32_to_bf16_rne(x: f32) -> u16 {
    let u = x.to_bits();
    let rb = 0x7FFFu32 + ((u >> 16) & 1u32);
    ((u.wrapping_add(rb)) >> 16) as u16
}

pub fn load_image_bytes(part: &Value, allowed_media_dir: Option<&str>) -> Result<Vec<u8>, String> {
    let ptype = part.get("type").and_then(|v| v.as_str()).unwrap_or("");
    let src: Option<&str> = match ptype {
        "image_url" => match part.get("image_url") {
            Some(Value::Object(map)) => map.get("url").and_then(|v| v.as_str()),
            Some(Value::String(s)) => Some(s.as_str()),
            _ => None,
        },
        "image" => part
            .get("image")
            .or_else(|| part.get("url"))
            .or_else(|| part.get("path"))
            .and_then(|v| v.as_str()),
        _ => None,
    };

    let src = match src {
        Some(s) if !s.is_empty() => s,
        _ => return Err(format!("Unsupported or empty image source in part: {ptype}")),
    };

    if let Some(rest) = src.strip_prefix("data:") {
        let (header, payload) = rest
            .split_once(',')
            .ok_or_else(|| "Malformed data URI for image".to_string())?;
        if !header.to_ascii_lowercase().contains(";base64") {
            return Err("Only base64 data URIs are supported for images".to_string());
        }
        if payload.len() > (VISION_MAX_IMAGE_BYTES * 4) / 3 + 16 {
            return Err("Image data URI exceeds maximum allowed size".to_string());
        }
        // Strip optional whitespace inside base64 payload (some clients wrap lines).
        let decoded = if payload.bytes().any(|b| b.is_ascii_whitespace()) {
            let clean: Vec<u8> = payload
                .bytes()
                .filter(|b| !b.is_ascii_whitespace())
                .collect();
            B64.decode(&clean)
        } else {
            B64.decode(payload.as_bytes())
        };
        let raw = decoded.map_err(|e| format!("Invalid base64 image data URI: {e}"))?;
        if raw.len() > VISION_MAX_IMAGE_BYTES {
            return Err("Decoded image exceeds maximum allowed size".to_string());
        }
        return Ok(raw);
    }

    let root_dir = allowed_media_dir.ok_or_else(|| {
        "Local image paths are disabled; pass base64 data URI or start server with --allowed-media-dir"
            .to_string()
    })?;
    let path_str = src.strip_prefix("file://").unwrap_or(src);
    let real_root = fs::canonicalize(root_dir)
        .map_err(|_| "Invalid --allowed-media-dir".to_string())?;
    let real_src = fs::canonicalize(Path::new(path_str))
        .map_err(|_| "Image path outside --allowed-media-dir or not found".to_string())?;
    if !real_src.starts_with(&real_root) {
        return Err("Image path outside --allowed-media-dir or not found".to_string());
    }
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&real_src)
        .map_err(|_| "Cannot open image file".to_string())?;
    let meta = file
        .metadata()
        .map_err(|_| "Cannot stat image file".to_string())?;
    if !meta.is_file() || meta.len() == 0 || meta.len() as usize > VISION_MAX_IMAGE_BYTES {
        return Err(format!("Image file size invalid or exceeds {VISION_MAX_IMAGE_BYTES} bytes"));
    }
    let mut raw = Vec::with_capacity((meta.len() as usize).min(VISION_MAX_IMAGE_BYTES));
    file.take((VISION_MAX_IMAGE_BYTES + 1) as u64)
        .read_to_end(&mut raw)
        .map_err(|e| format!("Failed to read image file: {e}"))?;
    if raw.is_empty() || raw.len() > VISION_MAX_IMAGE_BYTES {
        return Err(format!("Image file size invalid or exceeds {VISION_MAX_IMAGE_BYTES} bytes"));
    }
    Ok(raw)
}

/// Cached preprocessing: identical raw bytes (same SHA-256) reuse patches without re-decoding.
/// Only locks `PrepCache` for fast HashMap lookup/insert; never holds the lock during decode/resize/BF16 packing.
pub fn preprocess_image_bytes(raw_bytes: &[u8]) -> Result<PreprocessedImage, String> {
    let mut hasher = Sha256::new();
    hasher.update(raw_bytes);
    let digest = format!("{:x}", hasher.finalize());

    if let Ok(mut c) = prep_cache().lock() {
        if let Some(e) = c.get(&digest) {
            return Ok((e.patches, e.grid_h, e.grid_w, digest));
        }
    }
    let (patches, gh, gw) = preprocess_uncached(raw_bytes)?;
    let patches = Arc::new(patches);
    if let Ok(mut c) = prep_cache().lock() {
        c.insert(
            digest.clone(),
            PrepEntry {
                patches: patches.clone(),
                grid_h: gh,
                grid_w: gw,
            },
        );
    }
    Ok((patches, gh, gw, digest))
}

/// Parallel multi-image preprocessing using `std::thread::scope` when `raw_images.len() >= 2`.
/// Bit-identical to calling `preprocess_image_bytes` sequentially on each image.
/// Worker count is capped at `min(available_parallelism, raw_images.len())`, using dynamic work
/// distribution so heterogeneous image sizes stay balanced and `PrepCache` is only locked briefly
/// for O(1) lookup/insert.
pub fn preprocess_images_parallel(
    raw_images: &[Vec<u8>],
) -> Result<Vec<PreprocessedImage>, String> {
    let n = raw_images.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    if n == 1 {
        return Ok(vec![preprocess_image_bytes(&raw_images[0])?]);
    }
    let n_workers = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4)
        .min(n);
    if n_workers <= 1 {
        let mut out = Vec::with_capacity(n);
        for raw in raw_images {
            out.push(preprocess_image_bytes(raw)?);
        }
        return Ok(out);
    }

    let next_idx = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);

    let run_worker = || -> Vec<(usize, Result<PreprocessedImage, String>)> {
        let mut local = Vec::new();
        loop {
            if failed.load(Ordering::Relaxed) {
                break;
            }
            let idx = next_idx.fetch_add(1, Ordering::Relaxed);
            if idx >= n {
                break;
            }
            let res = preprocess_image_bytes(&raw_images[idx]);
            if res.is_err() {
                failed.store(true, Ordering::Relaxed);
            }
            local.push((idx, res));
        }
        local
    };

    let mut slots: Vec<Option<Result<PreprocessedImage, String>>> =
        (0..n).map(|_| None).collect();

    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_workers - 1);
        for _ in 1..n_workers {
            handles.push(scope.spawn(&run_worker));
        }
        let main_local = run_worker();
        for (idx, res) in main_local {
            slots[idx] = Some(res);
        }
        for h in handles {
            match h.join() {
                Ok(worker_local) => {
                    for (idx, res) in worker_local {
                        slots[idx] = Some(res);
                    }
                }
                Err(_) => {
                    failed.store(true, Ordering::Relaxed);
                }
            }
        }
    });

    let mut out = Vec::with_capacity(n);
    for (idx, slot) in slots.into_iter().enumerate() {
        match slot {
            Some(Ok(item)) => out.push(item),
            Some(Err(e)) => return Err(e),
            None => return Err(format!("Image preprocessing aborted at index {idx}")),
        }
    }
    Ok(out)
}

fn preprocess_uncached(raw_bytes: &[u8]) -> Result<(Vec<u16>, i32, i32), String> {
    let reader = image::ImageReader::new(std::io::Cursor::new(raw_bytes))
        .with_guessed_format()
        .map_err(|e| format!("Failed to detect image format: {e}"))?;
    let (w0, h0) = reader
        .into_dimensions()
        .map_err(|e| format!("Failed to read image dimensions: {e}"))?;
    if w0 == 0 || h0 == 0 || (w0 as u64).saturating_mul(h0 as u64) > VISION_MAX_RAW_PIXELS {
        return Err(format!("Image pixel count {w0}x{h0} exceeds limit"));
    }
    // Validate aspect ratio and target dimensions BEFORE allocating full decoded pixel buffers.
    let (rh, rw) = smart_resize(h0 as usize, w0 as usize, 32, VISION_MIN_PIXELS, VISION_MAX_PIXELS)?;

    let mut limits = Limits::default();
    limits.max_image_width = Some(w0);
    limits.max_image_height = Some(h0);
    limits.max_alloc = Some(256 * 1024 * 1024);
    let mut dec_reader = image::ImageReader::new(std::io::Cursor::new(raw_bytes))
        .with_guessed_format()
        .map_err(|e| format!("Failed to detect image format: {e}"))?;
    dec_reader.limits(limits);
    let im = dec_reader
        .decode()
        .map_err(|e| format!("Failed to decode image: {e}"))?;
    let (w, h) = im.dimensions();
    let (rh, rw) = if w != w0 || h != h0 {
        smart_resize(h as usize, w as usize, 32, VISION_MIN_PIXELS, VISION_MAX_PIXELS)?
    } else {
        (rh, rw)
    };

    // RGBA8 -> RGB8 before resize is bit-identical: image 0.25 resizes each channel independently
    // (no alpha premultiplication) and RGBA8->RGB8 just drops alpha.
    let rgb = if rw != w as usize || rh != h as usize {
        if matches!(im, image::DynamicImage::ImageRgba8(_)) {
            image::imageops::resize(&im.into_rgb8(), rw as u32, rh as u32, FilterType::CatmullRom)
        } else {
            im.resize_exact(rw as u32, rh as u32, FilterType::CatmullRom)
                .into_rgb8()
        }
    } else {
        im.into_rgb8()
    };

    let grid_h = rh / 16;
    let grid_w = rw / 16;
    let mh = grid_h / 2;
    let mw = grid_w / 2;
    let raw_rgb = rgb.as_raw();

    // Same f32 formula per byte value, evaluated once into a LUT.
    let mut lut = [0u16; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        let v = i as f32;
        let norm = (v / 255.0 - 0.5) * 2.0;
        *slot = f32_to_bf16_rne(norm);
    }

    // Spatial-merge-block patchify: [mh, mw, 2, 2, 3, 2(temporal), 16, 16] -> [gh*gw, 1536] bf16
    let mut patches = vec![0u16; grid_h * grid_w * 1536];
    let mut p_idx = 0usize;
    for bh in 0..mh {
        for bw in 0..mw {
            for sh in 0..2 {
                for sw in 0..2 {
                    let y0 = (bh * 2 + sh) * 16;
                    let x0 = (bw * 2 + sw) * 16;
                    let dst = &mut patches[p_idx * 1536..(p_idx + 1) * 1536];
                    for py in 0..16 {
                        let row_off = ((y0 + py) * rw + x0) * 3;
                        let row = &raw_rgb[row_off..row_off + 48];
                        let off = py * 16;
                        for (px, px3) in row.chunks_exact(3).enumerate() {
                            dst[off + px] = lut[px3[0] as usize];
                            dst[512 + off + px] = lut[px3[1] as usize];
                            dst[1024 + off + px] = lut[px3[2] as usize];
                        }
                    }
                    for c in 0..3 {
                        dst.copy_within(c * 512..c * 512 + 256, c * 512 + 256);
                    }
                    p_idx += 1;
                }
            }
        }
    }

    Ok((patches, grid_h as i32, grid_w as i32))
}

pub fn compute_mrope_positions(
    tokens: &[i32],
    image_grids: &[(i32, i32)],
    start_pos: i32,
    start_rope_delta: i32,
) -> Result<(Vec<i32>, i32), String> {
    let n = tokens.len();
    let mut pos3d = vec![0i32; n * 3];
    let mut cur_mrope = start_pos + start_rope_delta;
    let mut img_idx = 0usize;
    let mut i = 0usize;

    while i < n {
        if tokens[i] != IMAGE_TOKEN_ID {
            pos3d[i * 3] = cur_mrope;
            pos3d[i * 3 + 1] = cur_mrope;
            pos3d[i * 3 + 2] = cur_mrope;
            cur_mrope += 1;
            i += 1;
        } else {
            if img_idx >= image_grids.len() {
                return Err("More <|image_pad|> spans than encoded images".to_string());
            }
            let (gh, gw) = image_grids[img_idx];
            if gh <= 0 || gw <= 0 || gh % 2 != 0 || gw % 2 != 0 {
                return Err(format!("Invalid vision grid {gh}x{gw}"));
            }
            img_idx += 1;
            let llm_h = gh / 2;
            let llm_w = gw / 2;
            let n_vis = (llm_h as usize)
                .checked_mul(llm_w as usize)
                .ok_or_else(|| "Vision token count overflow".to_string())?;
            let end_i = i
                .checked_add(n_vis)
                .ok_or_else(|| "Vision span index overflow".to_string())?;
            if end_i > n {
                return Err("Truncated <|image_pad|> span".to_string());
            }
            for ih in 0..llm_h {
                for iw in 0..llm_w {
                    if tokens[i] != IMAGE_TOKEN_ID {
                        return Err("Non-<|image_pad|> token inside vision span".to_string());
                    }
                    pos3d[i * 3] = cur_mrope;
                    pos3d[i * 3 + 1] = cur_mrope + ih;
                    pos3d[i * 3 + 2] = cur_mrope + iw;
                    i += 1;
                }
            }
            cur_mrope += llm_h.max(llm_w);
        }
    }
    if img_idx != image_grids.len() {
        return Err(format!("Unused image grids: consumed {img_idx}/{}", image_grids.len()));
    }
    let next_rope_delta = cur_mrope - (start_pos + n as i32);
    Ok((pos3d, next_rope_delta))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{DynamicImage, ImageFormat, Rgb, RgbImage, Rgba, RgbaImage};
    use std::io::Cursor;

    fn make_synthetic_rgb_img(w: u32, h: u32, seed: u32, fmt: ImageFormat) -> Vec<u8> {
        let mut img = RgbImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let r = ((x.wrapping_mul(31).wrapping_add(y.wrapping_mul(17)).wrapping_add(seed)) & 0xFF) as u8;
                let g = ((x.wrapping_mul(13).wrapping_add(y.wrapping_mul(43)).wrapping_add(seed * 3)) & 0xFF) as u8;
                let b = ((x.wrapping_mul(7).wrapping_add(y.wrapping_mul(29)).wrapping_add(seed * 7)) & 0xFF) as u8;
                img.put_pixel(x, y, Rgb([r, g, b]));
            }
        }
        let mut buf = Cursor::new(Vec::new());
        DynamicImage::ImageRgb8(img).write_to(&mut buf, fmt).unwrap();
        buf.into_inner()
    }

    fn make_synthetic_rgba_png(w: u32, h: u32, seed: u32) -> Vec<u8> {
        let mut img = RgbaImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let r = ((x.wrapping_mul(19).wrapping_add(seed)) & 0xFF) as u8;
                let g = ((y.wrapping_mul(23).wrapping_add(seed * 5)) & 0xFF) as u8;
                let b = (((x ^ y).wrapping_add(seed * 11)) & 0xFF) as u8;
                let a = if (x + y) % 3 == 0 { 128 } else { 255 };
                img.put_pixel(x, y, Rgba([r, g, b, a]));
            }
        }
        let mut buf = Cursor::new(Vec::new());
        DynamicImage::ImageRgba8(img)
            .write_to(&mut buf, ImageFormat::Png)
            .unwrap();
        buf.into_inner()
    }

    #[test]
    fn test_preprocess_images_parallel_bit_exact_vs_sequential() {
        // Empty & single-image edge cases
        assert!(preprocess_images_parallel(&[]).unwrap().is_empty());

        let img0 = make_synthetic_rgb_img(320, 240, 101, ImageFormat::Png);
        let single_par = preprocess_images_parallel(std::slice::from_ref(&img0)).unwrap();
        let single_seq = preprocess_image_bytes(&img0).unwrap();
        assert_eq!(single_par.len(), 1);
        assert_eq!(single_par[0].0.as_slice(), single_seq.0.as_slice());
        assert_eq!(single_par[0].1, single_seq.1);
        assert_eq!(single_par[0].2, single_seq.2);
        assert_eq!(single_par[0].3, single_seq.3);

        // Multi-image heterogeneous batch: different dimensions, aspect ratios, formats, RGBA8, and duplicate
        let dup = make_synthetic_rgb_img(192, 160, 202, ImageFormat::Png);
        let batch = vec![
            make_synthetic_rgb_img(640, 480, 301, ImageFormat::Png),
            make_synthetic_rgb_img(256, 512, 302, ImageFormat::Jpeg),
            make_synthetic_rgba_png(384, 288, 303),
            make_synthetic_rgb_img(512, 320, 304, ImageFormat::Bmp),
            dup.clone(),
            dup,
        ];

        // Parallel run (cold cache for all 6)
        let par_cold = preprocess_images_parallel(&batch).unwrap();
        assert_eq!(par_cold.len(), batch.len());

        // Compare bit-for-bit against uncached sequential preprocessing + SHA-256
        for (i, raw) in batch.iter().enumerate() {
            let (seq_patches, seq_gh, seq_gw) = preprocess_uncached(raw).unwrap();
            let mut hasher = Sha256::new();
            hasher.update(raw);
            let seq_digest = format!("{:x}", hasher.finalize());

            assert_eq!(par_cold[i].1, seq_gh, "grid_h mismatch at image {i}");
            assert_eq!(par_cold[i].2, seq_gw, "grid_w mismatch at image {i}");
            assert_eq!(par_cold[i].3, seq_digest, "digest mismatch at image {i}");
            assert_eq!(
                par_cold[i].0.as_slice(),
                seq_patches.as_slice(),
                "BF16 patch data mismatch at image {i}"
            );
        }

        // Duplicate entries in same batch must have identical outputs
        assert_eq!(par_cold[4].0.as_slice(), par_cold[5].0.as_slice());
        assert_eq!(par_cold[4].3, par_cold[5].3);

        // Second parallel run (warm cache hits) must remain bit-identical
        let par_warm = preprocess_images_parallel(&batch).unwrap();
        for i in 0..batch.len() {
            assert_eq!(par_warm[i].0.as_slice(), par_cold[i].0.as_slice());
            assert_eq!(par_warm[i].1, par_cold[i].1);
            assert_eq!(par_warm[i].2, par_cold[i].2);
            assert_eq!(par_warm[i].3, par_cold[i].3);
        }
    }

    #[test]
    fn test_preprocess_images_parallel_error_handling() {
        let valid1 = make_synthetic_rgb_img(160, 160, 401, ImageFormat::Png);
        let valid2 = make_synthetic_rgb_img(160, 160, 402, ImageFormat::Png);
        let invalid = b"not a valid image payload".to_vec();

        let err = preprocess_images_parallel(&[valid1.clone(), invalid, valid2.clone()]);
        assert!(err.is_err());

        // Cache and subsequent parallel preprocessing must remain healthy
        let ok = preprocess_images_parallel(&[valid1, valid2]).unwrap();
        assert_eq!(ok.len(), 2);
    }
}
