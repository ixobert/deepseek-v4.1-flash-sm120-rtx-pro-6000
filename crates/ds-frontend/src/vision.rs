//! Native DeepSeek-V4.1 image preprocessor (exact port of `inference/image_processor.py`).

use anyhow::{Context, Result, bail};
use base64::Engine as _;
use ds_config::ds41;
use half::bf16;
use image::imageops::FilterType;
use image::{Rgb, RgbImage};

/// IMAGE TOKEN ID.
pub const IMAGE_TOKEN_ID: u32 = ds41::IMAGE_TOKEN_ID;
/// IMAGE START.
pub const IMAGE_START: u8 = 0;
/// IMAGE.
pub const IMAGE: u8 = 1;
/// IMAGE NEW LINE.
pub const IMAGE_NEW_LINE: u8 = 2;
/// IMAGE END.
pub const IMAGE_END: u8 = 3;
/// Maximum allowed HTTP(S) image download size (`25 MiB`) to prevent OOM on oversized remote URLs.
pub const MAX_IMAGE_DOWNLOAD_BYTES: usize = 25 * 1024 * 1024;

/// One preprocessed image ready for `ViT + Aligner` encoding and LLM token-span injection.
#[derive(Clone, Debug)]
pub struct PreparedImage {
    /// Start token index in the prompt's `input_ids` (filled when expanding `<｜deepseek_image｜>`).
    pub start: usize,
    /// Flattened BF16 patches `[n_vit_h * n_vit_w, 3 * 14 * 14]` stored as raw `u16` bits.
    pub patches_bf16: Vec<u16>,
    /// N vit h.
    pub n_vit_h: usize,
    /// N vit w.
    pub n_vit_w: usize,
    /// N llm h.
    pub n_llm_h: usize,
    /// N llm w.
    pub n_llm_w: usize,
    /// Per-token type inside the image span: `IMAGE_START`, `IMAGE`, `IMAGE_NEW_LINE`, `IMAGE_END`.
    pub types: Vec<u8>,
    /// Row index into the aligner output (`0..n_llm_h*n_llm_w`) for `IMAGE` tokens, `-1` for delimiters.
    pub img_idxs: Vec<i32>,
}

impl PreparedImage {
    #[inline]
    /// Num tokens.
    pub fn num_tokens(&self) -> usize {
        self.types.len()
    }
}

#[inline]
/// Num image tokens.
pub fn num_image_tokens(n_llm_h: usize, n_llm_w: usize) -> usize {
    n_llm_h * (n_llm_w + 1) + 2
}

/// Widen a pixel dim into `f64` for image-geometry math.
///
/// Image dims are bounded by the vision encoder's pixel/token limits, which are far below
/// `f64`'s 52-bit mantissa, so this conversion is lossless for every accepted image.
#[expect(
    clippy::cast_precision_loss,
    reason = "image dims stay far below 2^52, so the `usize` -> `f64` widening is lossless here"
)]
#[expect(
    clippy::as_conversions,
    reason = "documented lossless image-dim widening, kept as `as` so the geometry stays readable"
)]
#[inline]
fn px(v: usize) -> f64 {
    v as f64
}

/// Narrow a floored/rounded image-geometry value back into a pixel dim.
///
/// The value is always a bounded image dim (>= 0 and far below 2^52), so the truncation is the
/// intended rounding step of the resize arithmetic, not an unchekced loss.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the value is a floored image dim inside the encoder's pixel bounds"
)]
#[expect(
    clippy::cast_sign_loss,
    reason = "the floored value is non-negative by construction of the resize arithmetic"
)]
#[expect(
    clippy::as_conversions,
    reason = "documented bounded image-dim narrowing, kept as `as` so the geometry stays readable"
)]
#[inline]
fn px_back(v: f64) -> usize {
    v as usize
}

/// Narrow a rounded image dim into the `u32` pixel lattice of the RGB canvas.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the value is a rounded canvas dim clamped to the encoder's pixel bounds"
)]
#[expect(
    clippy::cast_sign_loss,
    reason = "the rounded canvas dim is non-negative by construction"
)]
#[expect(
    clippy::as_conversions,
    reason = "documented bounded canvas-dim narrowing, kept as `as` so the geometry stays readable"
)]
#[inline]
fn px_u32(v: f64) -> u32 {
    v as u32
}

/// Narrow a pixel dim into the `u32` pixel lattice of the RGB canvas.
#[expect(
    clippy::cast_possible_truncation,
    reason = "pixel dims are clamped by `VISION_MAX_IMAGE_TOKENS`, far below `u32::MAX`"
)]
#[expect(
    clippy::as_conversions,
    reason = "documented bounded pixel-dim narrowing, kept as `as` so the geometry stays readable"
)]
#[inline]
fn dim_u32(v: usize) -> u32 {
    v as u32
}

#[inline]
fn llm_grid(best_height: usize, best_width: usize, p: usize, r: usize) -> (usize, usize) {
    let nh = (best_height / p).div_ceil(r);
    let nw = (best_width / p).div_ceil(r);
    (nh, nw)
}

fn solve_resize_ratio(
    height: usize,
    width: usize,
    p: usize,
    r: usize,
    max_n_token: usize,
) -> (usize, usize) {
    let ratio = px(height) / px(width);
    let max_w_float = ((px(max_n_token) - 2.0) / ratio + 0.25).sqrt() - 0.5;
    let max_h_span = max_w_float * ratio;
    let cell = p * r;
    if max_w_float < 1.0 {
        return (((max_n_token - 2) / 2) * cell, cell);
    }
    if max_h_span < 1.0 {
        return (cell, (max_n_token - 3) * cell);
    }
    let beta = (max_w_float.floor() * px(cell) / px(width))
        .min(max_h_span.floor() * px(cell) / px(height));
    let bh = px_back((px(height) * beta / px(p)).floor()).max(1) * p;
    let bw = px_back((px(width) * beta / px(p)).floor()).max(1) * p;
    (bh, bw)
}

/// Plan image grid.
pub fn plan_image_grid(orig_w: usize, orig_h: usize) -> (usize, usize, usize, usize) {
    let p = ds41::VISION_PATCH_SIZE;
    let r = ds41::VISION_DOWNSAMPLE_RATIO;
    let max_tok = ds41::VISION_MAX_IMAGE_TOKENS;
    let min_px = ds41::VISION_MIN_PIXELS;

    let mut w = orig_w.max(1);
    let mut h = orig_h.max(1);
    if w * h < min_px {
        let ratio = (px(min_px) / px(w * h)).sqrt();
        w = px_back(px(w) * ratio);
        h = px_back(px(h) * ratio);
    }
    let mut best_w = w.div_ceil(p) * p;
    let mut best_h = h.div_ceil(p) * p;
    let (mut n_llm_h, mut n_llm_w) = llm_grid(best_h, best_w, p, r);
    if num_image_tokens(n_llm_h, n_llm_w) > max_tok {
        let (sh, sw) = solve_resize_ratio(h, w, p, r, max_tok);
        best_h = sh;
        best_w = sw;
        let (nh, nw) = llm_grid(best_h, best_w, p, r);
        n_llm_h = nh;
        n_llm_w = nw;
    }
    (n_llm_h, n_llm_w, best_h, best_w)
}

/// Decode standard base64, tolerating MIME/line-wrapped ASCII whitespace like Python's
/// `base64.b64decode`.
fn decode_base64_lenient(raw: &str) -> Result<Vec<u8>> {
    if !raw.bytes().any(|b| b.is_ascii_whitespace()) {
        return base64::engine::general_purpose::STANDARD
            .decode(raw)
            .context("invalid base64 payload");
    }
    let cleaned: Vec<u8> = raw
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    base64::engine::general_purpose::STANDARD
        .decode(&cleaned)
        .context("invalid base64 payload")
}

/// Decode an image from a `data:...;base64,...` URI, `http(s)://` URL, or raw base64 string.
///
/// Remote HTTP(S) fetches are capped at [`MAX_IMAGE_DOWNLOAD_BYTES`] (`25 MiB`).
///
/// # Errors
/// Returns an error for a malformed `data:` URI, an unsupported encoding, a failed or oversized
/// fetch, or an invalid base64 payload.
pub fn decode_image_url(url: &str) -> Result<Vec<u8>> {
    if let Some(rest) = url.strip_prefix("data:") {
        let (header, payload) = rest
            .split_once(',')
            .context("malformed data: image URL (missing comma)")?;
        if !header.contains(";base64") {
            bail!("unsupported data URL encoding: {header}");
        }
        return decode_base64_lenient(payload).context("invalid base64 in data: image URL");
    }
    if url.starts_with("http://") || url.starts_with("https://") {
        let agent = ureq::AgentBuilder::new()
            .timeout(std::time::Duration::from_secs(30))
            .build();
        let resp = agent
            .get(url)
            .call()
            .with_context(|| format!("failed to fetch image URL: {url}"))?;
        let max_bytes_u64 = u64::try_from(MAX_IMAGE_DOWNLOAD_BYTES).unwrap_or(u64::MAX);
        if resp
            .header("content-length")
            .and_then(|s| s.trim().parse::<u64>().ok())
            .is_some_and(|len| len > max_bytes_u64)
        {
            bail!(
                "image download from {url} exceeds maximum allowed size of {MAX_IMAGE_DOWNLOAD_BYTES} bytes"
            );
        }
        let mut bytes = Vec::new();
        let mut limited = std::io::Read::take(resp.into_reader(), max_bytes_u64.saturating_add(1));
        std::io::Read::read_to_end(&mut limited, &mut bytes)
            .context("failed to read image response body")?;
        if bytes.len() > MAX_IMAGE_DOWNLOAD_BYTES {
            bail!(
                "image download from {url} exceeds maximum allowed size of {MAX_IMAGE_DOWNLOAD_BYTES} bytes"
            );
        }
        return Ok(bytes);
    }
    decode_base64_lenient(url).context("invalid base64 image payload")
}

/// Compute exact Pillow `ImageOps.pad(..., centering=(0.5, 0.5))` geometry
/// `(new_w, new_h, off_x, off_y)` matching `inference/image_processor.py`.
///
/// Mirrors Pillow's `ImageOps.contain` (`round(orig_h / orig_w * best_w)` or
/// `round(orig_w / orig_h * best_h)` using IEEE 754 round-ties-to-even) and `ImageOps.pad`
/// centering (`round((best - new) * 0.5)` using IEEE 754 round-ties-to-even).
pub fn compute_pad_geometry(
    orig_w: usize,
    orig_h: usize,
    best_w: usize,
    best_h: usize,
) -> (u32, u32, u32, u32) {
    let target_w = dim_u32(best_w);
    let target_h = dim_u32(best_h);
    let orig_w = orig_w.max(1);
    let orig_h = orig_h.max(1);

    let im_ratio = px(orig_w) / px(orig_h);
    let dest_ratio = px(best_w) / px(best_h);
    let (new_w, new_h) = if im_ratio > dest_ratio {
        let scaled_h =
            px_u32((px(orig_h) / px(orig_w) * px(best_w)).round_ties_even()).clamp(1, target_h);
        (target_w, scaled_h)
    } else if im_ratio < dest_ratio {
        let scaled_w =
            px_u32((px(orig_w) / px(orig_h) * px(best_h)).round_ties_even()).clamp(1, target_w);
        (scaled_w, target_h)
    } else {
        (target_w, target_h)
    };

    let off_x = if new_w == target_w {
        0
    } else {
        px_u32((f64::from(target_w - new_w) * 0.5).round_ties_even())
    };
    let off_y = if new_h == target_h {
        0
    } else {
        px_u32((f64::from(target_h - new_h) * 0.5).round_ties_even())
    };
    (new_w, new_h, off_x, off_y)
}

/// Preprocess raw encoded image bytes (PNG/JPEG/WebP/GIF/BMP) into `ViT` BF16 patches.
///
/// # Errors
/// Returns an error if the bytes are not a decodable PNG/JPEG/WebP/GIF/BMP image.
///
/// # Panics
/// Panics if an image dim does not fit in `usize`; lossless on this 64-bit host.
pub fn preprocess_image_bytes(bytes: &[u8]) -> Result<PreparedImage> {
    let dyn_img = image::load_from_memory(bytes).context("failed to decode image bytes")?;
    let rgb = dyn_img.to_rgb8();
    let (orig_w, orig_h) = rgb.dimensions();
    let orig_width = usize::try_from(orig_w).expect("image width fits usize");
    let orig_height = usize::try_from(orig_h).expect("image height fits usize");
    let (n_llm_h, n_llm_w, best_h, best_w) = plan_image_grid(orig_width, orig_height);

    // Aspect-preserving pad centered on (127, 127, 127), matching Pillow `ImageOps.pad` exactly.
    let (new_w, new_h, off_x, off_y) = compute_pad_geometry(orig_width, orig_height, best_w, best_h);
    let resized = image::imageops::resize(&rgb, new_w, new_h, FilterType::CatmullRom);

    let mut canvas = RgbImage::from_pixel(dim_u32(best_w), dim_u32(best_h), Rgb([127, 127, 127]));
    image::imageops::overlay(&mut canvas, &resized, i64::from(off_x), i64::from(off_y));

    let p = ds41::VISION_PATCH_SIZE;
    let n_vit_h = best_h / p;
    let n_vit_w = best_w / p;
    let mut patches_bf16 = Vec::with_capacity(n_vit_h * n_vit_w * 3 * p * p);

    // Layout: [n_vit_h, n_vit_w, 3, p, p] matching image_processor.py!
    for vh in 0..n_vit_h {
        for vw in 0..n_vit_w {
            for c in 0..3 {
                for py in 0..p {
                    let y = dim_u32(vh * p + py);
                    for px in 0..p {
                        let x = dim_u32(vw * p + px);
                        let v = f32::from(canvas.get_pixel(x, y)[c]) / 255.0;
                        let norm = (v - 0.5) / 0.5;
                        patches_bf16.push(bf16::from_f32(norm).to_bits());
                    }
                }
            }
        }
    }

    let total_toks = num_image_tokens(n_llm_h, n_llm_w);
    let mut types = Vec::with_capacity(total_toks);
    let mut img_idxs = Vec::with_capacity(total_toks);
    types.push(IMAGE_START);
    img_idxs.push(-1);
    let mut row_idx = 0i32;
    for _ in 0..n_llm_h {
        for _ in 0..n_llm_w {
            types.push(IMAGE);
            img_idxs.push(row_idx);
            row_idx += 1;
        }
        types.push(IMAGE_NEW_LINE);
        img_idxs.push(-1);
    }
    types.push(IMAGE_END);
    img_idxs.push(-1);

    Ok(PreparedImage {
        start: 0,
        patches_bf16,
        n_vit_h,
        n_vit_w,
        n_llm_h,
        n_llm_w,
        types,
        img_idxs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_grid_matches_reference() {
        let (nh, nw, bh, bw) = plan_image_grid(640, 480);
        assert!(
            num_image_tokens(nh, nw) <= ds41::VISION_MAX_IMAGE_TOKENS,
            "image token count must stay within VISION_MAX_IMAGE_TOKENS"
        );
        assert_eq!(bh % ds41::VISION_PATCH_SIZE, 0, "best_h patch aligned");
        assert_eq!(bw % ds41::VISION_PATCH_SIZE, 0, "best_w patch aligned");
    }

    #[test]
    fn grid_and_pad_geometry_match_pillow_imageops_pad_across_22_sizes() {
        // Exact ground truth generated by official `inference/image_processor.py` + `PIL.ImageOps.pad`.
        let cases: &[((usize, usize), (usize, usize, usize, usize), (u32, u32, u32, u32))] = &[
            ((640, 480), (12, 16, 490, 644), (644, 483, 0, 4)),
            ((1280, 720), (18, 31, 728, 1288), (1288, 724, 0, 2)),
            ((720, 1280), (31, 18, 1288, 728), (724, 1288, 2, 0)),
            ((640, 481), (12, 16, 490, 644), (644, 484, 0, 3)),
            ((1920, 1080), (23, 41, 966, 1708), (1708, 961, 0, 2)),
            ((100, 100), (13, 13, 546, 546), (546, 546, 0, 0)),
            ((1024, 1024), (25, 25, 1036, 1036), (1036, 1036, 0, 0)),
            ((1, 1), (13, 13, 546, 546), (546, 546, 0, 0)),
            ((13, 13), (13, 13, 546, 546), (546, 546, 0, 0)),
            ((14, 14), (13, 13, 546, 546), (546, 546, 0, 0)),
            ((300, 200), (11, 16, 448, 672), (672, 448, 0, 0)),
            ((800, 600), (15, 20, 602, 812), (803, 602, 4, 0)),
            ((1000, 333), (8, 24, 336, 1008), (1008, 336, 0, 0)),
            ((333, 1000), (24, 8, 1008, 336), (336, 1008, 0, 0)),
            ((2048, 1536), (27, 36, 1134, 1512), (1512, 1134, 0, 0)),
            ((3840, 2160), (23, 41, 966, 1708), (1708, 961, 0, 2)),
            ((4000, 100), (3, 96, 112, 4004), (4004, 100, 0, 6)),
            ((100, 4000), (96, 3, 4004, 112), (100, 4004, 6, 0)),
            ((543, 545), (13, 13, 546, 546), (544, 546, 1, 0)),
            ((544, 544), (13, 13, 546, 546), (546, 546, 0, 0)),
            ((777, 519), (13, 19, 532, 784), (784, 524, 0, 4)),
            ((1366, 768), (19, 33, 770, 1372), (1370, 770, 1, 0)),
        ];
        for &((w, h), exp_grid, exp_pad) in cases {
            let grid = plan_image_grid(w, h);
            assert_eq!(grid, exp_grid, "plan_image_grid mismatch for {w}x{h}");
            let (_, _, best_h, best_w) = grid;
            let pad = compute_pad_geometry(w, h, best_w, best_h);
            assert_eq!(pad, exp_pad, "compute_pad_geometry mismatch for {w}x{h}");
        }
    }

    #[test]
    fn decode_image_url_strips_mime_base64_whitespace() {
        let payload = b"DeepSeek-V4.1-Flash vision payload";
        let b64 = base64::engine::general_purpose::STANDARD.encode(payload);
        // Split across MIME CRLF + spaces + tabs.
        let wrapped = format!(
            "  {}\r\n\t{} \n{}  ",
            &b64[..8],
            &b64[8..20],
            &b64[20..]
        );
        let decoded_raw = decode_image_url(&wrapped).expect("decode wrapped raw base64");
        assert_eq!(decoded_raw, payload, "raw base64 whitespace must be stripped");

        let data_uri = format!("data:image/png;base64,{wrapped}");
        let decoded_uri = decode_image_url(&data_uri).expect("decode wrapped data URI base64");
        assert_eq!(decoded_uri, payload, "data URI base64 whitespace must be stripped");
    }
}
