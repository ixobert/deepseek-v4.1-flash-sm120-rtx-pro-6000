//! Native DeepSeek-V4.1 `ViT` + 3x3 Aligner vision encoder.
//!
//! All 259 BF16 weights (~0.95 GiB) and the reusable scratch arena (420 MiB) live in GPU 0
//! GDDR7 VRAM (`DeviceBuf<u16>`) to avoid PCIe UVA bottlenecks on discrete x86 GPUs. Only the
//! compact final aligned image embeddings (`aligner_uva`, <=10 MiB) and delimiter vectors live
//! in portable pinned UVA (`UvaPinnedBuf`) so all TP ranks can inject them at Layer 0.

use std::collections::VecDeque;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use ds_config::ds41;
use ds_cuda::{CudaStream, DeviceBuf, UvaPinnedBuf, check_cuda, ffi};
use ds_frontend::PreparedImage;
use ds_weights::SafetensorsStore;

use crate::alined::alined_slice;
use crate::nums::{count_i32, size_f32};

const DEFAULT_VISION_CACHE_MAX_ENTRIES: usize = 2048;
const DEFAULT_VISION_CACHE_MAX_MIB: usize = 20 * 1024; // 20 GiB pageable host RAM budget (0 pinned mlock!)
const VISION_STAGING_POOL_CAP: usize = 16; // <= 160.3 MiB reusable portable pinned staging pool
const VISION_STAGING_BUF_U16S: usize = ds41::VISION_MAX_IMAGE_TOKENS * ds41::HIDDEN_SIZE; // 5,242,880 u16s = 10 MiB
const VISION_STAGING_SPAN_CAP: usize = 4096; // covers max image span (<=2050 tokens): 4 KiB types + 16 KiB idxs

/// Pageable host-RAM cached image embeddings (`0 bytes` pinned/mlocked RAM, H3).
struct CachedImageData {
    span_len: usize,
    aligner: Vec<u16>,
    types: Vec<u8>,
    img_idxs: Vec<i32>,
}

/// One pooled set of portable pinned UVA buffers for a single in-flight image (0 `cudaHostAlloc` on cache hit!).
#[derive(Debug)]
struct VisionStagingSlot {
    aligner: UvaPinnedBuf<u16>,
    types: UvaPinnedBuf<u8>,
    img_idxs: UvaPinnedBuf<i32>,
}

/// RAII portable pinned UVA staging buffers returned to `VisionState`'s reusable pool on drop.
#[derive(Debug)]
pub struct PooledVisionUva {
    slot: Option<VisionStagingSlot>,
    pool: Option<Arc<parking_lot::Mutex<Vec<VisionStagingSlot>>>>,
}

impl PooledVisionUva {
    fn acquire(
        pool: &Arc<parking_lot::Mutex<Vec<VisionStagingSlot>>>,
        needed_u16s: usize,
        needed_span: usize,
    ) -> Result<Self> {
        if needed_u16s <= VISION_STAGING_BUF_U16S && needed_span <= VISION_STAGING_SPAN_CAP {
            let slot = match pool.lock().pop() {
                Some(s) => s,
                None => VisionStagingSlot {
                    aligner: UvaPinnedBuf::<u16>::alloc(VISION_STAGING_BUF_U16S)?,
                    types: UvaPinnedBuf::<u8>::alloc(VISION_STAGING_SPAN_CAP)?,
                    img_idxs: UvaPinnedBuf::<i32>::alloc(VISION_STAGING_SPAN_CAP)?,
                },
            };
            Ok(Self {
                slot: Some(slot),
                pool: Some(Arc::clone(pool)),
            })
        } else {
            Ok(Self {
                slot: Some(VisionStagingSlot {
                    aligner: UvaPinnedBuf::<u16>::alloc(needed_u16s)?,
                    types: UvaPinnedBuf::<u8>::alloc(needed_span)?,
                    img_idxs: UvaPinnedBuf::<i32>::alloc(needed_span)?,
                }),
                pool: None,
            })
        }
    }

    /// Pointer to the portable pinned BF16 aligner embeddings.
    #[inline]
    pub fn aligner_ptr(&self) -> *const u16 {
        self.slot.as_ref().expect("live pooled UVA slot").aligner.as_ptr()
    }

    /// Pointer to the portable pinned per-span token kind codes.
    #[inline]
    pub fn types_ptr(&self) -> *const u8 {
        self.slot.as_ref().expect("live pooled UVA slot").types.as_ptr()
    }

    /// Pointer to the portable pinned per-span source row indices.
    #[inline]
    pub fn img_idxs_ptr(&self) -> *const i32 {
        self.slot.as_ref().expect("live pooled UVA slot").img_idxs.as_ptr()
    }

    #[inline]
    fn aligner_mut_ptr(&mut self) -> *mut u16 {
        self.slot.as_mut().expect("live pooled UVA slot").aligner.as_mut_ptr()
    }

    #[inline]
    fn aligner_slice(&self) -> &[u16] {
        self.slot.as_ref().expect("live pooled UVA slot").aligner.as_slice()
    }

    #[inline]
    fn aligner_mut_slice(&mut self) -> &mut [u16] {
        self.slot.as_mut().expect("live pooled UVA slot").aligner.as_mut_slice()
    }

    #[inline]
    fn types_mut_slice(&mut self) -> &mut [u8] {
        self.slot.as_mut().expect("live pooled UVA slot").types.as_mut_slice()
    }

    #[inline]
    fn img_idxs_mut_slice(&mut self) -> &mut [i32] {
        self.slot.as_mut().expect("live pooled UVA slot").img_idxs.as_mut_slice()
    }
}

impl Drop for PooledVisionUva {
    fn drop(&mut self) {
        if let (Some(pool), Some(slot)) = (self.pool.take(), self.slot.take()) {
            let mut guard = pool.lock();
            if guard.len() < VISION_STAGING_POOL_CAP {
                guard.push(slot);
            }
        }
    }
}

/// RAII guard that synchronizes a `CudaStream` on drop unless explicitly disarmed after the
/// normal completion sync, ensuring early `?` returns drain in-flight async H2D/ViT/D2H ops
/// before releasing `VisionScratchArena`, returning `PooledVisionUva`, or dropping caller patches (H4).
struct StreamSyncGuard<'a> {
    stream: Option<&'a CudaStream>,
}

impl<'a> StreamSyncGuard<'a> {
    #[inline]
    const fn new(stream: &'a CudaStream) -> Self {
        Self {
            stream: Some(stream),
        }
    }

    #[inline]
    fn disarm(&mut self) {
        self.stream = None;
    }
}

impl Drop for StreamSyncGuard<'_> {
    fn drop(&mut self) {
        if let Some(stream) = self.stream.take() {
            let _ = stream.sync();
        }
    }
}

/// Compact content-addressed image span key stored in `PrefixSnapshot` and `ActiveSeq`
/// so multimodal prefix-cache matching is O(num_images) and 100% collision-free across images.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageSpanKey {
    /// Inclusive prompt token start of the image span (`IMAGE_START`).
    pub start: usize,
    /// Exclusive prompt token end of the image span (`start + types.len()`).
    pub end: usize,
    /// Deterministic 128-bit content hash of `(n_vit_h, n_vit_w, n_llm_h, n_llm_w, patches, types, img_idxs)`.
    pub hash: [u64; 2],
}

/// Deterministic 128-bit content hash over a `PreparedImage`'s geometry, patches, and span layout.
#[must_use]
pub fn image_content_hash(img: &PreparedImage) -> [u64; 2] {
    #[inline]
    fn mix64(mut x: u64) -> u64 {
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }
    let mut h0: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h1: u64 = 0x8422_2325_cbf2_9ce4;
    let mut feed = |v: u64| {
        h0 = (h0 ^ v).wrapping_mul(0x0000_0100_0000_01b3);
        h1 = mix64(h1.rotate_left(17) ^ v.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    };
    feed(img.n_vit_h as u64);
    feed(img.n_vit_w as u64);
    feed(img.n_llm_h as u64);
    feed(img.n_llm_w as u64);
    feed(img.patches_bf16.len() as u64);
    feed(img.types.len() as u64);
    feed(img.img_idxs.len() as u64);
    for chunk in img.patches_bf16.chunks(4) {
        let mut word = 0u64;
        for (i, &u) in chunk.iter().enumerate() {
            word |= u64::from(u) << (i * 16);
        }
        feed(word);
    }
    for chunk in img.types.chunks(8) {
        let mut word = 0u64;
        for (i, &b) in chunk.iter().enumerate() {
            word |= u64::from(b) << (i * 8);
        }
        feed(word);
    }
    for chunk in img.img_idxs.chunks(2) {
        let lo = u64::from(chunk[0].cast_unsigned());
        let hi = chunk.get(1).map_or(0u64, |v| u64::from(v.cast_unsigned()));
        feed(lo | (hi << 32));
    }
    [mix64(h0), mix64(h1 ^ h0.rotate_left(29))]
}

/// Precompute sorted `ImageSpanKey`s for all images in a prompt.
#[must_use]
pub fn image_span_keys(images: &[PreparedImage]) -> Vec<ImageSpanKey> {
    let mut keys: Vec<ImageSpanKey> = images
        .iter()
        .map(|img| ImageSpanKey {
            start: img.start,
            end: img.start.saturating_add(img.types.len()),
            hash: image_content_hash(img),
        })
        .collect();
    keys.sort_unstable_by_key(|k| (k.start, k.end));
    keys
}

/// Clamp `pos` so it never falls strictly inside any image span (`span.start < pos < span.end`).
#[must_use]
pub fn clamp_outside_image_spans(mut pos: usize, imgs: &[ImageSpanKey]) -> usize {
    for span in imgs {
        if span.start < pos && pos < span.end {
            pos = span.start;
        }
    }
    pos
}

/// Longest bit-exact common prefix length across two prompts that may contain interleaved images.
///
/// Guarantees:
/// - Every token in `[0..lcp)` is identical.
/// - Every image span overlapping `[0..lcp)` has identical `(start, end, 128-bit content hash)`
///   in both prompts and ends at or before `lcp` (never slicing inside an image span).
/// - Any mismatched image clamps the common prefix strictly to `<= first_mismatch.start`.
#[must_use]
pub fn multimodal_common_prefix_len(
    toks_a: &[u32],
    imgs_a: &[ImageSpanKey],
    toks_b: &[u32],
    imgs_b: &[ImageSpanKey],
) -> usize {
    let mut lcp = toks_a
        .iter()
        .zip(toks_b.iter())
        .take_while(|(a, b)| a == b)
        .count();
    if imgs_a.is_empty() && imgs_b.is_empty() {
        return lcp;
    }
    let mut ia = 0usize;
    let mut ib = 0usize;
    loop {
        let a_opt = imgs_a.get(ia).filter(|s| s.start < lcp);
        let b_opt = imgs_b.get(ib).filter(|s| s.start < lcp);
        match (a_opt, b_opt) {
            (None, None) => break,
            (Some(a), None) => {
                lcp = lcp.min(a.start);
                break;
            }
            (None, Some(b)) => {
                lcp = lcp.min(b.start);
                break;
            }
            (Some(a), Some(b)) => {
                if a == b && a.end <= lcp {
                    ia += 1;
                    ib += 1;
                } else {
                    lcp = lcp.min(a.start.min(b.start));
                    break;
                }
            }
        }
    }
    clamp_outside_image_spans(clamp_outside_image_spans(lcp, imgs_a), imgs_b)
}

struct VisionLruCache {
    entries: VecDeque<([u64; 2], Arc<CachedImageData>, usize)>,
    total_bytes: usize,
    max_entries: usize,
    max_bytes: usize,
}

impl VisionLruCache {
    fn new() -> Self {
        let max_entries = std::env::var("DS_VISION_CACHE_MAX_ENTRIES")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(DEFAULT_VISION_CACHE_MAX_ENTRIES);
        let max_mib = std::env::var("DS_VISION_CACHE_MAX_MIB")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(DEFAULT_VISION_CACHE_MAX_MIB);
        Self {
            entries: VecDeque::with_capacity(max_entries.min(2048)),
            total_bytes: 0,
            max_entries,
            max_bytes: max_mib.saturating_mul(1024 * 1024),
        }
    }

    fn get(&mut self, key: [u64; 2]) -> Option<Arc<CachedImageData>> {
        let pos = self.entries.iter().position(|(k, _, _)| *k == key)?;
        let (k, data, bytes) = self.entries.remove(pos)?;
        let out = Arc::clone(&data);
        self.entries.push_back((k, data, bytes));
        Some(out)
    }

    fn insert(&mut self, key: [u64; 2], data: Arc<CachedImageData>, bytes: usize) {
        if let Some(pos) = self.entries.iter().position(|(k, _, _)| *k == key)
            && let Some((_, _, old_bytes)) = self.entries.remove(pos)
        {
            self.total_bytes = self.total_bytes.saturating_sub(old_bytes);
        }
        while !self.entries.is_empty()
            && (self.entries.len() >= self.max_entries
                || self.total_bytes.saturating_add(bytes) > self.max_bytes)
        {
            if let Some((_, _, old_bytes)) = self.entries.pop_front() {
                self.total_bytes = self.total_bytes.saturating_sub(old_bytes);
            }
        }
        if bytes <= self.max_bytes {
            self.total_bytes = self.total_bytes.saturating_add(bytes);
            self.entries.push_back((key, data, bytes));
        }
    }

    fn evict_to_bytes(&mut self, target_bytes: usize) -> usize {
        let mut evicted = 0usize;
        while self.total_bytes > target_bytes
            && let Some((_, _, old_bytes)) = self.entries.pop_front()
        {
            self.total_bytes = self.total_bytes.saturating_sub(old_bytes);
            evicted += 1;
        }
        evicted
    }
}

struct VisionBlockWeights {
    norm1: DeviceBuf<u16>,
    wqkv_w: DeviceBuf<u16>,
    wqkv_b: DeviceBuf<u16>,
    wo_w: DeviceBuf<u16>,
    wo_b: DeviceBuf<u16>,
    norm2: DeviceBuf<u16>,
    mlp_w1: DeviceBuf<u16>,
    mlp_w2: DeviceBuf<u16>,
}

/// Reusable GDDR7 device bump arena for transient `ViT` + Aligner activations (0 per-image cudaMalloc!).
struct VisionScratchArena {
    slab: DeviceBuf<u16>,
    cursor: usize,
}

impl VisionScratchArena {
    /// 420 MiB GDDR7 slab covers max 1024-token images (~9216 `ViT` patches, ~376 MiB peak including aligner output).
    fn alloc() -> Result<Self> {
        Ok(Self {
            slab: DeviceBuf::<u16>::alloc(210 * 1024 * 1024)?, // 420 MiB
            cursor: 0,
        })
    }

    #[inline]
    fn reset(&mut self) {
        self.cursor = 0;
    }

    /// Reserves `n_u16` elements (256-byte aligned) and returns their offset from the slab base.
    #[inline]
    fn bump(&mut self, n_u16: usize) -> Result<usize> {
        let aligned = (n_u16 + 127) & !127; // 256-byte alignment
        let end = self.cursor + aligned;
        anyhow::ensure!(
            end <= self.slab.len(),
            "VisionScratchArena overflow: need {end} u16s > {}",
            self.slab.len()
        );
        let off = self.cursor;
        self.cursor = end;
        Ok(off)
    }

    /// Device pointer of an offset `bump` returned since the last `reset`.
    #[inline]
    fn ptr(&mut self, off: usize) -> *mut u16 {
        assert!(off <= self.cursor, "vision arena offset past the cursor");
        // SAFETY: `off` came from `bump`, so it is inside the slab this arena owns.
        unsafe { self.slab.as_mut_ptr().add(off) }
    }
}

/// One image part-way through the encoder, parked between two `encode_image_step` calls.
///
/// It owns the pinned staging slot the result is copied into and the offsets of its activations
/// in the arena. Between steps nothing of it runs on the card, so dropping it is always safe.
struct EncodeJob {
    /// Content hash of the image.
    key: [u64; 2],
    /// Pinned staging the aligner output is copied into by the last slice.
    staging: PooledVisionUva,
    patches_off: usize,
    x_off: usize,
    norm_off: usize,
    qkv_off: usize,
    q_off: usize,
    k_off: usize,
    v_off: usize,
    attn_off: usize,
    mlp_w1_off: usize,
    mlp_act_off: usize,
    /// `ViT` layers already run and synced.
    next_layer: usize,
    /// Whether the patch copy-in and the patch embedding ran.
    embedded: bool,
    /// Host time per layer of the last slice, which sizes the next one.
    per_layer: Option<std::time::Duration>,
    /// Steps taken so far.
    slices: u32,
    /// Host time spent inside steps (each one ends with a stream sync).
    gpu: std::time::Duration,
    /// When the first step started.
    begun: std::time::Instant,
}

/// The arena and the one encode that may be using it, under one lock.
struct VisionEncodeState {
    arena: VisionScratchArena,
    /// The encode parked between two steps. `Some` means the arena is in use.
    job: Option<EncodeJob>,
}

/// How one finished encode went, for the step trace and the metrics.
#[derive(Debug, Clone, Copy)]
pub struct EncodeStats {
    /// `ViT` patches of the image.
    pub patches: usize,
    /// Steps the encode was run in.
    pub slices: u32,
    /// Host time spent inside those steps; every step ends with a stream sync, so this is the
    /// time the card spent on the image.
    pub gpu: std::time::Duration,
    /// Time from the first step to the end of the last, including whatever ran in between.
    pub wall: std::time::Duration,
}

/// Host time one scheduler turn lets the encoder run before it must yield: a slice is as many
/// whole `ViT` layers as fit into this at the measured time per layer, and at least one. About
/// one decode pass, so an encode costs the other requests one pass-length wait per turn; a layer
/// longer than this is a slice of its own.
pub const VISION_SLICE_BUDGET: std::time::Duration = std::time::Duration::from_millis(8);

/// The slice budget in force: `DS_VISION_SLICE_MS` (whole milliseconds, read once at the first
/// encode) or `VISION_SLICE_BUDGET`. `0` gives one layer per slice; a value above the encode
/// time gives the fewest slices (the first slice is always one layer).
pub fn vision_slice_budget() -> std::time::Duration {
    static BUDGET: std::sync::OnceLock<std::time::Duration> = std::sync::OnceLock::new();
    *BUDGET.get_or_init(|| {
        let budget = std::env::var("DS_VISION_SLICE_MS")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map_or(VISION_SLICE_BUDGET, std::time::Duration::from_millis);
        tracing::info!(slice_budget_ms = budget.as_millis(), "vision encode slice budget");
        budget
    })
}

/// Outcome of one `Gb300ModelRunner::encode_images_step` over the images of one request.
#[derive(Debug, Clone, Copy)]
pub struct ImagesStep {
    /// Every image the request needs is encoded.
    pub done: bool,
    /// Host time of the encoder slice this call ran and waited for, `None` when the cache had
    /// everything and no kernel ran.
    pub slice: Option<std::time::Duration>,
    /// Set when that slice finished an image.
    pub finished: Option<EncodeStats>,
    /// `ViT` layers of the current image done after this call.
    pub layers_done: usize,
}

impl ImagesStep {
    /// All needed images are encoded and this call ran no kernel.
    #[must_use]
    pub fn done_without_slice() -> Self {
        Self {
            done: true,
            slice: None,
            finished: None,
            layers_done: 0,
        }
    }
}

/// Outcome of one `VisionState::encode_image_step`.
#[derive(Debug)]
pub enum EncodeStep {
    /// The image is encoded. `stats` is `None` when the cache had it and no kernel ran.
    Ready {
        /// The encoded image, positioned at the request's span.
        image: EncodedImage,
        /// Timing of the encode, absent for a cache hit.
        stats: Option<EncodeStats>,
    },
    /// A slice ran and layers remain; nothing is running on the card.
    Pending {
        /// `ViT` layers done so far.
        layers_done: usize,
    },
}

/// GDDR7-resident DeepSeek-V4.1 `ViT` (32 layers, D=1024) + 3x3 Aligner (9216->5120->5120).
pub struct VisionState {
    /// Patch-embed projection `[1024, 588]` BF16.
    patch_w: DeviceBuf<u16>,
    /// Patch-embed bias `[1024]` BF16.
    patch_b: DeviceBuf<u16>,
    /// The 32 `ViT` blocks weights, in layer order.
    blocks: Vec<VisionBlockWeights>,
    /// Final `ViT` RMS norm weight `[1024]` BF16.
    norm: DeviceBuf<u16>,
    /// Aligner stage-1 projection `[9216, 5120]` BF16.
    aligner_w1_w: DeviceBuf<u16>,
    /// Aligner stage-1 bias `[5120]` BF16.
    aligner_w1_b: DeviceBuf<u16>,
    /// Aligner stage-2 projection `[5120, 5120]` BF16.
    aligner_w2_w: DeviceBuf<u16>,
    /// Aligner stage-2 bias `[5120]` BF16.
    aligner_w2_b: DeviceBuf<u16>,
    /// `[5120]` BF16 embedding written at an image's first span token (portable pinned UVA for all TP ranks).
    pub image_start: Arc<UvaPinnedBuf<u16>>,
    /// `[5120]` BF16 embedding written at an image's last span token (portable pinned UVA for all TP ranks).
    pub image_end: Arc<UvaPinnedBuf<u16>>,
    /// `[5120]` BF16 embedding written at each image newline row (portable pinned UVA for all TP ranks).
    pub image_newline: Arc<UvaPinnedBuf<u16>>,
    /// Reusable bump arena for the transient `ViT` and Aligner buffers in GPU 0 GDDR7, with the
    /// encode currently parked in it (one image at a time).
    enc: parking_lot::Mutex<VisionEncodeState>,
    /// Small reusable portable pinned staging pool (<=160.3 MiB) for active in-flight images (H3/HIGH-1).
    staging_pool: Arc<parking_lot::Mutex<Vec<VisionStagingSlot>>>,
    /// Bounded LRU cache of encoded image embeddings in pageable host RAM (default 2048 entries / 20 GiB).
    cache: parking_lot::Mutex<VisionLruCache>,
}

impl std::fmt::Debug for VisionState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let c = self.cache.lock();
        f.debug_struct("VisionState")
            .field("blocks", &self.blocks.len())
            .field("cached_images", &c.entries.len())
            .field("cached_mib", &(c.total_bytes / (1024 * 1024)))
            .finish_non_exhaustive()
    }
}

/// Shared Grace-UVA backing for one encoded image (reusable across turns via `Arc`).
#[derive(Debug)]
pub struct EncodedImageData {
    /// Tokens the image occupies in the prompt.
    pub span_len: usize,
    /// Pooled portable pinned UVA staging buffers (`aligner`, `types`, `img_idxs`).
    pub staging: PooledVisionUva,
    /// Shared `[5120]` BF16 image_start delimiter (portable pinned UVA, usable on all TP ranks).
    pub image_start: Arc<UvaPinnedBuf<u16>>,
    /// Shared `[5120]` BF16 image_end delimiter (portable pinned UVA, usable on all TP ranks).
    pub image_end: Arc<UvaPinnedBuf<u16>>,
    /// Shared `[5120]` BF16 image_newline delimiter (portable pinned UVA, usable on all TP ranks).
    pub image_newline: Arc<UvaPinnedBuf<u16>>,
}

/// Positioned reference to an encoded image ready for Layer-0 `h_hc` injection during prefill.
#[derive(Debug, Clone)]
pub struct EncodedImage {
    /// Prompt position the image's span starts at.
    pub start: usize,
    /// Shared UVA backing, reusable across turns through the LRU cache.
    pub data: Arc<EncodedImageData>,
}

fn load_bf16_uva(store: &SafetensorsStore, name: &str) -> Result<UvaPinnedBuf<u16>> {
    let raw = store
        .tensor_bytes(name)
        .with_context(|| format!("missing vision tensor {name}"))?;
    // A BF16 tensor is two bythes per element: an odd byth count would leave the last element
    // half-copied, so it is rejected before any view is formed.
    ensure!(
        raw.len().is_multiple_of(2),
        "odd byth count for the BF16 vision tensor {name}"
    );
    // SAFETY: the check above plus `alined_slice` (`bytemuck`'s checked cast) prove the bythes are
    // a whole number of `u16` elements and that the mmapped start meets `u16`'s alignment, so the
    // pinned copy covers exactly the tensor.
    let bf16_sl: &[u16] = alined_slice(raw).with_context(|| format!("vision tensor {name}"))?;
    UvaPinnedBuf::from_slice(bf16_sl)
}

fn load_bf16_device(
    store: &SafetensorsStore,
    name: &str,
    stream: &CudaStream,
) -> Result<DeviceBuf<u16>> {
    let raw = store
        .tensor_bytes(name)
        .with_context(|| format!("missing vision tensor {name}"))?;
    ensure!(
        raw.len().is_multiple_of(2),
        "odd byte count for the BF16 vision tensor {name}"
    );
    let bf16_sl: &[u16] = alined_slice(raw).with_context(|| format!("vision tensor {name}"))?;
    DeviceBuf::from_slice(bf16_sl, stream)
}

impl VisionState {
    /// Load all 259 BF16 vision + aligner tensors into GPU 0 GDDR7 (~0.95 GiB) and delimiter
    /// embeddings into portable pinned UVA so all TP ranks can inject them at Layer 0.
    ///
    /// # Errors
    ///
    /// Returns the checkpoint's missing/partial vision tensors and any device or UVA allocation
    /// failure; a checkpoint without vision leaves the state `None` instead of erroring.
    pub fn load(store: &SafetensorsStore, stream: &CudaStream) -> Result<Option<Self>> {
        if store.tensor_bytes("vision.patch_embed.proj.weight").is_err() {
            return Ok(None);
        }
        let patch_w = load_bf16_device(store, "vision.patch_embed.proj.weight", stream)?;
        let patch_b = load_bf16_device(store, "vision.patch_embed.proj.bias", stream)?;
        let mut blocks = Vec::with_capacity(ds41::VISION_NUM_LAYERS);
        for i in 0..ds41::VISION_NUM_LAYERS {
            let p = format!("vision.blocks.{i}");
            blocks.push(VisionBlockWeights {
                norm1: load_bf16_device(store, &format!("{p}.norm1.weight"), stream)?,
                wqkv_w: load_bf16_device(store, &format!("{p}.attn.wqkv.weight"), stream)?,
                wqkv_b: load_bf16_device(store, &format!("{p}.attn.wqkv.bias"), stream)?,
                wo_w: load_bf16_device(store, &format!("{p}.attn.wo.weight"), stream)?,
                wo_b: load_bf16_device(store, &format!("{p}.attn.wo.bias"), stream)?,
                norm2: load_bf16_device(store, &format!("{p}.norm2.weight"), stream)?,
                mlp_w1: load_bf16_device(store, &format!("{p}.mlp.w1.weight"), stream)?,
                mlp_w2: load_bf16_device(store, &format!("{p}.mlp.w2.weight"), stream)?,
            });
        }
        let norm = load_bf16_device(store, "vision.norm.weight", stream)?;
        let aligner_w1_w = load_bf16_device(store, "aligner.w1.weight", stream)?;
        let aligner_w1_b = load_bf16_device(store, "aligner.w1.bias", stream)?;
        let aligner_w2_w = load_bf16_device(store, "aligner.w2.weight", stream)?;
        let aligner_w2_b = load_bf16_device(store, "aligner.w2.bias", stream)?;
        stream.sync()?;
        let image_start = Arc::new(load_bf16_uva(store, "image_start")?);
        let image_end = Arc::new(load_bf16_uva(store, "image_end")?);
        let image_newline = Arc::new(load_bf16_uva(store, "image_newline")?);

        Ok(Some(Self {
            patch_w,
            patch_b,
            blocks,
            norm,
            aligner_w1_w,
            aligner_w1_b,
            aligner_w2_w,
            aligner_w2_b,
            image_start,
            image_end,
            image_newline,
            enc: parking_lot::Mutex::new(VisionEncodeState {
                arena: VisionScratchArena::alloc()?,
                job: None,
            }),
            staging_pool: Arc::new(parking_lot::Mutex::new(Vec::with_capacity(
                VISION_STAGING_POOL_CAP,
            ))),
            cache: parking_lot::Mutex::new(VisionLruCache::new()),
        }))
    }

    /// Total host RAM bytes currently held by `VisionLruCache`.
    pub fn cache_resident_bytes(&self) -> usize {
        self.cache.lock().total_bytes
    }

    /// Evict oldest cached image embeddings until `VisionLruCache` is at or below `target_bytes`.
    pub fn evict_cache_to_bytes(&self, target_bytes: usize) -> usize {
        self.cache.lock().evict_to_bytes(target_bytes)
    }

    /// Encode one `PreparedImage` through the 32-layer `ViT` + 3x3 Aligner, blocking until it is done
    /// (returns an `Arc`-shared cached entry in 0ms if the same image was already encoded).
    ///
    /// This is `encode_image_step` driven to completion with no budget (the first layer, then all
    /// the rest in one slice), so it runs exactly the kernels, order and values of the sliced path
    /// the scheduler uses.
    ///
    /// # Errors
    ///
    /// Returns an arena overflow, a CUDA kernel failure, or a Grace-UVA allocation failure.
    pub fn encode_image(&self, img: &PreparedImage, stream: &CudaStream) -> Result<EncodedImage> {
        let key = image_content_hash(img);
        loop {
            if let EncodeStep::Ready { image, .. } =
                self.encode_image_step(img, key, stream, std::time::Duration::MAX)?
            {
                return Ok(image);
            }
        }
    }

    /// Content hash and finished layer count of the encode parked between two steps, if any.
    pub fn encode_in_flight(&self) -> Option<([u64; 2], usize)> {
        self.enc.lock().job.as_ref().map(|j| (j.key, j.next_layer))
    }

    /// Drops the encode parked between two steps, if any, and frees the arena and its staging slot.
    ///
    /// Every step syncs the stream before it returns, so no kernel or copy of the dropped encode is
    /// still running. Returns whether there was one.
    pub fn abort_encode(&self) -> bool {
        let mut st = self.enc.lock();
        let had = st.job.take().is_some();
        if had {
            st.arena.reset();
        }
        had
    }

    /// The cache-hit path of an encode: copies the cached embeddings into pooled pinned staging
    /// without touching the GPU or the arena. `None` on a miss.
    ///
    /// # Errors
    ///
    /// Returns a pinned-staging allocation failure.
    pub fn encode_cached(&self, img: &PreparedImage, key: [u64; 2]) -> Result<Option<EncodedImage>> {
        let Some(cached) = self.cache.lock().get(key) else {
            return Ok(None);
        };
        let mut staging =
            PooledVisionUva::acquire(&self.staging_pool, cached.aligner.len(), cached.span_len)?;
        staging.aligner_mut_slice()[..cached.aligner.len()].copy_from_slice(&cached.aligner);
        staging.types_mut_slice()[..cached.span_len].copy_from_slice(&cached.types);
        staging.img_idxs_mut_slice()[..cached.span_len].copy_from_slice(&cached.img_idxs);
        Ok(Some(EncodedImage {
            start: img.start,
            data: Arc::new(EncodedImageData {
                span_len: cached.span_len,
                staging,
                image_start: Arc::clone(&self.image_start),
                image_end: Arc::clone(&self.image_end),
                image_newline: Arc::clone(&self.image_newline),
            }),
        }))
    }

    /// Advances the encode of `img` (content hash `key`) by one slice on `stream` and waits for it.
    ///
    /// A slice is whole `ViT` layers queued back to back and one stream sync: one layer, or as
    /// many as fit into `budget` at the time per layer the previous slice took (so a zero budget
    /// is one layer per step and an unbounded one is the first layer, then all the rest). The first
    /// slice also copies the patches in and runs the patch embedding; the slice that runs layer
    /// 32 also runs the aligner and the copy out. Every slice ends synced, so when this returns
    /// nothing of the encode is running on the card: the caller may run any other work, drop the
    /// request, or call `abort_encode`. `img.patches_bf16` is only read during the first slice.
    ///
    /// There is one arena, so one encode at a time. A parked encode of a different image is dropped
    /// and this one starts from its first layer; the scheduler therefore gives the encode turn to
    /// the request whose image is parked for as long as that request is alive.
    ///
    /// Same kernels, same order and same values as one uninterrupted encode: only stream syncs
    /// are added between slices.
    ///
    /// # Errors
    ///
    /// Returns an arena overflow, a CUDA kernel failure, or a Grace-UVA allocation failure. The
    /// stream is drained first and the parked encode is dropped, so the arena and the staging slot
    /// are free again.
    ///
    /// # Panics
    ///
    /// Panics only on an internal shape invariant (the arena cursor bound and the patch-texel
    /// count are derived from the checkpoint config), never on image content.
    #[expect(
        clippy::too_many_lines,
        reason = "start, slice, error drain and finish of one encode share the arena lock and the sync guard"
    )]
    pub fn encode_image_step(
        &self,
        img: &PreparedImage,
        key: [u64; 2],
        stream: &CudaStream,
        budget: std::time::Duration,
    ) -> Result<EncodeStep> {
        if let Some(image) = self.encode_cached(img, key)? {
            return Ok(EncodeStep::Ready { image, stats: None });
        }
        let t0 = std::time::Instant::now();
        let mut guard = self.enc.lock();
        let st = &mut *guard;
        if st.job.as_ref().is_some_and(|j| j.key != key) {
            // Nothing of the parked encode is running (every step ends synced), so dropping it
            // only returns its staging slot and lets the arena be reset below.
            st.job = None;
        }
        if st.job.is_none() {
            let n = img.n_vit_h * img.n_vit_w;
            let d = ds41::VISION_HIDDEN_SIZE;
            let inter = ds41::VISION_INTERMEDIATE_SIZE;
            let out_elems = img.n_llm_h * img.n_llm_w * ds41::HIDDEN_SIZE;
            // Pooled pinned staging first, the arena second: the same order as before slicing.
            let staging = PooledVisionUva::acquire(&self.staging_pool, out_elems, img.types.len())?;
            // O(1) bump-allocate all transient ViT buffers from the reusable GPU 0 arena
            // (0 per-image cudaMalloc/cudaFree, 0 PCIe UVA traffic inside ViT!).
            let arena = &mut st.arena;
            arena.reset();
            let patches_off = arena.bump(img.patches_bf16.len())?;
            let x_off = arena.bump(n * d)?;
            let norm_off = arena.bump(n * d)?;
            let qkv_off = arena.bump(n * 3 * d)?;
            let q_off = arena.bump(n * d)?;
            let k_off = arena.bump(n * d)?;
            let v_off = arena.bump(n * d)?;
            let attn_off = arena.bump(n * d)?;
            let mlp_w1_off = arena.bump(n * 2 * inter)?;
            let mlp_act_off = arena.bump(n * inter)?;
            st.job = Some(EncodeJob {
                key,
                staging,
                patches_off,
                x_off,
                norm_off,
                qkv_off,
                q_off,
                k_off,
                v_off,
                attn_off,
                mlp_w1_off,
                mlp_act_off,
                next_layer: 0,
                embedded: false,
                per_layer: None,
                slices: 0,
                gpu: std::time::Duration::ZERO,
                begun: t0,
            });
        }
        let VisionEncodeState { arena, job: job_slot } = st;
        let job = job_slot.as_mut().context("vision encode job")?;
        // Drains the stream if a launch below fails, before the job (arena, staging) is dropped
        // and before the caller can drop `img.patches_bf16` (H4).
        let mut sync_guard = StreamSyncGuard::new(stream);
        let s = stream.raw();
        let num_layers = self.blocks.len();
        // Layers this slice queues back to back before its one sync: as many as fit into `budget`
        // at the time per layer the previous slice measured, and one while nothing is measured.
        // (The first slice also pays the patch embedding and any first-of-a-shape product plan, so
        // its figure is high and the second slice is again short; from the third on it is exact.)
        let want = job
            .per_layer
            .map_or(1, |pl| {
                usize::try_from(budget.as_nanos() / pl.as_nanos().max(1)).unwrap_or(usize::MAX)
            })
            .max(1);
        let first_layer = job.next_layer;
        let run = (|| -> Result<bool> {
            if !job.embedded {
                self.enqueue_patch_embed(arena, job, img, s)?;
                job.embedded = true;
            }
            while job.next_layer - first_layer < want
                && let Some(blk) = self.blocks.get(job.next_layer)
            {
                self.enqueue_layer(arena, job, img, blk, s)?;
                job.next_layer += 1;
            }
            let done = job.next_layer >= num_layers;
            if done {
                self.enqueue_final_norm_and_aligner(arena, job, img, s)?;
            }
            stream.sync()?;
            Ok(done)
        })();
        let done = match run {
            Ok(done) => done,
            Err(e) => {
                drop(sync_guard);
                *job_slot = None;
                arena.reset();
                return Err(e);
            }
        };
        sync_guard.disarm();
        let took = t0.elapsed();
        job.slices += 1;
        job.gpu += took;
        if let Ok(ran) = u32::try_from(job.next_layer - first_layer)
            && ran > 0
        {
            job.per_layer = Some(took / ran);
        }
        if !done {
            return Ok(EncodeStep::Pending {
                layers_done: job.next_layer,
            });
        }
        let job = job_slot.take().context("vision encode job")?;
        arena.reset();
        drop(guard);

        let EncodeJob {
            mut staging,
            slices,
            gpu,
            begun,
            ..
        } = job;
        let span_len = img.types.len();
        let out_elems = img.n_llm_h * img.n_llm_w * ds41::HIDDEN_SIZE;
        let out_bytes = out_elems * std::mem::size_of::<u16>();
        staging.types_mut_slice()[..span_len].copy_from_slice(&img.types);
        staging.img_idxs_mut_slice()[..span_len].copy_from_slice(&img.img_idxs);

        let entry_bytes = out_bytes
            .saturating_add(span_len)
            .saturating_add(span_len.saturating_mul(std::mem::size_of::<i32>()));
        let cached = Arc::new(CachedImageData {
            span_len,
            aligner: staging.aligner_slice()[..out_elems].to_vec(),
            types: img.types.clone(),
            img_idxs: img.img_idxs.clone(),
        });
        self.cache.lock().insert(key, cached, entry_bytes);

        let data = Arc::new(EncodedImageData {
            span_len,
            staging,
            image_start: Arc::clone(&self.image_start),
            image_end: Arc::clone(&self.image_end),
            image_newline: Arc::clone(&self.image_newline),
        });

        Ok(EncodeStep::Ready {
            image: EncodedImage {
                start: img.start,
                data,
            },
            stats: Some(EncodeStats {
                patches: img.n_vit_h * img.n_vit_w,
                slices,
                gpu,
                wall: begun.elapsed(),
            }),
        })
    }

    /// Queues the patch copy-in and the patch embedding of a fresh job on `s` (no sync).
    fn enqueue_patch_embed(
        &self,
        arena: &mut VisionScratchArena,
        job: &EncodeJob,
        img: &PreparedImage,
        s: ffi::DsStream,
    ) -> Result<()> {
        let n = img.n_vit_h * img.n_vit_w;
        let d = ds41::VISION_HIDDEN_SIZE;
        let patches_ptr = arena.ptr(job.patches_off);
        let x_ptr = arena.ptr(job.x_off);
        let patch_bytes = std::mem::size_of_val(img.patches_bf16.as_slice());
        if patch_bytes > 0 {
            check_cuda(
                // SAFETY: `patches_ptr` is a valid device slice of `patch_bytes` inside `arena`,
                // `img.patches_bf16` is borrowed for the whole step, which syncs `s` before returning, and the copy is
                // ordered on `s` before `vision_patch_embed`.
                unsafe {
                    ffi::ds_cuda_memcpy_h2d(
                        patches_ptr.cast(),
                        img.patches_bf16.as_ptr().cast(),
                        patch_bytes,
                        s,
                    )
                },
                "vision_patches_h2d",
            )?;
        }
        // 1. PatchEmbed: [n, 588] x [1024, 588]^T + bias -> x_ptr [n, 1024]
        check_cuda(
            // SAFETY: every pointer `ds_cublaslt_bf16_gemm_bf16` takes lives in the vision arena or
            // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
            // launch on `s` orders it before the kernel that reads the output.
            unsafe {
                ffi::ds_cublaslt_bf16_gemm_bf16(
                    patches_ptr,
                    self.patch_w.as_ptr(),
                    x_ptr,
                    count_i32(n),
                    count_i32(d),
                    count_i32(ds41::VISION_PATCH_DIM),
                    s,
                )
            },
            "vision_patch_embed",
        )?;
        check_cuda(
            // SAFETY: every pointer `ds_vision_add_bias_bf16` takes lives in the vision arena or
            // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
            // launch on `s` orders it before the kernel that reads the output.
            unsafe {
                ffi::ds_vision_add_bias_bf16(
                    x_ptr,
                    self.patch_b.as_ptr(),
                    count_i32(n),
                    count_i32(d),
                    s,
                )
            },
            "vision_patch_bias",
        )?;
        Ok(())
    }

    /// Queues one `ViT` block (13 launches) of the parked job on `s` (no sync).
    #[expect(
        clippy::too_many_lines,
        reason = "one linear ViT block of 13 launches whose only state is the arena offsets of the job"
    )]
    fn enqueue_layer(
        &self,
        arena: &mut VisionScratchArena,
        job: &EncodeJob,
        img: &PreparedImage,
        blk: &VisionBlockWeights,
        s: ffi::DsStream,
    ) -> Result<()> {
        let n_h = img.n_vit_h;
        let n_w = img.n_vit_w;
        let n = n_h * n_w;
        let d = ds41::VISION_HIDDEN_SIZE;
        let h = ds41::VISION_NUM_HEADS;
        let hd = ds41::VISION_HEAD_DIM;
        let inter = ds41::VISION_INTERMEDIATE_SIZE;
        let x_ptr = arena.ptr(job.x_off);
        let norm_ptr = arena.ptr(job.norm_off);
        let qkv_ptr = arena.ptr(job.qkv_off);
        let q_ptr = arena.ptr(job.q_off);
        let k_ptr = arena.ptr(job.k_off);
        let v_ptr = arena.ptr(job.v_off);
        let attn_ptr = arena.ptr(job.attn_off);
        let mlp_w1_ptr = arena.ptr(job.mlp_w1_off);
        let mlp_act_ptr = arena.ptr(job.mlp_act_off);
        let attn_scale = size_f32(hd).sqrt().recip();
        check_cuda(
            // SAFETY: every pointer `ds_vision_rmsnorm_bf16` takes lives in the vision arena or
            // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
            // launch on `s` orders it before the kernel that reads the output.
            unsafe {
                ffi::ds_vision_rmsnorm_bf16(
                    x_ptr,
                    blk.norm1.as_ptr(),
                    norm_ptr,
                    count_i32(n),
                    count_i32(d),
                    ds41::VISION_RMS_NORM_EPS,
                    s,
                )
            },
            "vision_norm1",
        )?;
        check_cuda(
            // SAFETY: every pointer `ds_cublaslt_bf16_gemm_bf16` takes lives in the vision arena or
            // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
            // launch on `s` orders it before the kernel that reads the output.
            unsafe {
                ffi::ds_cublaslt_bf16_gemm_bf16(
                    norm_ptr,
                    blk.wqkv_w.as_ptr(),
                    qkv_ptr,
                    count_i32(n),
                    count_i32(3 * d),
                    count_i32(d),
                    s,
                )
            },
            "vision_wqkv",
        )?;
        check_cuda(
            // SAFETY: every pointer `ds_vision_add_bias_bf16` takes lives in the vision arena or
            // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
            // launch on `s` orders it before the kernel that reads the output.
            unsafe {
                ffi::ds_vision_add_bias_bf16(
                    qkv_ptr,
                    blk.wqkv_b.as_ptr(),
                    count_i32(n),
                    count_i32(3 * d),
                    s,
                )
            },
            "vision_wqkv_bias",
        )?;
        check_cuda(
            // SAFETY: every pointer `ds_vision_rope_2d_split_qkv_bf16` takes lives in the vision arena or
            // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
            // launch on `s` orders it before the kernel that reads the output.
            unsafe {
                ffi::ds_vision_rope_2d_split_qkv_bf16(
                    qkv_ptr,
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    count_i32(n_h),
                    count_i32(n_w),
                    count_i32(h),
                    count_i32(hd),
                    ds41::VISION_ROPE_THETA,
                    s,
                )
            },
            "vision_rope_2d",
        )?;
        check_cuda(
            // SAFETY: every pointer `ds_vision_sdpa_bidirectional_bf16` takes lives in the vision arena or
            // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
            // launch on `s` orders it before the kernel that reads the output.
            unsafe {
                ffi::ds_vision_sdpa_bidirectional_bf16(
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    attn_ptr,
                    count_i32(n),
                    count_i32(h),
                    attn_scale,
                    s,
                )
            },
            "vision_sdpa",
        )?;
        check_cuda(
            // SAFETY: every pointer `ds_cublaslt_bf16_gemm_bf16` takes lives in the vision arena or
            // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
            // launch on `s` orders it before the kernel that reads the output.
            unsafe {
                ffi::ds_cublaslt_bf16_gemm_bf16(
                    attn_ptr,
                    blk.wo_w.as_ptr(),
                    norm_ptr,
                    count_i32(n),
                    count_i32(d),
                    count_i32(d),
                    s,
                )
            },
            "vision_wo",
        )?;
        check_cuda(
            // SAFETY: every pointer `ds_vision_add_bias_bf16` takes lives in the vision arena or
            // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
            // launch on `s` orders it before the kernel that reads the output.
            unsafe {
                ffi::ds_vision_add_bias_bf16(
                    norm_ptr,
                    blk.wo_b.as_ptr(),
                    count_i32(n),
                    count_i32(d),
                    s,
                )
            },
            "vision_wo_bias",
        )?;
        check_cuda(
            // SAFETY: every pointer `ds_vision_add_residual_bf16` takes lives in the vision arena or
            // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
            // launch on `s` orders it before the kernel that reads the output.
            unsafe {
                ffi::ds_vision_add_residual_bf16(
                    x_ptr,
                    norm_ptr,
                    count_i32(n * d),
                    s,
                )
            },
            "vision_res1",
        )?;

        // MLP (SwiGLU)
        check_cuda(
            // SAFETY: every pointer `ds_vision_rmsnorm_bf16` takes lives in the vision arena or
            // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
            // launch on `s` orders it before the kernel that reads the output.
            unsafe {
                ffi::ds_vision_rmsnorm_bf16(
                    x_ptr,
                    blk.norm2.as_ptr(),
                    norm_ptr,
                    count_i32(n),
                    count_i32(d),
                    ds41::VISION_RMS_NORM_EPS,
                    s,
                )
            },
            "vision_norm2",
        )?;
        check_cuda(
            // SAFETY: every pointer `ds_cublaslt_bf16_gemm_bf16` takes lives in the vision arena or
            // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
            // launch on `s` orders it before the kernel that reads the output.
            unsafe {
                ffi::ds_cublaslt_bf16_gemm_bf16(
                    norm_ptr,
                    blk.mlp_w1.as_ptr(),
                    mlp_w1_ptr,
                    count_i32(n),
                    count_i32(2 * inter),
                    count_i32(d),
                    s,
                )
            },
            "vision_mlp_w1",
        )?;
        check_cuda(
            // SAFETY: every pointer `ds_vision_swiglu_bf16` takes lives in the vision arena or
            // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
            // launch on `s` orders it before the kernel that reads the output.
            unsafe {
                ffi::ds_vision_swiglu_bf16(
                    mlp_w1_ptr,
                    mlp_act_ptr,
                    count_i32(n),
                    count_i32(inter),
                    s,
                )
            },
            "vision_swiglu",
        )?;
        check_cuda(
            // SAFETY: every pointer `ds_cublaslt_bf16_gemm_bf16` takes lives in the vision arena or
            // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
            // launch on `s` orders it before the kernel that reads the output.
            unsafe {
                ffi::ds_cublaslt_bf16_gemm_bf16(
                    mlp_act_ptr,
                    blk.mlp_w2.as_ptr(),
                    norm_ptr,
                    count_i32(n),
                    count_i32(d),
                    count_i32(inter),
                    s,
                )
            },
            "vision_mlp_w2",
        )?;
        check_cuda(
            // SAFETY: every pointer `ds_vision_add_residual_bf16` takes lives in the vision arena or
            // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
            // launch on `s` orders it before the kernel that reads the output.
            unsafe {
                ffi::ds_vision_add_residual_bf16(
                    x_ptr,
                    norm_ptr,
                    count_i32(n * d),
                    s,
                )
            },
            "vision_res2",
        )?;
        Ok(())
    }

    /// Queues the final norm, the 3x3 aligner and the copy into the job's pinned staging on `s`
    /// (no sync).
    #[expect(
        clippy::too_many_lines,
        reason = "one linear aligner pipeline of 8 launches whose only state is the arena offsets of the job"
    )]
    fn enqueue_final_norm_and_aligner(
        &self,
        arena: &mut VisionScratchArena,
        job: &mut EncodeJob,
        img: &PreparedImage,
        s: ffi::DsStream,
    ) -> Result<()> {
        let n_h = img.n_vit_h;
        let n_w = img.n_vit_w;
        let n = n_h * n_w;
        let d = ds41::VISION_HIDDEN_SIZE;
        let llm_d = ds41::HIDDEN_SIZE;
        let n_llm = img.n_llm_h * img.n_llm_w;
        let x_ptr = arena.ptr(job.x_off);
        let norm_ptr = arena.ptr(job.norm_off);
        // 3. Final ViT RMSNorm
        check_cuda(
            // SAFETY: every pointer `ds_vision_rmsnorm_bf16` takes lives in the vision arena or
            // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
            // launch on `s` orders it before the kernel that reads the output.
            unsafe {
                ffi::ds_vision_rmsnorm_bf16(
                    x_ptr,
                    self.norm.as_ptr(),
                    norm_ptr,
                    count_i32(n),
                    count_i32(d),
                    ds41::VISION_RMS_NORM_EPS,
                    s,
                )
            },
            "vision_final_norm",
        )?;

        // 4. 3x3 Aligner: unfold [n_h, n_w, 1024] -> [n_llm, 9216] -> w1 + bias -> GELU -> w2 + bias -> [n_llm, 5120]
        let unfold_off = arena.bump(n_llm * ds41::VISION_ALIGNER_IN_DIM)?;
        let align1_off = arena.bump(n_llm * llm_d)?;
        let align2_off = arena.bump(n_llm * llm_d)?;
        let unfold_ptr = arena.ptr(unfold_off);
        let align1_ptr = arena.ptr(align1_off);
        let align2_ptr = arena.ptr(align2_off);

        check_cuda(
            // SAFETY: every pointer `ds_vision_unfold_3x3_bf16` takes lives in the vision arena or
            // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
            // launch on `s` orders it before the kernel that reads the output.
            unsafe {
                ffi::ds_vision_unfold_3x3_bf16(
                    norm_ptr,
                    unfold_ptr,
                    count_i32(n_h),
                    count_i32(n_w),
                    count_i32(d),
                    count_i32(ds41::VISION_DOWNSAMPLE_RATIO),
                    s,
                )
            },
            "vision_unfold_3x3",
        )?;
        check_cuda(
            // SAFETY: every pointer `ds_cublaslt_bf16_gemm_bf16` takes lives in the vision arena or
            // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
            // launch on `s` orders it before the kernel that reads the output.
            unsafe {
                ffi::ds_cublaslt_bf16_gemm_bf16(
                    unfold_ptr,
                    self.aligner_w1_w.as_ptr(),
                    align1_ptr,
                    count_i32(n_llm),
                    count_i32(llm_d),
                    count_i32(ds41::VISION_ALIGNER_IN_DIM),
                    s,
                )
            },
            "vision_aligner_w1",
        )?;
        check_cuda(
            // SAFETY: every pointer `ds_vision_add_bias_bf16` takes lives in the vision arena or
            // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
            // launch on `s` orders it before the kernel that reads the output.
            unsafe {
                ffi::ds_vision_add_bias_bf16(
                    align1_ptr,
                    self.aligner_w1_b.as_ptr(),
                    count_i32(n_llm),
                    count_i32(llm_d),
                    s,
                )
            },
            "vision_aligner_w1_bias",
        )?;
        check_cuda(
            // SAFETY: every pointer `ds_vision_gelu_bf16` takes lives in the vision arena or
            // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
            // launch on `s` orders it before the kernel that reads the output.
            unsafe {
                ffi::ds_vision_gelu_bf16(
                    align1_ptr,
                    count_i32(n_llm * llm_d),
                    s,
                )
            },
            "vision_aligner_gelu",
        )?;
        check_cuda(
            // SAFETY: every pointer `ds_cublaslt_bf16_gemm_bf16` takes lives in the GPU 0 GDDR7
            // vision arena or device weight buffer owned by this `VisionState` for the whole image.
            unsafe {
                ffi::ds_cublaslt_bf16_gemm_bf16(
                    align1_ptr,
                    self.aligner_w2_w.as_ptr(),
                    align2_ptr,
                    count_i32(n_llm),
                    count_i32(llm_d),
                    count_i32(llm_d),
                    s,
                )
            },
            "vision_aligner_w2",
        )?;
        check_cuda(
            // SAFETY: every pointer `ds_vision_add_bias_bf16` takes lives in the GPU 0 GDDR7
            // vision arena or device weight buffer owned by this `VisionState` for the whole image.
            unsafe {
                ffi::ds_vision_add_bias_bf16(
                    align2_ptr,
                    self.aligner_w2_b.as_ptr(),
                    count_i32(n_llm),
                    count_i32(llm_d),
                    s,
                )
            },
            "vision_aligner_w2_bias",
        )?;
        let out_bytes = n_llm * llm_d * std::mem::size_of::<u16>();
        if out_bytes > 0 {
            check_cuda(
                // SAFETY: `staging.aligner` is pinned host memory of >= `out_bytes`, `align2_ptr` is
                // a valid GDDR7 slice of `out_bytes`, and the step that queued this syncs the stream before the
                // job (which owns `staging` and the arena) can be dropped or finished.
                unsafe {
                    ffi::ds_cuda_memcpy_d2h(
                        job.staging.aligner_mut_ptr().cast(),
                        align2_ptr.cast(),
                        out_bytes,
                        s,
                    )
                },
                "vision_aligner_d2h",
            )?;
        }
        Ok(())
    }

    /// Overwrite any overlapping image spans in `h_hc [chunk_len, hc_mult, 5120]` at Layer 0.
    ///
    /// # Errors
    ///
    /// Returns the CUDA launch error of the span-injection kernel.
    ///
    /// # Safety
    ///
    /// `h_hc` must point at the current prefill strip's `h_hc` HBM buffer for `chunk_len` rows of
    /// `HC_MULT * HIDDEN_SIZE` BF16, live and GPU-first-touched for the whole strip; the caller
    /// owns it (`ScratchBuffers::h_hc`) for exactly that window.
    pub unsafe fn inject_into_chunk(
        &self,
        images: &[EncodedImage],
        chunk_start: usize,
        chunk_len: usize,
        h_hc: *mut u16,
        stream: &CudaStream,
    ) -> Result<()> {
        // SAFETY: forwarded from caller's contract on `h_hc` and `stream`.
        unsafe { inject_images_into_chunk(images, chunk_start, chunk_len, h_hc, stream) }
    }
}

/// Rank-independent Layer-0 `h_hc` vision span injection using portable pinned UVA buffers.
///
/// Safe to invoke on every TP rank (even follower ranks where `VisionState` is not loaded).
///
/// # Errors
///
/// Returns the CUDA launch error of the span-injection kernel.
///
/// # Safety
///
/// `h_hc` must point at the current prefill strip's `h_hc` HBM buffer for `chunk_len` rows of
/// `HC_MULT * HIDDEN_SIZE` BF16, live and GPU-first-touched for the whole strip.
pub unsafe fn inject_images_into_chunk(
    images: &[EncodedImage],
    chunk_start: usize,
    chunk_len: usize,
    h_hc: *mut u16,
    stream: &CudaStream,
) -> Result<()> {
    let chunk_end = chunk_start + chunk_len;
    for img in images {
        let img_end = img.start + img.data.span_len;
        let ov_start = chunk_start.max(img.start);
        let ov_end = chunk_end.min(img_end);
        if ov_start >= ov_end {
            continue;
        }
        let local_off = ov_start - img.start;
        let chunk_off = ov_start - chunk_start;
        let len = ov_end - ov_start;
        // SAFETY: `local_off < img.data.span_len`, so the offset stays inside `staging.types`.
        let types_ptr = unsafe { img.data.staging.types_ptr().add(local_off) };
        // SAFETY: the same bound holds for the parallel `staging.img_idxs` `[span_len]` allocation.
        let idxs_ptr = unsafe { img.data.staging.img_idxs_ptr().add(local_off) };
        check_cuda(
            // SAFETY: every pointer `ds_vision_inject_hc_bf16` takes lives in portable pinned
            // UVA memory owned by `img.data` for the duration of the stream-ordered launch.
            unsafe {
                ffi::ds_vision_inject_hc_bf16(
                    h_hc,
                    img.data.staging.aligner_ptr(),
                    img.data.image_start.as_ptr(),
                    img.data.image_end.as_ptr(),
                    img.data.image_newline.as_ptr(),
                    types_ptr,
                    idxs_ptr,
                    count_i32(chunk_off),
                    count_i32(len),
                    count_i32(ds41::HIDDEN_SIZE),
                    count_i32(ds41::HC_MULT),
                    stream.raw(),
                )
            },
            "vision_inject_hc",
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::io::Write as _;

    #[test]
    fn everystate_conform_vision_cache_trace() {
        let mut cache: VecDeque<u64> = VecDeque::with_capacity(2);
        let cap = 2usize;
        let mut pinned: Vec<u64> = Vec::new();
        let mut trace = Vec::new();

        let snap = |cache: &VecDeque<u64>,
                    arena_busy: bool,
                    arena_cursor: u8,
                    encoding_key: u64,
                    layers_done: u8,
                    pinned: &[u64]| {
            let mut p_sorted = pinned.to_vec();
            p_sorted.sort_unstable();
            p_sorted.dedup();
            let c_str = cache
                .iter()
                .map(std::string::ToString::to_string)
                .collect::<Vec<_>>()
                .join(",");
            let p_str = p_sorted
                .iter()
                .map(std::string::ToString::to_string)
                .collect::<Vec<_>>()
                .join(",");
            format!(
                r#"{{"state":{{"cache":[{c_str}],"arenaBusy":{arena_busy},"arenaCursor":{arena_cursor},"encodingKey":{encoding_key},"layersDone":{layers_done},"pinned":[{p_str}],"arenaViolation":false}}}}"#
            )
        };

        // `Layers = 2` in `specs/VisionCache.cfg`: an encode is parked, runs two slices, finishes.
        // Init
        trace.push(snap(&cache, false, 0, 0, 0, &pinned));
        // Miss img 1 -> parked -> slice, slice -> insert
        trace.push(snap(&cache, true, 1, 1, 0, &pinned));
        trace.push(snap(&cache, true, 1, 1, 1, &pinned));
        trace.push(snap(&cache, true, 1, 1, 2, &pinned));
        cache.push_back(1);
        pinned.push(1);
        trace.push(snap(&cache, false, 0, 0, 0, &pinned));
        // Miss img 2 -> parked -> slice, slice -> insert
        trace.push(snap(&cache, true, 1, 2, 0, &pinned));
        trace.push(snap(&cache, true, 1, 2, 1, &pinned));
        trace.push(snap(&cache, true, 1, 2, 2, &pinned));
        cache.push_back(2);
        pinned.push(2);
        trace.push(snap(&cache, false, 0, 0, 0, &pinned));
        // Miss img 3 -> parked -> one slice
        trace.push(snap(&cache, true, 1, 3, 0, &pinned));
        trace.push(snap(&cache, true, 1, 3, 1, &pinned));
        // Cache hit on img 1 while img 3 is parked between two slices -> promote to MRU
        // (no arena touch, the parked encode is left alone)
        let pos = cache.iter().position(|&k| k == 1).unwrap();
        let k = cache.remove(pos).unwrap();
        cache.push_back(k);
        trace.push(snap(&cache, true, 1, 3, 1, &pinned));
        // The request of img 3 goes away -> abort: arena freed and reset, cache untouched
        trace.push(snap(&cache, false, 0, 0, 0, &pinned));
        // Miss img 3 again -> parked -> slice, slice -> evict LRU (img 2, still pinned via Arc!)
        // -> insert img 3
        trace.push(snap(&cache, true, 1, 3, 0, &pinned));
        trace.push(snap(&cache, true, 1, 3, 1, &pinned));
        trace.push(snap(&cache, true, 1, 3, 2, &pinned));
        if cache.len() >= cap {
            cache.pop_front();
        }
        cache.push_back(3);
        pinned.push(3);
        trace.push(snap(&cache, false, 0, 0, 0, &pinned));
        // Release pin on evicted img 2
        pinned.retain(|&x| x != 2);
        trace.push(snap(&cache, false, 0, 0, 0, &pinned));

        let tmp = std::env::temp_dir().join("ds_vision_cache_conform.jsonl");
        let mut f = std::fs::File::create(&tmp).expect("create trace file");
        for state in &trace {
            writeln!(f, "{state}").expect("write trace line");
        }
        drop(f);

        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let out = std::process::Command::new("everystate")
            .args([
                "conform",
                "-config",
                root.join("specs/VisionCache.cfg").to_str().unwrap(),
                "-trace",
                tmp.to_str().unwrap(),
                root.join("specs/VisionCache.tla").to_str().unwrap(),
            ])
            .output()
            .expect("invoke everystate conform");
        let _ = std::fs::remove_file(&tmp);
        assert!(
            out.status.success(),
            "VisionCache conform failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn multimodal_prefix_len_handles_interleaved_and_mismatched_images() {
        use super::{ImageSpanKey, clamp_outside_image_spans, multimodal_common_prefix_len};

        let toks: Vec<u32> = (0..500).collect();
        let img_a = ImageSpanKey { start: 100, end: 150, hash: [1, 2] };
        let img_b = ImageSpanKey { start: 100, end: 150, hash: [9, 9] };
        let img_c = ImageSpanKey { start: 250, end: 320, hash: [3, 4] };
        let img_d = ImageSpanKey { start: 250, end: 320, hash: [5, 6] };

        // 1. Identical tokens + different image at [100..150] -> must stop at 100
        assert_eq!(multimodal_common_prefix_len(&toks, &[img_a], &toks, &[img_b]), 100);
        // 2. Identical text + identical img_a + identical text + different img_c vs img_d -> stops at 250
        assert_eq!(
            multimodal_common_prefix_len(&toks, &[img_a, img_c], &toks, &[img_a, img_d]),
            250
        );
        // 3. Identical text + both images identical -> full 500
        assert_eq!(
            multimodal_common_prefix_len(&toks, &[img_a, img_c], &toks, &[img_a, img_c]),
            500
        );
        // 4. Text diverges inside img_c at token 280 -> must clamp back to 250 (never mid-image!)
        let mut toks2 = toks.clone();
        toks2[280] = 9999;
        assert_eq!(
            multimodal_common_prefix_len(&toks, &[img_a, img_c], &toks2, &[img_a, img_c]),
            250
        );
        // 5. One prompt has image at 100, other is text-only -> stops at 100
        assert_eq!(multimodal_common_prefix_len(&toks, &[img_a], &toks, &[]), 100);
        // 6. Clamping outside image spans
        assert_eq!(clamp_outside_image_spans(120, &[img_a, img_c]), 100);
        assert_eq!(clamp_outside_image_spans(150, &[img_a, img_c]), 150);
        assert_eq!(clamp_outside_image_spans(319, &[img_a, img_c]), 250);
    }

    /// Signed integer whose difference between two BF16 bit patterns is their distance in ulps.
    fn kopt_bf16_rank(bits: u16) -> i32 {
        let mag = i32::from(bits & 0x7fff);
        if bits & 0x8000 == 0 { mag } else { -mag }
    }

    fn kopt_bf16_f64(bits: u16) -> f64 {
        f64::from(f32::from_bits(u32::from(bits) << 16))
    }

    /// One line comparing two BF16 embedding dumps `[rows, row_len]`: how many elements differ, by
    /// how many ulps, and how far apart the vectors are.
    fn kopt_cmp_line(name: &str, base_tag: &str, cur: &[u16], base: &[u16], row_len: usize) -> String {
        if cur.len() != base.len() {
            return format!(
                "KOPT_VIS_CMP img={name} base={base_tag} LENGTH_MISMATCH cur={} base={}",
                cur.len(),
                base.len()
            );
        }
        let (mut differ, mut ulp1, mut ulp2, mut ulp_gt2, mut max_ulp) = (0usize, 0usize, 0usize, 0usize, 0u32);
        let (mut max_abs, mut dot, mut na, mut nb, mut dd) = (0f64, 0f64, 0f64, 0f64, 0f64);
        let mut min_row_cos = 1f64;
        for (rc, rb) in cur.chunks(row_len).zip(base.chunks(row_len)) {
            let (mut rdot, mut rna, mut rnb) = (0f64, 0f64, 0f64);
            for (&c, &b) in rc.iter().zip(rb) {
                if c != b {
                    differ += 1;
                    let ulp = (kopt_bf16_rank(c) - kopt_bf16_rank(b)).unsigned_abs();
                    match ulp {
                        1 => ulp1 += 1,
                        2 => ulp2 += 1,
                        _ => ulp_gt2 += 1,
                    }
                    max_ulp = max_ulp.max(ulp);
                }
                let (x, y) = (kopt_bf16_f64(c), kopt_bf16_f64(b));
                max_abs = max_abs.max((x - y).abs());
                rdot += x * y;
                rna += x * x;
                rnb += y * y;
                dd += (x - y) * (x - y);
            }
            dot += rdot;
            na += rna;
            nb += rnb;
            if rna > 0.0 && rnb > 0.0 {
                min_row_cos = min_row_cos.min(rdot / (rna.sqrt() * rnb.sqrt()));
            }
        }
        let total = cur.len().max(1);
        let pct = 100.0 * f64::from(u32::try_from(differ).unwrap_or(u32::MAX))
            / f64::from(u32::try_from(total).unwrap_or(u32::MAX));
        format!(
            "KOPT_VIS_CMP img={name} base={base_tag} elems={total} identical={} differ={differ} ({pct:.3}%) ulp1={ulp1} ulp2={ulp2} ulp_gt2={ulp_gt2} max_ulp={max_ulp} max_abs={max_abs:.6} rel_l2={:.3e} cos={:.9} min_row_cos={:.9}",
            differ == 0,
            (dd / nb.max(f64::MIN_POSITIVE)).sqrt(),
            dot / (na.sqrt() * nb.sqrt()).max(f64::MIN_POSITIVE),
            min_row_cos,
        )
    }

    /// Whole image encoder on the real weights: every `*.png` / `*.jpg` under `$KOPT_OUT/img` goes
    /// through the production preprocessing and `VisionState::encode_image`. Writes the patches and
    /// the aligner output (`<stem>.emb.<KOPT_TAG>.bin`, raw BF16 `[rows, 5120]`), prints the encode
    /// time, and with `KOPT_CMP=<tag>` compares against an earlier dump. Skips without a checkpoint.
    #[test]
    fn kopt_vis_encode_real() {
        use std::time::Instant;

        let Ok(out) = std::env::var("KOPT_OUT") else {
            eprintln!("KOPT_VIS skip: KOPT_OUT is not set");
            return;
        };
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(ds_config::DEFAULT_MODEL_DIR);
        if !dir.join("model.safetensors.index.json").exists() {
            eprintln!("KOPT_VIS skip: no checkpoint at {}", dir.display());
            return;
        }
        let tag = std::env::var("KOPT_TAG").unwrap_or_else(|_| "cur".to_owned());
        let cmp = std::env::var("KOPT_CMP").ok();
        let only = std::env::var("KOPT_VIS_ONLY").ok();
        let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(format!("{out}/img"))
            .expect("image folder")
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| matches!(p.extension().and_then(|e| e.to_str()), Some("png" | "jpg")))
            .collect();
        files.sort();

        let store = super::SafetensorsStore::open(&dir, ds_config::hw::DEFAULT_HOT_EXPERTS_PER_LAYER)
            .expect("open checkpoint");
        let dev = ds_cuda::Gb300Device::init().expect("init device");
        let stream = dev.create_stream().expect("stream");
        let t_load = Instant::now();
        let vis = super::VisionState::load(&store, &stream)
            .expect("load vision weights")
            .expect("checkpoint has a vision tower");
        println!(
            "KOPT_VIS load_ms={:.0} files={} tag={tag} cmp={cmp:?}",
            t_load.elapsed().as_secs_f64() * 1e3,
            files.len()
        );
        let row_len = super::ds41::HIDDEN_SIZE;
        for path in files {
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("img").to_owned();
            if only.as_deref().is_some_and(|f| !stem.contains(f)) {
                continue;
            }
            let bytes = std::fs::read(&path).expect("read image");
            let img = ds_frontend::preprocess_image_bytes(&bytes).expect("preprocess");
            let rows = img.n_llm_h * img.n_llm_w;
            let t0 = Instant::now();
            let enc = vis.encode_image(&img, &stream).expect("encode");
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            let emb: Vec<u16> = enc.data.staging.aligner_slice()[..rows * row_len].to_vec();
            let t1 = Instant::now();
            let again = vis.encode_image(&img, &stream).expect("encode again");
            let hit_ms = t1.elapsed().as_secs_f64() * 1e3;
            let cached_same = again.data.staging.aligner_slice()[..rows * row_len] == emb[..];
            let mut fnv = 0xcbf2_9ce4_8422_2325_u64;
            for &b in bytemuck::cast_slice::<u16, u8>(&emb) {
                fnv = (fnv ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
            }
            println!(
                "KOPT_VIS img={stem} grid={}x{} patches={} rows={rows} encode_ms={ms:.1} cached_ms={hit_ms:.2} cached_same={cached_same} fnv={fnv:016x}",
                img.n_vit_h,
                img.n_vit_w,
                img.n_vit_h * img.n_vit_w,
            );
            let patches_path = format!("{out}/{stem}.patches.bin");
            if !std::path::Path::new(&patches_path).exists() {
                std::fs::write(&patches_path, bytemuck::cast_slice::<u16, u8>(&img.patches_bf16))
                    .expect("write patches");
                std::fs::write(
                    format!("{out}/{stem}.meta"),
                    format!("{} {} {} {}\n", img.n_vit_h, img.n_vit_w, img.n_llm_h, img.n_llm_w),
                )
                .expect("write meta");
            }
            std::fs::write(format!("{out}/{stem}.emb.{tag}.bin"), bytemuck::cast_slice::<u16, u8>(&emb))
                .expect("write embedding");
            if let Some(base_tag) = &cmp {
                match std::fs::read(format!("{out}/{stem}.emb.{base_tag}.bin")) {
                    Ok(raw) => {
                        let base: Vec<u16> =
                            raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
                        println!("{}", kopt_cmp_line(&stem, base_tag, &emb, &base, row_len));
                    }
                    Err(e) => println!("KOPT_VIS_CMP img={stem} base={base_tag} NO_BASELINE ({e})"),
                }
            }
        }
    }

    /// Sliced encode on the real weights (`$KOPT_OUT/img`, as `kopt_vis_encode_real`): budgeted
    /// steps from one layer per step to unbounded, an encode parked and dropped, and a second image
    /// taking the arena from a parked one. Every result must equal the blocking `encode_image` of
    /// the same image byte for byte, and the stream must be idle whenever a step has returned.
    /// Prints `KOPT_VIS_SLICED` lines (`KOPT_VIS_A` / `KOPT_VIS_B` pick the two images, `KOPT_CMP`
    /// a stored dump to compare the reference with). Skips without a checkpoint.
    #[test]
    fn kopt_vis_encode_sliced() {
        use super::{EncodeStep, image_content_hash, vision_slice_budget};
        use std::time::{Duration, Instant};

        let Ok(out) = std::env::var("KOPT_OUT") else {
            eprintln!("KOPT_VIS_SLICED skip: KOPT_OUT is not set");
            return;
        };
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(ds_config::DEFAULT_MODEL_DIR);
        if !dir.join("model.safetensors.index.json").exists() {
            eprintln!("KOPT_VIS_SLICED skip: no checkpoint at {}", dir.display());
            return;
        }
        let pick_a = std::env::var("KOPT_VIS_A").unwrap_or_else(|_| "f_small".to_owned());
        let pick_b = std::env::var("KOPT_VIS_B").unwrap_or_else(|_| "a_text".to_owned());
        let cmp_tag = std::env::var("KOPT_CMP").ok();
        let load = |needle: &str| {
            let path = std::fs::read_dir(format!("{out}/img"))
                .expect("image folder")
                .filter_map(Result::ok)
                .map(|e| e.path())
                .find(|p| p.file_stem().and_then(|s| s.to_str()).is_some_and(|s| s.contains(needle)))
                .expect("test image");
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("img").to_owned();
            let img = ds_frontend::preprocess_image_bytes(&std::fs::read(&path).expect("read image"))
                .expect("preprocess");
            let base: Option<Vec<u16>> = cmp_tag
                .as_ref()
                .and_then(|tag| std::fs::read(format!("{out}/{stem}.emb.{tag}.bin")).ok())
                .map(|raw| raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect());
            (stem, img, base)
        };
        let (name_a, img_a, base_a) = load(&pick_a);
        let (name_b, img_b, base_b) = load(&pick_b);
        let key_a = image_content_hash(&img_a);
        let key_b = image_content_hash(&img_b);
        assert_ne!(key_a, key_b, "the test needs two different images");

        let store = super::SafetensorsStore::open(&dir, ds_config::hw::DEFAULT_HOT_EXPERTS_PER_LAYER)
            .expect("open checkpoint");
        let dev = ds_cuda::Gb300Device::init().expect("init device");
        let stream = dev.create_stream().expect("stream");
        let vis = super::VisionState::load(&store, &stream)
            .expect("load vision weights")
            .expect("checkpoint has a vision tower");
        let emb = |enc: &super::EncodedImage, img: &ds_frontend::PreparedImage| -> Vec<u16> {
            enc.data.staging.aligner_slice()[..img.n_llm_h * img.n_llm_w * super::ds41::HIDDEN_SIZE].to_vec()
        };
        let layers = super::ds41::VISION_NUM_LAYERS;

        // Reference: the blocking wrapper (unbounded budget), also against a stored dump.
        let ref_a = emb(&vis.encode_image(&img_a, &stream).expect("encode a"), &img_a);
        let ref_b = emb(&vis.encode_image(&img_b, &stream).expect("encode b"), &img_b);
        println!(
            "KOPT_VIS_SLICED reference a={name_a} b={name_b} cmp={cmp_tag:?} a_same={:?} b_same={:?}",
            base_a.as_ref().map(|b| b[..] == ref_a[..]),
            base_b.as_ref().map(|b| b[..] == ref_b[..]),
        );

        // 1. Budgeted steps, parked in between: zero (one layer per step), the scheduler's
        //    `vision_slice_budget()`, and whatever `KOPT_VIS_BUDGETS_MS` lists (`max` = unbounded).
        let budgets: Vec<(String, Duration)> = std::env::var("KOPT_VIS_BUDGETS_MS")
            .unwrap_or_else(|_| format!("0,4,{},max", vision_slice_budget().as_millis()))
            .split(',')
            .filter_map(|t| {
                let t = t.trim();
                if t == "max" {
                    Some((t.to_owned(), Duration::MAX))
                } else {
                    t.parse::<u64>().ok().map(|ms| (t.to_owned(), Duration::from_millis(ms)))
                }
            })
            .collect();
        let reps: usize = std::env::var("KOPT_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
        for (name, img, key, reference) in
            [(&name_a, &img_a, key_a, &ref_a), (&name_b, &img_b, key_b, &ref_b)]
        {
            for (label, budget) in &budgets {
                let mut totals: Vec<f64> = Vec::new();
                let mut steps = 0usize;
                let mut worst = Duration::ZERO;
                let mut most_layers = 0usize;
                let mut same = true;
                for _ in 0..reps {
                    vis.evict_cache_to_bytes(0);
                    assert!(vis.encode_cached(img, key).expect("cache probe").is_none());
                    steps = 0;
                    let mut last_layers = 0usize;
                    let (enc, stats) = loop {
                        let t = Instant::now();
                        let step = vis.encode_image_step(img, key, &stream, *budget).expect("step");
                        worst = worst.max(t.elapsed());
                        steps += 1;
                        assert!(stream.is_idle().expect("stream query"), "a step returned with work still queued");
                        match step {
                            EncodeStep::Ready { image, stats } => {
                                most_layers = most_layers.max(layers - last_layers);
                                break (image, stats.expect("a real encode has stats"));
                            }
                            EncodeStep::Pending { layers_done } => {
                                assert!(layers_done > last_layers && layers_done < layers, "a slice runs at least one layer");
                                most_layers = most_layers.max(layers_done - last_layers);
                                last_layers = layers_done;
                                assert_eq!(vis.encode_in_flight(), Some((key, layers_done)));
                            }
                        }
                    };
                    assert_eq!(vis.encode_in_flight(), None, "a finished encode leaves the arena free");
                    assert_eq!(usize::try_from(stats.slices).expect("slices"), steps);
                    totals.push(stats.wall.as_secs_f64() * 1e3);
                    same &= emb(&enc, img)[..] == reference[..];
                    assert!(vis.encode_cached(img, key).expect("cache probe").is_some(), "the finished encode is cached");
                }
                totals.sort_by(f64::total_cmp);
                println!(
                    "KOPT_VIS_SLICED budget_ms={label} img={name} patches={} steps={steps} most_layers_per_step={most_layers} total_ms median={:.2} min={:.2} worst_step_ms={:.2} reps={reps} identical={same}",
                    img.n_vit_h * img.n_vit_w,
                    totals[totals.len() / 2],
                    totals[0],
                    worst.as_secs_f64() * 1e3,
                );
                assert!(same, "budget {label} ms changed the encoder output of {name}");
            }
        }

        // 2. Park image A after two layers, then drop it (its request went away).
        vis.evict_cache_to_bytes(0);
        for want in 1..=2usize {
            let step = vis.encode_image_step(&img_a, key_a, &stream, Duration::ZERO).expect("step a");
            assert!(matches!(step, EncodeStep::Pending { layers_done } if layers_done == want));
        }
        assert_eq!(vis.encode_in_flight(), Some((key_a, 2)));
        assert!(vis.abort_encode(), "a parked encode is dropped");
        assert!(!vis.abort_encode(), "nothing left to drop");
        assert_eq!(vis.encode_in_flight(), None);
        assert!(vis.encode_cached(&img_a, key_a).expect("cache probe").is_none(), "an aborted encode is not cached");
        let after_abort = emb(&vis.encode_image(&img_a, &stream).expect("encode a after abort"), &img_a);
        let abort_same = after_abort[..] == ref_a[..];
        println!("KOPT_VIS_SLICED park_abort img={name_a} parked_layers=2 identical_after_restart={abort_same}");
        assert!(abort_same, "an encode restarted after an abort differs");

        // 3. Image A parked after three layers, then image B asks for the one arena: A is dropped,
        //    B starts at its first layer; both must still come out identical.
        vis.evict_cache_to_bytes(0);
        for _ in 0..3 {
            let _ = vis.encode_image_step(&img_a, key_a, &stream, Duration::ZERO).expect("step a");
        }
        assert_eq!(vis.encode_in_flight(), Some((key_a, 3)));
        let step = vis.encode_image_step(&img_b, key_b, &stream, Duration::ZERO).expect("step b");
        assert!(matches!(step, EncodeStep::Pending { layers_done: 1 }));
        assert_eq!(vis.encode_in_flight(), Some((key_b, 1)), "the arena now holds image B at layer 1");
        let b_after = emb(&vis.encode_image(&img_b, &stream).expect("finish b"), &img_b);
        assert!(vis.encode_cached(&img_a, key_a).expect("cache probe").is_none(), "the dropped encode of A is not cached");
        let a_after = emb(&vis.encode_image(&img_a, &stream).expect("encode a again"), &img_a);
        let (b_same, a_same) = (b_after[..] == ref_b[..], a_after[..] == ref_a[..]);
        println!("KOPT_VIS_SLICED arena_takeover dropped={name_a} at_layer=3 then={name_b} identical_b={b_same} identical_a_restarted={a_same}");
        assert!(b_same && a_same, "an encode after an arena takeover differs");

        // 4. A cached image costs no step and leaves a parked encode of another image alone.
        vis.evict_cache_to_bytes(0);
        let _ = vis.encode_image(&img_b, &stream).expect("cache b");
        let _ = vis.encode_image_step(&img_a, key_a, &stream, Duration::ZERO).expect("park a");
        let hit = vis.encode_image_step(&img_b, key_b, &stream, Duration::ZERO).expect("hit b");
        let hit_ok = matches!(hit, EncodeStep::Ready { stats: None, .. });
        let parked_kept = vis.encode_in_flight() == Some((key_a, 1));
        println!("KOPT_VIS_SLICED cache_hit_beside_parked hit_without_kernels={hit_ok} parked_encode_kept={parked_kept}");
        assert!(hit_ok && parked_kept);
        assert!(vis.abort_encode());

        // 5. What the scheduler does between two slices: text products (BF16 in, F32 out) on the
        //    same stream, which use the same cuBLASLt scratch as the encoder's products, at a
        //    decode-sized row count (its 8 MiB size class) and a prefill-sized one (the encoder's
        //    16 MiB class). Neither side may change the other's values.
        let (tk, tn) = (1024usize, 1536usize);
        let pattern = |len: usize, salt: usize| -> Vec<u16> {
            (0..len)
                .map(|i| half::bf16::from_f32(f32::from(u8::try_from((i * 31 + salt) % 97).expect("small")) / 97.0 - 0.5).to_bits())
                .collect()
        };
        let w_dev = ds_cuda::DeviceBuf::from_slice(&pattern(tn * tk, 3), &stream).expect("text weight");
        let text_rows = [8usize, 384];
        let mut x_devs = Vec::new();
        let mut y_devs = Vec::new();
        for (i, &m) in text_rows.iter().enumerate() {
            x_devs.push(ds_cuda::DeviceBuf::from_slice(&pattern(m * tk, 7 + i), &stream).expect("text input"));
            y_devs.push(ds_cuda::DeviceBuf::<f32>::from_slice(&vec![0.0f32; m * tn], &stream).expect("text output"));
        }
        let mut text_pass = || -> Vec<Vec<u32>> {
            let mut out = Vec::new();
            for (i, &m) in text_rows.iter().enumerate() {
                let dim = |v: usize| i32::try_from(v).expect("dim");
                // SAFETY: the three buffers hold `m * tk`, `tn * tk` and `m * tn` elements and are
                // only read back after the stream sync below.
                let rc = unsafe {
                    ds_cuda::ffi::ds_cublaslt_bf16_gemm_f32(
                        x_devs[i].as_ptr(),
                        w_dev.as_ptr(),
                        y_devs[i].as_mut_ptr(),
                        dim(m),
                        dim(tn),
                        dim(tk),
                        stream.raw(),
                    )
                };
                ds_cuda::check_cuda(rc, "text product").expect("text product");
                let mut host = vec![0.0f32; m * tn];
                y_devs[i].copy_to_host(&mut host, &stream).expect("text output to host");
                stream.sync().expect("sync");
                out.push(host.iter().map(|v| v.to_bits()).collect());
            }
            out
        };
        let text_ref = text_pass();
        let mut text_same = true;
        let mut vis_same = true;
        let mut between = 0usize;
        for (img, key, reference) in [(&img_a, key_a, &ref_a), (&img_b, key_b, &ref_b)] {
            vis.evict_cache_to_bytes(0);
            let enc = loop {
                match vis.encode_image_step(img, key, &stream, Duration::ZERO).expect("step") {
                    EncodeStep::Ready { image, .. } => break image,
                    EncodeStep::Pending { .. } => {
                        text_same &= text_pass() == text_ref;
                        between += 1;
                    }
                }
            };
            vis_same &= emb(&enc, img)[..] == reference[..];
        }
        println!(
            "KOPT_VIS_SLICED text_products_between_slices rows={text_rows:?} passes={between} encoder_identical={vis_same} text_identical={text_same}"
        );
        assert!(vis_same, "text products between two slices changed the encoder output");
        assert!(text_same, "encoder slices changed a text product");
    }
}
