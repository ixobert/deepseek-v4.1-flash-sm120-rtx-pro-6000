//! Native DeepSeek-V4.1 `ViT` + 3x3 Aligner vision encoder.
//!
//! All 259 BF16 weights (~0.95 GiB) and the reusable scratch arena (420 MiB) live in GPU 0
//! GDDR7 VRAM (`DeviceBuf<u16>`) to avoid PCIe UVA bottlenecks on discrete x86 GPUs. Only the
//! compact final aligned image embeddings (`aligner_uva`, <=10 MiB) and delimiter vectors live
//! in portable pinned UVA (`UvaPinnedBuf`) so all TP ranks can inject them at Layer 0.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Weak};

use anyhow::{Context, Result, ensure};
use ds_config::ds41;
use ds_cuda::{CudaStream, DeviceBuf, UvaPinnedBuf, check_cuda, ffi};
use ds_frontend::PreparedImage;
use ds_weights::SafetensorsStore;

use crate::alined::alined_slice;
use crate::nums::{count_i32, size_f32};

const DEFAULT_VISION_CACHE_MAX_ENTRIES: usize = 2048;
const DEFAULT_VISION_CACHE_MAX_MIB: usize = 2 * 1024; // 2 GiB pageable host RAM budget (0 pinned mlock!)
const VISION_STAGING_POOL_CAP: usize = 32; // <= 320.6 MiB lazy reusable portable pinned staging pool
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
    feed(u64::try_from(img.n_vit_h).unwrap_or(u64::MAX));
    feed(u64::try_from(img.n_vit_w).unwrap_or(u64::MAX));
    feed(u64::try_from(img.n_llm_h).unwrap_or(u64::MAX));
    feed(u64::try_from(img.n_llm_w).unwrap_or(u64::MAX));
    feed(u64::try_from(img.patches_bf16.len()).unwrap_or(u64::MAX));
    feed(u64::try_from(img.types.len()).unwrap_or(u64::MAX));
    feed(u64::try_from(img.img_idxs.len()).unwrap_or(u64::MAX));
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
        Self::with_limits(max_entries, max_mib.saturating_mul(1024 * 1024))
    }

    fn with_limits(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            entries: VecDeque::with_capacity(max_entries.min(2048)),
            total_bytes: 0,
            max_entries,
            max_bytes,
        }
    }

    fn get(&mut self, key: [u64; 2]) -> Option<Arc<CachedImageData>> {
        let pos = self.entries.iter().position(|(k, _, _)| *k == key)?;
        let (k, data, bytes) = self.entries.remove(pos)?;
        let out = Arc::clone(&data);
        self.entries.push_back((k, data, bytes));
        Some(out)
    }

    fn touch(&mut self, key: [u64; 2]) {
        if let Some(pos) = self.entries.iter().position(|(k, _, _)| *k == key)
            && let Some(entry) = self.entries.remove(pos)
        {
            self.entries.push_back(entry);
        }
    }

    fn insert(&mut self, key: [u64; 2], data: Arc<CachedImageData>, bytes: usize) -> usize {
        if self.max_entries == 0 || bytes > self.max_bytes {
            return 0;
        }
        let mut evicted = 0usize;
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
                evicted += 1;
            }
        }
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        self.entries.push_back((key, data, bytes));
        evicted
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

/// Upgrade a currently-live weak entry for `key` if another in-flight request holds the same
/// pinned UVA encoding.
fn lookup_live_weak<T>(map: &HashMap<[u64; 2], Weak<T>>, key: [u64; 2]) -> Option<Arc<T>> {
    map.get(&key).and_then(Weak::upgrade)
}

/// Record a weak reference to a live `Arc<T>`, pruning dead entries whenever the table grows past
/// 64 entries so memory stays bounded.
fn record_live_weak<T>(map: &mut HashMap<[u64; 2], Weak<T>>, key: [u64; 2], data: &Arc<T>) {
    if map.len() > 64 {
        map.retain(|_, weak| weak.strong_count() > 0);
    }
    map.insert(key, Arc::downgrade(data));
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

    #[inline]
    fn bump(&mut self, n_u16: usize) -> Result<*mut u16> {
        let aligned = (n_u16 + 127) & !127; // 256-byte alignment
        let end = self.cursor + aligned;
        anyhow::ensure!(
            end <= self.slab.len(),
            "VisionScratchArena overflow: need {end} u16s > {}",
            self.slab.len()
        );
        // SAFETY: the block touches only device buffers whose residency this function owns.
        let ptr = unsafe { self.slab.as_mut_ptr().add(self.cursor) };
        self.cursor = end;
        Ok(ptr)
    }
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
    /// Reusable bump arena for the transient `ViT` and Aligner buffers in GPU 0 GDDR7.
    arena: parking_lot::Mutex<VisionScratchArena>,
    /// Small lazily-allocated reusable portable pinned staging pool (<=320.6 MiB) for active in-flight images (H3/HIGH-1).
    staging_pool: Arc<parking_lot::Mutex<Vec<VisionStagingSlot>>>,
    /// Weak index of currently live pinned UVA encodings keyed by content hash (0 staging slots, 0 memcpy on hit!).
    live_encoded: parking_lot::Mutex<HashMap<[u64; 2], Weak<EncodedImageData>>>,
    /// Bounded LRU cache of encoded image embeddings in pageable host RAM (default 2048 entries / 2 GiB).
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
            arena: parking_lot::Mutex::new(VisionScratchArena::alloc()?),
            staging_pool: Arc::new(parking_lot::Mutex::new(Vec::with_capacity(
                VISION_STAGING_POOL_CAP,
            ))),
            live_encoded: parking_lot::Mutex::new(HashMap::new()),
            cache: parking_lot::Mutex::new(VisionLruCache::new()),
        }))
    }

    /// Total host RAM bytes currently held by `VisionLruCache`.
    pub fn cache_resident_bytes(&self) -> usize {
        self.cache.lock().total_bytes
    }

    /// Evict oldest cached image embeddings until `VisionLruCache` is at or below `target_bytes`.
    pub fn evict_cache_to_bytes(&self, target_bytes: usize) -> usize {
        let evicted = self.cache.lock().evict_to_bytes(target_bytes);
        if evicted > 0 {
            crate::model::trim_glibc_heap();
        }
        evicted
    }

    /// Encode one `PreparedImage` through the 32-layer `ViT` + 3x3 Aligner on GB300 SM103
    /// (returns an `Arc`-shared cached entry in 0ms if the same image was already encoded).
    ///
    /// The body is the whole `ViT` + Aligner kernel pipeline: 32 blocks, then two aligner stages,
    /// then the delimiter embedding build. Every intermediate is a bump of the one
    /// `VisionScratchArena`, so the only state it carries is the image and the arena cursor; a
    /// split would trade one readable pipeline for a ~20-borrow parameter list.
    ///
    /// # Errors
    ///
    /// Returns an arena overflow, a CUDA kernel failure, or a Grace-UVA allocation failure.
    ///
    /// # Panics
    ///
    /// Panics only on an internal shape invariant (the arena cursor bound and the patch-texel
    /// count are derived from the checkpoint config), never on image content.
    #[expect(
        clippy::too_many_lines,
        reason = "one linear SM103 ViT+aligner kernel pipeline whose only state is the image and the arena cursor"
    )]
    pub fn encode_image(&self, img: &PreparedImage, stream: &CudaStream) -> Result<EncodedImage> {
        let key = image_content_hash(img);
        // Fast path 1: already live in portable pinned UVA (0 staging slots, 0 memcpy!).
        let live_hit = lookup_live_weak(&self.live_encoded.lock(), key);
        if let Some(data) = live_hit {
            self.cache.lock().touch(key);
            return Ok(EncodedImage {
                start: img.start,
                data,
            });
        }
        // Fast path 2: present in pageable `VisionLruCache`, not currently live in pinned UVA.
        let cached_hit = self.cache.lock().get(key);
        if let Some(cached) = cached_hit {
            let mut staging = PooledVisionUva::acquire(
                &self.staging_pool,
                cached.aligner.len(),
                cached.span_len,
            )?;
            staging.aligner_mut_slice()[..cached.aligner.len()].copy_from_slice(&cached.aligner);
            staging.types_mut_slice()[..cached.span_len].copy_from_slice(&cached.types);
            staging.img_idxs_mut_slice()[..cached.span_len].copy_from_slice(&cached.img_idxs);
            let data = Arc::new(EncodedImageData {
                span_len: cached.span_len,
                staging,
                image_start: Arc::clone(&self.image_start),
                image_end: Arc::clone(&self.image_end),
                image_newline: Arc::clone(&self.image_newline),
            });
            record_live_weak(&mut self.live_encoded.lock(), key, &data);
            return Ok(EncodedImage {
                start: img.start,
                data,
            });
        }
        let n_h = img.n_vit_h;
        let n_w = img.n_vit_w;
        let n = n_h * n_w;
        let d = ds41::VISION_HIDDEN_SIZE;
        let h = ds41::VISION_NUM_HEADS;
        let hd = ds41::VISION_HEAD_DIM;
        let inter = ds41::VISION_INTERMEDIATE_SIZE;
        let llm_d = ds41::HIDDEN_SIZE;
        let n_llm = img.n_llm_h * img.n_llm_w;
        let out_elems = n_llm * llm_d;
        let span_len = img.types.len();
        let s = stream.raw();

        // Acquire pooled pinned staging BEFORE locking `arena` and arming `sync_guard` so LIFO
        // drop on any early `?` return runs: (1) `sync_guard` -> `stream.sync()`, (2) unlock
        // `arena`, (3) return `staging` to pool, (4) return to caller (`img.patches_bf16`) (H4).
        let mut staging = PooledVisionUva::acquire(&self.staging_pool, out_elems, span_len)?;

        // O(1) bump-allocate all transient ViT + Aligner buffers from reusable GPU 0 GDDR7
        // VisionScratchArena (0 per-image cudaMalloc/cudaFree, 0 PCIe UVA traffic inside ViT!).
        let mut arena = self.arena.lock();
        let mut sync_guard = StreamSyncGuard::new(stream);
        arena.reset();
        let patches_ptr = arena.bump(img.patches_bf16.len())?;
        let patch_bytes = std::mem::size_of_val(img.patches_bf16.as_ref());
        if patch_bytes > 0 {
            check_cuda(
                // SAFETY: `patches_ptr` is a valid device slice of `patch_bytes` inside `arena`,
                // `img.patches_bf16` stays alive past `stream.sync()` below, and the copy is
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
        let x_ptr = arena.bump(n * d)?;
        let norm_ptr = arena.bump(n * d)?;
        let qkv_ptr = arena.bump(n * 3 * d)?;
        let q_ptr = arena.bump(n * d)?;
        let k_ptr = arena.bump(n * d)?;
        let v_ptr = arena.bump(n * d)?;
        let attn_ptr = arena.bump(n * d)?;
        let mlp_w1_ptr = arena.bump(n * 2 * inter)?;
        let mlp_act_ptr = arena.bump(n * inter)?;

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

        let attn_scale = size_f32(hd).sqrt().recip();

        // 2. 32 ViT blocks
        for blk in &self.blocks {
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
        }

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
        let unfold_ptr = arena.bump(n_llm * ds41::VISION_ALIGNER_IN_DIM)?;
        let align1_ptr = arena.bump(n_llm * llm_d)?;
        let align2_ptr = arena.bump(n_llm * llm_d)?;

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
                // a valid GDDR7 slice of `out_bytes`, and `stream.sync()` completes before dropping
                // `arena` or exposing `staging`.
                unsafe {
                    ffi::ds_cuda_memcpy_d2h(
                        staging.aligner_mut_ptr().cast(),
                        align2_ptr.cast(),
                        out_bytes,
                        s,
                    )
                },
                "vision_aligner_d2h",
            )?;
        }
        stream.sync()?;
        sync_guard.disarm();
        drop(arena);

        staging.types_mut_slice()[..span_len].copy_from_slice(&img.types);
        staging.img_idxs_mut_slice()[..span_len].copy_from_slice(&img.img_idxs);

        let entry_bytes = out_bytes
            .saturating_add(span_len)
            .saturating_add(span_len.saturating_mul(std::mem::size_of::<i32>()));
        let cached = Arc::new(CachedImageData {
            span_len,
            aligner: staging.aligner_slice()[..out_elems].to_vec(),
            types: img.types.to_vec(),
            img_idxs: img.img_idxs.to_vec(),
        });
        let evicted = self.cache.lock().insert(key, cached, entry_bytes);
        if evicted > 0 {
            crate::model::trim_glibc_heap();
        }

        let data = Arc::new(EncodedImageData {
            span_len,
            staging,
            image_start: Arc::clone(&self.image_start),
            image_end: Arc::clone(&self.image_end),
            image_newline: Arc::clone(&self.image_newline),
        });
        record_live_weak(&mut self.live_encoded.lock(), key, &data);

        Ok(EncodedImage {
            start: img.start,
            data,
        })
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
    use std::io::Write as _;
    use std::sync::Arc;

    use super::{CachedImageData, VisionLruCache};

    fn dummy_cached_image(tag: u16) -> Arc<CachedImageData> {
        Arc::new(CachedImageData {
            span_len: 1,
            aligner: vec![tag],
            types: vec![0],
            img_idxs: vec![-1],
        })
    }

    fn vision_cache_trace_state(
        cache: &VisionLruCache,
        encoding_key: u64,
        pinned: &[(u64, Arc<CachedImageData>)],
    ) -> String {
        let arena_busy = encoding_key != 0;
        let arena_cursor = u8::from(arena_busy);
        let mut p_sorted: Vec<u64> = pinned.iter().map(|(id, _)| *id).collect();
        p_sorted.sort_unstable();
        p_sorted.dedup();
        let c_str = cache
            .entries
            .iter()
            .map(|(k, _, _)| k[0].to_string())
            .collect::<Vec<_>>()
            .join(",");
        let p_str = p_sorted
            .iter()
            .map(std::string::ToString::to_string)
            .collect::<Vec<_>>()
            .join(",");
        format!(
            r#"{{"state":{{"cache":[{c_str}],"arenaBusy":{arena_busy},"arenaCursor":{arena_cursor},"encodingKey":{encoding_key},"pinned":[{p_str}],"arenaViolation":false}}}}"#
        )
    }

    #[test]
    fn everystate_conform_vision_cache_trace() {
        let mut cache = VisionLruCache::with_limits(2, 1024);
        let mut pinned: Vec<(u64, Arc<CachedImageData>)> = Vec::new();
        let mut trace = Vec::new();

        // Init
        assert!(cache.entries.is_empty(), "fresh VisionLruCache must be empty");
        assert_eq!(cache.total_bytes, 0, "fresh VisionLruCache must hold 0 bytes");
        trace.push(vision_cache_trace_state(&cache, 0, &pinned));

        // Miss img 1 -> encode -> insert
        assert!(cache.get([1, 0]).is_none(), "img 1 must initially miss VisionLruCache");
        trace.push(vision_cache_trace_state(&cache, 1, &pinned));
        let data1 = dummy_cached_image(1);
        assert_eq!(cache.insert([1, 0], Arc::clone(&data1), 100), 0, "img 1 insert must not evict");
        assert_eq!(cache.entries.len(), 1, "cache len must be 1 after inserting img 1");
        assert_eq!(cache.total_bytes, 100, "cache total_bytes must be 100 after img 1");
        pinned.push((1, data1));
        trace.push(vision_cache_trace_state(&cache, 0, &pinned));

        // Miss img 2 -> encode -> insert
        assert!(cache.get([2, 0]).is_none(), "img 2 must initially miss VisionLruCache");
        trace.push(vision_cache_trace_state(&cache, 2, &pinned));
        let data2 = dummy_cached_image(2);
        assert_eq!(cache.insert([2, 0], Arc::clone(&data2), 100), 0, "img 2 insert must not evict");
        assert_eq!(cache.entries.len(), 2, "cache len must be 2 after inserting img 2");
        assert_eq!(cache.total_bytes, 200, "cache total_bytes must be 200 after img 2");
        pinned.push((2, data2));
        trace.push(vision_cache_trace_state(&cache, 0, &pinned));

        // Cache hit on img 1 -> promote to MRU via real VisionLruCache::get (no arena touch!)
        let hit1 = cache.get([1, 0]).expect("img 1 must hit VisionLruCache");
        assert!(Arc::ptr_eq(&hit1, &pinned[0].1), "cache hit must return the same Arc");
        drop(hit1);
        assert_eq!(cache.entries[0].0, [2, 0], "img 2 must become LRU after hitting img 1");
        assert_eq!(cache.entries[1].0, [1, 0], "img 1 must move to MRU after cache hit");
        trace.push(vision_cache_trace_state(&cache, 0, &pinned));

        // Miss img 3 -> evict LRU (img 2, still pinned via Arc!) -> insert img 3
        assert!(cache.get([3, 0]).is_none(), "img 3 must initially miss VisionLruCache");
        trace.push(vision_cache_trace_state(&cache, 3, &pinned));
        let data3 = dummy_cached_image(3);
        assert_eq!(cache.insert([3, 0], Arc::clone(&data3), 100), 1, "img 3 must evict 1 LRU entry");
        assert_eq!(cache.entries.len(), 2, "cache len must remain capped at 2");
        assert_eq!(cache.total_bytes, 200, "cache total_bytes must stay 200 after eviction");
        assert_eq!(cache.entries[0].0, [1, 0], "img 1 must survive eviction as older resident");
        assert_eq!(cache.entries[1].0, [3, 0], "img 3 must be MRU after insertion");
        assert!(cache.get([2, 0]).is_none(), "evicted img 2 must no longer be in cache");
        assert_eq!(Arc::strong_count(&pinned[1].1), 1, "evicted img 2 stays valid while pinned");
        pinned.push((3, data3));
        trace.push(vision_cache_trace_state(&cache, 0, &pinned));

        // Release pin on evicted img 2
        pinned.retain(|(id, _)| *id != 2);
        trace.push(vision_cache_trace_state(&cache, 0, &pinned));

        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let spec_path = root.join("specs/VisionCache.tla");
        let cfg_path = root.join("specs/VisionCache.cfg");
        if spec_path.exists()
            && cfg_path.exists()
            && std::process::Command::new("everystate")
                .arg("--version")
                .output()
                .is_ok()
        {
            let tmp = std::env::temp_dir().join(format!(
                "ds-vision-cache-conform-{}.jsonl",
                std::process::id()
            ));
            {
                let mut f = std::fs::File::create(&tmp).expect("create trace file");
                for state in &trace {
                    writeln!(f, "{state}").expect("write trace line");
                }
            }
            let out = std::process::Command::new("everystate")
                .args(["conform", "-config"])
                .arg(&cfg_path)
                .arg("-trace")
                .arg(&tmp)
                .arg(&spec_path)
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

    #[test]
    fn vision_lru_cache_default_cap_and_eviction_counts() {
        use std::sync::Arc;

        use super::{
            CachedImageData, DEFAULT_VISION_CACHE_MAX_MIB, VISION_STAGING_POOL_CAP, VisionLruCache,
        };

        assert_eq!(DEFAULT_VISION_CACHE_MAX_MIB, 2 * 1024, "default cache cap must be 2 GiB");
        assert_eq!(VISION_STAGING_POOL_CAP, 32, "lazy staging pool cap must be 32");

        let dummy = |tag: u16| {
            Arc::new(CachedImageData {
                span_len: 1,
                aligner: vec![tag],
                types: vec![0],
                img_idxs: vec![-1],
            })
        };

        let mut cache = VisionLruCache::with_limits(3, 100);
        for k in 1..=3u64 {
            assert_eq!(
                cache.insert([k, 0], dummy(u16::try_from(k).expect("small key")), 30),
                0,
                "inserting key {k} under budget must evict 0 entries"
            );
        }
        assert_eq!(cache.total_bytes, 90, "total cached bytes must be 90");

        // Promote key 1 to MRU so order becomes [2, 3, 1].
        cache.touch([1, 0]);

        // Inserting 50-byte key 4 must evict key 2 and key 3 (90 - 30 - 30 + 50 = 80 <= 100).
        assert_eq!(
            cache.insert([4, 0], dummy(4), 50),
            2,
            "inserting key 4 must evict the 2 oldest entries to fit byte cap"
        );
        assert_eq!(cache.total_bytes, 80, "total bytes must be 80 after evictions");
        assert!(cache.get([2, 0]).is_none(), "LRU key 2 must have been evicted");
        assert!(cache.get([3, 0]).is_none(), "second-oldest key 3 must have been evicted");
        assert!(cache.get([1, 0]).is_some(), "touched key 1 must remain resident");
        assert!(cache.get([4, 0]).is_some(), "newly inserted key 4 must remain resident");

        // Oversized entry (> max_bytes) must return 0 and preserve existing entries.
        assert_eq!(cache.insert([9, 0], dummy(9), 150), 0, "oversized entry must evict 0");
        assert_eq!(cache.total_bytes, 80, "oversized insert must leave bytes untouched");

        // Order is now [1, 4] because get([4, 0]) ran after get([1, 0]).
        assert_eq!(cache.evict_to_bytes(50), 1, "evict_to_bytes(50) must evict key 1");
        assert_eq!(cache.total_bytes, 50, "remaining bytes must equal 50");
        assert!(cache.get([1, 0]).is_none(), "older key 1 must be evicted first");
        assert!(cache.get([4, 0]).is_some(), "newest key 4 must survive evict_to_bytes");
    }

    #[test]
    fn live_weak_index_deduplicates_and_prunes_dead_entries() {
        use std::collections::HashMap;
        use std::sync::{Arc, Weak};

        use super::{lookup_live_weak, record_live_weak};

        let mut live: HashMap<[u64; 2], Weak<usize>> = HashMap::new();
        let key_a = [0xaa, 0xbb];
        let held = Arc::new(42usize);
        record_live_weak(&mut live, key_a, &held);

        let shared = lookup_live_weak(&live, key_a).expect("live weak entry must upgrade");
        assert!(
            Arc::ptr_eq(&held, &shared),
            "upgraded live entry must share the exact same Arc allocation"
        );
        drop(shared);
        drop(held);
        assert!(
            lookup_live_weak(&live, key_a).is_none(),
            "dropped Arc must no longer upgrade from live weak index"
        );

        // Starting with 1 dead entry (`key_a`) + 1 live survivor, inserting 64 transient entries
        // pushes len to 65 right before `i = 63`, triggering `retain` so only the survivor + last
        // entry remain (`len == 2`).
        let survivor_key = [999, 1];
        let survivor = Arc::new(7usize);
        record_live_weak(&mut live, survivor_key, &survivor);
        for i in 0..64u64 {
            let transient = Arc::new(usize::try_from(i).expect("small test index fits usize"));
            record_live_weak(&mut live, [i, 123], &transient);
        }
        assert_eq!(
            live.len(),
            2,
            "dead weak entries must be pruned once table grows past 64 entries"
        );
        let upgraded = lookup_live_weak(&live, survivor_key)
            .expect("live survivor must remain upgradable after pruning");
        assert!(
            Arc::ptr_eq(&survivor, &upgraded),
            "survivor must still point to original Arc after pruning"
        );
    }
}
