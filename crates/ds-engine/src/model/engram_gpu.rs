//! 4-GPU Sharded Hot-Engram Cache in GDDR7 (`DS_ENGRAM_GPU_CACHE_GIB_PER_GPU`).
//!
//! DeepSeek-V4.1's two Engram embedding tables (`layers.{1,14}.engram.embed.{weight,scale}`)
//! total 189.13 GiB (24 prime-hashed columns x 2 layers, 256 B FP8 E4M3FN + 8 B UE8M0 = 264 B/row).
//!
//! Each TP rank `r` in `0..world_size` caches a disjoint shard of columns (`col % world_size == r`)
//! in a 4-way set-associative CLOCK cache backed by local 1.8 TB/s GDDR7 (`DeviceBuf<u8>`),
//! while rank 0 holds the compact CPU tag directory (`u32` tags: ~543 MiB total for 32 GiB GDDR7).
//!
//! On every decode step or large prefill chunk:
//! 1. Rank 0 hashes `[M, 24]` row IDs and probes the `world_size` disjoint shard directories in
//!    parallel on CPU. Warm hits touch zero host mmap/NVMe pages.
//! 2. Cold misses copy raw `264 B` rows from mmap into each shard's double-ended pinned staging
//!    buffer (in-batch duplicates automatically deduplicate against newly installed tags, and
//!    `pinned_ways` guarantees no slot referenced by the current launch is ever evicted mid-batch;
//!    rare 4-way set-saturation overflows use the tail bypass path).
//! 3. All `world_size` GPUs execute `ds_engram_cache_insert` + `ds_engram_cache_gather_dequant_bf16`
//!    (+ `ds_engram_bypass_dequant_bf16` if needed) concurrently on their private `engram_stream`,
//!    dequantizing bit-exact to BF16 and writing directly into every rank's GDDR7 `engram_emb_dev`
//!    via local + P2P stores (zero host memcpy, 1.8 TB/s GDDR7 input to `engram.wkv` GEMM).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Result, ensure};
use ds_config::ds41;
use ds_cuda::{CudaEvent, CudaStream, DeviceBuf, StreamPriority, UvaPinnedBuf, check_cuda, ffi};
use ds_engram::EngramHasher;
use rayon::prelude::*;

use crate::nums::{addr_ptr, addr_ptr_mut, count_i32, count_u64, ptr_usize, size_f64};

#[cfg(unix)]
unsafe extern "C" {
    fn pread(fd: i32, buf: *mut std::ffi::c_void, count: usize, offset: i64) -> isize;
    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
}
#[cfg(unix)]
const POSIX_FADV_WILLNEED: i32 = 3;

/// Copy one cold 256 B weight row + 8 B scale row into pinned staging, preferring zero-fault
/// `pread(fd, ...)` on `w_bytes` (5-12x faster than `mmap` faults across 32 Rayon threads by
/// bypassing Linux `mmap_lock` & PTE installation) with automatic fallback to `w_bytes` memcpy.
#[inline]
unsafe fn read_engram_cold_row(
    w_pread: Option<(i32, usize)>,
    w_bytes: &[u8],
    s_bytes: &[u8],
    row_u: usize,
    dst_w: *mut u8,
    dst_s: *mut u8,
) {
    // Scales (5.72 GiB) are already WILLNEED-prefetched into host RAM.
    // SAFETY: caller guarantees `row_u < max_rows` and `dst_s` points to `SCALE_BYTES` unique writable bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(
            s_bytes.as_ptr().add(row_u * SCALE_BYTES),
            dst_s,
            SCALE_BYTES,
        );
    }
    #[cfg(unix)]
    if let Some((w_fd, w_base)) = w_pread {
        let file_off = w_base + row_u * HEAD_DIM;
        let mut done = 0usize;
        while done < HEAD_DIM {
            let off_i64 = i64::try_from(file_off + done).unwrap_or(-1);
            if off_i64 < 0 {
                break;
            }
            // SAFETY: `w_fd` is the live shard fd owned by `SafetensorsStore`, `dst_w.add(done)` has
            // `HEAD_DIM - done` writable bytes, and `pread` is thread-safe and offset-atomic.
            let got = unsafe { pread(w_fd, dst_w.add(done).cast(), HEAD_DIM - done, off_i64) };
            if got > 0 {
                done += got.cast_unsigned();
            } else {
                break;
            }
        }
        if done == HEAD_DIM {
            return;
        }
    }
    // Fallback to mmap slice (unit tests or unexpected short pread).
    // SAFETY: caller guarantees `row_u < max_rows` and `dst_w` points to `HEAD_DIM` unique writable bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(w_bytes.as_ptr().add(row_u * HEAD_DIM), dst_w, HEAD_DIM);
    }
}

const WAYS: usize = 4;
const HEAD_DIM: usize = ds41::ENGRAM_HEAD_DIM; // 256 B FP8 weights
const SCALE_BYTES: usize = HEAD_DIM / ds41::FP8_BLOCK_SIZE; // 8 B UE8M0 scales
const ROW_BYTES: usize = HEAD_DIM + SCALE_BYTES; // 264 B/row in GDDR7
const SET_BYTES: usize = WAYS * ROW_BYTES; // 1,056 B/set in GDDR7
const CLOCK_BIT: u32 = 1u32 << 31;
const TAG_MASK: u32 = !CLOCK_BIT;
const MAX_TAG_ROW_ID: u64 = (1u64 << 31) - 2; // row_id + 1 must fit in 31 bits (> 2.14B >> 384M)
/// Minimum free GDDR7 reserved on each GPU after allocating the Engram cache so KV + CUDA graphs
/// + cuBLASLt workspaces have ample headroom.
const MIN_FREE_GDDR7_RESERVE_BYTES: usize = 4 * 1024 * 1024 * 1024; // 4.0 GiB

/// Default per-GPU GDDR7 Engram cache budget in GiB (9 GiB/GPU = 36 GiB across TP=4;
/// at `--max-num-seqs 16` with decoupled 32-token DSpark verify scratch, leaves 3.42 GiB free
/// GDDR7 on Rank 0 even under full `c4_256k` — cleanly above the 3.0 GiB UVM discard watermark —
/// while lifting Engram hit rate to 95.8% and 256K cold prefill by +20%).
pub const DEFAULT_ENGRAM_GPU_CACHE_GIB_PER_GPU: f64 = 9.0;

/// Compute the deterministic per-layer 4-way set count for one GPU from
/// `DS_ENGRAM_GPU_CACHE_GIB_PER_GPU` (`0` disables the GPU Engram cache).
pub fn configured_engram_gpu_num_sets() -> usize {
    let gib = std::env::var("DS_ENGRAM_GPU_CACHE_GIB_PER_GPU")
        .ok()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .unwrap_or(DEFAULT_ENGRAM_GPU_CACHE_GIB_PER_GPU);
    if !gib.is_finite() || gib <= 0.0 {
        return 0;
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::as_conversions,
        reason = "gib is finite and positive; clamping to 256 GiB prevents overflow"
    )]
    let bytes_per_gpu = (gib.min(256.0) * (1024.0 * 1024.0 * 1024.0)) as usize;
    let bytes_per_layer = bytes_per_gpu / 2;
    let num_sets = bytes_per_layer / SET_BYTES;
    if num_sets < 64 { 0 } else { num_sets }
}

/// Exact GDDR7 bytes required per GPU for `num_sets` (across both Engram layers).
#[inline]
pub const fn engram_gpu_bytes_for_sets(num_sets: usize) -> usize {
    num_sets.saturating_mul(SET_BYTES).saturating_mul(2)
}

/// Shared atomic counters exported to Prometheus `/metrics`.
#[derive(Debug, Default)]
pub struct GpuEngramStats {
    /// Total row lookups served directly from GDDR7 cache (including in-batch dedup hits).
    pub hits: AtomicU64,
    /// Total cold row misses faulted from host mmap and inserted into GDDR7 cache.
    pub misses: AtomicU64,
    /// Total rows served via direct bypass (4-way set saturation within a single launch).
    pub bypasses: AtomicU64,
    /// Total GDDR7 cache bytes allocated across all TP ranks.
    pub capacity_bytes: AtomicU64,
}

impl GpuEngramStats {
    /// Snapshot `(hits, misses, bypasses, capacity_bytes)`.
    #[inline]
    pub fn snapshot(&self) -> (u64, u64, u64, u64) {
        (
            self.hits.load(Ordering::Relaxed),
            self.misses.load(Ordering::Relaxed),
            self.bypasses.load(Ordering::Relaxed),
            self.capacity_bytes.load(Ordering::Relaxed),
        )
    }
}

/// Per-GPU owned GDDR7 slabs + private non-blocking stream + double-ended pinned staging buffers.
#[derive(Debug)]
pub struct GpuEngramShard {
    /// CUDA device ordinal owning these allocations (`0..world_size`).
    pub device_id: i32,
    /// Number of 4-way sets per Engram layer on this GPU.
    pub num_sets: usize,
    /// Maximum gather ops per launch on this shard (`max_m * cols_per_shard`).
    pub max_ops: usize,
    /// `[2]` GDDR7 weight slabs (`num_sets * 4 * 256` bytes per layer).
    pub cache_weights: [DeviceBuf<u8>; 2],
    /// `[2]` GDDR7 scale slabs (`num_sets * 4 * 8` bytes per layer).
    pub cache_scales: [DeviceBuf<u8>; 2],
    /// Dedicated high-priority non-blocking stream for decode Engram lookups.
    pub stream: CudaStream,
    /// Dedicated normal-priority non-blocking stream for background prefill Engram lookups
    /// so overlapped large prefill gathers never preempt active Layer 0..13 compute.
    pub prefill_stream: CudaStream,
    /// Completion event recorded after `insert + gather + bypass` on `self.stream`.
    pub done_ev: CudaEvent,
    /// Completion event recorded after `insert + gather + bypass` on `self.prefill_stream`.
    pub prefill_done_ev: CudaEvent,
    /// Pinned gather cache slot indices (`[max_ops]`).
    pub stage_cache_slots: UvaPinnedBuf<u32>,
    /// Pinned gather linear output row indices `tok * 24 + col` (`[max_ops]`).
    pub stage_out_rows: UvaPinnedBuf<u32>,
    /// Pinned double-ended slot/row array:
    /// - front `[0 .. n_misses)`: destination cache slot indices for `insert`,
    /// - back `[max_ops - n_bypass .. max_ops)`: output row indices for `bypass`.
    pub stage_miss_slots_or_bypass_rows: UvaPinnedBuf<u32>,
    /// Pinned double-ended raw weight staging (`[max_ops * 256]`):
    /// - front `[0 .. n_misses)` for `insert`,
    /// - back `[max_ops - n_bypass .. max_ops)` for `bypass`.
    pub stage_raw_weights: UvaPinnedBuf<u8>,
    /// Pinned double-ended raw scale staging (`[max_ops * 8]`):
    /// - front `[0 .. n_misses)` for `insert`,
    /// - back `[max_ops - n_bypass .. max_ops)` for `bypass`.
    pub stage_raw_scales: UvaPinnedBuf<u8>,
}

impl GpuEngramShard {
    /// Allocate a GDDR7 Engram cache shard on the currently active CUDA device.
    ///
    /// Returns `Ok(None)` if `num_sets == 0` or if free GDDR7 after allocation would fall below
    /// `MIN_FREE_GDDR7_RESERVE_BYTES`.
    ///
    /// # Errors
    /// Propagates CUDA allocation or stream/event creation failures.
    pub fn alloc(
        device_id: i32,
        num_sets: usize,
        max_m: usize,
        world_size: usize,
        free_gddr7_bytes: usize,
    ) -> Result<Option<Self>> {
        if num_sets == 0 {
            return Ok(None);
        }
        let needed = engram_gpu_bytes_for_sets(num_sets);
        if free_gddr7_bytes < needed.saturating_add(MIN_FREE_GDDR7_RESERVE_BYTES) {
            tracing::warn!(
                device_id,
                needed_gib = format_args!("{:.2}", size_f64(needed) / 1_073_741_824.0),
                free_gib = format_args!("{:.2}", size_f64(free_gddr7_bytes) / 1_073_741_824.0),
                "Insufficient free GDDR7 for GPU Engram cache; disabling on this rank"
            );
            return Ok(None);
        }
        let ws = world_size.max(1);
        let cols_per_shard = ds41::ENGRAM_HASH_COLS.div_ceil(ws);
        let max_ops = max_m.max(ds41::ENGRAM_HASH_COLS).saturating_mul(cols_per_shard);
        let total_slots = num_sets * WAYS;
        let w_bytes = total_slots * HEAD_DIM;
        let s_bytes = total_slots * SCALE_BYTES;

        let cache_weights = [DeviceBuf::alloc(w_bytes)?, DeviceBuf::alloc(w_bytes)?];
        let cache_scales = [DeviceBuf::alloc(s_bytes)?, DeviceBuf::alloc(s_bytes)?];
        let stream = CudaStream::new_with_priority(StreamPriority::High)?;
        let prefill_stream = CudaStream::new_with_priority(StreamPriority::Normal)?;
        let done_ev = CudaEvent::new()?;
        let prefill_done_ev = CudaEvent::new()?;

        let stage_cache_slots = UvaPinnedBuf::alloc(max_ops)?;
        let stage_out_rows = UvaPinnedBuf::alloc(max_ops)?;
        let stage_miss_slots_or_bypass_rows = UvaPinnedBuf::alloc(max_ops)?;
        let stage_raw_weights = UvaPinnedBuf::alloc(max_ops * HEAD_DIM)?;
        let stage_raw_scales = UvaPinnedBuf::alloc(max_ops * SCALE_BYTES)?;

        Ok(Some(Self {
            device_id,
            num_sets,
            max_ops,
            cache_weights,
            cache_scales,
            stream,
            prefill_stream,
            done_ev,
            prefill_done_ev,
            stage_cache_slots,
            stage_out_rows,
            stage_miss_slots_or_bypass_rows,
            stage_raw_weights,
            stage_raw_scales,
        }))
    }

    /// Synchronize both the high-priority decode and normal-priority prefill streams owned by
    /// this shard before releasing GDDR7 cache slabs or target buffers (C2).
    ///
    /// # Errors
    /// Propagates the first CUDA stream synchronization error, if any.
    pub fn sync_streams(&self) -> Result<()> {
        let hp = self.stream.sync();
        let pf = self.prefill_stream.sync();
        hp.and(pf)
    }

    /// Build a raw non-owning handle for rank 0's `GpuEngramCoordinator`.
    pub fn handle(&self) -> GpuEngramShardHandle {
        GpuEngramShardHandle {
            device_id: self.device_id,
            num_sets: self.num_sets,
            max_ops: self.max_ops,
            cache_weights: [
                ptr_usize(self.cache_weights[0].as_ptr()),
                ptr_usize(self.cache_weights[1].as_ptr()),
            ],
            cache_scales: [
                ptr_usize(self.cache_scales[0].as_ptr()),
                ptr_usize(self.cache_scales[1].as_ptr()),
            ],
            stream: ptr_usize(self.stream.raw()),
            prefill_stream: ptr_usize(self.prefill_stream.raw()),
            done_ev: ptr_usize(self.done_ev.raw()),
            prefill_done_ev: ptr_usize(self.prefill_done_ev.raw()),
            stage_cache_slots: ptr_usize(self.stage_cache_slots.as_ptr()),
            stage_out_rows: ptr_usize(self.stage_out_rows.as_ptr()),
            stage_miss_slots_or_bypass_rows: ptr_usize(self.stage_miss_slots_or_bypass_rows.as_ptr()),
            stage_raw_weights: ptr_usize(self.stage_raw_weights.as_ptr()),
            stage_raw_scales: ptr_usize(self.stage_raw_scales.as_ptr()),
        }
    }
}

/// Non-owning raw pointers into one rank's `GpuEngramShard` (lifetime bounded by the rank's runner).
#[derive(Clone, Copy, Debug)]
pub struct GpuEngramShardHandle {
    /// CUDA device ordinal owning this shard.
    pub device_id: i32,
    /// Number of 4-way sets per layer.
    pub num_sets: usize,
    /// Maximum staged ops per launch.
    pub max_ops: usize,
    /// `[2]` GDDR7 `cache_weights` device pointers.
    pub cache_weights: [usize; 2],
    /// `[2]` GDDR7 `cache_scales` device pointers.
    pub cache_scales: [usize; 2],
    /// Raw `cudaStream_t` (`engram_stream`, high-priority for decode).
    pub stream: usize,
    /// Raw `cudaStream_t` (`prefill_engram_stream`, normal-priority for prefill).
    pub prefill_stream: usize,
    /// Raw `cudaEvent_t` (`done_ev`).
    pub done_ev: usize,
    /// Raw `cudaEvent_t` (`prefill_done_ev`).
    pub prefill_done_ev: usize,
    /// Pinned `stage_cache_slots` pointer.
    pub stage_cache_slots: usize,
    /// Pinned `stage_out_rows` pointer.
    pub stage_out_rows: usize,
    /// Pinned double-ended `stage_miss_slots_or_bypass_rows` pointer.
    pub stage_miss_slots_or_bypass_rows: usize,
    /// Pinned double-ended `stage_raw_weights` pointer.
    pub stage_raw_weights: usize,
    /// Pinned double-ended `stage_raw_scales` pointer.
    pub stage_raw_scales: usize,
}

/// Selects which per-shard CUDA stream/event pair executes a GPU Engram lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_enums,
    reason = "each shard owns exactly two CUDA streams (high-priority decode/eng0 and normal-priority background prefill)"
)]
pub enum EngramStreamKind {
    /// High-priority stream (`engram_stream`) for latency-sensitive decode and Chunk-0 Layer-1 Engram.
    HighPriority,
    /// Normal-priority stream (`prefill_engram_stream`) for overlapped background prefill Engram so
    /// large gathers do not preempt active Layer 0..13 compute.
    PrefillBackground,
}

impl GpuEngramShardHandle {
    /// Return the `(stream, done_ev)` raw CUDA handles selected by `stream_kind`.
    #[inline]
    pub const fn stream_and_event(self, stream_kind: EngramStreamKind) -> (usize, usize) {
        match stream_kind {
            EngramStreamKind::HighPriority => (self.stream, self.done_ev),
            EngramStreamKind::PrefillBackground => (self.prefill_stream, self.prefill_done_ev),
        }
    }

    /// Synchronize both the high-priority and background-prefill streams referenced by this handle.
    ///
    /// # Safety
    /// The owning [`GpuEngramShard`] must still be alive so its `cudaStream_t` handles remain valid.
    ///
    /// # Errors
    /// Propagates the first CUDA stream synchronization error, if any.
    pub unsafe fn sync_streams(self) -> Result<()> {
        let mut first_err: Option<anyhow::Error> = None;
        for (stream_addr, label) in [
            (self.stream, "engram_shard_handle_sync_hp_stream"),
            (self.prefill_stream, "engram_shard_handle_sync_pf_stream"),
        ] {
            if stream_addr != 0 {
                let st: ffi::DsStream = addr_ptr_mut(stream_addr);
                // SAFETY: caller guarantees the shard owning `st` is still alive.
                let res = check_cuda(unsafe { ffi::ds_cuda_stream_sync(st) }, label);
                if let Err(e) = res
                    && first_err.is_none()
                {
                    first_err = Some(e);
                }
            }
        }
        if let Some(e) = first_err {
            return Err(e);
        }
        Ok(())
    }
}

/// Non-owning target device buffer addresses on one rank (decode + 2 prefill ping-pong banks).
#[derive(Clone, Copy, Debug)]
pub struct RankEngramDevTargets {
    /// Decode `scratch.engram_emb_dev[0..2]` device pointers (`0` if unavailable).
    pub decode_dev: [usize; 2],
    /// Prefill `input_banks[bank][eng_idx]` device pointers (`0` if unavailable).
    pub prefill_dev: [[usize; 2]; 2],
    /// Prefill `input_banks[bank].done_ev` raw `cudaEvent_t` (`0` if unavailable).
    pub prefill_done_ev: [usize; 2],
}

/// Result of planning one shard's ops for a single Engram layer launch.
#[derive(Clone, Copy, Debug, Default)]
struct ShardPlanCounts {
    n_gather: usize,
    n_misses: usize,
    n_bypass: usize,
    hits: u64,
    misses: u64,
    bypasses: u64,
}

/// CPU-side 4-way set-associative CLOCK directory for one `(layer, shard)` slice.
struct ShardClockDir {
    num_sets: usize,
    /// `[num_sets * 4]` entries: bit 31 = CLOCK ref bit, bits 0..30 = `row_id + 1` (`0` = empty).
    tags: Vec<u32>,
    /// `[num_sets]` CLOCK eviction hands (`0..4`).
    hands: Vec<u8>,
    /// `[num_sets]` per-launch pinned-way bitmask (`bit w` set => way `w` cannot be evicted in this batch).
    pinned_ways: Vec<u8>,
    /// Indices of sets with non-zero `pinned_ways` in the current batch (for `O(batch)` reset).
    touched_sets: Vec<u32>,
    /// Deferred `(src_row_id, dst_raw_slot)` copy list so cold mmap reads run at full Rayon NVMe QD.
    pending_reads: Vec<(u32, u32)>,
}

/// Compute the 4 KiB page-aligned `(offset, len)` byte range covering `[byte_off .. byte_off + row_bytes)`.
///
/// When a 256-byte row starts near the end of a 4 KiB page and straddles into the next page,
/// `len` expands to `8192` so `posix_fadvise(..., POSIX_FADV_WILLNEED)` prefetches both pages.
#[cfg(any(unix, test))]
#[inline]
const fn fadvise_page_aligned_range(byte_off: usize, row_bytes: usize) -> (usize, usize) {
    let page_off = byte_off & !4095usize;
    let end = byte_off
        .saturating_add(row_bytes)
        .saturating_add(4095)
        & !4095usize;
    (page_off, end.saturating_sub(page_off))
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn prefetch_read_t0<T>(ptr: *const T) {
    // SAFETY: `_mm_prefetch` is a non-faulting architectural cache hint.
    unsafe {
        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(ptr.cast());
    }
}

#[cfg(not(target_arch = "x86_64"))]
#[inline]
fn prefetch_read_t0<T>(_ptr: *const T) {}

impl ShardClockDir {
    fn new(num_sets: usize) -> Self {
        Self {
            num_sets,
            tags: vec![0u32; num_sets * WAYS],
            hands: vec![0u8; num_sets],
            pinned_ways: vec![0u8; num_sets],
            touched_sets: Vec::with_capacity(4096),
            pending_reads: Vec::with_capacity(4096),
        }
    }

    /// Fast uniform non-power-of-two set index via SplitMix64 mixing + Lemire 32x32->64 reduction.
    #[inline]
    fn set_index(&self, row_id: u64) -> usize {
        let mut x = row_id.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let h32 = u64::from(u32::try_from((x ^ (x >> 27)) & 0xFFFF_FFFF).unwrap_or(0));
        let idx_u64 = h32.wrapping_mul(count_u64(self.num_sets)) >> 32;
        usize::try_from(idx_u64).unwrap_or(0)
    }

    #[inline]
    fn pin_way(&mut self, set: usize, way: usize) {
        let prev = self.pinned_ways[set];
        if prev == 0 {
            self.touched_sets.push(u32::try_from(set).unwrap_or(0));
        }
        self.pinned_ways[set] = prev | (1u8 << way);
    }

    #[inline]
    fn clear_pins(&mut self) {
        for &set_u32 in &self.touched_sets {
            self.pinned_ways[usize::try_from(set_u32).unwrap_or(0)] = 0;
        }
        self.touched_sets.clear();
    }

    /// Invalidate every tag in this directory (used for fail-safe recovery if a GPU insert errors).
    fn invalidate_all(&mut self) {
        self.tags.fill(0);
        self.hands.fill(0);
        self.clear_pins();
        self.pending_reads.clear();
    }

    /// Probe/insert one batch of `row_id`s for this shard, populating the caller's staging slices.
    #[expect(
        clippy::too_many_arguments,
        reason = "plans one shard's hit/miss/bypass staging slices in a single pass without intermediate allocations"
    )]
    fn plan_batch(
        &mut self,
        hashes: &[u64],
        n_tokens: usize,
        shard_rank: usize,
        world_size: usize,
        w_bytes: &[u8],
        s_bytes: &[u8],
        w_pread: Option<(i32, usize)>,
        max_ops: usize,
        cache_slots: &mut [u32],
        out_rows: &mut [u32],
        miss_or_bypass: &mut [u32],
        raw_weights: &mut [u8],
        raw_scales: &mut [u8],
    ) -> ShardPlanCounts {
        let mut c = ShardPlanCounts::default();
        let max_rows = count_u64((w_bytes.len() / HEAD_DIM).min(s_bytes.len() / SCALE_BYTES));
        self.pending_reads.clear();

        for tok in 0..n_tokens {
            // Prefetch 543 MiB tag table + pinned_ways 2 tokens (12 shard ops) ahead to hide DRAM latency.
            if tok + 2 < n_tokens {
                let pf_base = (tok + 2) * ds41::ENGRAM_HASH_COLS;
                let mut pf_col = shard_rank;
                while pf_col < ds41::ENGRAM_HASH_COLS {
                    let pf_row = hashes[pf_base + pf_col];
                    if pf_row < max_rows && pf_row <= MAX_TAG_ROW_ID {
                        let pf_set = self.set_index(pf_row);
                        prefetch_read_t0(self.tags.as_ptr().wrapping_add(pf_set * WAYS));
                        prefetch_read_t0(self.pinned_ways.as_ptr().wrapping_add(pf_set));
                    }
                    pf_col += world_size;
                }
            }
            let tok_base = tok * ds41::ENGRAM_HASH_COLS;
            let mut col = shard_rank;
            while col < ds41::ENGRAM_HASH_COLS {
                let out_row = u32::try_from(tok_base + col).unwrap_or(u32::MAX);
                let row_id = hashes[tok_base + col];
                col += world_size;

                // Defensive out-of-bounds check -> zero bypass (matches CPU `dequant_row_fast`).
                if row_id >= max_rows || row_id > MAX_TAG_ROW_ID {
                    let b_idx = max_ops - 1 - c.n_bypass;
                    miss_or_bypass[b_idx] = out_row;
                    raw_weights[b_idx * HEAD_DIM..(b_idx + 1) * HEAD_DIM].fill(0);
                    raw_scales[b_idx * SCALE_BYTES..(b_idx + 1) * SCALE_BYTES].fill(0xFF);
                    c.n_bypass += 1;
                    c.bypasses += 1;
                    continue;
                }

                let set = self.set_index(row_id);
                let base = set * WAYS;
                let row_u32 = u32::try_from(row_id).unwrap_or(0);
                let want = row_u32 + 1;

                // 1. Probe 4 ways for hit (also catches in-batch duplicates of an earlier miss!).
                let mut hit_way: Option<usize> = None;
                for w in 0..WAYS {
                    let tag = self.tags[base + w];
                    if (tag & TAG_MASK) == want {
                        self.tags[base + w] = tag | CLOCK_BIT;
                        hit_way = Some(w);
                        break;
                    }
                }
                if let Some(w) = hit_way {
                    self.pin_way(set, w);
                    cache_slots[c.n_gather] = u32::try_from(base + w).unwrap_or(0);
                    out_rows[c.n_gather] = out_row;
                    c.n_gather += 1;
                    c.hits += 1;
                    continue;
                }

                // 2. Miss: defer raw 256 B weight + 8 B scale copy from host mmap so cold faults
                //    execute in parallel at full NVMe Queue Depth!
                let pin_mask = self.pinned_ways[set];
                if pin_mask == 0x0F {
                    // All 4 ways of this set are already referenced in this launch -> route to bypass.
                    let b_idx = max_ops - 1 - c.n_bypass;
                    miss_or_bypass[b_idx] = out_row;
                    self.pending_reads
                        .push((row_u32, u32::try_from(b_idx).unwrap_or(0)));
                    c.n_bypass += 1;
                    c.bypasses += 1;
                    continue;
                }

                // 3. CLOCK victim selection among unpinned ways (`pin_mask != 0x0F` guarantees progress).
                let mut hand = usize::from(self.hands[set]) & (WAYS - 1);
                let victim = loop {
                    if (pin_mask & (1u8 << hand)) == 0 {
                        let tag = self.tags[base + hand];
                        if tag == 0 || (tag & CLOCK_BIT) == 0 {
                            break hand;
                        }
                        self.tags[base + hand] = tag & TAG_MASK;
                    }
                    hand = (hand + 1) & (WAYS - 1);
                };
                self.hands[set] = u8::try_from((victim + 1) & (WAYS - 1)).unwrap_or(0);
                self.tags[base + victim] = want | CLOCK_BIT;
                self.pin_way(set, victim);

                let slot = u32::try_from(base + victim).unwrap_or(0);
                let m_idx = c.n_misses;
                miss_or_bypass[m_idx] = slot;
                self.pending_reads
                    .push((row_u32, u32::try_from(m_idx).unwrap_or(0)));
                c.n_misses += 1;
                c.misses += 1;

                cache_slots[c.n_gather] = slot;
                out_rows[c.n_gather] = out_row;
                c.n_gather += 1;
            }
        }

        // Execute deferred cold reads via zero-fault `pread` (5-12x faster than multi-threaded
        // `mmap` page faults by avoiding Linux `mmap_lock` & PTE contention). For decode/small
        // batches (4..=512 misses/shard), batch-submit `POSIX_FADV_WILLNEED` first so all random
        // 4 KiB NVMe reads enter the SSD queue simultaneously at full QD.
        let n_reads = self.pending_reads.len();
        if n_reads > 0 {
            #[cfg(unix)]
            if (4..=512).contains(&n_reads)
                && let Some((w_fd, w_base)) = w_pread
            {
                for &(row_u32, _) in &self.pending_reads {
                    let row_u = usize::try_from(row_u32).unwrap_or(0);
                    let Some(byte_off) = row_u
                        .checked_mul(HEAD_DIM)
                        .and_then(|off| w_base.checked_add(off))
                    else {
                        continue;
                    };
                    let (page_off, advise_len) = fadvise_page_aligned_range(byte_off, HEAD_DIM);
                    if advise_len > 0
                        && let (Ok(off_i64), Ok(len_i64)) =
                            (i64::try_from(page_off), i64::try_from(advise_len))
                    {
                        // SAFETY: `w_fd` is the open shard fd and `posix_fadvise` is advisory.
                        unsafe {
                            let _ = posix_fadvise(w_fd, off_i64, len_i64, POSIX_FADV_WILLNEED);
                        }
                    }
                }
            }
            if n_reads < 2 {
                for &(row_u32, dst_u32) in &self.pending_reads {
                    let row_u = usize::try_from(row_u32).unwrap_or(0);
                    let dst_u = usize::try_from(dst_u32).unwrap_or(0);
                    // SAFETY: `row_u < max_rows` and `dst_u < max_ops` were validated during planning.
                    unsafe {
                        read_engram_cold_row(
                            w_pread,
                            w_bytes,
                            s_bytes,
                            row_u,
                            raw_weights.as_mut_ptr().add(dst_u * HEAD_DIM),
                            raw_scales.as_mut_ptr().add(dst_u * SCALE_BYTES),
                        );
                    }
                }
            } else {
                let raw_w_addr = ptr_usize(raw_weights.as_ptr());
                let raw_s_addr = ptr_usize(raw_scales.as_ptr());
                self.pending_reads.par_iter().for_each(|&(row_u32, dst_u32)| {
                    let row_u = usize::try_from(row_u32).unwrap_or(0);
                    let dst_u = usize::try_from(dst_u32).unwrap_or(0);
                    let dst_w: *mut u8 = addr_ptr_mut(raw_w_addr);
                    let dst_s: *mut u8 = addr_ptr_mut(raw_s_addr);
                    // SAFETY: every `dst_u` in `pending_reads` is strictly unique (front
                    // `0..n_misses` and back `max_ops - n_bypass .. max_ops`, disjoint because
                    // `n_misses + n_bypass <= max_ops`), and `row_u < max_rows` was checked above.
                    unsafe {
                        read_engram_cold_row(
                            w_pread,
                            w_bytes,
                            s_bytes,
                            row_u,
                            dst_w.add(dst_u * HEAD_DIM),
                            dst_s.add(dst_u * SCALE_BYTES),
                        );
                    }
                });
            }
            self.pending_reads.clear();
        }

        self.clear_pins();
        c
    }
}

/// RAII guard restoring the calling thread's CUDA device ordinal on drop.
struct CudaDeviceGuard {
    restore_dev: i32,
}

impl Drop for CudaDeviceGuard {
    fn drop(&mut self) {
        // SAFETY: restoring rank 0's valid CUDA device ordinal.
        unsafe {
            let _ = ffi::ds_cuda_set_device(self.restore_dev);
        }
    }
}

/// Rank-0 coordinator driving all `world_size` GPUs' GDDR7 Engram cache shards.
pub struct GpuEngramCoordinator {
    rank0_device_id: i32,
    world_size: usize,
    shards: Vec<GpuEngramShardHandle>,
    targets: Vec<RankEngramDevTargets>,
    /// `[layer_idx][shard_rank]` CLOCK directories (each shard owns disjoint columns).
    dirs: [Vec<ShardClockDir>; 2],
    /// Reusable hash buffer (`[max_m * 24]`).
    hash_scratch: Vec<u64>,
    /// Shared Prometheus counters.
    pub stats: Arc<GpuEngramStats>,
}

impl std::fmt::Debug for GpuEngramCoordinator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuEngramCoordinator")
            .field("world_size", &self.world_size)
            .field("num_sets", &self.shards.first().map_or(0, |s| s.num_sets))
            .finish_non_exhaustive()
    }
}

impl GpuEngramCoordinator {
    /// Construct the coordinator from rank 0 + follower shard handles and device targets.
    ///
    /// # Errors
    /// Fails if shard/target counts disagree or any shard has mismatched `num_sets`.
    pub fn new(
        rank0_device_id: i32,
        shards: Vec<GpuEngramShardHandle>,
        targets: Vec<RankEngramDevTargets>,
        stats: Arc<GpuEngramStats>,
    ) -> Result<Self> {
        let world_size = shards.len();
        ensure!(
            world_size >= 1 && world_size <= 4 && targets.len() == world_size,
            "GpuEngramCoordinator invalid world_size={world_size} targets={}",
            targets.len()
        );
        let num_sets = shards[0].num_sets;
        let max_ops = shards[0].max_ops;
        let has_prefill0 = targets[0].prefill_dev[0][0] != 0;
        ensure!(num_sets >= 64, "GpuEngramCoordinator num_sets={num_sets} too small");
        for (r, (sh, tgt)) in shards.iter().zip(targets.iter()).enumerate() {
            ensure!(
                sh.num_sets == num_sets,
                "GpuEngramCoordinator shard {r} num_sets={} != rank0 {num_sets}",
                sh.num_sets
            );
            ensure!(
                sh.max_ops == max_ops,
                "GpuEngramCoordinator shard {r} max_ops={} != rank0 {max_ops}",
                sh.max_ops
            );
            ensure!(
                tgt.decode_dev[0] != 0 && tgt.decode_dev[1] != 0,
                "GpuEngramCoordinator rank {r} missing decode engram_emb_dev"
            );
            let has_pf = tgt.prefill_dev[0][0] != 0
                && tgt.prefill_dev[0][1] != 0
                && tgt.prefill_dev[1][0] != 0
                && tgt.prefill_dev[1][1] != 0;
            ensure!(
                has_pf == has_prefill0,
                "GpuEngramCoordinator rank {r} prefill_dev presence={has_pf} != rank0 {has_prefill0}"
            );
        }
        let total_bytes =
            count_u64(engram_gpu_bytes_for_sets(num_sets)).saturating_mul(count_u64(world_size));
        stats.capacity_bytes.store(total_bytes, Ordering::Relaxed);

        let mk_dirs = || (0..world_size).map(|_| ShardClockDir::new(num_sets)).collect();
        Ok(Self {
            rank0_device_id,
            world_size,
            shards,
            targets,
            dirs: [mk_dirs(), mk_dirs()],
            hash_scratch: Vec::with_capacity(64 * ds41::ENGRAM_HASH_COLS),
            stats,
        })
    }

    /// Synchronize every rank's `PrefillInputBank[bank_idx].done_ev` before overwriting that bank's
    /// `engram_emb_dev` via cross-GPU P2P stores.
    ///
    /// # Errors
    /// Propagates CUDA event synchronization errors.
    pub fn sync_prefill_bank_all_ranks(&self, bank_idx: usize) -> Result<()> {
        for tgt in &self.targets {
            let ev_addr = tgt.prefill_done_ev[bank_idx];
            if ev_addr != 0 {
                let ev: ffi::DsEvent = addr_ptr_mut(ev_addr);
                // SAFETY: `ev` is a live `cudaEvent_t` owned by that rank's `PrefillInputBank`.
                check_cuda(
                    unsafe { ffi::ds_cuda_event_sync(ev) },
                    "engram_gpu_sync_prefill_bank",
                )?;
            }
        }
        Ok(())
    }

    /// Populate all `world_size` GPUs' decode `scratch.engram_emb_dev[eng_idx]` for `token_ids`.
    ///
    /// # Errors
    /// Propagates CUDA launch/sync or sizing errors.
    #[expect(
        clippy::too_many_arguments,
        reason = "coordinates one decode layer's Engram lookup with optional pread fd+offset"
    )]
    pub fn populate_decode_layer(
        &mut self,
        eng_idx: usize,
        token_ids: &[u32],
        engram_histories: &[[i64; 3]],
        hasher: &EngramHasher,
        w_bytes: &[u8],
        s_bytes: &[u8],
        w_pread: Option<(i32, usize)>,
    ) -> Result<()> {
        let mut dsts = [std::ptr::null_mut::<u16>(); 4];
        for (r, tgt) in self.targets.iter().enumerate() {
            ensure!(
                tgt.decode_dev[eng_idx] != 0,
                "rank {r} missing decode engram_emb_dev[{eng_idx}]"
            );
            dsts[r] = addr_ptr_mut(tgt.decode_dev[eng_idx]);
        }
        self.populate_layer_into(
            eng_idx,
            token_ids,
            engram_histories,
            hasher,
            w_bytes,
            s_bytes,
            w_pread,
            dsts,
            EngramStreamKind::HighPriority,
        )
    }

    /// Populate all `world_size` GPUs' `input_banks[bank_idx].engram_emb_dev[eng_idx]` for prefill.
    ///
    /// # Errors
    /// Propagates CUDA launch/sync or sizing errors.
    #[expect(
        clippy::too_many_arguments,
        reason = "coordinates one prefill layer's Engram lookup with optional pread fd+offset"
    )]
    pub fn populate_prefill_layer(
        &mut self,
        bank_idx: usize,
        eng_idx: usize,
        token_ids: &[u32],
        engram_histories: &[[i64; 3]],
        hasher: &EngramHasher,
        w_bytes: &[u8],
        s_bytes: &[u8],
        w_pread: Option<(i32, usize)>,
        stream_kind: EngramStreamKind,
    ) -> Result<()> {
        let mut dsts = [std::ptr::null_mut::<u16>(); 4];
        for (r, tgt) in self.targets.iter().enumerate() {
            ensure!(
                tgt.prefill_dev[bank_idx][eng_idx] != 0,
                "rank {r} missing prefill bank {bank_idx} engram_emb_dev[{eng_idx}]"
            );
            dsts[r] = addr_ptr_mut(tgt.prefill_dev[bank_idx][eng_idx]);
        }
        self.populate_layer_into(
            eng_idx,
            token_ids,
            engram_histories,
            hasher,
            w_bytes,
            s_bytes,
            w_pread,
            dsts,
            stream_kind,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "coordinates one layer's hash, parallel shard planning, multi-GPU launch, and event sync"
    )]
    fn populate_layer_into(
        &mut self,
        eng_idx: usize,
        token_ids: &[u32],
        engram_histories: &[[i64; 3]],
        hasher: &EngramHasher,
        w_bytes: &[u8],
        s_bytes: &[u8],
        w_pread: Option<(i32, usize)>,
        dsts: [*mut u16; 4],
        stream_kind: EngramStreamKind,
    ) -> Result<()> {
        let n_tokens = token_ids.len();
        ensure!(
            engram_histories.len() == n_tokens,
            "engram histories len {} != tokens len {n_tokens}",
            engram_histories.len()
        );
        if n_tokens == 0 {
            return Ok(());
        }
        let cols_per_shard = ds41::ENGRAM_HASH_COLS.div_ceil(self.world_size);
        let need_ops = n_tokens * cols_per_shard;
        ensure!(
            need_ops <= self.shards[0].max_ops,
            "engram gpu ops {need_ops} exceeds shard max_ops {}",
            self.shards[0].max_ops
        );

        // 1. Compute all `[n_tokens, 24]` Engram row IDs.
        let total_hashes = n_tokens * ds41::ENGRAM_HASH_COLS;
        if self.hash_scratch.len() < total_hashes {
            self.hash_scratch.resize(total_hashes, 0);
        }
        let hashes = &mut self.hash_scratch[..total_hashes];
        if n_tokens < 64 {
            for (i, (&tid, hist)) in token_ids.iter().zip(engram_histories.iter()).enumerate() {
                let slot: &mut [u64; ds41::ENGRAM_HASH_COLS] = (&mut hashes
                    [i * ds41::ENGRAM_HASH_COLS..(i + 1) * ds41::ENGRAM_HASH_COLS])
                    .try_into()
                    .expect("slice is exactly ENGRAM_HASH_COLS");
                hasher.hash_single(eng_idx, hist, tid, slot);
            }
        } else {
            hashes
                .par_chunks_exact_mut(ds41::ENGRAM_HASH_COLS)
                .enumerate()
                .for_each(|(i, dst)| {
                    let slot: &mut [u64; ds41::ENGRAM_HASH_COLS] = dst
                        .try_into()
                        .expect("slice is exactly ENGRAM_HASH_COLS");
                    hasher.hash_single(eng_idx, &engram_histories[i], token_ids[i], slot);
                });
        }

        // 2. Probe/insert across all `world_size` disjoint shard directories (parallel when M >= 4).
        let hashes_ro: &[u64] = &self.hash_scratch[..total_hashes];
        let ws = self.world_size;
        let shards_ro = &self.shards;
        let plan_one = |(r, dir): (usize, &mut ShardClockDir)| -> ShardPlanCounts {
            let sh = shards_ro[r];
            #[expect(
                clippy::multiple_unsafe_ops_per_block,
                reason = "deriving five disjoint mutable views into shard r's exclusive pinned staging buffers"
            )]
            // SAFETY: each shard `r` owns its own disjoint pinned staging buffers, and rank 0's
            // previous launch on `sh.stream` has already synchronized `sh.done_ev`.
            let (cache_slots, out_rows, miss_or_bypass, raw_weights, raw_scales) = unsafe {
                (
                    std::slice::from_raw_parts_mut(addr_ptr_mut::<u32>(sh.stage_cache_slots), sh.max_ops),
                    std::slice::from_raw_parts_mut(addr_ptr_mut::<u32>(sh.stage_out_rows), sh.max_ops),
                    std::slice::from_raw_parts_mut(
                        addr_ptr_mut::<u32>(sh.stage_miss_slots_or_bypass_rows),
                        sh.max_ops,
                    ),
                    std::slice::from_raw_parts_mut(
                        addr_ptr_mut::<u8>(sh.stage_raw_weights),
                        sh.max_ops * HEAD_DIM,
                    ),
                    std::slice::from_raw_parts_mut(
                        addr_ptr_mut::<u8>(sh.stage_raw_scales),
                        sh.max_ops * SCALE_BYTES,
                    ),
                )
            };
            dir.plan_batch(
                hashes_ro,
                n_tokens,
                r,
                ws,
                w_bytes,
                s_bytes,
                w_pread,
                sh.max_ops,
                cache_slots,
                out_rows,
                miss_or_bypass,
                raw_weights,
                raw_scales,
            )
        };

        let counts: Vec<ShardPlanCounts> = if n_tokens < 4 || ws == 1 {
            self.dirs[eng_idx].iter_mut().enumerate().map(plan_one).collect()
        } else {
            self.dirs[eng_idx]
                .par_iter_mut()
                .enumerate()
                .map(plan_one)
                .collect()
        };

        // Ensure host writes to pinned staging buffers are visible before launching GPU work.
        std::sync::atomic::fence(Ordering::Release);

        // 3. Launch insert + gather_dequant + bypass concurrently on every GPU's private stream.
        //    Track every launched shard so on any partial CUDA failure we drain all launched
        //    streams AND invalidate any shard directory whose insert did not complete (HIGH-2).
        let mut launched = [false; 4];
        let mut launch_err: Option<(usize, anyhow::Error)> = None;
        let mut tot_hits = 0u64;
        let mut tot_misses = 0u64;
        let mut tot_bypasses = 0u64;
        {
            let _dev_guard = CudaDeviceGuard {
                restore_dev: self.rank0_device_id,
            };
            for (r, (sh, cnt)) in self.shards.iter().zip(counts.iter()).enumerate() {
                tot_hits += cnt.hits;
                tot_misses += cnt.misses;
                tot_bypasses += cnt.bypasses;
                if cnt.n_misses == 0 && cnt.n_gather == 0 && cnt.n_bypass == 0 {
                    continue;
                }
                let step_res: Result<()> = (|| {
                    // SAFETY: `sh.device_id` is a valid CUDA ordinal; `_dev_guard` restores rank 0.
                    check_cuda(
                        unsafe { ffi::ds_cuda_set_device(sh.device_id) },
                        "engram_gpu_set_device",
                    )?;
                    let (stream_addr, ev_addr) = sh.stream_and_event(stream_kind);
                    let stream: ffi::DsStream = addr_ptr_mut(stream_addr);
                    let cw: *mut u8 = addr_ptr_mut(sh.cache_weights[eng_idx]);
                    let cs: *mut u8 = addr_ptr_mut(sh.cache_scales[eng_idx]);
                    if cnt.n_misses > 0 {
                        launched[r] = true;
                        // SAFETY: front `[0..n_misses)` of the pinned staging buffers holds valid rows.
                        check_cuda(
                            unsafe {
                                ffi::ds_engram_cache_insert(
                                    cw,
                                    cs,
                                    addr_ptr::<u32>(sh.stage_miss_slots_or_bypass_rows),
                                    addr_ptr::<u8>(sh.stage_raw_weights),
                                    addr_ptr::<u8>(sh.stage_raw_scales),
                                    count_i32(cnt.n_misses),
                                    stream,
                                )
                            },
                            "ds_engram_cache_insert",
                        )?;
                    }
                    // Rotate destination ranks per shard (`dst0 = local rank r`, `dst1..3 = (r+1..3)%ws`)
                    // so every GPU writes a distinct P2P peer at every step -> zero 3-to-1 PCIe Gen5 incast!
                    let mut rot_dsts = [std::ptr::null_mut::<u16>(); 4];
                    for step in 0..ws {
                        rot_dsts[step] = dsts[(r + step) % ws];
                    }
                    if cnt.n_gather > 0 {
                        launched[r] = true;
                        // SAFETY: `cache_weights`/`cache_scales` live on `sh.device_id` and `rot_dsts[0..ws]`
                        // are P2P-accessible GDDR7 buffers with disjoint columns per shard `r`.
                        check_cuda(
                            unsafe {
                                ffi::ds_engram_cache_gather_dequant_bf16(
                                    cw.cast_const(),
                                    cs.cast_const(),
                                    addr_ptr::<u32>(sh.stage_cache_slots),
                                    addr_ptr::<u32>(sh.stage_out_rows),
                                    rot_dsts[0],
                                    rot_dsts[1],
                                    rot_dsts[2],
                                    rot_dsts[3],
                                    count_i32(ws),
                                    count_i32(cnt.n_gather),
                                    stream,
                                )
                            },
                            "ds_engram_cache_gather_dequant_bf16",
                        )?;
                    }
                    if cnt.n_bypass > 0 {
                        launched[r] = true;
                        let b_start = sh.max_ops - cnt.n_bypass;
                        let bw_ptr: *const u8 = addr_ptr(sh.stage_raw_weights);
                        let bs_ptr: *const u8 = addr_ptr(sh.stage_raw_scales);
                        let br_ptr: *const u32 = addr_ptr(sh.stage_miss_slots_or_bypass_rows);
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "pointer offsets into the back bypass slice and the kernel launch are one step"
                        )]
                        // SAFETY: back `[b_start..max_ops)` holds `n_bypass` contiguous overflow rows.
                        check_cuda(
                            unsafe {
                                ffi::ds_engram_bypass_dequant_bf16(
                                    bw_ptr.add(b_start * HEAD_DIM),
                                    bs_ptr.add(b_start * SCALE_BYTES),
                                    br_ptr.add(b_start),
                                    rot_dsts[0],
                                    rot_dsts[1],
                                    rot_dsts[2],
                                    rot_dsts[3],
                                    count_i32(ws),
                                    count_i32(cnt.n_bypass),
                                    stream,
                                )
                            },
                            "ds_engram_bypass_dequant_bf16",
                        )?;
                    }
                    let ev: ffi::DsEvent = addr_ptr_mut(ev_addr);
                    // SAFETY: `ev` and `stream` belong to `sh.device_id`.
                    check_cuda(
                        unsafe { ffi::ds_cuda_event_record(ev, stream) },
                        "engram_gpu_event_record",
                    )?;
                    Ok(())
                })();
                if let Err(err) = step_res {
                    launch_err = Some((r, err));
                    break;
                }
            }
        }

        if let Some((failed_r, err)) = launch_err {
            // Drain all already-launched streams so no GPU continues reading `stage_*` or writing
            // `dsts` after we return `Err`, and invalidate tags for any shard whose insert may not
            // have completed so future hits can never observe stale GDDR7 weights.
            for (k, sh) in self.shards.iter().enumerate() {
                if launched[k] {
                    let (stream_addr, _) = sh.stream_and_event(stream_kind);
                    let stream: ffi::DsStream = addr_ptr_mut(stream_addr);
                    // SAFETY: `stream` is a live non-blocking stream owned by shard `k`.
                    unsafe {
                        let _ = ffi::ds_cuda_stream_sync(stream);
                    }
                }
                if k >= failed_r {
                    self.dirs[eng_idx][k].invalidate_all();
                }
            }
            return Err(err);
        }

        // 4. Sync all `world_size` events so all local + P2P GDDR7 writes are globally visible
        //    before signalling `d_engram_ready` or launching prefill `wkv`.
        let mut sync_err: Option<anyhow::Error> = None;
        for (r, sh) in self.shards.iter().enumerate() {
            if !launched[r] {
                continue;
            }
            let (_, ev_addr) = sh.stream_and_event(stream_kind);
            let ev: ffi::DsEvent = addr_ptr_mut(ev_addr);
            // SAFETY: `ev` was just recorded above.
            if let Err(err) = check_cuda(
                unsafe { ffi::ds_cuda_event_sync(ev) },
                "engram_gpu_event_sync",
            ) {
                self.dirs[eng_idx][r].invalidate_all();
                if sync_err.is_none() {
                    sync_err = Some(err);
                }
            }
        }
        if let Some(err) = sync_err {
            return Err(err);
        }

        if tot_hits > 0 {
            self.stats.hits.fetch_add(tot_hits, Ordering::Relaxed);
        }
        if tot_misses > 0 {
            self.stats.misses.fetch_add(tot_misses, Ordering::Relaxed);
        }
        if tot_bypasses > 0 {
            self.stats.bypasses.fetch_add(tot_bypasses, Ordering::Relaxed);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shard_clock_dir_dedup_pinning_and_bypass_never_alias() {
        // Tiny 1-set (4-way) directory forces immediate 4-way set saturation + bypass on 5th row!
        let mut dir = ShardClockDir::new(1);
        let n_rows = 8usize;
        let mut w_bytes = vec![0u8; n_rows * HEAD_DIM];
        let mut s_bytes = vec![0u8; n_rows * SCALE_BYTES];
        for r in 0..n_rows {
            w_bytes[r * HEAD_DIM..(r + 1) * HEAD_DIM].fill(u8::try_from(r + 1).expect("row fits u8"));
            s_bytes[r * SCALE_BYTES..(r + 1) * SCALE_BYTES]
                .fill(u8::try_from(120 + r).expect("scale fits u8"));
        }
        let mut hashes = vec![0u64; 2 * ds41::ENGRAM_HASH_COLS];
        let shard0_cols = [0usize, 4, 8, 12, 16, 20];
        let seq_rows = [0u64, 1, 0, 2, 3, 4, 5, 2, 6, 1, 7, 0];
        for (idx, &row) in seq_rows.iter().enumerate() {
            let tok = idx / 6;
            let col = shard0_cols[idx % 6];
            hashes[tok * ds41::ENGRAM_HASH_COLS + col] = row;
        }

        let max_ops = 12usize;
        let mut cache_slots = vec![0u32; max_ops];
        let mut out_rows = vec![0u32; max_ops];
        let mut miss_or_bypass = vec![0u32; max_ops];
        let mut raw_w = vec![0u8; max_ops * HEAD_DIM];
        let mut raw_s = vec![0u8; max_ops * SCALE_BYTES];

        let c = dir.plan_batch(
            &hashes,
            2,
            0,
            4,
            &w_bytes,
            &s_bytes,
            None,
            max_ops,
            &mut cache_slots,
            &mut out_rows,
            &mut miss_or_bypass,
            &mut raw_w,
            &mut raw_s,
        );

        assert_eq!(c.n_misses, 4, "first 4 distinct rows must fill the 4 ways");
        assert_eq!(c.hits, 4, "in-batch duplicates must hit newly installed slots");
        assert_eq!(c.n_gather, 8, "all 8 cached+dedup rows must be gathered");
        assert_eq!(c.n_bypass, 4, "overflow rows when all 4 ways are pinned must bypass");

        let mut gpu_w = vec![0u8; 4 * HEAD_DIM];
        for i in 0..c.n_misses {
            let slot = usize::try_from(miss_or_bypass[i]).expect("slot fits usize");
            gpu_w[slot * HEAD_DIM..(slot + 1) * HEAD_DIM]
                .copy_from_slice(&raw_w[i * HEAD_DIM..(i + 1) * HEAD_DIM]);
        }
        let mut out_check = vec![0u8; 2 * ds41::ENGRAM_HASH_COLS];
        for i in 0..c.n_gather {
            let slot = usize::try_from(cache_slots[i]).expect("slot fits usize");
            let out_r = usize::try_from(out_rows[i]).expect("out_r fits usize");
            out_check[out_r] = gpu_w[slot * HEAD_DIM];
        }
        let b_start = max_ops - c.n_bypass;
        for i in 0..c.n_bypass {
            let out_r = usize::try_from(miss_or_bypass[b_start + i]).expect("out_r fits usize");
            out_check[out_r] = raw_w[(b_start + i) * HEAD_DIM];
        }
        for (idx, &row) in seq_rows.iter().enumerate() {
            let tok = idx / 6;
            let col = shard0_cols[idx % 6];
            let expected = u8::try_from(row + 1).expect("row fits u8");
            assert_eq!(
                out_check[tok * ds41::ENGRAM_HASH_COLS + col],
                expected,
                "row mismatch at seq idx {idx}"
            );
        }
        assert_eq!(dir.pinned_ways[0], 0, "pins must be cleared after plan_batch");
        assert!(dir.touched_sets.is_empty(), "touched_sets must be emptied after plan_batch");
    }

    #[test]
    fn lemire_set_index_in_bounds_and_non_pow2() {
        let num_sets = 4_067_203usize;
        let dir = ShardClockDir::new(num_sets);
        for r in [0u64, 1, 42, 16_000_000, 384_016_681] {
            assert!(dir.set_index(r) < num_sets, "set index for row {r} must be < num_sets");
        }
    }

    #[test]
    fn gpu_engram_dequant_bit_exact_all_65536_pairs() {
        let mut dev_count = 0i32;
        // SAFETY: stack out-pointer for CUDA device count query.
        let rc = unsafe { ffi::ds_cuda_get_device_count(&raw mut dev_count) };
        if rc != 0 || dev_count <= 0 {
            return;
        }
        // SAFETY: device 0 exists as verified by `dev_count > 0`.
        check_cuda(unsafe { ffi::ds_cuda_set_device(0) }, "set_device").expect("set_device 0");

        let n_rows = 256usize;
        let mut w_table = vec![0u8; n_rows * HEAD_DIM];
        let mut s_table = vec![0u8; n_rows * SCALE_BYTES];
        for s in 0..n_rows {
            for w in 0..HEAD_DIM {
                w_table[s * HEAD_DIM + w] = u8::try_from(w).expect("w fits u8");
            }
            for blk in 0..SCALE_BYTES {
                s_table[s * SCALE_BYTES + blk] = u8::try_from(s).expect("s fits u8");
            }
        }

        let stream = CudaStream::new().expect("stream");
        let mut cache_w = DeviceBuf::<u8>::alloc(n_rows * HEAD_DIM).expect("cache_w");
        let mut cache_s = DeviceBuf::<u8>::alloc(n_rows * SCALE_BYTES).expect("cache_s");
        let mut out_dev = DeviceBuf::<u16>::alloc(n_rows * HEAD_DIM).expect("out_dev");
        let mut out_bypass_dev = DeviceBuf::<u16>::alloc(n_rows * HEAD_DIM).expect("out_bypass_dev");

        let mut miss_slots = UvaPinnedBuf::<u32>::alloc(n_rows).expect("miss_slots");
        let mut out_rows = UvaPinnedBuf::<u32>::alloc(n_rows).expect("out_rows");
        let mut miss_w = UvaPinnedBuf::<u8>::alloc(n_rows * HEAD_DIM).expect("miss_w");
        let mut miss_s = UvaPinnedBuf::<u8>::alloc(n_rows * SCALE_BYTES).expect("miss_s");
        for i in 0..n_rows {
            let i_u32 = u32::try_from(i).expect("i fits u32");
            miss_slots.as_mut_slice()[i] = i_u32;
            out_rows.as_mut_slice()[i] = i_u32;
        }
        miss_w.as_mut_slice().copy_from_slice(&w_table);
        miss_s.as_mut_slice().copy_from_slice(&s_table);

        // SAFETY: all buffers are live and sized for `n_rows` on device 0.
        check_cuda(
            unsafe {
                ffi::ds_engram_cache_insert(
                    cache_w.as_mut_ptr(),
                    cache_s.as_mut_ptr(),
                    miss_slots.as_ptr(),
                    miss_w.as_ptr(),
                    miss_s.as_ptr(),
                    count_i32(n_rows),
                    stream.raw(),
                )
            },
            "insert",
        )
        .expect("insert");
        // SAFETY: `cache_w`/`cache_s` hold all `n_rows` inserted above on the same stream.
        check_cuda(
            unsafe {
                ffi::ds_engram_cache_gather_dequant_bf16(
                    cache_w.as_ptr(),
                    cache_s.as_ptr(),
                    miss_slots.as_ptr(),
                    out_rows.as_ptr(),
                    out_dev.as_mut_ptr(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    1,
                    count_i32(n_rows),
                    stream.raw(),
                )
            },
            "gather",
        )
        .expect("gather");
        // SAFETY: `miss_w`/`miss_s` hold all `n_rows` raw rows on the same stream.
        check_cuda(
            unsafe {
                ffi::ds_engram_bypass_dequant_bf16(
                    miss_w.as_ptr(),
                    miss_s.as_ptr(),
                    out_rows.as_ptr(),
                    out_bypass_dev.as_mut_ptr(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    1,
                    count_i32(n_rows),
                    stream.raw(),
                )
            },
            "bypass",
        )
        .expect("bypass");
        stream.sync().expect("sync");

        let mut got_gather = vec![0u16; n_rows * HEAD_DIM];
        let mut got_bypass = vec![0u16; n_rows * HEAD_DIM];
        out_dev.copy_to_host(&mut got_gather, &stream).expect("d2h gather");
        out_bypass_dev
            .copy_to_host(&mut got_bypass, &stream)
            .expect("d2h bypass");
        stream.sync().expect("d2h sync");

        let f32_lut = ds_engram::fp8_e4m3_to_f32_lut();
        let mut mismatches = 0usize;
        let mut first_diff = String::new();
        for s in 0..256usize {
            let scale = ds_engram::ue8m0_to_f32(u8::try_from(s).expect("s fits u8"));
            for w in 0..256usize {
                let expected = half::bf16::from_f32(f32_lut[w] * scale).to_bits();
                let g = got_gather[s * HEAD_DIM + w];
                let b = got_bypass[s * HEAD_DIM + w];
                if g != expected || b != expected {
                    if mismatches == 0 {
                        first_diff = format!(
                            "first mismatch s={s:#04x} w={w:#04x}: expected={expected:#06x} gather={g:#06x} bypass={b:#06x}"
                        );
                    }
                    mismatches += 1;
                }
            }
        }
        assert_eq!(
            mismatches, 0,
            "GPU Engram dequant had {mismatches} bit mismatches out of 65,536 pairs ({first_diff})"
        );
    }

    #[test]
    fn shard_handle_stream_and_event_selection() {
        let h = GpuEngramShardHandle {
            device_id: 0,
            num_sets: 64,
            max_ops: 64,
            cache_weights: [0, 0],
            cache_scales: [0, 0],
            stream: 0x1000,
            prefill_stream: 0x2000,
            done_ev: 0x3000,
            prefill_done_ev: 0x4000,
            stage_cache_slots: 0,
            stage_out_rows: 0,
            stage_miss_slots_or_bypass_rows: 0,
            stage_raw_weights: 0,
            stage_raw_scales: 0,
        };
        assert_eq!(
            h.stream_and_event(EngramStreamKind::HighPriority),
            (0x1000, 0x3000),
            "HighPriority must select primary stream and done_ev"
        );
        assert_eq!(
            h.stream_and_event(EngramStreamKind::PrefillBackground),
            (0x2000, 0x4000),
            "PrefillBackground must select prefill_stream and prefill_done_ev"
        );
    }

    #[test]
    fn fadvise_page_aligned_range_covers_straddling_rows() {
        // Aligned row at start of page 0 -> single 4 KiB page.
        assert_eq!(
            fadvise_page_aligned_range(0, HEAD_DIM),
            (0, 4096),
            "row at offset 0 fits in one 4 KiB page"
        );
        // Row ending exactly at byte 4096 (3840..4096) -> still single 4 KiB page.
        assert_eq!(
            fadvise_page_aligned_range(4096 - HEAD_DIM, HEAD_DIM),
            (0, 4096),
            "row ending on page boundary fits in one 4 KiB page"
        );
        // Row starting at 3841 (straddles 1 byte into page 1) -> must span 8 KiB (both pages).
        assert_eq!(
            fadvise_page_aligned_range(4096 - HEAD_DIM + 1, HEAD_DIM),
            (0, 8192),
            "row straddling by 1 byte must advise both pages"
        );
        // Unaligned safetensors header base + row near end of page 10 -> spans pages 10 and 11.
        let base = 10 * 4096 + 4000;
        assert_eq!(
            fadvise_page_aligned_range(base, HEAD_DIM),
            (10 * 4096, 8192),
            "straddling row on arbitrary page must cover both pages"
        );
        // Row starting exactly at next page boundary -> single 4 KiB page.
        assert_eq!(
            fadvise_page_aligned_range(11 * 4096, HEAD_DIM),
            (11 * 4096, 4096),
            "row at next page boundary fits in one 4 KiB page"
        );
    }
}
