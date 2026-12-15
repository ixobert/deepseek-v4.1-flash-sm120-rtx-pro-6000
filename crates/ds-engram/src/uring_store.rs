//! MFlashKV-inspired batched async `io_uring` (`O_DIRECT`) + pinned scales + RAM Zipf hot-row
//! cache for DeepSeek-V4.1's 189 GiB read-only Engram tables (`layers.{1,14}.engram.embed.*`).
//!
//! - Pins all `5.72 GiB` of `F8_E8M0` scales in host RAM (eliminating 50% of NVMe faults).
//! - Maintains a bounded 4-way set-associative CLOCK hot-row cache (`DS_ENGRAM_CACHE_GIB`, default
//!   `16` GiB total = `8 GiB`/layer = `33.55M` rows/layer, demand-paged on first touch).
//! - Issues all cold misses in a single pipelined `QD = 256` `io_uring` `O_DIRECT` submission with
//!   4 KiB page deduplication and straddle-safe `4 KiB`/`8 KiB` reads (zero OS page-cache thrash,
//!   zero `mmap_lock` contention, 100% bit-exact to `mmap`).

#[cfg(not(target_os = "linux"))]
use anyhow::Result;
#[cfg(not(target_os = "linux"))]
use ds_weights::SafetensorsStore;
#[cfg(not(target_os = "linux"))]
use half::bf16;

#[cfg(target_os = "linux")]
mod linux_impl {
    use std::alloc::{Layout, alloc_zeroed, dealloc};
    use std::collections::HashMap;
    use std::fs::{File, OpenOptions};
    use std::os::unix::fs::OpenOptionsExt;
    use std::os::unix::io::AsRawFd;
    use std::path::Path;
    use std::sync::atomic::{AtomicU64, Ordering};

    use anyhow::{Context, Result, bail};
    use ds_config::ds41;
    use ds_weights::SafetensorsStore;
    use half::bf16;
    use io_uring::{IoUring, opcode, types};
    use parking_lot::Mutex;
    use rayon::prelude::*;

    use crate::dequant_block32;

    const HEAD_DIM: usize = ds41::ENGRAM_HEAD_DIM; // 256 bytes/row
    const BLOCKS_PER_ROW: usize = HEAD_DIM / ds41::FP8_BLOCK_SIZE; // 8 scale bytes/row
    const PAGE_SIZE: usize = 4096;
    const SLOT_BYTES: usize = 8192; // Handles both single-page (4 KiB) and straddling (8 KiB) rows
    const RING_DEPTH: usize = 256;
    const WAYS: usize = 4;
    const CLOCK_BIT: u64 = 1u64 << 63;
    const TAG_MASK: u64 = !CLOCK_BIT;
    const NONE_IDX: u32 = u32::MAX;

    /// 4 KiB page-aligned DMA buffer (`RING_DEPTH * SLOT_BYTES = 2 MiB`) for `O_DIRECT` `io_uring`.
    struct AlignedDmaBuf {
        ptr: *mut u8,
        layout: Layout,
    }

    // SAFETY: `AlignedDmaBuf` owns an exclusively allocated heap slab accessed only under the
    // owning `UringLayerEngine`'s `Mutex`.
    unsafe impl Send for AlignedDmaBuf {}

    impl AlignedDmaBuf {
        fn new(n_slots: usize) -> Result<Self> {
            let total = n_slots
                .checked_mul(SLOT_BYTES)
                .context("DMA buffer size overflow")?;
            let layout = Layout::from_size_align(total, PAGE_SIZE)
                .context("invalid 4 KiB DMA buffer layout")?;
            // SAFETY: `total > 0` and alignment is 4096 (power of two).
            let ptr = unsafe { alloc_zeroed(layout) };
            if ptr.is_null() {
                bail!("failed to allocate {total}-byte 4 KiB-aligned DMA buffer");
            }
            Ok(Self { ptr, layout })
        }

        #[inline]
        fn slot_mut_ptr(&mut self, slot: usize) -> *mut u8 {
            // SAFETY: caller ensures `slot < RING_DEPTH`.
            unsafe { self.ptr.add(slot * SLOT_BYTES) }
        }

        #[inline]
        fn slot_slice(&self, slot: usize) -> &[u8] {
            // SAFETY: caller ensures `slot < RING_DEPTH` and no mutable borrow aliases it.
            unsafe { std::slice::from_raw_parts(self.ptr.add(slot * SLOT_BYTES), SLOT_BYTES) }
        }
    }

    impl Drop for AlignedDmaBuf {
        fn drop(&mut self) {
            // SAFETY: `self.ptr` was allocated with `self.layout` in `AlignedDmaBuf::new`.
            unsafe {
                dealloc(self.ptr, self.layout);
            }
        }
    }

    /// 4-way set-associative CLOCK hot-row cache storing raw 256-byte `F8_E4M3` Engram rows.
    struct HotRowCache {
        set_mask: usize,
        tags: Vec<u64>,
        hands: Vec<u8>,
        data: Vec<u8>,
    }

    impl HotRowCache {
        fn new(bytes_budget: usize) -> Self {
            let set_bytes = WAYS * HEAD_DIM; // 1024 B/set
            let raw_sets = bytes_budget / set_bytes;
            if raw_sets < 64 {
                return Self {
                    set_mask: 0,
                    tags: Vec::new(),
                    hands: Vec::new(),
                    data: Vec::new(),
                };
            }
            let num_sets = raw_sets.next_power_of_two() >> usize::from(!raw_sets.is_power_of_two());
            let total_slots = num_sets * WAYS;
            Self {
                set_mask: num_sets - 1,
                tags: vec![0u64; total_slots],
                hands: vec![0u8; num_sets],
                data: vec![0u8; total_slots * HEAD_DIM],
            }
        }

        #[inline]
        const fn enabled(&self) -> bool {
            !self.tags.is_empty()
        }

        #[inline]
        fn set_index(&self, row_id: u64) -> usize {
            // SplitMix64 finalizer bit-mix for uniform distribution across prime-hashed row IDs.
            let mut x = row_id.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            usize::try_from((x ^ (x >> 27)) & u64::try_from(self.set_mask).unwrap_or(0)).unwrap_or(0)
        }

        #[inline]
        fn probe(&mut self, row_id: u64) -> Option<&[u8]> {
            if !self.enabled() {
                return None;
            }
            let set = self.set_index(row_id);
            let want = row_id.wrapping_add(1);
            let base = set * WAYS;
            for w in 0..WAYS {
                let tag = self.tags[base + w];
                if (tag & TAG_MASK) == want {
                    self.tags[base + w] = tag | CLOCK_BIT;
                    let off = (base + w) * HEAD_DIM;
                    return Some(&self.data[off..off + HEAD_DIM]);
                }
            }
            None
        }

        #[inline]
        fn insert(&mut self, row_id: u64, row_data: &[u8]) {
            if !self.enabled() {
                return;
            }
            let set = self.set_index(row_id);
            let want = row_id.wrapping_add(1);
            let base = set * WAYS;
            // Avoid duplicate insertion if the same row appeared twice in one miss batch.
            for w in 0..WAYS {
                let tag = self.tags[base + w];
                if (tag & TAG_MASK) == want {
                    self.tags[base + w] = tag | CLOCK_BIT;
                    return;
                }
                if tag == 0 {
                    self.tags[base + w] = want | CLOCK_BIT;
                    let off = (base + w) * HEAD_DIM;
                    self.data[off..off + HEAD_DIM].copy_from_slice(row_data);
                    return;
                }
            }
            // 4-way CLOCK second-chance eviction.
            let mut h = usize::from(self.hands[set]) & (WAYS - 1);
            loop {
                let tag = self.tags[base + h];
                if (tag & CLOCK_BIT) == 0 {
                    self.tags[base + h] = want | CLOCK_BIT;
                    let off = (base + h) * HEAD_DIM;
                    self.data[off..off + HEAD_DIM].copy_from_slice(row_data);
                    self.hands[set] = u8::try_from((h + 1) & (WAYS - 1)).unwrap_or(0);
                    return;
                }
                self.tags[base + h] = tag & TAG_MASK;
                h = (h + 1) & (WAYS - 1);
            }
        }
    }

    #[derive(Clone, Copy)]
    struct BlockReq {
        aligned_off: usize,
        read_len: u32,
        head_consumer: u32,
    }

    #[derive(Clone, Copy)]
    struct MissConsumer {
        out_idx: u32,
        row_u64: u64,
        intra: u16,
        next: u32,
    }

    struct UringLayerEngine {
        direct_file: File,
        ring: IoUring,
        dma: AlignedDmaBuf,
        weight_file_offset: usize,
        num_rows: usize,
        cache: HotRowCache,
        // Reusable scratch buffers (zero heap allocations on steady-state decode!).
        block_map: HashMap<usize, u32>,
        blocks: Vec<BlockReq>,
        consumers: Vec<MissConsumer>,
    }

    // SAFETY: `IoUring` and `AlignedDmaBuf` are only accessed while holding the enclosing `Mutex`.
    unsafe impl Send for UringLayerEngine {}

    #[inline(always)]
    fn dequant_row_from_slices(
        w_row: &[u8],
        s_row: &[u8],
        dst: &mut [bf16],
        f32_lut: &[f32; 256],
        bf16_lut: &[u16; 256],
    ) {
        for (blk, &s_blk) in s_row.iter().enumerate() {
            let base = blk * ds41::FP8_BLOCK_SIZE;
            dequant_block32(
                &w_row[base..base + ds41::FP8_BLOCK_SIZE],
                s_blk,
                &mut dst[base..base + ds41::FP8_BLOCK_SIZE],
                f32_lut,
                bf16_lut,
            );
        }
    }

    /// Sequentially read a scale tensor (`~2.86 GiB`) into host RAM in parallel 16 MiB chunks,
    /// then advise Linux to drop the file's scale range from OS page cache to avoid double-buffering.
    fn load_pinned_scales(path: &Path, file_offset: usize, byte_len: usize) -> Result<Vec<u8>> {
        let file = File::open(path)
            .with_context(|| format!("open Engram scale shard {}", path.display()))?;
        let raw_fd = file.as_raw_fd();
        let mut buf = vec![0u8; byte_len];
        const CHUNK: usize = 16 * 1024 * 1024;
        let read_res: Result<()> = buf
            .par_chunks_mut(CHUNK)
            .enumerate()
            .try_for_each(|(idx, dst)| {
                let mut done = 0usize;
                let base_off = file_offset + idx * CHUNK;
                while done < dst.len() {
                    let off_i64 = i64::try_from(base_off + done)
                        .context("scale read offset exceeds i64")?;
                    // SAFETY: `raw_fd` stays open across the Rayon scope, and `dst[done..]` is
                    // an exclusively borrowed writable slice.
                    let n = unsafe {
                        libc::pread(
                            raw_fd,
                            dst[done..].as_mut_ptr().cast::<libc::c_void>(),
                            dst.len() - done,
                            off_i64,
                        )
                    };
                    if n <= 0 {
                        bail!(
                            "pread failed loading Engram scales from {} at offset {}",
                            path.display(),
                            base_off + done
                        );
                    }
                    done += n.cast_unsigned();
                }
                Ok(())
            });
        read_res?;
        // Release duplicate OS page cache for the scale range (now pinned in `buf`).
        let off_i64 = i64::try_from(file_offset).unwrap_or(0);
        let len_i64 = i64::try_from(byte_len).unwrap_or(0);
        // SAFETY: advisory kernel hint on live `raw_fd`.
        unsafe {
            libc::posix_fadvise(raw_fd, off_i64, len_i64, libc::POSIX_FADV_DONTNEED);
        }
        Ok(buf)
    }

    /// MFlashKV-inspired batched async `io_uring` (`O_DIRECT`) + pinned scales + RAM hot-row cache.
    pub struct EngramUringStore {
        scales: [Vec<u8>; 2],
        engines: [Mutex<UringLayerEngine>; 2],
        cache_gib: usize,
        hits: [AtomicU64; 2],
        misses: [AtomicU64; 2],
        blocks_read: [AtomicU64; 2],
    }

    impl std::fmt::Debug for EngramUringStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("EngramUringStore")
                .field("cache_gib", &self.cache_gib)
                .field("scale_bytes", &[self.scales[0].len(), self.scales[1].len()])
                .field(
                    "hits",
                    &[
                        self.hits[0].load(Ordering::Relaxed),
                        self.hits[1].load(Ordering::Relaxed),
                    ],
                )
                .field(
                    "misses",
                    &[
                        self.misses[0].load(Ordering::Relaxed),
                        self.misses[1].load(Ordering::Relaxed),
                    ],
                )
                .finish_non_exhaustive()
        }
    }

    impl EngramUringStore {
        /// Open both Engram weight shards with `O_DIRECT` + `io_uring` (QD=256), pin both
        /// `F8_E8M0` scale tables (`5.72 GiB`) in host RAM, and allocate the bounded CLOCK cache.
        pub fn open(store: &SafetensorsStore, cache_gib: usize) -> Result<Self> {
            let t0 = std::time::Instant::now();
            let w_names = [
                "layers.1.engram.embed.weight",
                "layers.14.engram.embed.weight",
            ];
            let s_names = [
                "layers.1.engram.embed.scale",
                "layers.14.engram.embed.scale",
            ];

            // Verify io_uring + O_DIRECT upfront BEFORE allocating 5.72 GiB scales!
            let mut engines_vec = Vec::with_capacity(2);
            let per_layer_cache_bytes = (cache_gib * 1024 * 1024 * 1024) / 2;
            for &w_name in &w_names {
                let (w_path, w_off, w_len) = store.tensor_disk_location(w_name)?;
                let direct_file = OpenOptions::new()
                    .read(true)
                    .custom_flags(libc::O_DIRECT)
                    .open(w_path)
                    .with_context(|| format!("open O_DIRECT {}", w_path.display()))?;
                let ring = IoUring::new(u32::try_from(RING_DEPTH).expect("RING_DEPTH fits u32"))
                    .context("io_uring_setup failed (hint: pass --security-opt seccomp=unconfined in Docker)")?;
                let dma = AlignedDmaBuf::new(RING_DEPTH)?;
                engines_vec.push(Mutex::new(UringLayerEngine {
                    direct_file,
                    ring,
                    dma,
                    weight_file_offset: w_off,
                    num_rows: w_len / HEAD_DIM,
                    cache: HotRowCache::new(per_layer_cache_bytes),
                    block_map: HashMap::with_capacity(1024),
                    blocks: Vec::with_capacity(1024),
                    consumers: Vec::with_capacity(2048),
                }));
            }

            let (s0_path, s0_off, s0_len) = store.tensor_disk_location(s_names[0])?;
            let (s1_path, s1_off, s1_len) = store.tensor_disk_location(s_names[1])?;
            let (sc0, sc1) = rayon::join(
                || load_pinned_scales(s0_path, s0_off, s0_len),
                || load_pinned_scales(s1_path, s1_off, s1_len),
            );
            let scales = [sc0?, sc1?];
            let mut it = engines_vec.into_iter();
            let engines = [
                it.next().expect("layer 0 engine"),
                it.next().expect("layer 1 engine"),
            ];

            tracing::info!(
                scales_gib = format_args!("{:.2}", (s0_len + s1_len) as f64 / (1024.0 * 1024.0 * 1024.0)),
                cache_gib,
                ring_qd = RING_DEPTH,
                load_ms = format_args!("{:.0}", t0.elapsed().as_secs_f64() * 1000.0),
                "Engram io_uring O_DIRECT + pinned scales + CLOCK hot-row cache initialized"
            );

            Ok(Self {
                scales,
                engines,
                cache_gib,
                hits: [AtomicU64::new(0), AtomicU64::new(0)],
                misses: [AtomicU64::new(0), AtomicU64::new(0)],
                blocks_read: [AtomicU64::new(0), AtomicU64::new(0)],
            })
        }

        /// Snapshot `(hits, misses, blocks_read)` telemetry for `layer_idx` (`0` or `1`).
        pub fn stats(&self, layer_idx: usize) -> (u64, u64, u64) {
            (
                self.hits[layer_idx].load(Ordering::Relaxed),
                self.misses[layer_idx].load(Ordering::Relaxed),
                self.blocks_read[layer_idx].load(Ordering::Relaxed),
            )
        }

        /// Gather and bit-exact AVX-512BW dequantize `hashes` for `layer_idx` into `out_bf16`.
        pub fn gather_dequant_rows(
            &self,
            layer_idx: usize,
            hashes: &[u64],
            out_bf16: &mut [bf16],
            f32_lut: &[f32; 256],
            bf16_lut: &[u16; 256],
        ) -> Result<()> {
            let scale_bytes = &self.scales[layer_idx];
            let mut eng = self.engines[layer_idx].lock();
            let num_rows = eng.num_rows;
            let weight_off = eng.weight_file_offset;

            eng.block_map.clear();
            eng.blocks.clear();
            eng.consumers.clear();

            let mut local_hits = 0u64;
            let mut local_misses = 0u64;

            // Phase 1: Probe CLOCK hot-row cache; dequantize hits immediately, group misses by 4 KiB page.
            for (idx, &row_u64) in hashes.iter().enumerate() {
                let dst = &mut out_bf16[idx * HEAD_DIM..(idx + 1) * HEAD_DIM];
                let Ok(row) = usize::try_from(row_u64) else {
                    dst.fill(bf16::ZERO);
                    continue;
                };
                if row >= num_rows {
                    dst.fill(bf16::ZERO);
                    continue;
                }
                let s_off = row * BLOCKS_PER_ROW;
                let s_row = &scale_bytes[s_off..s_off + BLOCKS_PER_ROW];
                if let Some(w_row) = eng.cache.probe(row_u64) {
                    dequant_row_from_slices(w_row, s_row, dst, f32_lut, bf16_lut);
                    local_hits += 1;
                } else {
                    local_misses += 1;
                    let byte_off = weight_off + row * HEAD_DIM;
                    let aligned_off = byte_off & !(PAGE_SIZE - 1);
                    let intra = byte_off - aligned_off;
                    let need_len: u32 = if intra + HEAD_DIM <= PAGE_SIZE {
                        u32::try_from(PAGE_SIZE).expect("PAGE_SIZE fits u32")
                    } else {
                        u32::try_from(SLOT_BYTES).expect("SLOT_BYTES fits u32")
                    };
                    let cons_idx = u32::try_from(eng.consumers.len()).expect("consumer idx fits u32");
                    let out_idx = u32::try_from(idx).expect("out_idx fits u32");
                    let intra_u16 = u16::try_from(intra).expect("intra < 4096 fits u16");

                    if let Some(&blk_idx) = eng.block_map.get(&aligned_off) {
                        let b = &mut eng.blocks[usize::try_from(blk_idx).expect("blk fits usize")];
                        if need_len > b.read_len {
                            b.read_len = need_len;
                        }
                        let prev_head = b.head_consumer;
                        b.head_consumer = cons_idx;
                        eng.consumers.push(MissConsumer {
                            out_idx,
                            row_u64,
                            intra: intra_u16,
                            next: prev_head,
                        });
                    } else {
                        let blk_idx = u32::try_from(eng.blocks.len()).expect("blk_idx fits u32");
                        eng.block_map.insert(aligned_off, blk_idx);
                        eng.blocks.push(BlockReq {
                            aligned_off,
                            read_len: need_len,
                            head_consumer: cons_idx,
                        });
                        eng.consumers.push(MissConsumer {
                            out_idx,
                            row_u64,
                            intra: intra_u16,
                            next: NONE_IDX,
                        });
                    }
                }
            }

            self.hits[layer_idx].fetch_add(local_hits, Ordering::Relaxed);
            self.misses[layer_idx].fetch_add(local_misses, Ordering::Relaxed);

            let total_blocks = eng.blocks.len();
            if total_blocks == 0 {
                return Ok(());
            }
            self.blocks_read[layer_idx].fetch_add(
                u64::try_from(total_blocks).unwrap_or(0),
                Ordering::Relaxed,
            );

            // Phase 2: Sustained QD=256 pipelined `io_uring` `O_DIRECT` reads + inline cache fill & dequant!
            let raw_fd = eng.direct_file.as_raw_fd();
            let mut free_slots = [0u16; RING_DEPTH];
            for (i, slot) in free_slots.iter_mut().enumerate() {
                *slot = u16::try_from(i).expect("slot fits u16");
            }
            let mut free_top = RING_DEPTH;
            let mut next_blk = 0usize;
            let mut in_flight = 0usize;

            // Split borrows across `eng` fields cleanly.
            let UringLayerEngine {
                ref mut ring,
                ref mut dma,
                ref mut cache,
                ref blocks,
                ref consumers,
                ..
            } = *eng;

            while next_blk < total_blocks || in_flight > 0 {
                // Refill SQ up to QD=256
                {
                    let mut sq = ring.submission();
                    while next_blk < total_blocks && free_top > 0 && !sq.is_full() {
                        free_top -= 1;
                        let slot = usize::from(free_slots[free_top]);
                        let blk = blocks[next_blk];
                        let buf_ptr = dma.slot_mut_ptr(slot);
                        let ud = (u64::try_from(slot).unwrap_or(0) << 32)
                            | u64::try_from(next_blk).unwrap_or(0);
                        let entry = opcode::Read::new(types::Fd(raw_fd), buf_ptr, blk.read_len)
                            .offset(u64::try_from(blk.aligned_off).expect("aligned_off fits u64"))
                            .build()
                            .user_data(ud);
                        // SAFETY: `buf_ptr` points to a 4 KiB-aligned `SLOT_BYTES` region owned by
                        // `dma` that remains live and unaliased until this `slot` is reaped from CQ.
                        unsafe {
                            sq.push(&entry).context("io_uring SQ push failed")?;
                        }
                        next_blk += 1;
                        in_flight += 1;
                    }
                }

                // Wait for completions: reap eagerly (`1`) on the tail so CPU dequant overlaps slow
                // tail NVMe reads; batch (`16`) during large prefill to minimize syscalls.
                let want_wait = if next_blk < total_blocks {
                    in_flight.min(16)
                } else {
                    1
                };
                ring.submit_and_wait(want_wait)
                    .context("io_uring submit_and_wait failed")?;

                let mut cq = ring.completion();
                for cqe in &mut cq {
                    let res = cqe.result();
                    let ud = cqe.user_data();
                    let slot = usize::try_from(ud >> 32).expect("slot fits usize");
                    let blk_idx = usize::try_from(ud & 0xFFFF_FFFF).expect("blk_idx fits usize");
                    if res < 0 {
                        bail!(
                            "io_uring O_DIRECT read failed at offset {} (errno={})",
                            blocks[blk_idx].aligned_off,
                            -res
                        );
                    }
                    let n_read = res.cast_unsigned();
                    let slot_data = dma.slot_slice(slot);

                    let mut c_idx = blocks[blk_idx].head_consumer;
                    while c_idx != NONE_IDX {
                        let cons = consumers[usize::try_from(c_idx).expect("c_idx fits usize")];
                        let intra = usize::from(cons.intra);
                        if intra + HEAD_DIM > usize::try_from(n_read).unwrap_or(0) {
                            bail!(
                                "io_uring short read at offset {}: got {n_read} B, need {} B",
                                blocks[blk_idx].aligned_off,
                                intra + HEAD_DIM
                            );
                        }
                        let w_row = &slot_data[intra..intra + HEAD_DIM];
                        cache.insert(cons.row_u64, w_row);
                        let row_usize = usize::try_from(cons.row_u64).expect("row fits usize");
                        let s_off = row_usize * BLOCKS_PER_ROW;
                        let s_row = &scale_bytes[s_off..s_off + BLOCKS_PER_ROW];
                        let out_i = usize::try_from(cons.out_idx).expect("out_idx fits usize");
                        let dst = &mut out_bf16[out_i * HEAD_DIM..(out_i + 1) * HEAD_DIM];
                        dequant_row_from_slices(w_row, s_row, dst, f32_lut, bf16_lut);
                        c_idx = cons.next;
                    }

                    free_slots[free_top] = u16::try_from(slot).expect("slot fits u16");
                    free_top += 1;
                    in_flight -= 1;
                }
            }

            Ok(())
        }
    }
}

#[cfg(target_os = "linux")]
pub use linux_impl::EngramUringStore;

#[cfg(not(target_os = "linux"))]
/// Non-Linux stub for [`EngramUringStore`] (`io_uring` is Linux-only).
pub struct EngramUringStore;

#[cfg(not(target_os = "linux"))]
impl Debug for EngramUringStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("EngramUringStore(unsupported)")
    }
}

#[cfg(not(target_os = "linux"))]
impl EngramUringStore {
    /// Always returns an error on non-Linux hosts so callers fall back to `mmap`.
    ///
    /// # Errors
    /// Always fails with an unsupported-platform error on non-Linux hosts.
    pub fn open(_store: &SafetensorsStore, _cache_gib: usize) -> Result<Self> {
        anyhow::bail!("io_uring Engram backend is only supported on Linux")
    }

    /// Returns `(0, 0, 0)` on non-Linux hosts.
    pub fn stats(&self, _layer_idx: usize) -> (u64, u64, u64) {
        (0, 0, 0)
    }

    /// Unused stub on non-Linux hosts.
    ///
    /// # Errors
    /// Always fails on non-Linux hosts.
    pub fn gather_dequant_rows(
        &self,
        _layer_idx: usize,
        _hashes: &[u64],
        _out_bf16: &mut [bf16],
        _f32_lut: &[f32; 256],
        _bf16_lut: &[u16; 256],
    ) -> Result<()> {
        anyhow::bail!("io_uring Engram backend is only supported on Linux")
    }
}
