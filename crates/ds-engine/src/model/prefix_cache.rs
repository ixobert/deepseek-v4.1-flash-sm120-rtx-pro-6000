use std::collections::HashSet;

use crate::alined::{alined_slice, alined_slice_mut};
use crate::nums::count_i32;
use crate::vision::{ImageSpanKey, clamp_outside_image_spans, multimodal_common_prefix_len};

use super::{
    Arc, COMP_KV_FP4_BYTES_PER_POS, COMP_KV_SF_BYTES_PER_POS, COMP_STATE_RING, CompressedKvSnap,
    Context, FlightGuard, FlightPhase, GPU_PREFAULT_TOKS, Gb300ModelRunner,
    INDEX_K_FP4_BYTES_PER_POS, INDEX_K_SF_BYTES_PER_POS, IdleWarmupTask, Instant, KvDtype,
    MAX_PREFIX_SNAPSHOTS, MAX_PREFIX_WIN_BLOCKS_PER_SNAP, PREFIX_WIN_BLOCK, PendingWinBlock,
    PrefixSnapshot, Result, WINDOW_RING_CAP, WindowBlock, alloc_u8_uninit_cap_thp,
    alloc_u16_uninit_cap_thp, bail, check_cuda, ds41, ensure, ffi, par_copy_u16,
    prefix_cache_max_bytes, ptr_usize, should_capture_win_block, size_f32, size_f64, tp4,
    trim_glibc_heap, u16_copy_alloc_thp,
};

/// Exact resident host RAM bytes of `cache` plus a candidate snapshot, deduplicating shared
/// `Arc<WindowBlock>` allocations so multi-turn conversations aren't evicted prematurely.
pub(super) fn prefix_cache_unique_bytes(
    cache: &[(Arc<PrefixSnapshot>, u64)],
    extra_non_block_bytes: usize,
    extra_blocks: &[(usize, Arc<WindowBlock>)],
) -> usize {
    let mut total = extra_non_block_bytes;
    let mut seen_blocks: HashSet<usize> = HashSet::with_capacity(256);
    for (_, blk) in extra_blocks {
        if seen_blocks.insert(ptr_usize(Arc::as_ptr(blk))) {
            total = total.saturating_add(blk.approx_bytes);
        }
    }
    for (sn, _) in cache {
        total = total.saturating_add(sn.non_block_bytes);
        for (_, blk) in &sn.window_blocks {
            if seen_blocks.insert(ptr_usize(Arc::as_ptr(blk))) {
                total = total.saturating_add(blk.approx_bytes);
            }
        }
    }
    total
}

/// Shared zero-allocation core for partial-prefix restore length computation, operating on any
/// sorted strictly-ascending sequence of captured `block_idx` checkpoints.
fn compute_partial_prefix_restore_len_by(
    lcp: usize,
    tail_valid_from: usize,
    n_blocks: usize,
    block_at: impl Fn(usize) -> usize,
    snap_images: &[ImageSpanKey],
    prompt_images: &[ImageSpanKey],
) -> usize {
    let has_block = |target: usize| -> bool {
        let mut lo = 0usize;
        let mut hi = n_blocks;
        while lo < hi {
            let mid = lo.midpoint(hi);
            match block_at(mid).cmp(&target) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return true,
            }
        }
        false
    };
    let prev_checkpoint_end_below = |pos: usize| -> usize {
        if pos == 0 || n_blocks == 0 {
            return 0;
        }
        // Largest `b` in checkpoints with `(b + 1) * PREFIX_WIN_BLOCK < pos`,
        // i.e. `b < (pos - 1) / PREFIX_WIN_BLOCK`.
        let limit = (pos - 1) / PREFIX_WIN_BLOCK;
        let mut lo = 0usize;
        let mut hi = n_blocks;
        while lo < hi {
            let mid = lo.midpoint(hi);
            if block_at(mid) < limit {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo == 0 {
            0
        } else {
            (block_at(lo - 1) + 1) * PREFIX_WIN_BLOCK
        }
    };

    let mut pos = lcp;
    loop {
        let prev = pos;
        pos &= !1;
        pos = clamp_outside_image_spans(pos, snap_images);
        pos = clamp_outside_image_spans(pos, prompt_images);
        pos &= !1;
        if pos == 0 {
            return 0;
        }
        let win_start = pos.saturating_sub(PREFIX_WIN_BLOCK);
        let in_tail_ring = win_start >= tail_valid_from;
        if !in_tail_ring {
            let first_b = win_start / PREFIX_WIN_BLOCK;
            let last_b = (pos - 1) / PREFIX_WIN_BLOCK;
            let covered = has_block(first_b) && (last_b == first_b || has_block(last_b));
            if !covered {
                pos = prev_checkpoint_end_below(pos);
            }
        }
        if pos == prev {
            return pos;
        }
    }
}

/// Compute the largest valid partial-prefix restore length `<= lcp` satisfying all invariants:
/// 1. `pos % 2 == 0` (ratio-2 compressor pairs complete, zero live `comp_{kv,sc}_state`),
/// 2. `pos` never lands strictly inside any image span of either snapshot or target prompt
///    (even across adjacent odd-boundary images),
/// 3. Either `[pos - 128 .. pos)` lies strictly inside the snapshot's valid tail-ring range
///    `[tail_valid_from .. slen)`, OR every 128-token block covering `[pos.saturating_sub(128) .. pos)`
///    exists in the sorted sparse checkpoint list `block_indices`.
#[cfg(test)]
pub(crate) fn compute_partial_prefix_restore_len(
    lcp: usize,
    tail_valid_from: usize,
    block_indices: &[usize],
    snap_images: &[ImageSpanKey],
    prompt_images: &[ImageSpanKey],
) -> usize {
    compute_partial_prefix_restore_len_by(
        lcp,
        tail_valid_from,
        block_indices.len(),
        |i| block_indices[i],
        snap_images,
        prompt_images,
    )
}

#[inline]
fn compute_partial_prefix_restore_len_blocks(
    lcp: usize,
    tail_valid_from: usize,
    blocks: &[(usize, Arc<WindowBlock>)],
    snap_images: &[ImageSpanKey],
    prompt_images: &[ImageSpanKey],
) -> usize {
    compute_partial_prefix_restore_len_by(
        lcp,
        tail_valid_from,
        blocks.len(),
        |i| blocks[i].0,
        snap_images,
        prompt_images,
    )
}

impl Gb300ModelRunner {
    /// Record a contiguous range `[seed_start .. seed_end)` of valid `DSpark` MTP KV for `seq_slot`.
    #[inline]
    pub(super) fn mark_slot_mtp_seeded(&mut self, seq_slot: usize, seed_start: usize, seed_end: usize) {
        if seed_end <= seed_start || self.in_warmup {
            return;
        }
        if let Some(range) = self.slot_mtp_valid_range.get_mut(seq_slot) {
            if range.0 <= seed_start && range.1 >= seed_start {
                range.1 = range.1.max(seed_end);
            } else {
                *range = (seed_start, seed_end);
            }
        }
    }

    /// Clamp the upper bound of `slot_mtp_valid_range[seq_slot]` to `max_end` after speculative
    /// verify rejection or `EOS`/`max_emit` truncation so rejected draft KV can never overhang
    /// `seq.pos` or bridge a later unseeded gap.
    #[inline]
    pub(super) fn clamp_slot_mtp_valid_end(&mut self, seq_slot: usize, max_end: usize) {
        if let Some(range) = self.slot_mtp_valid_range.get_mut(seq_slot) {
            range.1 = range.1.min(max_end);
            if range.0 >= range.1 {
                *range = (usize::MAX, 0);
            }
        }
    }

    /// Reports whether `seq_slot` has contiguous valid `DSpark` MTP KV covering the full sliding
    /// window `[pos.saturating_sub(ds41::SLIDING_WINDOW) .. pos)` (CRIT-3).
    #[inline]
    pub fn is_slot_mtp_synced_at(&self, seq_slot: usize, pos: usize) -> bool {
        if self.dspark.is_none() || pos == 0 {
            return false;
        }
        self.slot_mtp_valid_range
            .get(seq_slot)
            .is_some_and(|&(lo, hi)| hi >= pos && lo <= pos.saturating_sub(ds41::SLIDING_WINDOW))
    }
    /// Reports whether this runner carries `DSpark-5` speculative-decoding weights.
    pub fn has_dspark(&self) -> bool {        self.dspark.is_some()
    }

    /// Save a complete, bit-exact KV + `DSpark` + Engram snapshot for `prefix_tokens` into Grace UVA LRU cache.
    #[inline]
    pub fn prefix_cache_len(&self) -> usize {
        self.prefix_cache.len()
    }

    /// Exclusive upper watermark (`max_block_idx + 1`, or `0` if empty) over all 128-token
    /// `WindowBlock`s already captured or queued in bounce DMA for `seq_slot`.
    #[inline]
    pub(super) fn slot_total_win_blocks(&self, seq_slot: usize) -> usize {
        let committed_next = self
            .slot_win_blocks
            .get(seq_slot)
            .and_then(|v| v.last())
            .map_or(0, |&(b_idx, _)| b_idx.saturating_add(1));
        let pending_next = self
            .win_bounce
            .as_ref()
            .map_or(0, |p| p.next_block_idx_for_slot(seq_slot));
        committed_next.max(pending_next)
    }

    /// Drain all in-flight pinned bounce banks into plain Grace RAM `WindowBlock`s in strict order.
    pub(super) fn flush_pending_win_blocks(&mut self) -> Result<()> {
        if let Some(ref mut pool) = self.win_bounce {
            pool.drain_all(&mut self.slot_win_blocks)?;
        }
        Ok(())
    }

    /// Clear per-slot incremental 128-token sliding-window history WITHOUT wiping
    /// `slot_live_kv_prefix` (used when retiring host `WindowBlock`s while GPU `compress_kv`/`index_k`
    /// remain intact in GDDR7, or before checking self-donor reuse).
    #[inline]
    pub fn reset_slot_prefix_blocks_keep_live_kv(&mut self, seq_slot: usize) {
        if let Some(v) = self.slot_win_valid_from.get_mut(seq_slot) {
            *v = 0;
        }
        if let Some(r) = self.slot_mtp_valid_range.get_mut(seq_slot) {
            *r = (usize::MAX, 0);
        }
        if let Some(ref mut pool) = self.win_bounce {
            pool.discard_slot(seq_slot);
            if let Some(v) = self.slot_win_blocks.get_mut(seq_slot) {
                pool.recycle_blocks(v.drain(..).map(|(_, blk)| blk));
            }
        } else if let Some(v) = self.slot_win_blocks.get_mut(seq_slot) {
            v.clear();
        }
    }

    /// Clear per-slot incremental 128-token sliding-window history AND invalidate live GDDR7 KV tag.
    #[inline]
    pub fn reset_slot_prefix_blocks(&mut self, seq_slot: usize) {
        if let Some(live) = self.slot_live_kv_prefix.get_mut(seq_slot) {
            *live = None;
        }
        self.reset_slot_prefix_blocks_keep_live_kv(seq_slot);
    }

    /// Invalidate `slot_live_kv_prefix[seq_slot]` whenever a write starts below its valid prefix
    /// boundary `dlen` (guaranteeing `[0..dlen/ratio)` in GDDR7 is always bit-exact to `snap_id`).
    #[inline]
    pub(super) fn invalidate_slot_live_kv_if_below(
        &mut self,
        seq_slot: usize,
        write_start_pos: usize,
    ) {
        if let Some(live) = self.slot_live_kv_prefix.get_mut(seq_slot)
            && live.is_some_and(|(_, dlen)| write_start_pos < dlen)
        {
            *live = None;
        }
    }

    /// Capture one contiguous 128-token half of the 256-slot sliding-window ring buffer in Grace RAM
    /// right when prefill crosses `end_pos = 128 * m`, using the pre-allocated 2-bank pinned bounce
    /// pool (ZERO per-block `cudaHostAlloc`, ZERO `self.stream.sync()` GPU pipeline drain!).
    /// # Errors
    ///
    /// Propagates the devic, allocator, or shape error of the operation described above.
    ///
    /// # Panics
    ///
    /// Panics when `seq_slot` leaves `max_num_seqs`, or when the 2-bank bounce pool was not
    /// allocated for this runner.
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "the flags select the devic path (KV, `DSpark`, or graph variant) for the same stage and are consumed as branch conditions at the call site; an enum would add a conversion at every caller without removing the branch"
    )]
    pub fn capture_prefill_window_block(
        &mut self,
        seq_slot: usize,
        end_pos: usize,
        capture_mtp: bool,
    ) -> Result<()> {
        if self.is_probe_mode || end_pos == 0 || !end_pos.is_multiple_of(PREFIX_WIN_BLOCK) {
            return Ok(());
        }
        if seq_slot >= self.slot_win_blocks.len() {
            return Ok(());
        }
        let block_idx = end_pos / PREFIX_WIN_BLOCK - 1;
        if !should_capture_win_block(block_idx)
            || block_idx < self.slot_total_win_blocks(seq_slot)
            || block_idx >= MAX_PREFIX_WIN_BLOCKS_PER_SNAP
        {
            return Ok(());
        }
        let Some(ref mut pool) = self.win_bounce else {
            return Ok(());
        };
        let bank_idx = pool.next_bank;
        pool.drain_bank(bank_idx, &mut self.slot_win_blocks)?;
        pool.next_bank = bank_idx ^ 1;

        let n_layers = self.layers.len();
        let max_kv_slots = self.scratch.max_kv_slots;
        let ring_elems = WINDOW_RING_CAP * ds41::HEAD_DIM;
        let blk_elems = PREFIX_WIN_BLOCK * ds41::HEAD_DIM;
        // Block 0, 2, 4... live in ring slots [0..128); block 1, 3, 5... live in [128..256).
        let ring_half_off = (block_idx & 1) * blk_elems;
        let s = self.stream.raw();
        let win_dst = self
            .win_bounce
            .as_ref()
            .expect("win_bounce checked Some")
            .banks[bank_idx]
            .window_kv
            .as_ptr().cast_mut();
        for lid in 0..n_layers {
            let src_off = (lid * max_kv_slots + seq_slot) * ring_elems + ring_half_off;
            let dst_off = lid * blk_elems;
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                )]
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    ffi::ds_cuda_memcpy_d2h(
                        win_dst.add(dst_off).cast(),
                        self.scratch.window_kv.as_ptr().add(src_off).cast(),
                        blk_elems * 2,
                        s,
                    )
                },
                "prefix_blk_save_win_kv",
            )?;
        }
        let has_mtp = capture_mtp && self.dspark.is_some();
        if has_mtp {
            let dsp = self.dspark.as_ref().expect("dspark checked Some");
            let mtp_dst = self
                .win_bounce
                .as_ref()
                .expect("win_bounce checked Some")
                .banks[bank_idx]
                .mtp_window_kv
                .as_ptr().cast_mut();
            for m_lid in 0..ds41::NUM_MTP_LAYERS {
                let src_off = (m_lid * max_kv_slots + seq_slot) * ring_elems + ring_half_off;
                let dst_off = m_lid * blk_elems;
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                    )]
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_cuda_memcpy_d2h(
                            mtp_dst.add(dst_off).cast(),
                            dsp.window_kv.as_ptr().add(src_off).cast(),
                            blk_elems * 2,
                            s,
                        )
                    },
                    "prefix_blk_save_mtp_win_kv",
                )?;
            }
        }
        let bank = &mut self
            .win_bounce
            .as_mut()
            .expect("win_bounce checked Some")
            .banks[bank_idx];
        bank.ready_ev.record(&self.stream)?;
        bank.dma_in_flight = true;
        bank.pending.push(PendingWinBlock {
            seq_slot,
            block_idx,
            bounce_slot: 0,
            mtp_bounce_slot: if has_mtp { Some(0) } else { None },
        });
        Ok(())
    }

    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "the flags select the devic path (KV, `DSpark`, or graph variant) for the same stage and are consumed as branch conditions at the call site; an enum would add a conversion at every caller without removing the branch"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    /// Saves a complete, bit-exact KV + `DSpark` + Engram snapshot for `prefix_tokens` into the
    /// Grace-`Uva` LRU prefix cache, with 72-core parallel copies and zero `cudaHostAlloc`.
    ///
    /// # Errors
    ///
    /// Propagates the devic error of the bounce `D2H` copies and the stream syncronisation, and
    /// fials when the bounce buffer was not allocated for this runner.
    ///
    /// # Panics
    ///
    /// Panics when `seq_slot` leaves `max_num_seqs`, or when the bounce buffer was not allocated
    /// for this runner.
    pub fn save_prefix_snapshot(
        &mut self,
        seq_slot: usize,
        prefix_tokens: &[u32],
        image_keys: &[ImageSpanKey],
        engram_hist: [i64; 3],
        save_mtp: bool,
    ) -> Result<()> {
        let len = prefix_tokens.len();
        if len < 64 || self.is_probe_mode {
            return Ok(());
        }
        // Never save a snapshot whose boundary slices through the middle of an image span.
        if clamp_outside_image_spans(len, image_keys) != len {
            return Ok(());
        }
        let snap_images: Vec<ImageSpanKey> = image_keys
            .iter()
            .copied()
            .filter(|s| s.end <= len)
            .collect();
        self.flush_async_prefill()?;
        let prof = std::env::var_os("DS_PROFILE_STEP").is_some();
        let t_save0 = if prof { Some(Instant::now()) } else { None };
        let _flight = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::PrefixSave, len);
        if let Some(existing_id) = self.prefix_cache.iter().find_map(|(s, _)| {
            (s.prefix_tokens.as_slice() == prefix_tokens
                && s.image_spans.as_slice() == snap_images.as_slice())
            .then_some(s.snap_id)
        }) {
            if let Some(live) = self.slot_live_kv_prefix.get_mut(seq_slot) {
                *live = Some((existing_id, len));
            }
            return Ok(());
        }
        // Ensure all asynchronously captured WindowBlocks and GPU ATS KV writes are visible to Grace CPU.
        self.flush_pending_win_blocks()?;
        let n_layers = self.layers.len();
        let max_kv_slots = self.scratch.max_kv_slots;
        ensure!(
            seq_slot < max_kv_slots,
            "save_prefix_snapshot seq_slot ({seq_slot}) out of bounds [0, {max_kv_slots})"
        );
        let win_elems = WINDOW_RING_CAP * ds41::HEAD_DIM;
        let s = self.stream.raw();

        // Reuse ONE pre-allocated pinned bounce buffer for HBM window_kv + mtp_window_kv + comp_state
        // (eliminates ~16 per-turn `cudaHostAlloc` calls that caused 600-1,000ms stalls!).
        let win_total = n_layers * win_elems;
        let mtp_total = ds41::NUM_MTP_LAYERS * win_elems;
        let st_elems = COMP_STATE_RING * ds41::HEAD_DIM;
        let st_u16_elems = st_elems * 2;
        let bounce_ptr = self
            .prefix_bounce_u16
            .as_mut()
            .expect("prefix_bounce_u16 allocated for full runner")
            .as_mut_ptr();

        for lid in 0..n_layers {
            let src_off = (lid * max_kv_slots + seq_slot) * win_elems;
            let dst_off = lid * win_elems;
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                )]
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    ffi::ds_cuda_memcpy_d2h(
                        bounce_ptr.add(dst_off).cast(),
                        self.scratch.window_kv.as_ptr().add(src_off).cast(),
                        win_elems * 2,
                        s,
                    )
                },
                "prefix_save_win_kv",
            )?;
        }
        let mtp_range = self
            .slot_mtp_valid_range
            .get(seq_slot)
            .copied()
            .unwrap_or((usize::MAX, 0));
        let has_mtp = save_mtp
            && self.dspark.is_some()
            && mtp_range.1 >= len
            && mtp_range.0 <= len.saturating_sub(PREFIX_WIN_BLOCK);
        let tail_valid_from = self
            .slot_win_valid_from
            .get(seq_slot)
            .copied()
            .unwrap_or(0)
            .max(len.saturating_sub(WINDOW_RING_CAP));
        let mtp_tail_valid_from = if has_mtp {
            mtp_range.0.max(len.saturating_sub(WINDOW_RING_CAP))
        } else {
            usize::MAX
        };
        if has_mtp {
            let dsp = self.dspark.as_ref().expect("dspark loaded for the snapshot path");
            for m_lid in 0..ds41::NUM_MTP_LAYERS {
                let src_off = (m_lid * max_kv_slots + seq_slot) * win_elems;
                let dst_off = win_total + m_lid * win_elems;
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                    )]
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_cuda_memcpy_d2h(
                            bounce_ptr.add(dst_off).cast(),
                            dsp.window_kv.as_ptr().add(src_off).cast(),
                            win_elems * 2,
                            s,
                        )
                    },
                    "prefix_save_mtp_win_kv",
                )?;
            }
        }
        let st_base_u16 = win_total + mtp_total;
        for src in 0..3 {
            let st_off = seq_slot * st_elems;
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                )]
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    ffi::ds_cuda_memcpy_d2h(
                        bounce_ptr.add(st_base_u16 + (2 * src) * st_u16_elems).cast(),
                        self.scratch.comp_kv_state[src].as_ptr().add(st_off).cast(),
                        st_elems * 4,
                        s,
                    )
                },
                "prefix_save_comp_kv_st",
            )?;
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                )]
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    ffi::ds_cuda_memcpy_d2h(
                        bounce_ptr.add(st_base_u16 + (2 * src + 1) * st_u16_elems).cast(),
                        self.scratch.comp_sc_state[src].as_ptr().add(st_off).cast(),
                        st_elems * 4,
                        s,
                    )
                },
                "prefix_save_comp_sc_st",
            )?;
        }
        // Single stream sync guarantees both bounce D2H copies and GPU ATS KV writes are visible to Grace CPU.
        self.stream.sync()?;

        let bounce_sl = self
            .prefix_bounce_u16
            .as_ref()
            .expect("prefix_bounce_u16 allocated for full runner")
            .as_slice();        let window_kv = u16_copy_alloc_thp(&bounce_sl[..win_total]);
        let mtp_window_kv = if has_mtp {
            Some(u16_copy_alloc_thp(&bounce_sl[win_total..win_total + mtp_total]))
        } else {
            None
        };
        let mut comp_kv_state = Vec::with_capacity(3);
        let mut comp_sc_state = Vec::with_capacity(3);
        for src in 0..3 {
            let kv_u16 = &bounce_sl[st_base_u16 + (2 * src) * st_u16_elems
                ..st_base_u16 + (2 * src + 1) * st_u16_elems];
            let sc_u16 = &bounce_sl[st_base_u16 + (2 * src + 1) * st_u16_elems
                ..st_base_u16 + (2 * src + 2) * st_u16_elems];
            let mut kvs = vec![0.0f32; st_elems];
            let mut scs = vec![0.0f32; st_elems];
            kvs.copy_from_slice(
                alined_slice(kv_u16).with_context(|| format!("comp_kv_state slot {src}"))?,
            );
            scs.copy_from_slice(
                alined_slice(sc_u16).with_context(|| format!("comp_sc_state slot {src}"))?,
            );
            comp_kv_state.push(kvs);
            comp_sc_state.push(scs);
        }

        // Pinned-bounce GPU DMA D2H of compress_kv & index_k (BF16 or native NVFP4/MXFP4) into
        // host buffers so UVM KV pages stay 100% resident in 1.8 TB/s GDDR7 AND PCIe Gen5 DMA runs
        // at full pinned speed (zero GPU->CPU UVM migration faults AND zero slow pageable staging!).
        let mut approx_bytes = win_total * 2 + 6 * st_elems * 4;
        if mtp_window_kv.is_some() {
            approx_bytes += mtp_total * 2;
        }
        let bounce_cap = self
            .prefix_bounce_u16
            .as_ref()
            .expect("prefix_bounce_u16 allocated for full runner")
            .len();
        let bounce_mut_ptr = self
            .prefix_bounce_u16
            .as_mut()
            .expect("prefix_bounce_u16 allocated for full runner")
            .as_mut_ptr();
        let compressed_kv = match self.scratch.kv_dtype {
            KvDtype::Bf16 => {
                let mut compress_kv = Vec::with_capacity(4);
                let mut index_k = Vec::with_capacity(4);
                for src in 0..4 {
                    let ratio = if src < 3 { 2 } else { 1 };
                    let comp_len = (len / ratio).min(self.scratch.compress_max_lens[src]);
                    let c_elems = comp_len * ds41::HEAD_DIM;
                    let i_elems = comp_len * ds41::INDEX_HEAD_DIM;
                    approx_bytes += (c_elems + i_elems) * 2;
                    let mut c_buf = alloc_u16_uninit_cap_thp(c_elems);
                    let mut i_buf = alloc_u16_uninit_cap_thp(i_elems);
                    if comp_len > 0 {
                        let c_src_off =
                            seq_slot * self.scratch.compress_max_lens[src] * ds41::HEAD_DIM;
                        let i_src_off =
                            seq_slot * self.scratch.compress_max_lens[src] * ds41::INDEX_HEAD_DIM;
                        let c_dev_base = self.scratch.compress_kv[src].as_ptr();
                        let mut done = 0usize;
                        while done < c_elems {
                            let n = (c_elems - done).min(bounce_cap);
                            check_cuda(
                                #[expect(
                                    clippy::multiple_unsafe_ops_per_block,
                                    reason = "pointer offset and pinned D2H DMA are one stream operation"
                                )]
                                // SAFETY: `bounce_mut_ptr` has capacity `bounce_cap >= n` and is synced before read.
                                unsafe {
                                    ffi::ds_cuda_memcpy_d2h(
                                        bounce_mut_ptr.cast(),
                                        c_dev_base.add(c_src_off + done).cast(),
                                        n * 2,
                                        s,
                                    )
                                },
                                "prefix_save_compress_kv_d2h",
                            )?;
                            self.stream.sync()?;
                            // SAFETY: `self.stream.sync()` completed the D2H into `bounce_mut_ptr[..n]`.
                            let sl = unsafe { std::slice::from_raw_parts(bounce_mut_ptr, n) };
                            c_buf.extend_from_slice(sl);
                            done += n;
                        }
                        let i_dev_base = self.scratch.index_k[src].as_ptr();
                        let mut done = 0usize;
                        while done < i_elems {
                            let n = (i_elems - done).min(bounce_cap);
                            check_cuda(
                                #[expect(
                                    clippy::multiple_unsafe_ops_per_block,
                                    reason = "pointer offset and pinned D2H DMA are one stream operation"
                                )]
                                // SAFETY: `bounce_mut_ptr` has capacity `bounce_cap >= n` and is synced before read.
                                unsafe {
                                    ffi::ds_cuda_memcpy_d2h(
                                        bounce_mut_ptr.cast(),
                                        i_dev_base.add(i_src_off + done).cast(),
                                        n * 2,
                                        s,
                                    )
                                },
                                "prefix_save_index_k_d2h",
                            )?;
                            self.stream.sync()?;
                            // SAFETY: `self.stream.sync()` completed the D2H into `bounce_mut_ptr[..n]`.
                            let sl = unsafe { std::slice::from_raw_parts(bounce_mut_ptr, n) };
                            i_buf.extend_from_slice(sl);
                            done += n;
                        }
                    }
                    compress_kv.push(c_buf);
                    index_k.push(i_buf);
                }
                CompressedKvSnap::Bf16 {
                    compress_kv,
                    index_k,
                }
            }
            KvDtype::Fp4 => {
                let bounce_cap_bytes = bounce_cap * 2;
                let bounce_u8_ptr = bounce_mut_ptr.cast::<u8>();
                let mut compress_kv_fp4 = Vec::with_capacity(4);
                let mut compress_kv_sf = Vec::with_capacity(4);
                let mut index_k_fp4 = Vec::with_capacity(4);
                let mut index_k_sf = Vec::with_capacity(4);
                for src in 0..4 {
                    let ratio = if src < 3 { 2 } else { 1 };
                    let clen = self.scratch.compress_max_lens[src];
                    let comp_len = (len / ratio).min(clen);
                    let comp_fp4_bytes = comp_len * COMP_KV_FP4_BYTES_PER_POS;
                    let comp_sf_bytes = comp_len * COMP_KV_SF_BYTES_PER_POS;
                    let idx_fp4_bytes = comp_len * INDEX_K_FP4_BYTES_PER_POS;
                    let idx_sf_bytes = comp_len * INDEX_K_SF_BYTES_PER_POS;
                    approx_bytes += comp_fp4_bytes + comp_sf_bytes + idx_fp4_bytes + idx_sf_bytes;
                    let mut comp_fp4_buf = alloc_u8_uninit_cap_thp(comp_fp4_bytes);
                    let mut comp_sf_buf = alloc_u8_uninit_cap_thp(comp_sf_bytes);
                    let mut idx_fp4_buf = alloc_u8_uninit_cap_thp(idx_fp4_bytes);
                    let mut idx_sf_buf = alloc_u8_uninit_cap_thp(idx_sf_bytes);
                    if comp_len > 0 {
                        let slot_pos = seq_slot * clen;
                        // SAFETY: `slot_pos * 256 + comp_fp4_bytes` lies inside `compress_kv_fp4[src]`.
                        let comp_fp4_dev = unsafe {
                            self.scratch.compress_kv_fp4[src]
                                .as_ptr()
                                .add(slot_pos * COMP_KV_FP4_BYTES_PER_POS)
                        };
                        // SAFETY: `slot_pos * 32 + comp_sf_bytes` lies inside `compress_kv_sf[src]`.
                        let comp_sf_dev = unsafe {
                            self.scratch.compress_kv_sf[src]
                                .as_ptr()
                                .add(slot_pos * COMP_KV_SF_BYTES_PER_POS)
                        };
                        // SAFETY: `slot_pos * 64 + idx_fp4_bytes` lies inside `index_k_fp4[src]`.
                        let idx_fp4_dev = unsafe {
                            self.scratch.index_k_fp4[src]
                                .as_ptr()
                                .add(slot_pos * INDEX_K_FP4_BYTES_PER_POS)
                        };
                        // SAFETY: `slot_pos * 4 + idx_sf_bytes` lies inside `index_k_sf[src]`.
                        let idx_sf_dev = unsafe {
                            self.scratch.index_k_sf[src]
                                .as_ptr()
                                .add(slot_pos * INDEX_K_SF_BYTES_PER_POS)
                        };
                        let targets: [(*const u8, usize, &mut Vec<u8>, &str); 4] = [
                            (
                                comp_fp4_dev,
                                comp_fp4_bytes,
                                &mut comp_fp4_buf,
                                "prefix_save_compress_kv_fp4_d2h",
                            ),
                            (
                                comp_sf_dev,
                                comp_sf_bytes,
                                &mut comp_sf_buf,
                                "prefix_save_compress_kv_sf_d2h",
                            ),
                            (
                                idx_fp4_dev,
                                idx_fp4_bytes,
                                &mut idx_fp4_buf,
                                "prefix_save_index_k_fp4_d2h",
                            ),
                            (
                                idx_sf_dev,
                                idx_sf_bytes,
                                &mut idx_sf_buf,
                                "prefix_save_index_k_sf_d2h",
                            ),
                        ];
                        for (dev_src, total_bytes, host_dst, tag) in targets {
                            let mut done = 0usize;
                            while done < total_bytes {
                                let n = (total_bytes - done).min(bounce_cap_bytes);
                                check_cuda(
                                    #[expect(
                                        clippy::multiple_unsafe_ops_per_block,
                                        reason = "pointer offset and pinned D2H DMA are one stream operation"
                                    )]
                                    // SAFETY: `bounce_u8_ptr` has capacity `bounce_cap_bytes >= n` and is synced before read.
                                    unsafe {
                                        ffi::ds_cuda_memcpy_d2h(
                                            bounce_u8_ptr.cast(),
                                            dev_src.add(done).cast(),
                                            n,
                                            s,
                                        )
                                    },
                                    tag,
                                )?;
                                self.stream.sync()?;
                                // SAFETY: `self.stream.sync()` completed the D2H into `bounce_u8_ptr[..n]`.
                                let sl = unsafe { std::slice::from_raw_parts(bounce_u8_ptr, n) };
                                host_dst.extend_from_slice(sl);
                                done += n;
                            }
                        }
                    }
                    compress_kv_fp4.push(comp_fp4_buf);
                    compress_kv_sf.push(comp_sf_buf);
                    index_k_fp4.push(idx_fp4_buf);
                    index_k_sf.push(idx_sf_buf);
                }
                CompressedKvSnap::Fp4 {
                    compress_kv_fp4,
                    compress_kv_sf,
                    index_k_fp4,
                    index_k_sf,
                }
            }
        };

        let want_blocks = len / PREFIX_WIN_BLOCK;
        let mut window_blocks: Vec<(usize, Arc<WindowBlock>)> = self
            .slot_win_blocks
            .get(seq_slot)
            .map_or_default(|v| {
                v.iter()
                    .take_while(|&&(bi, _)| bi < want_blocks)
                    .map(|(bi, blk)| (*bi, Arc::clone(blk)))
                    .collect()
            });
        // If `len` lands exactly on a checkpoint boundary (`128 * (tail_bi + 1)`), materialize that
        // boundary block from `window_kv`/`mtp_window_kv` so extending this snapshot later never
        // leaves a 1-checkpoint gap at `len`.
        if len > 0 && len.is_multiple_of(PREFIX_WIN_BLOCK) {
            let tail_bi = want_blocks - 1;
            let tail_covered = tail_valid_from <= tail_bi * PREFIX_WIN_BLOCK;
            if tail_covered
                && should_capture_win_block(tail_bi)
                && window_blocks.last().is_none_or(|&(bi, _)| bi != tail_bi)
            {
                let blk_elems = PREFIX_WIN_BLOCK * ds41::HEAD_DIM;
                let ring_half_off = (tail_bi & 1) * blk_elems;
                let mut blk_win = Vec::with_capacity(n_layers * blk_elems);
                for lid in 0..n_layers {
                    let src = lid * win_elems + ring_half_off;
                    blk_win.extend_from_slice(&window_kv[src..src + blk_elems]);
                }
                let blk_mtp = mtp_window_kv.as_ref().and_then(|mtp_buf| {
                    (mtp_tail_valid_from <= tail_bi * PREFIX_WIN_BLOCK).then(|| {
                        let mut m = Vec::with_capacity(ds41::NUM_MTP_LAYERS * blk_elems);
                        for m_lid in 0..ds41::NUM_MTP_LAYERS {
                            let src = m_lid * win_elems + ring_half_off;
                            m.extend_from_slice(&mtp_buf[src..src + blk_elems]);
                        }
                        m
                    })
                });
                let blk_bytes = blk_win.len() * 2 + blk_mtp.as_ref().map_or(0, |v| v.len() * 2);
                let arc_blk = Arc::new(WindowBlock {
                    window_kv: blk_win,
                    mtp_window_kv: blk_mtp,
                    approx_bytes: blk_bytes,
                });
                window_blocks.push((tail_bi, Arc::clone(&arc_blk)));
                if let Some(slot_v) = self.slot_win_blocks.get_mut(seq_slot)
                    && slot_v.last().is_none_or(|&(bi, _)| bi < tail_bi)
                {
                    slot_v.push((tail_bi, arc_blk));
                }
            }
        }
        let non_block_bytes = approx_bytes;
        for (_, blk) in &window_blocks {
            approx_bytes = approx_bytes.saturating_add(blk.approx_bytes);
        }

        self.prefix_cache_clock += 1;
        let max_prefix_bytes = prefix_cache_max_bytes();
        let mut evicted_any = false;
        while !self.prefix_cache.is_empty()
            && (self.prefix_cache.len() >= MAX_PREFIX_SNAPSHOTS
                || prefix_cache_unique_bytes(&self.prefix_cache, non_block_bytes, &window_blocks)
                    > max_prefix_bytes)
        {
            if let Some((lru_idx, _)) = self
                .prefix_cache
                .iter()
                .enumerate()
                .min_by_key(|(_, (_, last_used))| *last_used)
            {
                let (evicted, _) = self.prefix_cache.swap_remove(lru_idx);
                if let (Some(pool), Ok(inner)) = (&mut self.win_bounce, Arc::try_unwrap(evicted)) {
                    pool.recycle_blocks(inner.window_blocks.into_iter().map(|(_, blk)| blk));
                }
                evicted_any = true;
            }
        }
        if evicted_any {
            trim_glibc_heap();
        }
        if prefix_cache_unique_bytes(&[], non_block_bytes, &window_blocks) <= max_prefix_bytes {
            self.next_snap_id = self.next_snap_id.wrapping_add(1).max(1);
            let snap_id = self.next_snap_id;
            self.prefix_cache.push((
                Arc::new(PrefixSnapshot {
                    snap_id,
                    prefix_tokens: prefix_tokens.to_vec(),
                    image_spans: snap_images,
                    engram_hist,
                    window_kv,
                    mtp_window_kv,
                    window_blocks,
                    tail_valid_from,
                    mtp_tail_valid_from,
                    compressed_kv,
                    comp_kv_state,
                    comp_sc_state,
                    non_block_bytes,
                    approx_bytes,
                    last_used: self.prefix_cache_clock,
                }),
                self.prefix_cache_clock,
            ));
            if let Some(live) = self.slot_live_kv_prefix.get_mut(seq_slot) {
                *live = Some((snap_id, len));
            }
        }
        if let Some(t0) = t_save0 {
            tracing::info!(
                len,
                approx_mib = format_args!("{:.1}", size_f64(approx_bytes) / (1024.0 * 1024.0)),
                dur_us = t0.elapsed().as_micros(),
                "PROFILE_PREFIX_SAVE"
            );
        }
        Ok(())
    }

    /// Restore the longest exact or even-aligned partial strict-prefix snapshot
    /// (`cand_len < prompt_tokens.len()`) into `seq_slot`.
    ///
    /// - Exact full-snapshot matches (`cand_len == snap.len`) restore the exact saved ring + compressor state.
    /// - Arbitrary partial-prefix matches (`64 <= cand_len < snap.len`, `cand_len % 2 == 0`) reconstruct
    ///   the exact 128-token sliding window `[cand_len - 128 .. cand_len)` from `snap.window_kv` (when
    ///   within the trailing 256-token ring) or `snap.window_blocks` (128-token `Arc` blocks), copy
    ///   `compress_kv[0..cand_len/ratio]` and `index_k[0..cand_len/ratio]`, and recompute `engram_hist`
    ///   from `prefix_tokens[cand_len-3..cand_len]`. At even `cand_len`, ratio-2 `comp_{kv,sc}_state`
    ///   has zero live state (the next token at even `pos = cand_len` writes fresh before any odd read).
    /// # Errors
    ///
    /// Propagates the devic, allocator, or shape error of the operation described above.
    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    /// Restors the longest matching prefix snapshot into `seq_slot`: the tail ring or the 128-token
    /// `Arc` block chain, the compressed `KV`/`index_k` sources, and the `DSpark` window state.
    ///
    /// # Errors
    ///
    /// Propagates the devic error of the bounce `H2D` copies and of the `DSpark` restore launchers.
    ///
    /// # Panics
    ///
    /// Panics when `seq_slot` leaves `max_num_seqs`, or when the bounce buffer was not allocated for
    /// this runner.
    pub fn restore_prefix_snapshot(
        &mut self,
        seq_slot: usize,
        prompt_tokens: &[u32],
        image_keys: &[ImageSpanKey],
        min_restore_len: usize,
    ) -> Result<Option<(usize, [i64; 3], bool)>> {
        if self.is_probe_mode || self.prefix_cache.is_empty() || prompt_tokens.len() <= 1 {
            if min_restore_len == 0 {
                self.reset_slot_prefix_blocks(seq_slot);
            }
            return Ok(None);
        }
        self.flush_async_prefill()?;
        let _flight = FlightGuard::enter(
            self.metrics.as_ref(),
            FlightPhase::PrefixRestore,
            prompt_tokens.len(),
        );
        let max_strict = prompt_tokens.len() - 1;
        let min_needed = min_restore_len.max(64);
        let mut best_idx: Option<usize> = None;
        let mut best_len = 0usize;
        let mut best_exact = false;

        for (i, (snap, _)) in self.prefix_cache.iter().enumerate() {
            let slen = snap.prefix_tokens.len();
            let raw_lcp = multimodal_common_prefix_len(
                &snap.prefix_tokens,
                &snap.image_spans,
                prompt_tokens,
                image_keys,
            );
            let lcp = clamp_outside_image_spans(
                clamp_outside_image_spans(raw_lcp.min(max_strict), &snap.image_spans),
                image_keys,
            );
            if lcp < min_needed {
                continue;
            }
            let (cand_len, is_exact) = if lcp == slen {
                (slen, true)
            } else {
                let even_lcp = compute_partial_prefix_restore_len_blocks(
                    lcp,
                    snap.tail_valid_from,
                    &snap.window_blocks,
                    &snap.image_spans,
                    image_keys,
                );
                if even_lcp < min_needed {
                    continue;
                }
                (even_lcp, false)
            };
            if cand_len > best_len || (cand_len == best_len && is_exact && !best_exact) {
                best_len = cand_len;
                best_idx = Some(i);
                best_exact = is_exact;
            }
        }
        let Some(idx) = best_idx else {
            if min_restore_len == 0 {
                self.reset_slot_prefix_blocks(seq_slot);
            }
            return Ok(None);
        };
        self.prefix_cache_clock += 1;
        let clock = self.prefix_cache_clock;
        let pad_cid = self
            .engram_hasher
            .as_ref()
            .map_or(2, |h| h.pad_compressed_id());
        let engram_hasher = self.engram_hasher.clone();

        let snap = {
            let entry = &mut self.prefix_cache[idx];
            entry.1 = clock;
            Arc::clone(&entry.0)
        };

        // Check self-donor first (0.00 ms no-op for `compress_kv` + `index_k`!), then any other
        // live slot holding the same immutable `(snap_id, >= best_len)` in GDDR7!
        let self_is_donor = self
            .slot_live_kv_prefix
            .get(seq_slot)
            .copied()
            .flatten()
            .is_some_and(|(sid, dlen)| sid == snap.snap_id && dlen >= best_len);
        let donor_comp_slot = if self_is_donor {
            Some(seq_slot)
        } else {
            self.slot_live_kv_prefix
                .iter()
                .enumerate()
                .find_map(|(sl, tag)| match *tag {
                    Some((sid, dlen))
                        if sl != seq_slot && sid == snap.snap_id && dlen >= best_len =>
                    {
                        Some(sl)
                    }
                    _ => None,
                })
        };
        // Only reset slot_win_blocks once a strictly improving snapshot is confirmed!
        self.reset_slot_prefix_blocks_keep_live_kv(seq_slot);
        if !self_is_donor && let Some(live) = self.slot_live_kv_prefix.get_mut(seq_slot) {
            *live = None;
        }

        let hist = if best_exact {
            snap.engram_hist
        } else {
            let mut h = [pad_cid; 3];
            let h_start = best_len.saturating_sub(3);
            for &tid in &snap.prefix_tokens[h_start..best_len] {
                let cid = engram_hasher
                    .as_deref()
                    .map_or(pad_cid, |eh| eh.compress_id(tid));
                h = [h[1], h[2], cid];
            }
            h
        };

        let use_tail_ring = best_exact
            || best_len.saturating_sub(PREFIX_WIN_BLOCK) >= snap.tail_valid_from;

        let prof = std::env::var_os("DS_PROFILE_STEP").is_some();
        let t_rest0 = if prof { Some(Instant::now()) } else { None };
        // Record high-water before H2D copies so even a partial failure is still discarded on slot free.
        self.record_slot_kv_high_water(seq_slot, best_len);
        if let Some(ref followers) = self.tp_followers {
            followers.send_all(|| tp4::TpCmd::RestorePrefixSnapshot {
                seq_slot,
                snap: Arc::clone(&snap),
                best_len,
                best_exact,
                use_tail_ring,
                donor_comp_slot,
            })?;
        }
        let apply_res = self.restore_prefix_snapshot_apply(
            seq_slot,
            &snap,
            best_len,
            best_exact,
            use_tail_ring,
            donor_comp_slot,
        );
        let follow_res = if let Some(ref followers) = self.tp_followers {
            followers.wait_all()
        } else {
            Ok(())
        };
        let dspark_restored = match (apply_res, follow_res) {
            (Ok(v), Ok(())) => v,
            (Err(e), _) | (Ok(_), Err(e)) => return Err(e),
        };
        if let Some(live) = self.slot_live_kv_prefix.get_mut(seq_slot) {
            *live = Some((snap.snap_id, best_len));
        }
        if let Some(t0) = t_rest0 {
            tracing::info!(
                seq_slot,
                best_len,
                best_exact,
                use_tail_ring,
                dur_us = t0.elapsed().as_micros(),
                "PROFILE_PREFIX_RESTORE"
            );
        }
        Ok(Some((best_len, hist, dspark_restored)))
    }

    /// Apply a chosen `PrefixSnapshot` into `seq_slot` on this GPU rank.
    pub(super) fn restore_prefix_snapshot_apply(
        &mut self,
        seq_slot: usize,
        snap: &PrefixSnapshot,
        best_len: usize,
        best_exact: bool,
        use_tail_ring: bool,
        donor_comp_slot: Option<usize>,
    ) -> Result<bool> {
        let res = self.restore_prefix_snapshot_apply_inner(
            seq_slot,
            snap,
            best_len,
            best_exact,
            use_tail_ring,
            donor_comp_slot,
        );
        if res.is_err() {
            // Drain any in-flight async H2D/D2D copies off `prefix_bounce_u16` before error recovery
            // reuses the pinned bounce buffer on a subsequent restore (H3).
            let _ = self.stream.sync();
        }
        res
    }

    #[expect(
        clippy::too_many_lines,
        reason = "prefix restore copies window KV, MTP window KV, compressor state, and compressed KV/indexer slabs in one stream pass"
    )]
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "pre-existing internal prefix-restore flags; preserved for caller parity"
    )]
    fn restore_prefix_snapshot_apply_inner(
        &mut self,
        seq_slot: usize,
        snap: &PrefixSnapshot,
        best_len: usize,
        best_exact: bool,
        use_tail_ring: bool,
        donor_comp_slot: Option<usize>,
    ) -> Result<bool> {
        let n_layers = self.layers.len();
        let max_kv_slots = self.scratch.max_kv_slots;
        ensure!(
            seq_slot < max_kv_slots,
            "restore_prefix_snapshot seq_slot ({seq_slot}) out of bounds [0, {max_kv_slots})"
        );
        if let Some(donor) = donor_comp_slot {
            ensure!(
                donor < max_kv_slots,
                "restore_prefix_snapshot donor_comp_slot ({donor}) out of bounds [0, {max_kv_slots})"
            );
        }
        let win_elems = WINDOW_RING_CAP * ds41::HEAD_DIM;
        let blk_elems = PREFIX_WIN_BLOCK * ds41::HEAD_DIM;
        let s = self.stream.raw();
        let mut dspark_restored = self.dspark.is_some();
        let win_total = n_layers * win_elems;
        let mtp_total = ds41::NUM_MTP_LAYERS * win_elems;
        let st_elems = COMP_STATE_RING * ds41::HEAD_DIM;
        let st_u16_elems = st_elems * 2;
        let st_base_u16 = win_total + mtp_total;

        // Stage window_kv + mtp_window_kv + comp_state into pre-allocated pinned bounce buffer so
        // H2D runs at full C2C DMA speed (~0.05 ms) with ZERO cudaHostAlloc or pageable pinning!
        let bounce_sl = self
            .prefix_bounce_u16
            .as_mut()
            .expect("prefix_bounce_u16 allocated for full runner")
            .as_mut_slice();
        if use_tail_ring {
            par_copy_u16(&mut bounce_sl[..win_total], &snap.window_kv);
            let mtp_valid_for_pos = best_len.saturating_sub(PREFIX_WIN_BLOCK)
                >= snap.mtp_tail_valid_from;
            if mtp_valid_for_pos && let Some(ref mtp_buf) = snap.mtp_window_kv {
                bounce_sl[win_total..win_total + mtp_total].copy_from_slice(mtp_buf);
            } else {
                dspark_restored = false;
            }
        }
        if best_exact {
            for src in 0..3 {
                let kv_dst = alined_slice_mut(
                    &mut bounce_sl[st_base_u16 + (2 * src) * st_u16_elems
                        ..st_base_u16 + (2 * src + 1) * st_u16_elems],
                )
                .with_context(|| format!("bounce comp_kv_state slot {src}"))?;
                kv_dst.copy_from_slice(&snap.comp_kv_state[src]);
                let sc_dst = alined_slice_mut(
                    &mut bounce_sl[st_base_u16 + (2 * src + 1) * st_u16_elems
                        ..st_base_u16 + (2 * src + 2) * st_u16_elems],
                )
                .with_context(|| format!("bounce comp_sc_state slot {src}"))?;
                sc_dst.copy_from_slice(&snap.comp_sc_state[src]);
            }
        }
        let bounce_ptr = self
            .prefix_bounce_u16
            .as_ref()
            .expect("prefix_bounce_u16 allocated for full runner")
            .as_ptr();

        if use_tail_ring {
            for lid in 0..n_layers {
                let dst_off = (lid * max_kv_slots + seq_slot) * win_elems;
                let src_off = lid * win_elems;
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                    )]
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_cuda_memcpy_h2d(
                            self.scratch.window_kv.as_mut_ptr().add(dst_off).cast(),
                            bounce_ptr.add(src_off).cast(),
                            win_elems * 2,
                            s,
                        )
                    },
                    "prefix_restore_win_kv",
                )?;
            }
            if dspark_restored
                && let Some(ref mut dsp) = self.dspark {
                    for m_lid in 0..ds41::NUM_MTP_LAYERS {
                        let dst_off = (m_lid * max_kv_slots + seq_slot) * win_elems;
                        let src_off = win_total + m_lid * win_elems;
                        check_cuda(
                            #[expect(
                                clippy::multiple_unsafe_ops_per_block,
                                reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                            )]
                            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                            unsafe {
                                ffi::ds_cuda_memcpy_h2d(
                                    dsp.window_kv.as_mut_ptr().add(dst_off).cast(),
                                    bounce_ptr.add(src_off).cast(),
                                    win_elems * 2,
                                    s,
                                )
                            },
                            "prefix_restore_mtp_win_kv",
                        )?;
                    }
                }
        } else {
            // Reconstruct the exact 128-token sliding window `[win_start .. best_len)` across
            // at most two contiguous 128-token `WindowBlock`s via pinned `prefix_bounce_u16`!
            let bounce_mut_ptr = self
                .prefix_bounce_u16
                .as_mut()
                .expect("prefix_bounce_u16 allocated for full runner")
                .as_mut_ptr();
            let win_start = best_len.saturating_sub(PREFIX_WIN_BLOCK);
            let mut cur_p = win_start;
            while cur_p < best_len {
                let b_idx = cur_p / PREFIX_WIN_BLOCK;
                let b_end = ((b_idx + 1) * PREFIX_WIN_BLOCK).min(best_len);
                let n_tok = b_end - cur_p;
                let src_tok_off = cur_p % PREFIX_WIN_BLOCK;
                let dst_ring_off = cur_p % WINDOW_RING_CAP;
                let copy_elems = n_tok * ds41::HEAD_DIM;
                let copy_bytes = copy_elems * 2;
                let blk_pos = snap
                    .window_blocks
                    .binary_search_by_key(&b_idx, |&(idx, _)| idx)
                    .ok()
                    .with_context(|| {
                        format!("prefix restore missing WindowBlock {b_idx} for best_len={best_len}")
                    })?;
                let blk = &snap.window_blocks[blk_pos].1;

                for lid in 0..n_layers {
                    let b_off = lid * win_elems + dst_ring_off * ds41::HEAD_DIM;
                    let src_off = lid * blk_elems + src_tok_off * ds41::HEAD_DIM;
                    // SAFETY: `b_off + copy_elems <= win_total`, disjoint from `st_base_u16`.
                    let b_dst = unsafe {
                        std::slice::from_raw_parts_mut(bounce_mut_ptr.add(b_off), copy_elems)
                    };
                    b_dst.copy_from_slice(&blk.window_kv[src_off..src_off + copy_elems]);
                    let dst_off = (lid * max_kv_slots + seq_slot) * win_elems
                        + dst_ring_off * ds41::HEAD_DIM;
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                        )]
                        // SAFETY: pinned bounce slice stays live until `self.stream.sync()` below.
                        unsafe {
                            ffi::ds_cuda_memcpy_h2d(
                                self.scratch.window_kv.as_mut_ptr().add(dst_off).cast(),
                                bounce_mut_ptr.add(b_off).cast(),
                                copy_bytes,
                                s,
                            )
                        },
                        "prefix_restore_blk_win_kv",
                    )?;
                }
                if let (Some(dsp), Some(mtp_buf)) = (&mut self.dspark, &blk.mtp_window_kv) {
                    for m_lid in 0..ds41::NUM_MTP_LAYERS {
                        let b_off = win_total + m_lid * win_elems + dst_ring_off * ds41::HEAD_DIM;
                        let src_off = m_lid * blk_elems + src_tok_off * ds41::HEAD_DIM;
                        // SAFETY: `b_off + copy_elems <= win_total + mtp_total`, disjoint from `st_base_u16`.
                        let b_dst = unsafe {
                            std::slice::from_raw_parts_mut(bounce_mut_ptr.add(b_off), copy_elems)
                        };
                        b_dst.copy_from_slice(&mtp_buf[src_off..src_off + copy_elems]);
                        let dst_off = (m_lid * max_kv_slots + seq_slot) * win_elems
                            + dst_ring_off * ds41::HEAD_DIM;
                        check_cuda(
                            #[expect(
                                clippy::multiple_unsafe_ops_per_block,
                                reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                            )]
                            // SAFETY: pinned bounce slice stays live until `self.stream.sync()` below.
                            unsafe {
                                ffi::ds_cuda_memcpy_h2d(
                                    dsp.window_kv.as_mut_ptr().add(dst_off).cast(),
                                    bounce_mut_ptr.add(b_off).cast(),
                                    copy_bytes,
                                    s,
                                )
                            },
                            "prefix_restore_blk_mtp_win_kv",
                        )?;
                    }
                } else {
                    dspark_restored = false;
                }
                cur_p = b_end;
            }
        }

        if best_exact {
            for src in 0..3 {
                let st_off = seq_slot * st_elems;
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                    )]
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_cuda_memcpy_h2d(
                            self.scratch.comp_kv_state[src].as_mut_ptr().add(st_off).cast(),
                            bounce_ptr.add(st_base_u16 + (2 * src) * st_u16_elems).cast(),
                            st_elems * 4,
                            s,
                        )
                    },
                    "prefix_restore_comp_kv_st",
                )?;
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                    )]
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_cuda_memcpy_h2d(
                            self.scratch.comp_sc_state[src].as_mut_ptr().add(st_off).cast(),
                            bounce_ptr.add(st_base_u16 + (2 * src + 1) * st_u16_elems).cast(),
                            st_elems * 4,
                            s,
                        )
                    },
                    "prefix_restore_comp_sc_st",
                )?;
            }
        }

        // Either reuse `seq_slot`'s own already-resident immutable `compress_kv`/`index_k` in-place
        // (self-donor = 0.00 ms!), clone on GPU GDDR7 from a live donor slot (~0.3 ms at 64K vs
        // ~55 ms PCIe H2D!), or fall back to pinned-bounce H2D DMA from CPU.
        if donor_comp_slot == Some(seq_slot) {
            // Self-donor: `[0 .. best_len / ratio)` already matches `snap` bit-for-bit in GDDR7.
        } else if let Some(donor) = donor_comp_slot {
            for src in 0..4 {
                let ratio = if src < 3 { 2 } else { 1 };
                let clen = self.scratch.compress_max_lens[src];
                let comp_len = (best_len / ratio).min(clen);
                if comp_len == 0 {
                    continue;
                }
                match self.scratch.kv_dtype {
                    KvDtype::Bf16 => {
                        let c_elems = comp_len * ds41::HEAD_DIM;
                        let i_elems = comp_len * ds41::INDEX_HEAD_DIM;
                        let c_src_off = donor * clen * ds41::HEAD_DIM;
                        let c_dst_off = seq_slot * clen * ds41::HEAD_DIM;
                        let i_src_off = donor * clen * ds41::INDEX_HEAD_DIM;
                        let i_dst_off = seq_slot * clen * ds41::INDEX_HEAD_DIM;
                        check_cuda(
                            #[expect(
                                clippy::multiple_unsafe_ops_per_block,
                                reason = "pointer offsets and D2D copy are one stream operation"
                            )]
                            // SAFETY: disjoint per-slot ranges within UVM `compress_kv[src]`, bounded by `compress_max_lens[src]`.
                            unsafe {
                                ffi::ds_cuda_memcpy_default(
                                    self.scratch.compress_kv[src].as_mut_ptr().add(c_dst_off).cast(),
                                    self.scratch.compress_kv[src].as_ptr().add(c_src_off).cast(),
                                    c_elems * 2,
                                    s,
                                )
                            },
                            "prefix_restore_donor_compress_kv_d2d",
                        )?;
                        check_cuda(
                            #[expect(
                                clippy::multiple_unsafe_ops_per_block,
                                reason = "pointer offsets and D2D copy are one stream operation"
                            )]
                            // SAFETY: disjoint per-slot ranges within UVM `index_k[src]`, bounded by `compress_max_lens[src]`.
                            unsafe {
                                ffi::ds_cuda_memcpy_default(
                                    self.scratch.index_k[src].as_mut_ptr().add(i_dst_off).cast(),
                                    self.scratch.index_k[src].as_ptr().add(i_src_off).cast(),
                                    i_elems * 2,
                                    s,
                                )
                            },
                            "prefix_restore_donor_index_k_d2d",
                        )?;
                    }
                    KvDtype::Fp4 => {
                        let fp4_copies: [(*mut u8, *const u8, usize, &str); 4] = [
                            (
                                self.scratch.compress_kv_fp4[src].as_mut_ptr(),
                                self.scratch.compress_kv_fp4[src].as_ptr(),
                                COMP_KV_FP4_BYTES_PER_POS,
                                "prefix_restore_donor_compress_kv_fp4_d2d",
                            ),
                            (
                                self.scratch.compress_kv_sf[src].as_mut_ptr(),
                                self.scratch.compress_kv_sf[src].as_ptr(),
                                COMP_KV_SF_BYTES_PER_POS,
                                "prefix_restore_donor_compress_kv_sf_d2d",
                            ),
                            (
                                self.scratch.index_k_fp4[src].as_mut_ptr(),
                                self.scratch.index_k_fp4[src].as_ptr(),
                                INDEX_K_FP4_BYTES_PER_POS,
                                "prefix_restore_donor_index_k_fp4_d2d",
                            ),
                            (
                                self.scratch.index_k_sf[src].as_mut_ptr(),
                                self.scratch.index_k_sf[src].as_ptr(),
                                INDEX_K_SF_BYTES_PER_POS,
                                "prefix_restore_donor_index_k_sf_d2d",
                            ),
                        ];
                        for (dst_base, src_base, bpp, tag) in fp4_copies {
                            let dst_off = seq_slot * clen * bpp;
                            let src_off = donor * clen * bpp;
                            check_cuda(
                                #[expect(
                                    clippy::multiple_unsafe_ops_per_block,
                                    reason = "disjoint per-slot pointer offsets and D2D copy are one stream operation"
                                )]
                                // SAFETY: disjoint per-slot ranges within UVM FP4/SF buffers, bounded by `compress_max_lens[src]`.
                                unsafe {
                                    ffi::ds_cuda_memcpy_default(
                                        dst_base.add(dst_off).cast(),
                                        src_base.add(src_off).cast(),
                                        comp_len * bpp,
                                        s,
                                    )
                                },
                                tag,
                            )?;
                        }
                    }
                }
            }
        } else {
            // Pinned-bounce GPU DMA H2D of compress_kv & index_k straight into GDDR7-resident UVM pages!
            // Wait for preceding window_kv / comp_state H2D from `prefix_bounce_u16` before reusing it.
            self.stream.sync()?;
            let bounce_cap = self
                .prefix_bounce_u16
                .as_ref()
                .expect("prefix_bounce_u16 allocated for full runner")
                .len();
            let bounce_mut_ptr = self
                .prefix_bounce_u16
                .as_mut()
                .expect("prefix_bounce_u16 allocated for full runner")
                .as_mut_ptr();
            // Pack multiple small slices (e.g. all 6K compress_kv/index_k) into `prefix_bounce_u16`
            // before syncing so 6K restore runs in 1-2 pinned PCIe Gen5 DMA bursts (~1 ms total!).
            match (self.scratch.kv_dtype, &snap.compressed_kv) {
                (
                    KvDtype::Bf16,
                    CompressedKvSnap::Bf16 {
                        compress_kv,
                        index_k,
                    },
                ) => {
                    let mut bounce_used = 0usize;
                    for src in 0..4 {
                        let ratio = if src < 3 { 2 } else { 1 };
                        let clen = self.scratch.compress_max_lens[src];
                        let comp_len = (best_len / ratio).min(clen);
                        if comp_len == 0 {
                            continue;
                        }
                        let c_elems = comp_len * ds41::HEAD_DIM;
                        let i_elems = comp_len * ds41::INDEX_HEAD_DIM;
                        let c_dst_off = seq_slot * clen * ds41::HEAD_DIM;
                        let i_dst_off = seq_slot * clen * ds41::INDEX_HEAD_DIM;

                        let pairs: [(*mut u16, &[u16], &str); 2] = [
                            (
                                // SAFETY: `c_dst_off + c_elems` is bounded by `compress_max_lens[src]`.
                                unsafe { self.scratch.compress_kv[src].as_mut_ptr().add(c_dst_off) },
                                &compress_kv[src][..c_elems],
                                "prefix_restore_compress_kv_h2d",
                            ),
                            (
                                // SAFETY: `i_dst_off + i_elems` is bounded by `compress_max_lens[src]`.
                                unsafe { self.scratch.index_k[src].as_mut_ptr().add(i_dst_off) },
                                &index_k[src][..i_elems],
                                "prefix_restore_index_k_h2d",
                            ),
                        ];
                        for (dev_dst, host_src, tag) in pairs {
                            let mut done = 0usize;
                            while done < host_src.len() {
                                if bounce_used == bounce_cap {
                                    self.stream.sync()?;
                                    bounce_used = 0;
                                }
                                let n = (host_src.len() - done).min(bounce_cap - bounce_used);
                                // SAFETY: `bounce_used <= bounce_cap`, so `bounce_mut_ptr.add(bounce_used)` stays in bounds.
                                let bounce_slot = unsafe { bounce_mut_ptr.add(bounce_used) };
                                // SAFETY: `[bounce_used..bounce_used+n]` is unused by any in-flight H2D on `s`.
                                let dst_sl = unsafe { std::slice::from_raw_parts_mut(bounce_slot, n) };
                                dst_sl.copy_from_slice(&host_src[done..done + n]);
                                check_cuda(
                                    #[expect(
                                        clippy::multiple_unsafe_ops_per_block,
                                        reason = "pointer offsets and pinned H2D DMA are one stream operation"
                                    )]
                                    // SAFETY: pinned bounce slice stays untouched until `self.stream.sync()`.
                                    unsafe {
                                        ffi::ds_cuda_memcpy_h2d(
                                            dev_dst.add(done).cast(),
                                            bounce_slot.cast(),
                                            n * 2,
                                            s,
                                        )
                                    },
                                    tag,
                                )?;
                                bounce_used += n;
                                done += n;
                            }
                        }
                    }
                }
                (
                    KvDtype::Fp4,
                    CompressedKvSnap::Fp4 {
                        compress_kv_fp4,
                        compress_kv_sf,
                        index_k_fp4,
                        index_k_sf,
                    },
                ) => {
                    let bounce_cap_bytes = bounce_cap * 2;
                    let bounce_u8_ptr = bounce_mut_ptr.cast::<u8>();
                    let mut bounce_used = 0usize;
                    for src in 0..4 {
                        let ratio = if src < 3 { 2 } else { 1 };
                        let clen = self.scratch.compress_max_lens[src];
                        let comp_len = (best_len / ratio).min(clen);
                        if comp_len == 0 {
                            continue;
                        }
                        let slot_pos = seq_slot * clen;
                        let quads: [(*mut u8, &[u8], &str); 4] = [
                            (
                                // SAFETY: `slot_pos * 256 + comp_len * 256` is bounded by `compress_max_lens[src]`.
                                unsafe {
                                    self.scratch.compress_kv_fp4[src]
                                        .as_mut_ptr()
                                        .add(slot_pos * COMP_KV_FP4_BYTES_PER_POS)
                                },
                                &compress_kv_fp4[src][..comp_len * COMP_KV_FP4_BYTES_PER_POS],
                                "prefix_restore_compress_kv_fp4_h2d",
                            ),
                            (
                                // SAFETY: `slot_pos * 32 + comp_len * 32` is bounded by `compress_max_lens[src]`.
                                unsafe {
                                    self.scratch.compress_kv_sf[src]
                                        .as_mut_ptr()
                                        .add(slot_pos * COMP_KV_SF_BYTES_PER_POS)
                                },
                                &compress_kv_sf[src][..comp_len * COMP_KV_SF_BYTES_PER_POS],
                                "prefix_restore_compress_kv_sf_h2d",
                            ),
                            (
                                // SAFETY: `slot_pos * 64 + comp_len * 64` is bounded by `compress_max_lens[src]`.
                                unsafe {
                                    self.scratch.index_k_fp4[src]
                                        .as_mut_ptr()
                                        .add(slot_pos * INDEX_K_FP4_BYTES_PER_POS)
                                },
                                &index_k_fp4[src][..comp_len * INDEX_K_FP4_BYTES_PER_POS],
                                "prefix_restore_index_k_fp4_h2d",
                            ),
                            (
                                // SAFETY: `slot_pos * 4 + comp_len * 4` is bounded by `compress_max_lens[src]`.
                                unsafe {
                                    self.scratch.index_k_sf[src]
                                        .as_mut_ptr()
                                        .add(slot_pos * INDEX_K_SF_BYTES_PER_POS)
                                },
                                &index_k_sf[src][..comp_len * INDEX_K_SF_BYTES_PER_POS],
                                "prefix_restore_index_k_sf_h2d",
                            ),
                        ];
                        for (dev_dst, host_src, tag) in quads {
                            let mut done = 0usize;
                            while done < host_src.len() {
                                // Align each bounce slice to 16 bytes for optimal PCIe Gen5 DMA alignment.
                                bounce_used = bounce_used.next_multiple_of(16);
                                if bounce_used >= bounce_cap_bytes {
                                    self.stream.sync()?;
                                    bounce_used = 0;
                                }
                                let n = (host_src.len() - done).min(bounce_cap_bytes - bounce_used);
                                // SAFETY: `bounce_used < bounce_cap_bytes`, so `bounce_u8_ptr.add(bounce_used)` stays in bounds.
                                let bounce_slot = unsafe { bounce_u8_ptr.add(bounce_used) };
                                // SAFETY: `[bounce_used..bounce_used+n]` is unused by any in-flight H2D on `s`.
                                let dst_sl = unsafe { std::slice::from_raw_parts_mut(bounce_slot, n) };
                                dst_sl.copy_from_slice(&host_src[done..done + n]);
                                check_cuda(
                                    #[expect(
                                        clippy::multiple_unsafe_ops_per_block,
                                        reason = "pointer offset and pinned H2D DMA are one stream operation"
                                    )]
                                    // SAFETY: pinned bounce slice stays untouched until `self.stream.sync()`.
                                    unsafe {
                                        ffi::ds_cuda_memcpy_h2d(
                                            dev_dst.add(done).cast(),
                                            bounce_slot.cast(),
                                            n,
                                            s,
                                        )
                                    },
                                    tag,
                                )?;
                                bounce_used += n;
                                done += n;
                            }
                        }
                    }
                }
                _ => {
                    bail!(
                        "PrefixSnapshot compressed_kv dtype mismatch with runner kv_dtype ({:?})",
                        self.scratch.kv_dtype
                    );
                }
            }
        }

        // Inherit the restored snapshot's `Arc<WindowBlock>` prefix (zero copy!) and valid tail
        // bounds ONLY on rank 0 — TP followers never save snapshots or receive `reset_slot_prefix_blocks`,
        // so keeping `Arc<WindowBlock>` on followers would pin evicted snapshots indefinitely (H1).
        if self.tp.rank == 0 {
            let keep_blocks = (best_len / PREFIX_WIN_BLOCK).min(MAX_PREFIX_WIN_BLOCKS_PER_SNAP);
            let inherited: Vec<(usize, Arc<WindowBlock>)> = snap
                .window_blocks
                .iter()
                .take_while(|&&(bi, _)| bi < keep_blocks)
                .map(|(bi, blk)| (*bi, Arc::clone(blk)))
                .collect();
            if let Some(slot_v) = self.slot_win_blocks.get_mut(seq_slot) {
                *slot_v = inherited;
            }
            let slen = snap.prefix_tokens.len();
            if let Some(wf) = self.slot_win_valid_from.get_mut(seq_slot) {
                *wf = if use_tail_ring {
                    snap.tail_valid_from.max(slen.saturating_sub(WINDOW_RING_CAP))
                } else {
                    best_len.saturating_sub(PREFIX_WIN_BLOCK)
                };
            }
            if let Some(mr) = self.slot_mtp_valid_range.get_mut(seq_slot) {
                *mr = if dspark_restored {
                    let m_from = if use_tail_ring {
                        snap.mtp_tail_valid_from
                            .max(slen.saturating_sub(WINDOW_RING_CAP))
                    } else {
                        best_len.saturating_sub(PREFIX_WIN_BLOCK)
                    };
                    (m_from, best_len)
                } else {
                    (usize::MAX, 0)
                };
            }
        }

        self.stream.sync()?;
        Ok(dspark_restored)
    }

    /// GPU-local GDDR7 D2D broadcast of an already-populated slot's KV + compressor + MTP state
    /// into one or more peer `dst_slots` on this rank (1.8 TB/s local VRAM, ~0.25 ms at 64K
    /// instead of ~55 ms/slot redundant PCIe H2D!).
    pub(super) fn clone_slot_prefix_d2d_apply(
        &mut self,
        src_slot: usize,
        dst_slots: &[usize],
        best_len: usize,
        copy_comp_state: bool,
        copy_mtp: bool,
        skip_comp_mask: u64,
    ) -> Result<()> {
        let res = self.clone_slot_prefix_d2d_apply_inner(
            src_slot,
            dst_slots,
            best_len,
            copy_comp_state,
            copy_mtp,
            skip_comp_mask,
        );
        if res.is_err() {
            // Drain any in-flight async D2D copies before error recovery resets/reuses slots (H3).
            let _ = self.stream.sync();
        }
        res
    }

    #[expect(
        clippy::too_many_lines,
        reason = "D2D prefix broadcast copies window KV, MTP window KV, compressor state, and compressed KV/indexer slabs in one stream pass"
    )]
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "pre-existing internal D2D prefix-clone flags; preserved for caller parity"
    )]
    fn clone_slot_prefix_d2d_apply_inner(
        &mut self,
        src_slot: usize,
        dst_slots: &[usize],
        best_len: usize,
        copy_comp_state: bool,
        copy_mtp: bool,
        skip_comp_mask: u64,
    ) -> Result<()> {
        let n_layers = self.layers.len();
        let max_kv_slots = self.scratch.max_kv_slots;
        ensure!(
            src_slot < max_kv_slots,
            "clone_slot_prefix_d2d src_slot ({src_slot}) out of bounds [0, {max_kv_slots})"
        );
        let win_elems = WINDOW_RING_CAP * ds41::HEAD_DIM;
        let st_elems = COMP_STATE_RING * ds41::HEAD_DIM;
        let s = self.stream.raw();
        let mut did_copy = false;

        for &dst_slot in dst_slots {
            ensure!(
                dst_slot < max_kv_slots,
                "clone_slot_prefix_d2d dst_slot ({dst_slot}) out of bounds [0, {max_kv_slots})"
            );
            if dst_slot == src_slot {
                continue;
            }
            did_copy = true;
            for lid in 0..n_layers {
                let src_off = (lid * max_kv_slots + src_slot) * win_elems;
                let dst_off = (lid * max_kv_slots + dst_slot) * win_elems;
                check_cuda(
                    // SAFETY: `src_off` and `dst_off` are distinct live slot slices within `window_kv`.
                    unsafe {
                        ffi::ds_cuda_memcpy_d2d(
                            self.scratch.window_kv.as_mut_ptr().add(dst_off).cast(),
                            self.scratch.window_kv.as_ptr().add(src_off).cast(),
                            win_elems * 2,
                            s,
                        )
                    },
                    "prefix_clone_win_kv_d2d",
                )?;
            }
            if copy_mtp && let Some(ref mut dsp) = self.dspark {
                for m_lid in 0..ds41::NUM_MTP_LAYERS {
                    let src_off = (m_lid * max_kv_slots + src_slot) * win_elems;
                    let dst_off = (m_lid * max_kv_slots + dst_slot) * win_elems;
                    check_cuda(
                        // SAFETY: `src_off` and `dst_off` are distinct live slot slices within `dsp.window_kv`.
                        unsafe {
                            ffi::ds_cuda_memcpy_d2d(
                                dsp.window_kv.as_mut_ptr().add(dst_off).cast(),
                                dsp.window_kv.as_ptr().add(src_off).cast(),
                                win_elems * 2,
                                s,
                            )
                        },
                        "prefix_clone_mtp_win_kv_d2d",
                    )?;
                }
            }
            if copy_comp_state {
                for src in 0..3 {
                    let src_off = src_slot * st_elems;
                    let dst_off = dst_slot * st_elems;
                    check_cuda(
                        // SAFETY: `src_off` and `dst_off` are distinct live slot slices within `comp_kv_state`.
                        unsafe {
                            ffi::ds_cuda_memcpy_d2d(
                                self.scratch.comp_kv_state[src].as_mut_ptr().add(dst_off).cast(),
                                self.scratch.comp_kv_state[src].as_ptr().add(src_off).cast(),
                                st_elems * 4,
                                s,
                            )
                        },
                        "prefix_clone_comp_kv_st_d2d",
                    )?;
                    check_cuda(
                        // SAFETY: `src_off` and `dst_off` are distinct live slot slices within `comp_sc_state`.
                        unsafe {
                            ffi::ds_cuda_memcpy_d2d(
                                self.scratch.comp_sc_state[src].as_mut_ptr().add(dst_off).cast(),
                                self.scratch.comp_sc_state[src].as_ptr().add(src_off).cast(),
                                st_elems * 4,
                                s,
                            )
                        },
                        "prefix_clone_comp_sc_st_d2d",
                    )?;
                }
            }
            if dst_slot < 64 && (skip_comp_mask & (1u64 << dst_slot)) != 0 {
                continue;
            }
            for src in 0..4 {
                let ratio = if src < 3 { 2 } else { 1 };
                let clen = self.scratch.compress_max_lens[src];
                let comp_len = (best_len / ratio).min(clen);
                if comp_len == 0 {
                    continue;
                }
                match self.scratch.kv_dtype {
                    KvDtype::Bf16 => {
                        let c_elems = comp_len * ds41::HEAD_DIM;
                        let i_elems = comp_len * ds41::INDEX_HEAD_DIM;
                        let c_src_off = src_slot * clen * ds41::HEAD_DIM;
                        let c_dst_off = dst_slot * clen * ds41::HEAD_DIM;
                        let i_src_off = src_slot * clen * ds41::INDEX_HEAD_DIM;
                        let i_dst_off = dst_slot * clen * ds41::INDEX_HEAD_DIM;
                        check_cuda(
                            #[expect(
                                clippy::multiple_unsafe_ops_per_block,
                                reason = "disjoint per-slot pointer offsets and D2D copy are one stream operation"
                            )]
                            // SAFETY: disjoint per-slot ranges within UVM `compress_kv[src]`, bounded by `compress_max_lens[src]`.
                            unsafe {
                                ffi::ds_cuda_memcpy_default(
                                    self.scratch.compress_kv[src].as_mut_ptr().add(c_dst_off).cast(),
                                    self.scratch.compress_kv[src].as_ptr().add(c_src_off).cast(),
                                    c_elems * 2,
                                    s,
                                )
                            },
                            "prefix_clone_compress_kv_d2d",
                        )?;
                        check_cuda(
                            #[expect(
                                clippy::multiple_unsafe_ops_per_block,
                                reason = "disjoint per-slot pointer offsets and D2D copy are one stream operation"
                            )]
                            // SAFETY: disjoint per-slot ranges within UVM `index_k[src]`, bounded by `compress_max_lens[src]`.
                            unsafe {
                                ffi::ds_cuda_memcpy_default(
                                    self.scratch.index_k[src].as_mut_ptr().add(i_dst_off).cast(),
                                    self.scratch.index_k[src].as_ptr().add(i_src_off).cast(),
                                    i_elems * 2,
                                    s,
                                )
                            },
                            "prefix_clone_index_k_d2d",
                        )?;
                    }
                    KvDtype::Fp4 => {
                        let fp4_copies: [(*mut u8, *const u8, usize, &str); 4] = [
                            (
                                self.scratch.compress_kv_fp4[src].as_mut_ptr(),
                                self.scratch.compress_kv_fp4[src].as_ptr(),
                                COMP_KV_FP4_BYTES_PER_POS,
                                "prefix_clone_compress_kv_fp4_d2d",
                            ),
                            (
                                self.scratch.compress_kv_sf[src].as_mut_ptr(),
                                self.scratch.compress_kv_sf[src].as_ptr(),
                                COMP_KV_SF_BYTES_PER_POS,
                                "prefix_clone_compress_kv_sf_d2d",
                            ),
                            (
                                self.scratch.index_k_fp4[src].as_mut_ptr(),
                                self.scratch.index_k_fp4[src].as_ptr(),
                                INDEX_K_FP4_BYTES_PER_POS,
                                "prefix_clone_index_k_fp4_d2d",
                            ),
                            (
                                self.scratch.index_k_sf[src].as_mut_ptr(),
                                self.scratch.index_k_sf[src].as_ptr(),
                                INDEX_K_SF_BYTES_PER_POS,
                                "prefix_clone_index_k_sf_d2d",
                            ),
                        ];
                        for (dst_base, src_base, bpp, tag) in fp4_copies {
                            let dst_off = dst_slot * clen * bpp;
                            let src_off = src_slot * clen * bpp;
                            check_cuda(
                                #[expect(
                                    clippy::multiple_unsafe_ops_per_block,
                                    reason = "disjoint per-slot pointer offsets and D2D copy are one stream operation"
                                )]
                                // SAFETY: disjoint per-slot ranges within UVM FP4/SF buffers, bounded by `compress_max_lens[src]`.
                                unsafe {
                                    ffi::ds_cuda_memcpy_default(
                                        dst_base.add(dst_off).cast(),
                                        src_base.add(src_off).cast(),
                                        comp_len * bpp,
                                        s,
                                    )
                                },
                                tag,
                            )?;
                        }
                    }
                }
            }
        }
        if did_copy {
            self.stream.sync()?;
        }
        Ok(())
    }

    /// Apply one chosen `PrefixSnapshot` via H2D into `dst_slots[0]`, then D2D-broadcast locally
    /// on GDDR7 into `dst_slots[1..]` in a single TP4 round-trip.
    pub(super) fn restore_prefix_snapshot_batch_apply(
        &mut self,
        dst_slots: &[usize],
        snap: &PrefixSnapshot,
        best_len: usize,
        best_exact: bool,
        use_tail_ring: bool,
        donor_comp_slot: Option<usize>,
        skip_comp_mask: u64,
    ) -> Result<bool> {
        let Some((&first_slot, rest_slots)) = dst_slots.split_first() else {
            return Ok(false);
        };
        let dspark_restored = self.restore_prefix_snapshot_apply(
            first_slot,
            snap,
            best_len,
            best_exact,
            use_tail_ring,
            donor_comp_slot,
        )?;
        if !rest_slots.is_empty() {
            self.clone_slot_prefix_d2d_apply(
                first_slot,
                rest_slots,
                best_len,
                best_exact,
                dspark_restored,
                skip_comp_mask,
            )?;
            if self.tp.rank == 0 {
                let first_blocks = self
                    .slot_win_blocks
                    .get(first_slot)
                    .cloned()
                    .unwrap_or_default();
                let first_wf = self
                    .slot_win_valid_from
                    .get(first_slot)
                    .copied()
                    .unwrap_or(0);
                let first_mr = self
                    .slot_mtp_valid_range
                    .get(first_slot)
                    .copied()
                    .unwrap_or((usize::MAX, 0));
                for &dst_slot in rest_slots {
                    if let Some(slot_v) = self.slot_win_blocks.get_mut(dst_slot) {
                        *slot_v = first_blocks.clone();
                    }
                    if let Some(wf) = self.slot_win_valid_from.get_mut(dst_slot) {
                        *wf = first_wf;
                    }
                    if let Some(mr) = self.slot_mtp_valid_range.get_mut(dst_slot) {
                        *mr = first_mr;
                    }
                }
            }
        }
        Ok(dspark_restored)
    }

    /// Batch-restore newly admitted sequences sharing identical `(snap_idx, best_len, best_exact, use_tail_ring)`:
    /// H2D once into the first slot per group, then local GDDR7 D2D-clone into all peer slots!
    pub fn restore_prefix_snapshots_batch(
        &mut self,
        reqs: &[(usize, &[u32], &[ImageSpanKey], usize)],
    ) -> Result<Vec<Option<(usize, [i64; 3], bool)>>> {
        let mut results: Vec<Option<(usize, [i64; 3], bool)>> = vec![None; reqs.len()];
        if reqs.is_empty() {
            return Ok(results);
        }
        if self.is_probe_mode || self.prefix_cache.is_empty() {
            for &(seq_slot, _, _, min_restore_len) in reqs {
                if min_restore_len == 0 {
                    self.reset_slot_prefix_blocks(seq_slot);
                }
            }
            return Ok(results);
        }
        self.flush_async_prefill()?;

        let mut groups: Vec<((usize, usize, bool, bool), Vec<(usize, usize)>)> = Vec::new();
        for (req_i, &(seq_slot, prompt_tokens, image_keys, min_restore_len)) in reqs.iter().enumerate() {
            if prompt_tokens.len() <= 1 {
                if min_restore_len == 0 {
                    self.reset_slot_prefix_blocks(seq_slot);
                }
                continue;
            }
            let max_strict = prompt_tokens.len() - 1;
            let min_needed = min_restore_len.max(64);
            let mut best_idx: Option<usize> = None;
            let mut best_len = 0usize;
            let mut best_exact = false;

            for (i, (snap, _)) in self.prefix_cache.iter().enumerate() {
                let slen = snap.prefix_tokens.len();
                let raw_lcp = multimodal_common_prefix_len(
                    &snap.prefix_tokens,
                    &snap.image_spans,
                    prompt_tokens,
                    image_keys,
                );
                let lcp = clamp_outside_image_spans(
                    clamp_outside_image_spans(raw_lcp.min(max_strict), &snap.image_spans),
                    image_keys,
                );
                if lcp < min_needed {
                    continue;
                }
                let (cand_len, is_exact) = if lcp == slen {
                    (slen, true)
                } else {
                    let even_lcp = compute_partial_prefix_restore_len_blocks(
                        lcp,
                        snap.tail_valid_from,
                        &snap.window_blocks,
                        &snap.image_spans,
                        image_keys,
                    );
                    if even_lcp < min_needed {
                        continue;
                    }
                    (even_lcp, false)
                };
                if cand_len > best_len || (cand_len == best_len && is_exact && !best_exact) {
                    best_len = cand_len;
                    best_idx = Some(i);
                    best_exact = is_exact;
                }
            }
            let Some(idx) = best_idx else {
                if min_restore_len == 0 {
                    self.reset_slot_prefix_blocks(seq_slot);
                }
                continue;
            };
            let snap_tail_valid = self.prefix_cache[idx].0.tail_valid_from;
            let use_tail_ring = best_exact
                || best_len.saturating_sub(PREFIX_WIN_BLOCK) >= snap_tail_valid;
            let key = (idx, best_len, best_exact, use_tail_ring);
            if let Some((_, members)) = groups.iter_mut().find(|(k, _)| *k == key) {
                members.push((req_i, seq_slot));
            } else {
                groups.push((key, vec![(req_i, seq_slot)]));
            }
        }

        let pad_cid = self
            .engram_hasher
            .as_ref()
            .map_or(2, |h| h.pad_compressed_id());
        let engram_hasher = self.engram_hasher.clone();
        let prof = std::env::var_os("DS_PROFILE_STEP").is_some();

        for ((idx, best_len, best_exact, use_tail_ring), members) in groups {
            let _flight = FlightGuard::enter(
                self.metrics.as_ref(),
                FlightPhase::PrefixRestore,
                best_len,
            );
            let mut dst_slots: Vec<usize> = members.iter().map(|&(_, sl)| sl).collect();
            self.prefix_cache_clock += 1;
            let clock = self.prefix_cache_clock;
            let snap = {
                let entry = &mut self.prefix_cache[idx];
                entry.1 = clock;
                Arc::clone(&entry.0)
            };
            let hist = if best_exact {
                snap.engram_hist
            } else {
                let mut h = [pad_cid; 3];
                let h_start = best_len.saturating_sub(3);
                for &tid in &snap.prefix_tokens[h_start..best_len] {
                    let cid = engram_hasher
                        .as_deref()
                        .map_or(pad_cid, |eh| eh.compress_id(tid));
                    h = [h[1], h[2], cid];
                }
                h
            };

            // Detect any destination slot(s) that ALREADY hold `(snap.snap_id, >= best_len)` in
            // GDDR7 (self-donor = 0.00 ms for `compress_kv`+`index_k`!), promoting a self-donor
            // to `dst_slots[0]` so both H2D and redundant D2D copies are bypassed.
            let mut skip_comp_mask = 0u64;
            let mut self_donor_pos: Option<usize> = None;
            for (pos, &sl) in dst_slots.iter().enumerate() {
                if sl < 64
                    && let Some(Some((sid, dlen))) = self.slot_live_kv_prefix.get(sl)
                    && *sid == snap.snap_id
                    && *dlen >= best_len
                {
                    skip_comp_mask |= 1u64 << sl;
                    if self_donor_pos.is_none() {
                        self_donor_pos = Some(pos);
                    }
                }
            }
            if let Some(pos) = self_donor_pos
                && pos != 0
            {
                dst_slots.swap(0, pos);
            }
            let donor_comp_slot = if self_donor_pos.is_some() {
                Some(dst_slots[0])
            } else {
                self.slot_live_kv_prefix
                    .iter()
                    .enumerate()
                    .find_map(|(sl, tag)| match *tag {
                        Some((sid, dlen))
                            if !dst_slots.contains(&sl)
                                && sid == snap.snap_id
                                && dlen >= best_len =>
                        {
                            Some(sl)
                        }
                        _ => None,
                    })
            };
            for &sl in &dst_slots {
                self.reset_slot_prefix_blocks_keep_live_kv(sl);
                if !(sl < 64 && (skip_comp_mask & (1u64 << sl)) != 0)
                    && let Some(live) = self.slot_live_kv_prefix.get_mut(sl)
                {
                    *live = None;
                }
                self.record_slot_kv_high_water(sl, best_len);
            }
            let t_rest0 = if prof { Some(Instant::now()) } else { None };
            if let Some(ref followers) = self.tp_followers {
                followers.send_all(|| tp4::TpCmd::RestorePrefixSnapshotBatch {
                    dst_slots: dst_slots.clone(),
                    snap: Arc::clone(&snap),
                    best_len,
                    best_exact,
                    use_tail_ring,
                    donor_comp_slot,
                    skip_comp_mask,
                })?;
            }
            let apply_res = self.restore_prefix_snapshot_batch_apply(
                &dst_slots,
                &snap,
                best_len,
                best_exact,
                use_tail_ring,
                donor_comp_slot,
                skip_comp_mask,
            );
            let follow_res = if let Some(ref followers) = self.tp_followers {
                followers.wait_all()
            } else {
                Ok(())
            };
            let dspark_restored = match (apply_res, follow_res) {
                (Ok(v), Ok(())) => v,
                (Err(e), _) | (Ok(_), Err(e)) => return Err(e),
            };
            for &sl in &dst_slots {
                if let Some(live) = self.slot_live_kv_prefix.get_mut(sl) {
                    *live = Some((snap.snap_id, best_len));
                }
            }
            if let Some(t0) = t_rest0 {
                tracing::info!(
                    n_slots = dst_slots.len(),
                    first_slot = dst_slots[0],
                    donor_comp_slot,
                    skip_comp_mask,
                    best_len,
                    best_exact,
                    use_tail_ring,
                    dur_us = t0.elapsed().as_micros(),
                    "PROFILE_PREFIX_RESTORE_BATCH"
                );
            }
            for (req_i, _) in members {
                results[req_i] = Some((best_len, hist, dspark_restored));
            }
        }
        Ok(results)
    }

    /// Upgrade active peer slots sharing `snap_len` directly from a live GPU `src_slot` via
    /// GDDR7 D2D copy across all TP4 ranks (zero CPU RAM round-trip, zero PCIe H2D!).
    pub fn clone_live_slot_prefix_d2d(
        &mut self,
        src_slot: usize,
        dst_slots: &[usize],
        snap_len: usize,
        copy_mtp: bool,
    ) -> Result<bool> {
        if dst_slots.is_empty() || snap_len == 0 {
            return Ok(false);
        }
        self.flush_async_prefill()?;
        self.flush_pending_win_blocks()?;
        let prof = std::env::var_os("DS_PROFILE_STEP").is_some();
        let t0 = if prof { Some(Instant::now()) } else { None };
        let _flight = FlightGuard::enter(
            self.metrics.as_ref(),
            FlightPhase::PrefixRestore,
            snap_len,
        );

        let mtp_range = self
            .slot_mtp_valid_range
            .get(src_slot)
            .copied()
            .unwrap_or((usize::MAX, 0));
        let has_mtp = copy_mtp
            && self.dspark.is_some()
            && mtp_range.1 >= snap_len
            && mtp_range.0 <= snap_len.saturating_sub(PREFIX_WIN_BLOCK);

        for &dst_slot in dst_slots {
            if dst_slot != src_slot {
                self.reset_slot_prefix_blocks(dst_slot);
                self.record_slot_kv_high_water(dst_slot, snap_len);
            }
        }
        if let Some(ref followers) = self.tp_followers {
            followers.send_all(|| tp4::TpCmd::CloneSlotPrefixD2d {
                src_slot,
                dst_slots: dst_slots.to_vec(),
                best_len: snap_len,
                copy_comp_state: true,
                copy_mtp: has_mtp,
            })?;
        }
        let apply_res = self.clone_slot_prefix_d2d_apply(
            src_slot,
            dst_slots,
            snap_len,
            true,
            has_mtp,
            0,
        );
        let follow_res = if let Some(ref followers) = self.tp_followers {
            followers.wait_all()
        } else {
            Ok(())
        };
        match (apply_res, follow_res) {
            (Ok(()), Ok(())) => {}
            (Err(e), _) | (Ok(()), Err(e)) => return Err(e),
        }

        if self.tp.rank == 0 {
            let keep_blocks = (snap_len / PREFIX_WIN_BLOCK)
                .min(MAX_PREFIX_WIN_BLOCKS_PER_SNAP);
            let src_blocks: Vec<(usize, Arc<WindowBlock>)> = self
                .slot_win_blocks
                .get(src_slot)
                .map_or_default(|v| {
                    v.iter()
                        .take_while(|&&(bi, _)| bi < keep_blocks)
                        .map(|(bi, blk)| (*bi, Arc::clone(blk)))
                        .collect()
                });
            let src_wf = self
                .slot_win_valid_from
                .get(src_slot)
                .copied()
                .unwrap_or(0)
                .max(snap_len.saturating_sub(WINDOW_RING_CAP));
            let dst_mr = if has_mtp {
                (mtp_range.0.max(snap_len.saturating_sub(WINDOW_RING_CAP)), snap_len)
            } else {
                (usize::MAX, 0)
            };
            let src_live = self
                .slot_live_kv_prefix
                .get(src_slot)
                .copied()
                .flatten()
                .map(|(sid, slen)| (sid, slen.min(snap_len)));
            for &dst_slot in dst_slots {
                if dst_slot == src_slot {
                    continue;
                }
                if let Some(live) = self.slot_live_kv_prefix.get_mut(dst_slot) {
                    *live = src_live;
                }
                if let Some(slot_v) = self.slot_win_blocks.get_mut(dst_slot) {
                    *slot_v = src_blocks.clone();
                }
                if let Some(wf) = self.slot_win_valid_from.get_mut(dst_slot) {
                    *wf = src_wf;
                }
                if let Some(mr) = self.slot_mtp_valid_range.get_mut(dst_slot) {
                    *mr = dst_mr;
                }
            }
        }
        if let Some(t0) = t0 {
            tracing::info!(
                src_slot,
                n_dst = dst_slots.len(),
                snap_len,
                has_mtp,
                dur_us = t0.elapsed().as_micros(),
                "PROFILE_PREFIX_CLONE_D2D"
            );
        }
        Ok(has_mtp)
    }

    /// Fast boot warmup: capture ONLY the critical-path `B=1` + `DSpark` `draft`/`B=6` graphs
    /// (~0.3s with disk-cached cuBLASLt!), and enqueue all remaining batch/prefill graphs to warm
    /// incrementally on idle scheduler ticks *after* the HTTP server is already serving traffic!
    /// # Errors
    ///
    /// Propagates the devic, allocator, or shape error of the operation described above.
    pub fn warmup_real_b1(&mut self) -> Result<()> {
        let pad = self
            .engram_hasher
            .as_ref()
            .map_or(2, |h| h.pad_compressed_id());
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let max_b = self.scratch.max_batch.min(16);
        self.in_warmup = true;
        let warmup_res: Result<()> = (|| {
            let _ = self.forward_real_step(
                &[ds41::BOS_TOKEN_ID],
                &[0],
                &[0],
                &[[pad, pad, pad]],
                &[0.0],
                &[1.0],
                &mut rng,
            )?;
            if self.dspark.is_some() && max_b >= 6 {
                self.dspark_seed_kv(0, 0, 1)?;
                self.dspark_seed_kv(0, 0, 6)?;
                let _ = self.dspark_draft_5(0, 0, ds41::BOS_TOKEN_ID)?;
                let _ = self.forward_real_step(
                    &[ds41::BOS_TOKEN_ID; 6],
                    &[1, 2, 3, 4, 5, 6],
                    &[0; 6],
                    &[[pad, pad, pad]; 6],
                    &[0.0; 6],
                    &[1.0; 6],
                    &mut rng,
                )?;
            }
            Ok(())
        })();
        self.in_warmup = false;
        warmup_res?;
        self.reset_slot_prefix_blocks(0);

        // Queue remaining CUDA graphs & prefill strip cuBLASLt shapes for post-boot idle warming!
        self.idle_warmup_queue.clear();
        if let Some(ref dsp) = self.dspark {
            for &sb in &[2usize, 3, 4, 5, 8, 16] {
                if sb <= max_b {
                    self.idle_warmup_queue
                        .push_back(IdleWarmupTask::DsparkSeed(sb));
                }
            }
            for &nb in &[2usize, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16] {
                if let Some(ks) = super::dspark_batch_k_drafts(nb, self.scratch.max_batch)
                    && nb <= dsp.max_draft_streams_for(ks)
                    && nb * super::dspark_batch_block_size(ks) <= self.scratch.max_batch
                {
                    self.idle_warmup_queue
                        .push_back(IdleWarmupTask::DsparkBatchDraft(nb, ks));
                }
            }
        }
        for &wb in &[12usize, 15, 16, 8, 2, 3, 4, 5, 7, 9, 10, 11, 13, 14] {
            if wb <= max_b && !self.real_graphs.contains_key(&wb) {
                self.idle_warmup_queue
                    .push_back(IdleWarmupTask::DecodeGraph(wb));
            }
        }
        // Pre-warm high-concurrency & batched-DSpark verify decode CUDA graphs (`17..=max_batch`)
        // in idle background so C=8..32 bursts and B=3..16 DSpark verify shapes never stall!
        let full_max_b = self.scratch.max_batch;
        if full_max_b > 16 {
            for &wb in &[32usize, 30, 28, 24, 18, 27, 22, 26, 20, 64, 48, 36, 40, 44, 52, 56, 60] {
                if wb <= full_max_b && !self.real_graphs.contains_key(&wb) {
                    self.idle_warmup_queue
                        .push_back(IdleWarmupTask::DecodeGraph(wb));
                }
            }
            for wb in 17..=full_max_b {
                if !matches!(
                    wb,
                    32 | 30 | 28 | 24 | 18 | 27 | 22 | 26 | 20 | 64 | 48 | 36 | 40 | 44 | 52 | 56 | 60
                ) && !self.real_graphs.contains_key(&wb)
                {
                    self.idle_warmup_queue
                        .push_back(IdleWarmupTask::DecodeGraph(wb));
                }
            }
        }
        for &pb in &[1usize, 2, 4, 8, 16] {
            if pb <= max_b {
                self.idle_warmup_queue
                    .push_back(IdleWarmupTask::PrefillSmallGraph(pb));
            }
        }
        if let Some(max_pm) = self.prefill_scratch.as_ref().map(|p| p.max_m) {
            for &pm in &[8192usize, 4096, 2048, 1024, 512, 256, 128, 64] {
                if pm <= max_pm {
                    self.idle_warmup_queue
                        .push_back(IdleWarmupTask::PrefillLargeStrip(pm));
                }
            }
        }

        if let Some(ref followers) = self.tp_followers {
            followers.send_all(|| tp4::TpCmd::ZeroKvCaches)?;
        }
        let local_res = self.zero_kv_caches_local();
        let follow_res = if let Some(ref followers) = self.tp_followers {
            followers.wait_all()
        } else {
            Ok(())
        };
        local_res.and(follow_res)?;
        self.slot_kv_high_water.fill(0);
        self.slot_live_kv_prefix.fill(None);
        self.pending_discarded_vram_bytes = 0;
        self.pending_discarded_vram_at = None;
        self.last_observed_free_vram_bytes = None;
        // Refresh physical GDDR7 KV capacity after CUDA graph captures & workspaces are resident.
        self.recompute_kv_vram_capacity_blocks();
        Ok(())
    }

    pub(super) fn zero_kv_caches_local(&mut self) -> Result<()> {
        self.stream.sync()?;
        if let Some(ref mut ps) = self.prefill_scratch {
            for bank in &mut ps.input_banks {
                bank.in_flight = false;
                bank.in_flight_images.clear();
            }
            ps.input_bank_idx = 0;
            ps.prefetched_engram = None;
        }
        self.flush_pending_win_blocks()?;
        self.prefill_swap_tick = 0;
        self.scratch.d_layer_uva_miss.as_mut_slice().fill(-1);
        self.scratch.d_layer_used_mask.as_mut_slice().fill(0);
        for layer in &mut self.layers {
            layer.uva_miss_hits.fill(0);
            layer.expert_activity.fill(0);
            layer.expert_last_seen.fill(0);
        }
        if let Some(ref mut dsp) = self.dspark {
            dsp.window_kv.zero_async(&self.stream)?;
        }
        self.scratch.window_kv.zero_async(&self.stream)?;
        // Demand-paged ATS BF16 compress_kv / index_k are strictly write-before-read from pos=0.
        // In native FP4 mode, zero the 8K prefault window of all 4 FP4/SF buffers across active
        // slots so stale quantized payloads/scales never linger across clean resets.
        if !self.is_probe_mode && self.scratch.kv_dtype == KvDtype::Fp4 {
            let n_slots = count_i32(self.max_active_slots.min(self.scratch.max_kv_slots));
            if n_slots > 0 {
                for src in 0..4 {
                    let ratio = if src < 3 { 2 } else { 1 };
                    let clen = self.scratch.compress_max_lens[src];
                    let pf_comp = (GPU_PREFAULT_TOKS / ratio).min(clen);
                    let fp4_targets: [(*mut u8, usize, &str); 4] = [
                        (
                            self.scratch.compress_kv_fp4[src].as_mut_ptr(),
                            COMP_KV_FP4_BYTES_PER_POS,
                            "zero_kv_compress_kv_fp4",
                        ),
                        (
                            self.scratch.compress_kv_sf[src].as_mut_ptr(),
                            COMP_KV_SF_BYTES_PER_POS,
                            "zero_kv_compress_kv_sf",
                        ),
                        (
                            self.scratch.index_k_fp4[src].as_mut_ptr(),
                            INDEX_K_FP4_BYTES_PER_POS,
                            "zero_kv_index_k_fp4",
                        ),
                        (
                            self.scratch.index_k_sf[src].as_mut_ptr(),
                            INDEX_K_SF_BYTES_PER_POS,
                            "zero_kv_index_k_sf",
                        ),
                    ];
                    for (ptr, bpp, tag) in fp4_targets {
                        check_cuda(
                            // SAFETY: `ptr` points into a live `UvaAtsBuf<u8>` sized for
                            // `max_kv_slots * clen * bpp` bytes (`n_slots <= max_kv_slots`,
                            // `pf_comp <= clen`), queued in stream order on `self.stream`.
                            unsafe {
                                ffi::ds_zero_u8_strided(
                                    ptr,
                                    clen * bpp,
                                    pf_comp * bpp,
                                    n_slots,
                                    self.stream.raw(),
                                )
                            },
                            tag,
                        )?;
                    }
                }
            }
        }
        for buf in &mut self.scratch.comp_kv_state { buf.zero_async(&self.stream)?; }
        for buf in &mut self.scratch.comp_sc_state { buf.zero_async(&self.stream)?; }
        self.stream.sync()?;
        Ok(())
    }

    #[inline]
    /// Reports whether a deferred post-boot graph warmup item is still queued.
    pub fn has_pending_idle_warmup(&self) -> bool {        !self.idle_warmup_queue.is_empty()
    }

    /// Execute ONE deferred post-boot warmup item (~25-40 ms) while the scheduler is idle.
    /// Immediately preemptible between items when any HTTP request arrives.
    /// # Errors
    ///
    /// Propagates the devic, allocator, or shape error of the operation described above.
    pub fn warmup_next_idle_task(&mut self) -> Result<bool> {
        if self.idle_warmup_queue.is_empty() {
            return Ok(false);
        }
        // Drain any background hot-swap DMA before disabling hot-swap commits during warmup (`HIGH-4a`).
        if !self.pending_swaps.is_empty() {
            self.swap_stream.sync()?;
            self.commit_completed_hot_swaps()?;
        }
        let Some(task) = self.idle_warmup_queue.pop_front() else {
            return Ok(false);
        };
        // Clear any stale one-shot decode/readout flags before running idle warmup tasks (`HIGH-1`).
        self.logit_mask_rows = 0;
        self.force_full_logits = false;
        self.capture_readout_hidden = false;
        let pad = self
            .engram_hasher
            .as_ref()
            .map_or(2, |h| h.pad_compressed_id());
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        self.in_warmup = true;
        let res: Result<()> = match task {
            IdleWarmupTask::DsparkSeed(sb) => self.dspark_seed_kv(0, 0, sb),
            IdleWarmupTask::DsparkBatchDraft(nb, ks) => {
                let items = vec![(0i32, 0i32, ds41::BOS_TOKEN_ID); nb];
                self.dspark_draft_batch_greedy(&items, ks).map(|_| ())
            }
            IdleWarmupTask::DecodeGraph(wb) => {
                if self.real_graphs.contains_key(&wb) {
                    Ok(())
                } else {
                    let tids = vec![ds41::BOS_TOKEN_ID; wb];
                    let pos: Vec<i32> = (0..count_i32(wb)).collect();
                    let slots = vec![0i32; wb];
                    let hists = vec![[pad, pad, pad]; wb];
                    let temps = vec![0.0f32; wb];
                    let top_ps = vec![1.0f32; wb];
                    self.forward_real_step(&tids, &pos, &slots, &hists, &temps, &top_ps, &mut rng)
                        .map(|_| ())
                }
            }
            IdleWarmupTask::PrefillSmallGraph(pb) => {
                if self.real_prefill_graphs.contains_key(&pb) {
                    Ok(())
                } else {
                    let tids = vec![ds41::BOS_TOKEN_ID; pb];
                    let pos: Vec<i32> = (0..count_i32(pb)).collect();
                    let slots = vec![0i32; pb];
                    let hists = vec![[pad, pad, pad]; pb];
                    self.forward_real_prefill_step(&tids, &pos, &slots, &hists)
                }
            }
            IdleWarmupTask::PrefillLargeStrip(pm) => {
                let tids = vec![ds41::BOS_TOKEN_ID; pm];
                self.forward_real_prefill_large(
                    0,
                    0,
                    &tids,
                    None,
                    [pad, pad, pad],
                    0.0,
                    1.0,
                    true,
                    pm,
                    None,
                    None,
                    &mut rng,
                )
                .map(|_| ())
            }
        };
        self.in_warmup = false;
        self.flush_async_prefill()?;
        self.reset_slot_prefix_blocks(0);
        self.scratch.d_layer_uva_miss.as_mut_slice().fill(-1);
        self.scratch.d_layer_used_mask.as_mut_slice().fill(0);
        res?;
        if self.idle_warmup_queue.is_empty() {
            self.recompute_kv_vram_capacity_blocks();
        }
        Ok(true)
    }

    /// Per-op microsecond breakdown of Layer 0 for exact bottleneck localization.
    /// # Errors
    ///
    /// Propagates the devic, allocator, or shape error of the operation described above.
    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    /// Profiles the Layer-0 launcher sequence at batch `b` and returns the per-step microsecund
    /// timings.
    ///
    /// # Errors
    ///
    /// Propagates the devic error of the timed launchers and of the stream syncronisation.
    ///
    /// # Panics
    ///
    /// Panics when `b` leaves `1..=max_batch`, or when the runner was not fully loaded.
    pub fn profile_layer0(&mut self, b: usize) -> Result<Vec<(&'static str, f64)>> {        let tids = vec![100u32; b];
        let pos = vec![64i32; b];
        // Warmup once
        let _ = self.forward_step(&tids, &pos)?;

        let d = count_i32(ds41::HIDDEN_SIZE);
        let hc = count_i32(ds41::HC_MULT);
        let s = self.stream.raw();
        let layer = &self.layers[0];
        let iters = 20usize;

        let mut out = Vec::new();
        let pos_uva = self.step_arena.alloc_slice_copy(&pos).expect("arena");
        let mut win_idxs = self.step_arena.new_vec_with_capacity::<i32>(b * 8);
        for _ in 0..b {
            for t in 0..8 {
                win_idxs.push(t);
            }
        }

        macro_rules! time_op {
            ($label:expr, $body:expr) => {{
                for _ in 0..3 {
                    // SAFETY: warmup primes cuBLASLt plan selection before timing begins.
                    check_cuda(unsafe { $body }, $label)?;
                }
                self.stream.sync()?;
                let t0 = Instant::now();
                for _ in 0..iters {
                    // SAFETY: each timed kernel receives the live buffers of its bench case, which outlive the timing loop, and runs on the stream they were created on.
                    check_cuda(unsafe { $body }, $label)?;
                }
                self.stream.sync()?;
                out.push(($label, t0.elapsed().as_secs_f64() * 1e6 / size_f64(iters)));
            }};
        }

        time_op!(
            "hc_attn_sinkhorn",
            ffi::ds_hc_mixes_sinkhorn_bf16(
                self.scratch.h_hc.as_ptr(),
                layer.hc_attn_fn.as_ptr(),
                layer.hc_attn_scale.as_ptr(),
                layer.hc_attn_base.as_ptr(),
                self.scratch.next_pre_mix.as_mut_ptr(),
                self.scratch.post_mix.as_mut_ptr(),
                self.scratch.comb_mix.as_mut_ptr(),
                count_i32(b),
                d,
                hc,
                count_i32(ds41::HC_SINKHORN_ITERS),
                ds41::RMS_NORM_EPS,
                ds41::HC_EPS,
                s,
            )
        );
        time_op!(
            "hc_pre",
            ffi::ds_hc_pre_bf16(
                self.scratch.h_hc.as_ptr(),
                self.scratch.pre_mix.as_ptr(),
                self.scratch.h_flat.as_mut_ptr(),
                count_i32(b),
                d,
                hc,
                s,
            )
        );
        time_op!(
            "rmsnorm",
            ffi::ds_rmsnorm_bf16(
                self.scratch.h_flat.as_ptr(),
                layer.attn_norm.as_ptr(),
                self.scratch.h_norm.as_mut_ptr(),
                count_i32(b),
                d,
                ds41::RMS_NORM_EPS,
                s,
            )
        );
        time_op!(
            "wq_a_kv_lt",
            ffi::ds_cublaslt_mxfp8_gemm_bf16(
                self.scratch.h_norm.as_ptr(),
                layer.wq_a_kv.weight.as_ptr(),
                layer.wq_a_kv.scale_swizzled.as_ptr(),
                self.scratch.qr.as_mut_ptr(),
                count_i32(b),
                count_i32(layer.wq_a_kv.n),
                count_i32(layer.wq_a_kv.k),
                s,
            )
        );
        time_op!(
            "wq_b_lt",
            ffi::ds_cublaslt_mxfp8_gemm_bf16(
                self.scratch.qr.as_ptr(),
                layer.wq_b.weight.as_ptr(),
                layer.wq_b.scale_swizzled.as_ptr(),
                self.scratch.q.as_mut_ptr(),
                count_i32(b),
                count_i32(layer.wq_b.n),
                count_i32(layer.wq_b.k),
                s,
            )
        );
        time_op!(
            "sparse_mla_8",
            ffi::ds_sparse_mla_attn_bf16(
                self.scratch.q.as_ptr(),
                self.scratch.window_kv.as_ptr(),
                layer.attn_sink.as_ptr(),
                win_idxs.as_ptr(),
                self.scratch.attn_out.as_mut_ptr(),
                count_i32(b),
                count_i32(ds41::NUM_ATTENTION_HEADS),
                count_i32(ds41::HEAD_DIM),
                8,
                size_f32(ds41::HEAD_DIM).sqrt().recip(),
                s,
            )
        );
        time_op!(
            "grouped_wo_a_lt",
            ffi::ds_cublaslt_grouped_wo_a_mxfp8(
                self.scratch.attn_out.as_ptr(),
                layer.wo_a.weight.as_ptr(),
                layer.wo_a.scale_swizzled.as_ptr(),
                self.scratch.o_lora.as_mut_ptr(),
                count_i32(b),
                count_i32(ds41::O_GROUPS),
                count_i32(ds41::O_LORA_RANK),
                count_i32(ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS),
                s,
            )
        );
        time_op!(
            "wo_b_lt",
            ffi::ds_cublaslt_mxfp8_gemm_bf16(
                self.scratch.o_lora.as_ptr(),
                layer.wo_b.weight.as_ptr(),
                layer.wo_b.scale_swizzled.as_ptr(),
                self.scratch.sub_out.as_mut_ptr(),
                count_i32(b),
                count_i32(layer.wo_b.n),
                count_i32(layer.wo_b.k),
                s,
            )
        );
        time_op!(
            "hc_post",
            ffi::ds_hc_post_bf16(
                self.scratch.sub_out.as_ptr(),
                self.scratch.h_hc.as_ptr(),
                self.scratch.post_mix.as_ptr(),
                self.scratch.comb_mix.as_ptr(),
                self.scratch.h_hc_alt.as_mut_ptr(),
                count_i32(b),
                d,
                hc,
                s,
            )
        );
        time_op!(
            "moe_gate_lt",
            ffi::ds_cublaslt_bf16_gemm_f32(
                self.scratch.h_norm.as_ptr(),
                layer.gate_weight.as_ptr(),
                self.scratch.gate_logits.as_mut_ptr(),
                count_i32(b),
                count_i32(ds41::N_ROUTED_EXPERTS),
                d,
                s,
            )
        );
        time_op!(
            "shared_w13_lt",
            ffi::ds_cublaslt_mxfp8_gemm_bf16(
                self.scratch.h_norm.as_ptr(),
                layer.shared_w13.weight.as_ptr(),
                layer.shared_w13.scale_swizzled.as_ptr(),
                self.scratch.ffn_gate.as_mut_ptr(),
                count_i32(b),
                count_i32(layer.shared_w13.n),
                count_i32(layer.shared_w13.k),
                s,
            )
        );
        time_op!(
            "shared_w2_lt",
            ffi::ds_cublaslt_mxfp8_gemm_bf16(
                self.scratch.ffn_act.as_ptr(),
                layer.shared_w2.weight.as_ptr(),
                layer.shared_w2.scale_swizzled.as_ptr(),
                self.scratch.sub_out.as_mut_ptr(),
                count_i32(b),
                count_i32(layer.shared_w2.n),
                count_i32(layer.shared_w2.k),
                s,
            )
        );
        let n_loaded = count_i32(layer.n_routed_experts);
        time_op!(
            "moe_grouped_mxfp4",
            ffi::ds_moe_grouped_mxfp4_forward(
                self.scratch.h_norm.as_ptr(),
                layer.expert_ptr_table.as_ptr(),
                self.scratch.moe_indices.as_ptr(),
                self.scratch.moe_weights.as_ptr(),
                self.scratch.moe_act.as_mut_ptr(),
                self.scratch.sub_out_f32.as_mut_ptr(),
                self.scratch.moe_w2_partial_f32.as_mut_ptr(),
                self.scratch.moe_group_ws.as_mut_ptr(),
                self.scratch.sub_out.as_mut_ptr(),
                count_i32(b),
                count_i32(ds41::NUM_EXPERTS_PER_TOK),
                n_loaded,
                d,
                count_i32(self.moe_inter_local),
                ds41::SWIGLU_LIMIT,
                s,
            )
        );
        drop(win_idxs);
        let _ = pos_uva;
        self.step_arena.reset();
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use crate::vision::ImageSpanKey;

    use super::{
        MAX_PREFIX_WIN_BLOCKS_PER_SNAP, PREFIX_WIN_BLOCK, compute_partial_prefix_restore_len,
        should_capture_win_block,
    };
    use crate::model::prefill_completed_window_blocks;

    #[test]
    fn test_sparse_prefix_checkpoints_cover_1m() {
        let blocks_1m: Vec<usize> = (0..MAX_PREFIX_WIN_BLOCKS_PER_SNAP)
            .filter(|&b| should_capture_win_block(b))
            .collect();
        // 128 dense (0..16K) + 56 mid (16K..131K, stride 2K) + 224 far (131K..1M, stride 4K) = 408.
        assert_eq!(blocks_1m.len(), 408, "1M tiered sparse checkpoints must capture 408 blocks");
        assert!(blocks_1m.len() <= 410, "1M tiered sparse checkpoint count must stay <= 410");
        assert!(
            !should_capture_win_block(MAX_PREFIX_WIN_BLOCKS_PER_SNAP),
            "blocks at or past 1M (block 8192) must not be captured"
        );

        // Exact alignment at 16K (16,384), 131K (131,072), 512K (524,288), and 1M (1,048,576).
        for &(tok_boundary, label) in &[
            (16_384usize, "16K"),
            (131_072usize, "131K"),
            (524_288usize, "512K"),
            (1_048_576usize, "1M"),
        ] {
            let b_idx = tok_boundary / PREFIX_WIN_BLOCK - 1;
            assert!(should_capture_win_block(b_idx), "{label} boundary must be a checkpoint");
            assert_eq!(
                compute_partial_prefix_restore_len(tok_boundary, usize::MAX, &blocks_1m, &[], &[]),
                tok_boundary,
                "exact restore at {label} checkpoint must hit {tok_boundary}"
            );
        }

        // Arbitrary divergence points in the 131K..1M sparse tier must land within <= 4096 tokens.
        for &div_pos in &[150_000usize, 475_000usize, 990_000usize] {
            let restored = compute_partial_prefix_restore_len(div_pos, usize::MAX, &blocks_1m, &[], &[]);
            assert!(restored > 0 && restored <= div_pos, "restored {restored} out of (0..={div_pos}]");
            assert!(
                div_pos - restored <= 4_096,
                "sparse 4K restore at {div_pos} landed too far back at {restored}"
            );
            assert!(
                restored.is_multiple_of(PREFIX_WIN_BLOCK),
                "sparse tier restore {restored} must align to a 128-token checkpoint block"
            );
            let b_idx = restored / PREFIX_WIN_BLOCK - 1;
            assert!(
                blocks_1m.binary_search(&b_idx).is_ok(),
                "restored checkpoint block {b_idx} must exist in blocks_1m"
            );
        }

        // Dense region (0..16,384) still restores arbitrary even positions (e.g., 10,002).
        assert_eq!(
            compute_partial_prefix_restore_len(10_003, usize::MAX, &blocks_1m, &[], &[]),
            10_002,
            "dense region <= 16K must preserve arbitrary even-token partial restore"
        );

        // Image span straddling 147,456 (block 1151) must clamp cleanly to 143,360 (block 1119).
        let img = ImageSpanKey { start: 147_400, end: 147_600, hash: [9, 9] };
        assert_eq!(
            compute_partial_prefix_restore_len(150_000, usize::MAX, &blocks_1m, &[img], &[img]),
            143_360,
            "image span straddling 147,456 checkpoint must step back to 143,360"
        );

        // Batch prefill capture over 8K chunks in sparse tiers produces strictly ascending checkpoints.
        assert_eq!(
            prefill_completed_window_blocks(128, 16_384, 8_192, 100_000, MAX_PREFIX_WIN_BLOCKS_PER_SNAP),
            vec![143, 159, 175, 191],
            "16K..24K chunk must capture only 2K-aligned checkpoints"
        );
        assert_eq!(
            prefill_completed_window_blocks(1024, 131_072, 8_192, 1_048_576, MAX_PREFIX_WIN_BLOCKS_PER_SNAP),
            vec![1055, 1087],
            "131K..139K chunk must capture only 4K-aligned checkpoints"
        );
    }
}
