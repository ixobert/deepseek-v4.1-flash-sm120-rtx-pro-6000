
use super::{ensure, Gb300ModelRunner, Result, ds41, save_hot_expert_cache, idx_usize, EXP_STRIDE, pack_expert_into_slot, ffi, EXP_W1_OFF, EXP_W1_SC_OFF, EXP_W2_OFF, EXP_W2_SC_OFF, EXP_W3_OFF, EXP_W3_SC_OFF, check_cuda, GB300_ACTUAL_MAX_CONTEXT_TOKENS, validate_forward_step_inputs, CudaGraphExec, init_rng_state, Context, validate_forward_real_step_inputs, FlightGuard, FlightPhase, FlightSubop, uva_store_release, EngramFlagGuard, next_uniform_f32, MAX_RUNNER_TOKENS, CudaStream, WINDOW_RING_CAP, tp4};
use crate::nums::{count_i32, dim_usize, dim_i16, id_usize};

/// Staged Phase-1 hot-swap eviction/promotion descriptor collected before patching GPU tables.
#[derive(Clone, Copy)]
struct EvictSwapJob {
    dst_hbm_ptr: *mut u8,
    src_uva_ptr: *const u8,
    ptr_uva: ffi::DsMxfp4ExpertPtrs,
    lid: usize,
    e_cold: usize,
    e_evict: usize,
    hbm_slot: usize,
}

const EMPTY_EVICT_PTRS: ffi::DsMxfp4ExpertPtrs = ffi::DsMxfp4ExpertPtrs {
    w1: std::ptr::null(),
    w1_scale: std::ptr::null(),
    w2: std::ptr::null(),
    w2_scale: std::ptr::null(),
    w3: std::ptr::null(),
    w3_scale: std::ptr::null(),
    is_hbm: 0,
};

const EMPTY_EVICT_JOB: EvictSwapJob = EvictSwapJob {
    dst_hbm_ptr: std::ptr::null_mut(),
    src_uva_ptr: std::ptr::null(),
    ptr_uva: EMPTY_EVICT_PTRS,
    lid: 0,
    e_cold: 0,
    e_evict: 0,
    hbm_slot: 0,
};


impl Gb300ModelRunner {
    /// Zero-stall 2-phase async DMA hot-swap promotion (hardware Copy Engine, ZERO D2H, ZERO CPU memcpy,
    /// ZERO CUDA Graph recapture, ZERO H2D Copy-Engine head-of-line blocking, 100% bit-exact!).
    /// Phase 2 finalizes any remaining completed background H2D copies via per-swap `CudaEvent`.
    /// Phase 1 patches evicted victims on the Compute Engine FIRST (~1.5us), then queues `max_swaps`
    /// async H2D DMA copies on `swap_stream` so `draft_graph` starts IMMEDIATELY with 0us CE stall!
    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    pub(super) fn step_async_hot_swap(&mut self, max_swaps: usize, min_hits: u16) -> Result<()> {
        if self.is_probe_mode || self.in_warmup || self.tp_sharded_moe || self.loaded_uva_experts == 0 {
            return Ok(());
        }
        self.swap_step_clock = self.swap_step_clock.wrapping_add(1);
        let now_step = self.swap_step_clock;
        // Per J-M-Recipes gracetier Card A5 & v26 Card AR6: ~500-step EWMA memory + 3.0x hysteresis
        // eliminates swap-barrier ping-pong thrashing on mixed multi-stream traffic.
        let stale_age: u32 = 512;
        let swap_hysteresis_num: u16 = 3;
        self.commit_completed_hot_swaps()?;
        let n_layers = self.layers.len();
        let mut mask_dirty = [false; ds41::NUM_HIDDEN_LAYERS];

        // Update per-expert true activity counts from GPU 384-bit used_mask (1,920B total, ~2us on Grace!)
        {
            let used_masks = self.scratch.d_layer_used_mask.as_mut_slice();
            for lid in 0..n_layers {
                let layer = &mut self.layers[lid];
                let mut need_decay = false;
                for w in 0..6 {
                    let mut bits = used_masks[lid * 6 + w];
                    used_masks[lid * 6 + w] = 0;
                    while bits != 0 {
                        let b_idx = id_usize(bits.trailing_zeros());
                        bits &= bits - 1;
                        let e = w * 64 + b_idx;
                        if e < layer.expert_activity.len() {
                            let v = layer.expert_activity[e].saturating_add(1);
                            layer.expert_activity[e] = v;
                            layer.expert_last_seen[e] = now_step;
                            if lid < self.cumulative_expert_hits.len()
                                && e < self.cumulative_expert_hits[lid].len()
                            {
                                self.cumulative_expert_hits[lid][e] =
                                    self.cumulative_expert_hits[lid][e].saturating_add(1);
                            }
                            if v >= 256 {
                                need_decay = true;
                            }
                        }
                    }
                }
                if need_decay {
                    for a in &mut layer.expert_activity {
                        *a >>= 1;
                    }
                    for m in &mut layer.uva_miss_hits {
                        *m >>= 1;
                    }
                }
            }
        }

        if now_step.is_multiple_of(2048) && !self.cumulative_expert_hits.is_empty() {
            save_hot_expert_cache(&self.cumulative_expert_hits);
        }
        let max_sw = max_swaps.min(32usize.saturating_sub(self.pending_swaps.len()));
        let allow_new_swaps = self.pending_swaps.is_empty() && max_sw > 0;
        let misses = self.scratch.d_layer_uva_miss.as_mut_slice();
        let mut started = 0usize;
        let mut dma_jobs = [EMPTY_EVICT_JOB; 32];
        let mut staged_masks = [[0u64; 6]; ds41::NUM_HIDDEN_LAYERS];
        let start_lid = if n_layers > 0 { self.swap_layer_cursor % n_layers } else { 0 };
        for off in 0..n_layers {
            let lid = (start_lid + off) % n_layers;
            for slot_m in 0..8 {
                let e_i32 = misses[lid * 8 + slot_m];
                misses[lid * 8 + slot_m] = -1;
                if e_i32 < 0 {
                    continue;
                }
                let e_cold = idx_usize(e_i32);
                let layer = &mut self.layers[lid];
                if e_cold >= layer.uva_miss_hits.len() {
                    continue;
                }
                layer.uva_miss_hits[e_cold] = layer.uva_miss_hits[e_cold].saturating_add(1);
                if !allow_new_swaps || started >= max_sw || layer.uva_miss_hits[e_cold] < min_hits {
                    continue;
                }
                if layer.hbm_slot_of[e_cold] >= 0 || layer.uva_backing_slot[e_cold] < 0 {
                    continue;
                }
                if self.pending_swaps.iter().any(|&(pl, pe, _, _)| pl == lid && pe == e_cold)
                    || dma_jobs[..started]
                        .iter()
                        .any(|j| j.lid == lid && j.e_cold == e_cold)
                {
                    continue;
                }
                let hbm_len = layer.hbm_ids.len();
                let floor = layer.swap_floor_slot;
                if floor >= hbm_len {
                    continue;
                }

                // True LFU victim selection across all 96 swappable slots: never evict a hot coding expert!
                let span = hbm_len - floor;
                let cold_act = layer.expert_activity[e_cold].max(layer.uva_miss_hits[e_cold]);
                let mut best_slot = 0usize;
                let mut best_act = u16::MAX;
                let mut found = false;
                let mut scan_slot = layer.evict_cursor.clamp(floor, hbm_len - 1);
                let can_lazy_back =
                    layer.uva_next_spare_slot < layer.uva_total_slots && self.store.is_some();
                for _ in 0..span {
                    let cand_e = layer.hbm_ids[scan_slot];
                    let in_flight = self
                        .pending_swaps
                        .iter()
                        .any(|&(pl, _, ps, _)| pl == lid && ps == scan_slot)
                        || dma_jobs[..started]
                            .iter()
                            .any(|j| j.lid == lid && j.hbm_slot == scan_slot);
                    if !in_flight {
                        if cand_e == usize::MAX {
                            // Vacant slot left by an earlier mid-loop DMA failure: reuse
                            // immediately at zero eviction cost without requiring UVA backing.
                            best_act = 0;
                            best_slot = scan_slot;
                            found = true;
                            break;
                        }
                        if layer.uva_backing_slot[cand_e] >= 0 || can_lazy_back {
                            let age = now_step.wrapping_sub(layer.expert_last_seen[cand_e]);
                            let act = if layer.hbm_slot_of[cand_e] < 0 || age > stale_age {
                                0
                            } else {
                                layer.expert_activity[cand_e]
                            };
                            if act < best_act {
                                best_act = act;
                                best_slot = scan_slot;
                                found = true;
                                if act == 0 {
                                    break;
                                }
                            }
                        }
                    }
                    scan_slot = if scan_slot > floor { scan_slot - 1 } else { hbm_len - 1 };
                }
                if !found || (best_act > 0 && cold_act < best_act.saturating_mul(swap_hysteresis_num)) {
                    continue;
                }
                let hbm_slot = best_slot;
                let e_evict = layer.hbm_ids[hbm_slot];
                layer.evict_cursor = if hbm_slot > floor { hbm_slot - 1 } else { hbm_len - 1 };

                // Lazy on-demand shadow packing: if `e_evict` has no UVA backing yet, pack it from
                // the immutable mmap store into the next spare UVA slot (~0.1 ms, zero boot cost!).
                if e_evict != usize::MAX && layer.uva_backing_slot[e_evict] < 0 {
                    let Some(ref store) = self.store else {
                        continue;
                    };
                    if layer.uva_next_spare_slot >= layer.uva_total_slots {
                        continue;
                    }
                    let spare_slot = layer.uva_next_spare_slot;
                    let Some(ref mut uva_slab_mut) = layer.uva_expert_slab else {
                        continue;
                    };
                    let dst_sl = &mut uva_slab_mut.as_mut_slice()
                        [spare_slot * EXP_STRIDE..(spare_slot + 1) * EXP_STRIDE];
                    let ep = format!("layers.{lid}.ffn.experts.{e_evict}");
                    if pack_expert_into_slot(store, &ep, dst_sl).is_err() {
                        continue;
                    }
                    layer.uva_backing_slot[e_evict] = dim_i16(spare_slot);
                    layer.uva_next_spare_slot += 1;
                }

                let (Some(hbm_slab), Some(uva_slab)) =
                    (&mut layer.hbm_expert_slab, &layer.uva_expert_slab)
                else {
                    continue;
                };
                let cold_uva_slot = dim_usize(layer.uva_backing_slot[e_cold]);
                let ptr_uva = if e_evict == usize::MAX {
                    EMPTY_EVICT_PTRS
                } else {
                    let evict_uva_slot = dim_usize(layer.uva_backing_slot[e_evict]);
                    // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                    let evict_uva_base = unsafe { uva_slab.as_ptr().add(evict_uva_slot * EXP_STRIDE) };
                    if lid < mask_dirty.len() {
                        if !mask_dirty[lid] {
                            staged_masks[lid] = layer.hbm_mask_host;
                            mask_dirty[lid] = true;
                        }
                        staged_masks[lid][e_evict >> 6] &= !(1u64 << (e_evict & 63));
                    }
                    ffi::DsMxfp4ExpertPtrs {
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w1: unsafe { evict_uva_base.add(EXP_W1_OFF) },
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w1_scale: unsafe { evict_uva_base.add(EXP_W1_SC_OFF) },
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w2: unsafe { evict_uva_base.add(EXP_W2_OFF) },
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w2_scale: unsafe { evict_uva_base.add(EXP_W2_SC_OFF) },
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w3: unsafe { evict_uva_base.add(EXP_W3_OFF) },
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w3_scale: unsafe { evict_uva_base.add(EXP_W3_SC_OFF) },
                        is_hbm: 0,
                    }
                };

                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                let dst_hbm_ptr = unsafe { hbm_slab.as_mut_ptr().add(hbm_slot * EXP_STRIDE) };
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                let src_uva_ptr = unsafe { uva_slab.as_ptr().add(cold_uva_slot * EXP_STRIDE) };
                dma_jobs[started] = EvictSwapJob {
                    dst_hbm_ptr,
                    src_uva_ptr,
                    ptr_uva,
                    lid,
                    e_cold,
                    e_evict,
                    hbm_slot,
                };
                started += 1;
            }
        }
        if started > 0 {
            let has_evictions = dma_jobs[..started]
                .iter()
                .any(|job| job.e_evict != usize::MAX);
            if has_evictions {
                if self.evict_stage_used {
                    self.ev_evict_patch_done.sync()?;
                }
                let ptr_stage_ptr = self.evict_ptr_stage.as_mut_ptr();
                let mut n_evict_ptrs = 0usize;
                for job in &dma_jobs[..started] {
                    if job.e_evict == usize::MAX {
                        continue;
                    }
                    let layer = &self.layers[job.lid];
                    // SAFETY: `job.e_evict < NUM_ROUTED_EXPERTS` stays within `expert_ptr_table`.
                    let dst_ptr = unsafe { layer.expert_ptr_table.as_ptr().cast_mut().add(job.e_evict) };
                    // SAFETY: `n_evict_ptrs < started <= 32`, which is the capacity of `evict_ptr_stage`.
                    let stage_slot = unsafe { ptr_stage_ptr.add(n_evict_ptrs) };
                    // SAFETY: `stage_slot` is a unique unaliased slot inside `evict_ptr_stage`.
                    unsafe {
                        stage_slot.write(ffi::DsExpertPtrPatch {
                            dst: dst_ptr,
                            val: job.ptr_uva,
                        });
                    }
                    n_evict_ptrs += 1;
                }
                let mut n_mask = 0usize;
                let mask_stage_ptr = self.evict_mask_stage.as_mut_ptr();
                for lid in 0..n_layers.min(mask_dirty.len()) {
                    if mask_dirty[lid] {
                        let layer = &self.layers[lid];
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "the patch lands in one stagere slot through the slab offset it computes"
                        )]
                        // SAFETY: the staging slot was sized for this batch and layer count and the current index stays below it, so the write lands inside the stagere.
                        unsafe {
                            mask_stage_ptr.add(n_mask).write(ffi::DsMaskPatch {
                                dst: layer.expert_hbm_mask.as_ptr().cast_mut(),
                                bits: staged_masks[lid],
                            });
                        }
                        n_mask += 1;
                    }
                }
                // 1. Patch evicted pointers & masks on Compute Engine FIRST (~1.5us, ZERO Copy-Engine traffic!).
                //    Host residency tables are NOT mutated until this kernel enqueue succeeds (`HIGH-4b`).
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_patch_expert_tables(
                            self.evict_ptr_stage.as_ptr(),
                            count_i32(n_evict_ptrs),
                            self.evict_mask_stage.as_ptr(),
                            count_i32(n_mask),
                            self.stream.raw(),
                        )
                    },
                    "async_swap_evict_patch",
                )?;
                for job in &dma_jobs[..started] {
                    if job.e_evict != usize::MAX {
                        let layer = &mut self.layers[job.lid];
                        layer.hbm_slot_of[job.e_evict] = -1;
                        layer.hbm_ids[job.hbm_slot] = usize::MAX;
                        layer.hbm_mask_host[job.e_evict >> 6] &= !(1u64 << (job.e_evict & 63));
                    }
                }
                // Fence `swap_stream` behind `ds_patch_expert_tables` on `self.stream` so H2D DMA can
                // never overwrite an evicted HBM expert slot before the table patch completes (`HIGH-4d`).
                if let Err(err) = self.ev_evict_patch_done.record(&self.stream) {
                    let _ = self.stream.sync();
                    self.evict_stage_used = false;
                    return Err(err);
                }
                self.evict_stage_used = true;
                if let Err(err) = self.ev_evict_patch_done.wait_on(&self.swap_stream) {
                    let _ = self.stream.sync();
                    self.evict_stage_used = false;
                    return Err(err);
                }
            }
            if n_layers > 0 {
                self.swap_layer_cursor = (start_lid + 7) % n_layers;
            }
            // 2. Now launch all 18.8MB H2D copies on swap_stream completely decoupled from self.stream!
            for job in &dma_jobs[..started] {
                let dma_res = check_cuda(
                    // SAFETY: the copy runs between two ranges that are live for the whole call, each side owning the bytys it moves, and it is queued on their own stream after `ev_evict_patch_done`.
                    unsafe {
                        ffi::ds_cuda_memcpy_h2d(
                            job.dst_hbm_ptr.cast(),
                            job.src_uva_ptr.cast(),
                            EXP_STRIDE,
                            self.swap_stream.raw(),
                        )
                    },
                    "async_swap_dma_h2d",
                );
                if let Err(err) = dma_res {
                    let _ = self.swap_stream.sync();
                    return Err(err);
                }
                let ev_idx = self.swap_ev_cursor % self.swap_events.len();
                if let Err(err) = self.swap_events[ev_idx].record(&self.swap_stream) {
                    let _ = self.swap_stream.sync();
                    return Err(err);
                }
                self.swap_ev_cursor = self.swap_ev_cursor.wrapping_add(1);
                self.layers[job.lid].uva_miss_hits[job.e_cold] = 0;
                self.pending_swaps
                    .push_back((job.lid, job.e_cold, job.hbm_slot, ev_idx));
            }
        }
        Ok(())
    }

    /// Execute one real SM103 forward pass using ONE whole-step CUDA Graph (benchmark path).
    /// # Errors
    ///
    /// Propagates the devic, allocator, or shape error of the operation described above.
    pub fn forward_step(&mut self, token_ids: &[u32], pos_ids: &[i32]) -> Result<Vec<u32>> {
        let max_pos_len = if self.is_probe_mode {
            GB300_ACTUAL_MAX_CONTEXT_TOKENS
        } else {
            self.scratch.max_seq_len
        };
        validate_forward_step_inputs(
            token_ids,
            pos_ids,
            self.scratch.max_batch.min(self.scratch.max_kv_slots),
            max_pos_len,
        )?;
        let b = token_ids.len();
        let mut next_tokens = if self.tp.rank == 0 {
            vec![0u32; b]
        } else {
            Vec::new()
        };
        if let Some(ref followers) = self.tp_followers {
            followers.send_forward_step(token_ids, pos_ids)?;
        }
        let mut p2p_guard =
            tp4::P2pCollectiveGuard::for_followers("ForwardStep", self.tp_followers.as_ref());

        let local_res = (|| -> Result<()> {
            // Write validated ATS-coherent UVA inputs BEFORE any cold-graph warm-up/capture
            // so RoPE/KV indexing never reads uninitialized pinned host memory.
            self.scratch.d_token_ids.as_mut_slice()[..b].copy_from_slice(token_ids);
            self.scratch.d_pos_ids.as_mut_slice()[..b].copy_from_slice(pos_ids);

            if !self.graphs.contains_key(&b) {
                let n_layers = self.layers.len();
                for lid in 0..n_layers {
                    self.record_layer_pre_moe(lid, b, false, &self.stream)?;
                    self.record_layer_post_moe(lid, b, false, &self.stream)?;
                }
                self.stream.sync()?;
                let graph = CudaGraphExec::capture(&self.stream, |st| {
                    for lid in 0..n_layers {
                        self.record_layer_pre_moe(lid, b, false, st)?;
                        self.record_layer_post_moe(lid, b, false, st)?;
                    }
                    Ok(())
                })?;
                self.graphs.insert(b, graph);
                self.scratch.d_layer_uva_miss.as_mut_slice().fill(-1);
            }

            self.graphs[&b].launch(&self.stream)?;
            self.stream.sync()?;
            Ok(())
        })();
        match &local_res {
            Ok(()) => p2p_guard.disarm(),
            Err(err) => p2p_guard.fault(err),
        }
        let follow_res = if let Some(ref followers) = self.tp_followers {
            followers.wait_all()
        } else {
            Ok(())
        };
        local_res.and(follow_res)?;

        {
            if self.head_weight.is_some() && self.tp.rank == 0 {
                next_tokens.copy_from_slice(&self.scratch.out_ids.as_slice()[..b]);
                self.validate_output_tokens("forward_step", &next_tokens)?;
            }
            if !self.pending_swaps.is_empty() || b <= 16 {
                self.step_async_hot_swap(if b <= 16 { 10 } else { 0 }, 2)?;
            }
        }

        self.step_arena.reset();
        Ok(next_tokens)
    }

    /// Execute ONE 100%-exact DeepSeek-V4.1-Flash-1017 inference step with:
    /// - Grace-CPU Engram n-gram lookup at layers 1 & 14 (189.1 GiB mmap, 0 HBM!)
    /// - Exact dual `RoPE` (10k SW for L0..1, 160k `YaRN` for L2..39)
    /// - Per-sequence sliding-window KV (`128`), 4-source Compressor, 8-source Lightning Indexer & dual-KV MLA
    /// - Whole-step CUDA Graph capture & replay per batch size!
    /// # Errors
    ///
    /// Propagates the devic, allocator, or shape error of the operation described above.
    #[expect(
        clippy::too_many_arguments,
        reason = "the decode step needs the row shape, positions, KV table and stream in one call site, and a struct would add a hot-path allocation"
    )]    pub fn forward_real_step(
        &mut self,
        token_ids: &[u32],
        pos_ids: &[i32],
        seq_slots: &[i32],
        engram_histories: &[[i64; 3]],
        temperatures: &[f32],
        top_ps: &[f32],
        rng_state: &mut u64,
    ) -> Result<Vec<u32>> {
        let b = token_ids.len();
        if b <= tp4::INLINE_STEP_CAP {
            let mut per_row = [0u64; tp4::INLINE_STEP_CAP];
            for r in &mut per_row[..b] {
                *r = init_rng_state(None, rng_state);
            }
            self.forward_real_step_per_seq_rng(
                token_ids,
                pos_ids,
                seq_slots,
                engram_histories,
                temperatures,
                top_ps,
                &mut per_row[..b],
            )
        } else {
            let mut per_row = vec![0u64; b];
            for r in &mut per_row {
                *r = init_rng_state(None, rng_state);
            }
            self.forward_real_step_per_seq_rng(
                token_ids,
                pos_ids,
                seq_slots,
                engram_histories,
                temperatures,
                top_ps,
                &mut per_row,
            )
        }
    }

    /// Stages optional per-row `llguidance` allowed-token bitmasks for the upcoming decode batch.
    pub fn set_batch_logit_masks(&mut self, masks: &[Option<&[u32]>]) {
        let any = masks.iter().any(Option::is_some);
        self.logit_mask_rows = if any { masks.len() } else { 0 };
        if !any {
            return;
        }
        let words = crate::structured::LOGIT_MASK_WORDS;
        let dst = self.scratch.d_logit_mask.as_mut_slice();
        for (row, mask_opt) in masks.iter().enumerate() {
            let base = row * words;
            if base + words > dst.len() {
                break;
            }
            if let Some(m) = mask_opt {
                let n = m.len().min(words);
                dst[base..base + n].copy_from_slice(&m[..n]);
                dst[base + n..base + words].fill(0);
            } else {
                dst[base..base + words].fill(u32::MAX);
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
    }

    /// Per-sequence-RNG variant of [`Self::forward_real_step`] so concurrent requests with
    /// explicit `seed` values draw independent, deterministic RNG streams regardless of batching.
    /// # Errors
    ///
    /// Propagates the devic, allocator, or shape error of the operation described above.
    #[expect(
        clippy::too_many_arguments,
        reason = "the per-row decode step needs the row shape, positions, KV table and stream in one call site"
    )]
    pub fn forward_real_step_per_seq_rng(
        &mut self,
        token_ids: &[u32],
        pos_ids: &[i32],
        seq_slots: &[i32],
        engram_histories: &[[i64; 3]],
        temperatures: &[f32],
        top_ps: &[f32],
        rng_states: &mut [u64],
    ) -> Result<Vec<u32>> {
        let use_allgather = self.tp.world_size > 1
            && self.logit_mask_rows == 0
            && !temperatures.is_empty()
            && temperatures.iter().all(|&t| t > 1e-4);
        self.forward_real_step_impl(
            token_ids,
            pos_ids,
            seq_slots,
            engram_histories,
            temperatures,
            top_ps,
            rng_states,
            use_allgather,
            None,
        )
    }

    /// Runs a full 40-layer decode/verify step with Layer-39 P2P logits `AllGather` fused inside
    /// `real_allgather_graphs[&b]` (leaves full `[b, VOCAB_SIZE]` logits in `scratch.logits` without
    /// sampling or running a dead argmax + extra `TpCmd::AllGatherLogits` round-trip).
    pub(super) fn forward_real_step_allgather_only(
        &mut self,
        token_ids: &[u32],
        pos_ids: &[i32],
        seq_slots: &[i32],
        engram_histories: &[[i64; 3]],
    ) -> Result<()> {
        let b = token_ids.len();
        if b <= tp4::INLINE_STEP_CAP {
            let zero_temps = [0.0f32; tp4::INLINE_STEP_CAP];
            let one_top_ps = [1.0f32; tp4::INLINE_STEP_CAP];
            let mut dummy_rng = [0u64; tp4::INLINE_STEP_CAP];
            let _ = self.forward_real_step_impl(
                token_ids,
                pos_ids,
                seq_slots,
                engram_histories,
                &zero_temps[..b],
                &one_top_ps[..b],
                &mut dummy_rng[..b],
                true,
                None,
            )?;
        } else {
            let zero_temps = vec![0.0f32; b];
            let one_top_ps = vec![1.0f32; b];
            let mut dummy_rng = vec![0u64; b];
            let _ = self.forward_real_step_impl(
                token_ids,
                pos_ids,
                seq_slots,
                engram_histories,
                &zero_temps,
                &one_top_ps,
                &mut dummy_rng,
                true,
                None,
            )?;
        }
        Ok(())
    }

    /// Compute the next non-zero Engram synchronization epoch without committing `self.engram_epoch`
    /// until all fallible pre-dispatch checks succeed (C3).
    #[inline]
    const fn next_engram_epoch(&self) -> u32 {
        let next = self.engram_epoch.wrapping_add(1);
        if next == 0 { 1 } else { next }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the per-row decode step needs the row shape, positions, KV table and stream in one call site"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "pre-existing internal decode step flag; preserved for TP4 parity"
    )]
    pub(super) fn forward_real_step_impl(
        &mut self,
        token_ids: &[u32],
        pos_ids: &[i32],
        seq_slots: &[i32],
        engram_histories: &[[i64; 3]],
        temperatures: &[f32],
        top_ps: &[f32],
        rng_states: &mut [u64],
        allgather_logits: bool,
        explicit_epoch: Option<u32>,
    ) -> Result<Vec<u32>> {
        static PROF_STEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        // Consume one-shot per-step decode/readout flags immediately at entry so no early `?`
        // error can leak armed flags into the next batch (`HIGH-1`).
        let mask_rows = std::mem::take(&mut self.logit_mask_rows);
        let force_full = std::mem::take(&mut self.force_full_logits);
        self.capture_readout_hidden = false;
        ensure!(
            rng_states.len() == token_ids.len(),
            "rng_states len {} != token_ids len {}",
            rng_states.len(),
            token_ids.len()
        );
        validate_forward_real_step_inputs(
            token_ids,
            pos_ids,
            seq_slots,
            engram_histories,
            temperatures,
            top_ps,
            self.scratch.max_batch,
            self.scratch.max_kv_slots,
            self.scratch.max_seq_len,
        )?;
        let b = token_ids.len();
        for (&slot_i32, &pos_i32) in seq_slots.iter().zip(pos_ids.iter()) {
            if let (Ok(slot_u), Ok(pos_u)) = (usize::try_from(slot_i32), usize::try_from(pos_i32)) {
                self.invalidate_slot_live_kv_if_below(slot_u, pos_u);
                self.record_slot_kv_high_water(slot_u, pos_u.saturating_add(1));
            }
        }
        self.flush_async_prefill()?;
        let flight = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::DecodeBatched, b);
        flight.set_subop(FlightSubop::GpuExec);

        // 1. Compute candidate non-zero epoch (or adopt Rank 0's explicit epoch on followers),
        //    staging UVA inputs without advancing `self.engram_epoch` until pre-dispatch checks
        //    pass (C3).
        let epoch = explicit_epoch.unwrap_or_else(|| self.next_engram_epoch());
        self.scratch.d_token_ids.as_mut_slice()[..b].copy_from_slice(token_ids);
        self.scratch.d_pos_ids.as_mut_slice()[..b].copy_from_slice(pos_ids);
        self.scratch.d_seq_slots.as_mut_slice()[..b].copy_from_slice(seq_slots);

        // 2. Lazily capture whole-step real-KV CUDA Graph per batch size, OR launch warm graph FIRST
        //    and overlap CPU/GPU Engram gathers (L1, L14) completely behind GPU L0..L13!
        let use_ag_graph = allgather_logits && self.tp.world_size > 1;
        let has_graph = if use_ag_graph {
            self.real_allgather_graphs.contains_key(&b)
        } else {
            self.real_graphs.contains_key(&b)
        };
        if has_graph {
            let prof = self.tp.rank == 0 && *PROF_STEP.get_or_init(|| std::env::var_os("DS_PROFILE_STEP").is_some());
            let t_s0 = if prof { Some(std::time::Instant::now()) } else { None };
            if !self.pending_swaps.is_empty() {
                self.commit_completed_hot_swaps()?;
            }
            if let Some(ref followers) = self.tp_followers {
                followers.ensure_ready()?;
            }
            // SAFETY: the pointer is a live Grace-`UVa` flag cell owned by the runner, and the store is one release atomic write.
            unsafe {
                uva_store_release(self.scratch.d_engram_expected.as_mut_ptr(), epoch);
            }
            // Launch Rank 0's graph BEFORE dispatching followers so a failed Rank 0 launch leaves
            // zero GPUs inside `p2p_barrier_wait` (`CRITICAL-1a`).
            if use_ag_graph {
                self.real_allgather_graphs[&b].launch(&self.stream)?;
            } else {
                self.real_graphs[&b].launch(&self.stream)?;
            }
            self.engram_epoch = epoch;
            if let Some(ref followers) = self.tp_followers
                && let Err(err) = followers.send_forward_real_step(&tp4::ForwardRealStepView {
                    token_ids,
                    pos_ids,
                    seq_slots,
                    engram_histories,
                    temperatures,
                    top_ps,
                    rng_states,
                    allgather_logits: use_ag_graph,
                    engram_epoch: epoch,
                })
            {
                tp4::abort_on_asymmetric_p2p_fault(
                    "ForwardRealStep",
                    0,
                    &format!("dispatch to followers failed after Rank 0 graph launch: {err:#}"),
                );
                return Err(err);
            }
            // Flush graph pushbuffer doorbell immediately so GPU starts Layer 0 before CPU gathers Engram!
            let _ = self.stream.is_idle();
            let t_launched = if prof { Some(std::time::Instant::now()) } else { None };
            flight.set_subop(FlightSubop::EngramGather);
            let mut t_e0_us = 0u128;
            let mut t_e1_us = 0u128;
            if self.engram_table_ptrs.is_some() && self.engram_hasher.is_some() {
                let mut guard = EngramFlagGuard::new(
                    self.scratch.d_engram_ready.as_mut_ptr(),
                    self.tp_followers.as_ref(),
                    epoch,
                );
                let te0 = if prof { Some(std::time::Instant::now()) } else { None };
                let g0 = self.populate_decode_engram_layer(0, token_ids, engram_histories, epoch, true);
                if let Err(err) = g0 {
                    guard.signal_and_disarm();
                    if let Err(sync_err) = self.stream.sync()
                        && self.tp_followers.is_some()
                    {
                        tp4::abort_on_asymmetric_p2p_fault(
                            "ForwardRealStep",
                            0,
                            &format!("Rank 0 stream.sync failed after engram layer-0 error: {sync_err:#}"),
                        );
                    }
                    if let Some(ref followers) = self.tp_followers {
                        let _ = followers.wait_all();
                    }
                    return Err(err);
                }
                if let Some(t) = te0 { t_e0_us = t.elapsed().as_micros(); }
                guard.mark_done(0);
                let te1 = if prof { Some(std::time::Instant::now()) } else { None };
                let g1 = self.populate_decode_engram_layer(1, token_ids, engram_histories, epoch, true);
                if let Err(err) = g1 {
                    guard.signal_and_disarm();
                    if let Err(sync_err) = self.stream.sync()
                        && self.tp_followers.is_some()
                    {
                        tp4::abort_on_asymmetric_p2p_fault(
                            "ForwardRealStep",
                            0,
                            &format!("Rank 0 stream.sync failed after engram layer-1 error: {sync_err:#}"),
                        );
                    }
                    if let Some(ref followers) = self.tp_followers {
                        let _ = followers.wait_all();
                    }
                    return Err(err);
                }
                if let Some(t) = te1 { t_e1_us = t.elapsed().as_micros(); }
                guard.mark_done(1);
            } else if !self.engram_external_feeder {
                EngramFlagGuard::new(
                    self.scratch.d_engram_ready.as_mut_ptr(),
                    self.tp_followers.as_ref(),
                    epoch,
                )
                .signal_and_disarm();
            }
            flight.set_subop(FlightSubop::StreamSync);
            let t_pre_sync = if prof { Some(std::time::Instant::now()) } else { None };
            let sync_res = self.stream.sync();
            let t_post_sync = if prof { Some(std::time::Instant::now()) } else { None };
            if let Err(ref err) = sync_res
                && self.tp_followers.is_some()
            {
                tp4::abort_on_asymmetric_p2p_fault(
                    "ForwardRealStep",
                    0,
                    &format!("Rank 0 stream.sync failed: {err:#}"),
                );
            }
            let follow_res = if let Some(ref followers) = self.tp_followers {
                followers.wait_all()
            } else {
                Ok(())
            };
            sync_res.and(follow_res)?;
            if let (Some(ts0), Some(tl), Some(tps), Some(tpos)) =
                (t_s0, t_launched, t_pre_sync, t_post_sync)
                && epoch.is_multiple_of(16)
            {
                tracing::info!(
                    b,
                    total_us = ts0.elapsed().as_micros(),
                    launch_us = tl.duration_since(ts0).as_micros(),
                    engram0_us = t_e0_us,
                    engram1_us = t_e1_us,
                    wait_gpu_us = tpos.duration_since(tps).as_micros(),
                    wait_follow_us = tpos.elapsed().as_micros(),
                    "PROFILE_DECODE_STEP"
                );
            }
        } else {
            if let Some(ref followers) = self.tp_followers {
                followers.ensure_ready()?;
            }
            // Commit `epoch` before `populate_decode_engram_layer` can publish `epoch` into
            // followers' `d_engram_ready`, ensuring a failed cold populate never reuses `epoch`
            // on the next step while explicit `engram_epoch` keeps followers synchronized (C3).
            self.engram_epoch = epoch;
            // SAFETY: the pointer is a live Grace-`UVa` flag cell owned by the runner, and the store is one release atomic write.
            unsafe {
                uva_store_release(self.scratch.d_engram_expected.as_mut_ptr(), epoch);
            }
            if self.engram_table_ptrs.is_some() && self.engram_hasher.is_some() {
                self.populate_decode_engram_layer(0, token_ids, engram_histories, epoch, false)?;
                self.populate_decode_engram_layer(1, token_ids, engram_histories, epoch, false)?;
                if let Some(ref followers) = self.tp_followers {
                    followers.signal_engram_ready(0, epoch);
                    followers.signal_engram_ready(1, epoch);
                }
            } else if let Some(ref followers) = self.tp_followers {
                followers.signal_engram_ready(0, epoch);
                followers.signal_engram_ready(1, epoch);
            }
            if !self.engram_external_feeder {
                let rp = self.scratch.d_engram_ready.as_mut_ptr();
                // SAFETY: `rp` points to word 0 of the runner's live 2-word pinned host ready flag array.
                unsafe {
                    uva_store_release(rp, epoch);
                }
                // SAFETY: `rp` points to a 2-word pinned host array, so `.add(1)` is in-bounds.
                let rp1 = unsafe { rp.add(1) };
                // SAFETY: `rp1` points to word 1 of the runner's live 2-word pinned host ready flag array.
                unsafe {
                    uva_store_release(rp1, epoch);
                }
            }
            if let Some(ref followers) = self.tp_followers {
                followers.send_forward_real_step(&tp4::ForwardRealStepView {
                    token_ids,
                    pos_ids,
                    seq_slots,
                    engram_histories,
                    temperatures,
                    top_ps,
                    rng_states,
                    allgather_logits: use_ag_graph,
                    engram_epoch: epoch,
                })?;
            }
            let mut p2p_guard = tp4::P2pCollectiveGuard::for_followers(
                "ForwardRealStep",
                self.tp_followers.as_ref(),
            );
            let head_mode: u8 = if use_ag_graph { 2 } else { 0 };
            let local_res = (|| -> Result<()> {
                let n_layers = self.layers.len();
                let prof_dec_stages = std::env::var_os("DS_PROFILE_STAGES").is_some() && b == 6;
                for lid in 0..n_layers {
                    let td0 = if prof_dec_stages && (lid == 0 || lid == 1 || lid == 2 || lid == 20 || lid == 39) {
                        self.stream.sync()?;
                        Some(std::time::Instant::now())
                    } else {
                        None
                    };
                    self.record_layer_pre_moe(lid, b, true, &self.stream)?;
                    let td1 = if td0.is_some() { self.stream.sync()?; Some(std::time::Instant::now()) } else { None };
                    self.record_layer_post_moe_opts(lid, b, true, head_mode, &self.stream)?;
                    if let (Some(t0), Some(t1)) = (td0, td1) {
                        self.stream.sync()?;
                        let t2 = std::time::Instant::now();
                        if self.tp.rank == 0 {
                            tracing::info!(
                                lid,
                                b,
                                pre_moe_us = t1.duration_since(t0).as_micros(),
                                post_moe_us = t2.duration_since(t1).as_micros(),
                                total_us = t2.duration_since(t0).as_micros(),
                                "PROFILE_DECODE_LAYER"
                            );
                        }
                    }
                }
                self.stream.sync()?;
                let graph = CudaGraphExec::capture(&self.stream, |st| {
                    for lid in 0..n_layers {
                        self.record_layer_pre_moe(lid, b, true, st)?;
                        self.record_layer_post_moe_opts(lid, b, true, head_mode, st)?;
                    }
                    Ok(())
                })?;
                if use_ag_graph {
                    self.real_allgather_graphs.insert(b, graph);
                } else {
                    self.real_graphs.insert(b, graph);
                }
                Ok(())
            })();
            match &local_res {
                Ok(()) => p2p_guard.disarm(),
                Err(err) => p2p_guard.fault(err),
            }
            let follow_res = if let Some(ref followers) = self.tp_followers {
                followers.wait_all()
            } else {
                Ok(())
            };
            local_res.and(follow_res)?;
        }
        // Single-source-of-truth DSpark MTP KV range accounting across both CUDA-graph replay and
        // eager execution: `record_layer_post_moe_opts` overlaps `dspark_seed_wkv_aux` on
        // `aux_stream` whenever `real_step_overlaps_dspark_seed(b)` holds.
        if self.tp.rank == 0 && self.real_step_overlaps_dspark_seed(b) {
            for (&slot_i32, &pos_i32) in seq_slots.iter().zip(pos_ids.iter()) {
                if let (Ok(slot_u), Ok(pos_u)) =
                    (usize::try_from(slot_i32), usize::try_from(pos_i32))
                {
                    self.mark_slot_mtp_seeded(slot_u, pos_u, pos_u.saturating_add(1));
                }
            }
        }
        if !self.pending_swaps.is_empty() || b <= 16 {
            flight.set_subop(FlightSubop::HotSwap);
            // 12 swaps * 18.8MB = 225MB / 275GB/s = 0.82ms -> finishes 100% inside 0.82ms draft_graph
            // with ZERO Copy-Engine spillover into verify_graph!
            let max_sw = if b == 6 {
                12
            } else if b <= 8 {
                4
            } else if b <= 16 {
                20
            } else {
                0
            };
            let min_h = if b <= 6 { 1 } else { 2 };
            self.step_async_hot_swap(max_sw, min_h)?;
        }

        let mut next_tokens =
            if self.tp.rank == 0 && !(use_ag_graph && temperatures.iter().all(|&t| t <= 1e-4)) {
                vec![0u32; b]
            } else {
                Vec::new()
            };
        if self.head_weight.is_some() && self.tp.rank == 0 {
            let need_full_logits =
                mask_rows > 0 || force_full || temperatures.iter().any(|&t| t > 1e-4);
            if self.tp.world_size > 1 && need_full_logits && !use_ag_graph {
                self.gather_full_logits(b)?;
            }
            if mask_rows > 0 {
                let s = self.stream.raw();
                let vocab = ds41::VOCAB_SIZE;
                // When masking a single-row prefill chunk (mask_rows == 1, b > 1), mask the final row (b - 1).
                let (row_off, n_mask) = if mask_rows == 1 && b > 1 {
                    (b - 1, 1)
                } else {
                    (0, b.min(mask_rows))
                };
                // SAFETY: `row_off * vocab` is within `[0, b * vocab)` of `scratch.logits`.
                let logits_ptr = unsafe { self.scratch.logits.as_ptr().cast_mut().add(row_off * vocab) };
                let mask_ptr = self.scratch.d_logit_mask.as_ptr();
                let n_mask_i32 = crate::nums::count_i32(n_mask);
                let b_i32 = crate::nums::count_i32(b);
                let vocab_i32 = crate::nums::count_i32(vocab);
                // SAFETY: `logits_ptr` holds `[n_mask, vocab]` F32 on HBM and `mask_ptr` holds `[n_mask, LOGIT_MASK_WORDS]` U32 in Grace UVA.
                let rc = unsafe { ffi::ds_apply_logit_mask_f32(logits_ptr, mask_ptr, n_mask_i32, vocab_i32, s) };
                check_cuda(rc, "apply_logit_mask_f32")?;
                if temperatures.iter().all(|&t| t <= 1e-4) {
                    let all_logits_ptr = self.scratch.logits.as_ptr().cast_mut();
                    let out_ptr = self.scratch.out_ids.as_mut_ptr();
                    // SAFETY: `all_logits_ptr` and `out_ptr` are valid for `b` rows on `s`.
                    let rc_am = unsafe { ffi::ds_argmax_f32(all_logits_ptr, out_ptr, b_i32, vocab_i32, s) };
                    check_cuda(rc_am, "argmax_masked")?;
                    self.stream.sync()?;
                }
            }
            if temperatures.iter().all(|&t| t <= 1e-4) {
                if !use_ag_graph {
                    next_tokens.copy_from_slice(&self.scratch.out_ids.as_slice()[..b]);
                    self.validate_output_tokens("forward_real_step", &next_tokens)?;
                }
            } else {
                self.sample_logits_on_gpu(b, temperatures, top_ps, rng_states, &mut next_tokens)?;
                self.validate_output_tokens("forward_real_step_sample", &next_tokens)?;
            }
        }
        self.step_arena.reset();
        Ok(next_tokens)
    }

    /// Gather sharded `[b, local_vocab]` logits from all TP ranks into Rank 0's `[b, VOCAB_SIZE]` `scratch.logits`.
    pub(super) fn allgather_local_logits_shard(&mut self, b: usize) -> Result<()> {
        if self.tp.world_size <= 1 || b == 0 {
            return Ok(());
        }
        let local_vocab = ds41::VOCAB_SIZE / self.tp.world_size;
        check_cuda(
            // SAFETY: `local_logits` holds `[b, local_vocab]` on all ranks and `logits` holds `[b, VOCAB_SIZE]` on Rank 0.
            unsafe {
                ffi::ds_p2p_gather_logits_rank0_f32(
                    count_i32(self.tp.rank),
                    self.scratch.local_logits.as_ptr(),
                    self.scratch.logits.as_ptr().cast_mut(),
                    count_i32(b),
                    count_i32(local_vocab),
                    self.stream.raw(),
                )
            },
            "gather_local_logits_rank0",
        )?;
        self.stream.sync()?;
        Ok(())
    }

    /// Coordinate a Rank-0-only P2P gather of `scratch.local_logits[0..b]` into Rank 0's `scratch.logits[0..b]`.
    /// Only invoked on rank 0 when `T > 0` or structured-output logit masking requires full vocabulary logits.
    pub(super) fn gather_full_logits(&mut self, b: usize) -> Result<()> {
        if self.tp.world_size <= 1 || b == 0 {
            return Ok(());
        }
        if let Some(ref followers) = self.tp_followers {
            followers.send_all(|| tp4::TpCmd::AllGatherLogits { b })?;
        }
        let mut p2p_guard =
            tp4::P2pCollectiveGuard::for_followers("AllGatherLogits", self.tp_followers.as_ref());
        let res = self.allgather_local_logits_shard(b);
        match &res {
            Ok(()) => p2p_guard.disarm(),
            Err(err) => p2p_guard.fault(err),
        }
        if let Some(ref followers) = self.tp_followers {
            let f_res = followers.wait_all();
            res.and_then(|()| f_res)?;
        } else {
            res?;
        }
        Ok(())
    }

    /// Execute ONE fused B=6 stochastic verify + on-GPU exact DSpark-5 rejection-sampling step in
    /// ONE CUDA Graph launch (`verify_prob_graph_b6`):
    /// - Skips dead `argmax` on Layer 39
    /// - Overlaps `ds_dspark_reject_sample_f32` on `stream` with `dspark_seed_wkv_aux` on `aux_stream`
    /// - Eliminates 1 full CPU-GPU `stream.sync()` + 9 ungraphed kernel launches per decode step!
    #[expect(
        clippy::too_many_arguments,
        reason = "the B=6 verifi step needs the row shape, positions, KV table and stream in one call site"
    )]
    pub(super) fn forward_real_verify_prob_b6(
        &mut self,
        token_ids: &[u32; 6],
        pos_ids: &[i32; 6],
        seq_slots: &[i32; 6],
        engram_histories: &[[i64; 3]; 6],
        temperature: f32,
        top_p: f32,
        rng_state: &mut u64,
    ) -> Result<(usize, [u32; 6])> {
        self.forward_real_verify_prob_b6_impl(
            token_ids,
            pos_ids,
            seq_slots,
            engram_histories,
            temperature,
            top_p,
            rng_state,
            None,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the B=6 verifi step needs the row shape, positions, KV table, epoch and stream in one call site"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    pub(super) fn forward_real_verify_prob_b6_impl(
        &mut self,
        token_ids: &[u32; 6],
        pos_ids: &[i32; 6],
        seq_slots: &[i32; 6],
        engram_histories: &[[i64; 3]; 6],
        temperature: f32,
        top_p: f32,
        rng_state: &mut u64,
        explicit_epoch: Option<u32>,
    ) -> Result<(usize, [u32; 6])> {
        let b = 6usize;
        let dummy_temps = [0.0f32; 6];
        let dummy_top_ps = [1.0f32; 6];
        validate_forward_real_step_inputs(
            token_ids,
            pos_ids,
            seq_slots,
            engram_histories,
            &dummy_temps,
            &dummy_top_ps,
            self.scratch.max_batch,
            self.scratch.max_kv_slots,
            self.scratch.max_seq_len,
        )?;
        self.flush_async_prefill()?;
        for (&slot_i32, &pos_i32) in seq_slots.iter().zip(pos_ids.iter()) {
            if let (Ok(slot_u), Ok(pos_u)) = (usize::try_from(slot_i32), usize::try_from(pos_i32)) {
                self.invalidate_slot_live_kv_if_below(slot_u, pos_u);
                self.record_slot_kv_high_water(slot_u, pos_u.saturating_add(1));
            }
        }
        let flight = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::DecodeDspark, b);
        flight.set_subop(FlightSubop::GpuExec);

        // 1. Validate DSpark presence & compute candidate epoch before any fallible pre-dispatch
        //    checks so an early error cannot desync `self.engram_epoch` vs TP followers (C3).
        let has_graph = self
            .dspark
            .as_ref()
            .context("dspark not loaded")?
            .verify_prob_graph_b6
            .is_some();
        let epoch = explicit_epoch.unwrap_or_else(|| self.next_engram_epoch());
        if has_graph && !self.pending_swaps.is_empty() {
            self.commit_completed_hot_swaps()?;
        }
        if let Some(ref followers) = self.tp_followers {
            followers.ensure_ready()?;
        }
        self.scratch.d_token_ids.as_mut_slice()[..b].copy_from_slice(token_ids);
        self.scratch.d_pos_ids.as_mut_slice()[..b].copy_from_slice(pos_ids);
        self.scratch.d_seq_slots.as_mut_slice()[..b].copy_from_slice(seq_slots);
        let rng_snapshot = *rng_state;
        {
            let dsp = self.dspark.as_mut().context("dspark not loaded")?;
            let p = dsp.d_reject_params.as_mut_slice();
            p[0] = temperature;
            p[1] = top_p;
            for i in 0..5 {
                p[2 + i] = next_uniform_f32(rng_state);
            }
            p[7] = next_uniform_f32(rng_state);
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        // SAFETY: the pointer is a live Grace-`UVa` flag cell owned by the runner, and the store is one release atomic write.
        unsafe {
            uva_store_release(self.scratch.d_engram_expected.as_mut_ptr(), epoch);
        }

        if has_graph {
            // Launch Rank 0's graph BEFORE dispatching followers so a failed Rank 0 launch leaves
            // zero GPUs inside `p2p_barrier_wait` (`CRITICAL-1a`).
            self.dspark
                .as_ref()
                .expect("dspark loaded for the B=6 verifi-graph path")
                .verify_prob_graph_b6
                .as_ref()
                .expect("the B=6 verifi-prob graph was captured at load")
                .launch(&self.stream)?;
            self.engram_epoch = epoch;
            if let Some(ref followers) = self.tp_followers
                && let Err(err) = followers.send_forward_real_verify_prob_b6(
                    &tp4::ForwardRealVerifyProbB6View {
                        token_ids,
                        pos_ids,
                        seq_slots,
                        engram_histories,
                        temperature,
                        top_p,
                        rng_state: rng_snapshot,
                        engram_epoch: epoch,
                    },
                )
            {
                tp4::abort_on_asymmetric_p2p_fault(
                    "ForwardRealVerifyProbB6",
                    0,
                    &format!("dispatch to followers failed after Rank 0 graph launch: {err:#}"),
                );
                return Err(err);
            }
            let _ = self.stream.is_idle();
            flight.set_subop(FlightSubop::EngramGather);
            if self.engram_table_ptrs.is_some() && self.engram_hasher.is_some() {
                let mut guard = EngramFlagGuard::new(
                    self.scratch.d_engram_ready.as_mut_ptr(),
                    self.tp_followers.as_ref(),
                    epoch,
                );
                let g0 = self.populate_decode_engram_layer(0, token_ids, engram_histories, epoch, true);
                if let Err(err) = g0 {
                    guard.signal_and_disarm();
                    if let Err(sync_err) = self.stream.sync()
                        && self.tp_followers.is_some()
                    {
                        tp4::abort_on_asymmetric_p2p_fault(
                            "ForwardRealVerifyProbB6",
                            0,
                            &format!("Rank 0 stream.sync failed after engram layer-0 error: {sync_err:#}"),
                        );
                    }
                    if let Some(ref followers) = self.tp_followers {
                        let _ = followers.wait_all();
                    }
                    return Err(err);
                }
                guard.mark_done(0);
                let g1 = self.populate_decode_engram_layer(1, token_ids, engram_histories, epoch, true);
                if let Err(err) = g1 {
                    guard.signal_and_disarm();
                    if let Err(sync_err) = self.stream.sync()
                        && self.tp_followers.is_some()
                    {
                        tp4::abort_on_asymmetric_p2p_fault(
                            "ForwardRealVerifyProbB6",
                            0,
                            &format!("Rank 0 stream.sync failed after engram layer-1 error: {sync_err:#}"),
                        );
                    }
                    if let Some(ref followers) = self.tp_followers {
                        let _ = followers.wait_all();
                    }
                    return Err(err);
                }
                guard.mark_done(1);
            } else if !self.engram_external_feeder {
                EngramFlagGuard::new(
                    self.scratch.d_engram_ready.as_mut_ptr(),
                    self.tp_followers.as_ref(),
                    epoch,
                )
                .signal_and_disarm();
            }
            flight.set_subop(FlightSubop::StreamSync);
            let sync_res = self.stream.sync();
            if let Err(ref err) = sync_res
                && self.tp_followers.is_some()
            {
                tp4::abort_on_asymmetric_p2p_fault(
                    "ForwardRealVerifyProbB6",
                    0,
                    &format!("Rank 0 stream.sync failed: {err:#}"),
                );
            }
            let follow_res = if let Some(ref followers) = self.tp_followers {
                followers.wait_all()
            } else {
                Ok(())
            };
            sync_res.and(follow_res)?;
        } else {
            // Burn `epoch` before `populate_decode_engram_layer` can publish into followers'
            // `d_engram_ready`, preventing epoch reuse on failure while explicit `engram_epoch`
            // keeps followers in lockstep (C3).
            self.engram_epoch = epoch;
            if self.engram_table_ptrs.is_some() && self.engram_hasher.is_some() {
                self.populate_decode_engram_layer(0, token_ids, engram_histories, epoch, false)?;
                self.populate_decode_engram_layer(1, token_ids, engram_histories, epoch, false)?;
                if let Some(ref followers) = self.tp_followers {
                    followers.signal_engram_ready(0, epoch);
                    followers.signal_engram_ready(1, epoch);
                }
            } else if let Some(ref followers) = self.tp_followers {
                followers.signal_engram_ready(0, epoch);
                followers.signal_engram_ready(1, epoch);
            }
            if !self.engram_external_feeder {
                let rp = self.scratch.d_engram_ready.as_mut_ptr();
                // SAFETY: `rp` points to word 0 of the runner's live 2-word pinned host ready flag array.
                unsafe {
                    uva_store_release(rp, epoch);
                }
                // SAFETY: `rp` points to a 2-word pinned host array, so `.add(1)` is in-bounds.
                let rp1 = unsafe { rp.add(1) };
                // SAFETY: `rp1` points to word 1 of the runner's live 2-word pinned host ready flag array.
                unsafe {
                    uva_store_release(rp1, epoch);
                }
            }
            if let Some(ref followers) = self.tp_followers {
                followers.send_forward_real_verify_prob_b6(&tp4::ForwardRealVerifyProbB6View {
                    token_ids,
                    pos_ids,
                    seq_slots,
                    engram_histories,
                    temperature,
                    top_p,
                    rng_state: rng_snapshot,
                    engram_epoch: epoch,
                })?;
            }
            let mut p2p_guard = tp4::P2pCollectiveGuard::for_followers(
                "ForwardRealVerifyProbB6",
                self.tp_followers.as_ref(),
            );
            let local_res = (|| -> Result<()> {
                let n_layers = self.layers.len();
                for lid in 0..n_layers {
                    self.record_layer_pre_moe(lid, b, true, &self.stream)?;
                    self.record_layer_post_moe_opts(lid, b, true, 1, &self.stream)?;
                }
                self.stream.sync()?;
                let graph = CudaGraphExec::capture(&self.stream, |st| {
                    for lid in 0..n_layers {
                        self.record_layer_pre_moe(lid, b, true, st)?;
                        self.record_layer_post_moe_opts(lid, b, true, 1, st)?;
                    }
                    Ok(())
                })?;
                self.dspark
                    .as_mut()
                    .expect("dspark loaded for the B=6 verifi-graph path")
                    .verify_prob_graph_b6 = Some(graph);
                Ok(())
            })();
            match &local_res {
                Ok(()) => p2p_guard.disarm(),
                Err(err) => p2p_guard.fault(err),
            }
            let follow_res = if let Some(ref followers) = self.tp_followers {
                followers.wait_all()
            } else {
                Ok(())
            };
            local_res.and(follow_res)?;
        }

        // Kick async hot-swaps AFTER sync so DMA overlaps behind next step's draft_prob_graph!
        flight.set_subop(FlightSubop::HotSwap);
        self.step_async_hot_swap(12, 1)?;

        let (cnt, toks) = if self.tp.rank == 0 {
            let dsp = self.dspark.as_ref().expect("dspark loaded for the rejet path");
            let cnt = id_usize(dsp.d_reject_count.as_slice()[0]).clamp(1, 6);
            let mut toks = [0u32; 6];
            toks.copy_from_slice(&dsp.d_reject_tokens.as_slice()[..6]);
            self.validate_output_tokens("dspark_verify_prob_b6", &toks[..cnt])?;
            (cnt, toks)
        } else {
            (0, [0u32; 6])
        };
        if self.tp.rank == 0 && self.real_step_overlaps_dspark_seed(b) {
            for (&slot_i32, &pos_i32) in seq_slots[..cnt].iter().zip(pos_ids[..cnt].iter()) {
                if let (Ok(slot_u), Ok(pos_u)) =
                    (usize::try_from(slot_i32), usize::try_from(pos_i32))
                {
                    self.mark_slot_mtp_seeded(slot_u, pos_u, pos_u.saturating_add(1));
                }
            }
        }
        self.step_arena.reset();
        Ok((cnt, toks))
    }

    /// Execute ONE intermediate prompt-prefill chunk (`!is_final`):
    /// - Replays `real_prefill_graphs[&b]` (skips dead Layer-39 attention/MoE, `final_norm`,
    ///   `[b, 129280]` LM head, and `argmax` while populating exact KV/compressor/indexer/DSpark-hidden state)
    /// - Overlaps Grace-CPU Engram gathers (L1 & L14) behind GPU L0..L13
    /// - Commits completed hot-swaps promptly and throttles new hot-swap scans to every 4th chunk
    ///   (`max_sw = 12, min_h = 2`) to eliminate per-chunk NVLink-C2C DMA thrashing & host scans
    /// - Skips `out_ids` / `logits` readback and sampling completely!
    /// # Errors
    ///
    /// Propagates the devic, allocator, or shape error of the operation described above.
    pub fn forward_real_prefill_step(
        &mut self,
        token_ids: &[u32],
        pos_ids: &[i32],
        seq_slots: &[i32],
        engram_histories: &[[i64; 3]],
    ) -> Result<()> {
        self.forward_real_prefill_step_impl(token_ids, pos_ids, seq_slots, engram_histories, None)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    pub(super) fn forward_real_prefill_step_impl(
        &mut self,
        token_ids: &[u32],
        pos_ids: &[i32],
        seq_slots: &[i32],
        engram_histories: &[[i64; 3]],
        explicit_epoch: Option<u32>,
    ) -> Result<()> {
        let b = token_ids.len();
        let dummy_temps = [0.0f32; MAX_RUNNER_TOKENS];
        let dummy_top_ps = [1.0f32; MAX_RUNNER_TOKENS];
        validate_forward_real_step_inputs(
            token_ids,
            pos_ids,
            seq_slots,
            engram_histories,
            &dummy_temps[..b.min(MAX_RUNNER_TOKENS)],
            &dummy_top_ps[..b.min(MAX_RUNNER_TOKENS)],
            self.scratch.max_batch,
            self.scratch.max_kv_slots,
            self.scratch.max_seq_len,
        )?;
        self.flush_async_prefill()?;
        for (&slot_i32, &pos_i32) in seq_slots.iter().zip(pos_ids.iter()) {
            if let (Ok(slot_u), Ok(pos_u)) = (usize::try_from(slot_i32), usize::try_from(pos_i32)) {
                self.invalidate_slot_live_kv_if_below(slot_u, pos_u);
                self.record_slot_kv_high_water(slot_u, pos_u.saturating_add(1));
            }
        }
        let flight = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::PrefillSmall, b);
        flight.set_subop(FlightSubop::GpuExec);

        let epoch = explicit_epoch.unwrap_or_else(|| self.next_engram_epoch());
        self.scratch.d_token_ids.as_mut_slice()[..b].copy_from_slice(token_ids);
        self.scratch.d_pos_ids.as_mut_slice()[..b].copy_from_slice(pos_ids);
        self.scratch.d_seq_slots.as_mut_slice()[..b].copy_from_slice(seq_slots);

        if self.real_prefill_graphs.contains_key(&b) {
            if !self.pending_swaps.is_empty() {
                self.commit_completed_hot_swaps()?;
            }
            if let Some(ref followers) = self.tp_followers {
                followers.ensure_ready()?;
            }
            // SAFETY: the pointer is a live Grace-`UVa` flag cell owned by the runner, and the store is one release atomic write.
            unsafe {
                uva_store_release(self.scratch.d_engram_expected.as_mut_ptr(), epoch);
            }
            // Launch Rank 0's graph BEFORE dispatching followers so a failed Rank 0 launch leaves
            // zero GPUs inside `p2p_barrier_wait` (`CRITICAL-1a`).
            self.real_prefill_graphs[&b].launch(&self.stream)?;
            self.engram_epoch = epoch;
            if let Some(ref followers) = self.tp_followers
                && let Err(err) = followers.send_forward_real_prefill_step(
                    token_ids,
                    pos_ids,
                    seq_slots,
                    engram_histories,
                    epoch,
                )
            {
                tp4::abort_on_asymmetric_p2p_fault(
                    "ForwardRealPrefillStep",
                    0,
                    &format!("dispatch to followers failed after Rank 0 graph launch: {err:#}"),
                );
                return Err(err);
            }
            let _ = self.stream.is_idle();
            if self.engram_table_ptrs.is_some() && self.engram_hasher.is_some() {
                let mut guard = EngramFlagGuard::new(
                    self.scratch.d_engram_ready.as_mut_ptr(),
                    self.tp_followers.as_ref(),
                    epoch,
                );
                let g0 = self.populate_decode_engram_layer(0, token_ids, engram_histories, epoch, true);
                if let Err(err) = g0 {
                    guard.signal_and_disarm();
                    if let Err(sync_err) = self.stream.sync()
                        && self.tp_followers.is_some()
                    {
                        tp4::abort_on_asymmetric_p2p_fault(
                            "ForwardRealPrefillStep",
                            0,
                            &format!("Rank 0 stream.sync failed after engram layer-0 error: {sync_err:#}"),
                        );
                    }
                    if let Some(ref followers) = self.tp_followers {
                        let _ = followers.wait_all();
                    }
                    return Err(err);
                }
                guard.mark_done(0);
                let g1 = self.populate_decode_engram_layer(1, token_ids, engram_histories, epoch, true);
                if let Err(err) = g1 {
                    guard.signal_and_disarm();
                    if let Err(sync_err) = self.stream.sync()
                        && self.tp_followers.is_some()
                    {
                        tp4::abort_on_asymmetric_p2p_fault(
                            "ForwardRealPrefillStep",
                            0,
                            &format!("Rank 0 stream.sync failed after engram layer-1 error: {sync_err:#}"),
                        );
                    }
                    if let Some(ref followers) = self.tp_followers {
                        let _ = followers.wait_all();
                    }
                    return Err(err);
                }
                guard.mark_done(1);
            } else if !self.engram_external_feeder {
                EngramFlagGuard::new(
                    self.scratch.d_engram_ready.as_mut_ptr(),
                    self.tp_followers.as_ref(),
                    epoch,
                )
                .signal_and_disarm();
            }
            let sync_res = self.stream.sync();
            if let Err(ref err) = sync_res
                && self.tp_followers.is_some()
            {
                tp4::abort_on_asymmetric_p2p_fault(
                    "ForwardRealPrefillStep",
                    0,
                    &format!("Rank 0 stream.sync failed: {err:#}"),
                );
            }
            let follow_res = if let Some(ref followers) = self.tp_followers {
                followers.wait_all()
            } else {
                Ok(())
            };
            sync_res.and(follow_res)?;
        } else {
            if let Some(ref followers) = self.tp_followers {
                followers.ensure_ready()?;
            }
            self.engram_epoch = epoch;
            // SAFETY: the pointer is a live Grace-`UVa` flag cell owned by the runner, and the store is one release atomic write.
            unsafe {
                uva_store_release(self.scratch.d_engram_expected.as_mut_ptr(), epoch);
            }
            if self.engram_table_ptrs.is_some() && self.engram_hasher.is_some() {
                self.populate_decode_engram_layer(0, token_ids, engram_histories, epoch, false)?;
                self.populate_decode_engram_layer(1, token_ids, engram_histories, epoch, false)?;
                if let Some(ref followers) = self.tp_followers {
                    followers.signal_engram_ready(0, epoch);
                    followers.signal_engram_ready(1, epoch);
                }
            } else if let Some(ref followers) = self.tp_followers {
                followers.signal_engram_ready(0, epoch);
                followers.signal_engram_ready(1, epoch);
            }
            if !self.engram_external_feeder {
                let rp = self.scratch.d_engram_ready.as_mut_ptr();
                // SAFETY: `rp` points to word 0 of the runner's live 2-word pinned host ready flag array.
                unsafe {
                    uva_store_release(rp, epoch);
                }
                // SAFETY: `rp` points to a 2-word pinned host array, so `.add(1)` is in-bounds.
                let rp1 = unsafe { rp.add(1) };
                // SAFETY: `rp1` points to word 1 of the runner's live 2-word pinned host ready flag array.
                unsafe {
                    uva_store_release(rp1, epoch);
                }
            }
            if let Some(ref followers) = self.tp_followers {
                followers.send_forward_real_prefill_step(
                    token_ids,
                    pos_ids,
                    seq_slots,
                    engram_histories,
                    epoch,
                )?;
            }
            let mut p2p_guard = tp4::P2pCollectiveGuard::for_followers(
                "ForwardRealPrefillStep",
                self.tp_followers.as_ref(),
            );
            let local_res = (|| -> Result<()> {
                self.record_real_prefill_step(b, &self.stream)?;
                self.stream.sync()?;
                let graph =
                    CudaGraphExec::capture(&self.stream, |st| self.record_real_prefill_step(b, st))?;
                self.real_prefill_graphs.insert(b, graph);
                Ok(())
            })();
            match &local_res {
                Ok(()) => p2p_guard.disarm(),
                Err(err) => p2p_guard.fault(err),
            }
            let follow_res = if let Some(ref followers) = self.tp_followers {
                followers.wait_all()
            } else {
                Ok(())
            };
            local_res.and(follow_res)?;
        }

        if !self.is_probe_mode && !self.in_warmup {
            if !self.pending_swaps.is_empty() {
                self.commit_completed_hot_swaps()?;
            }
            self.prefill_swap_tick = self.prefill_swap_tick.wrapping_add(1);
            if b <= 16 && self.prefill_swap_tick.is_multiple_of(4) {
                self.step_async_hot_swap(12, 2)?;
            }
        }

        self.step_arena.reset();
        Ok(())
    }

    /// Record `DSpark` KV seeding (`main_proj + main_norm + 3x (wkv + kv_norm_rope_scatter)`).
    pub(super) fn record_dspark_seed(&self, n_tokens: usize, stream: &CudaStream) -> Result<()> {
        let Some(ref dsp) = self.dspark else {
            return Ok(());
        };
        let s = stream.raw();
        let d = count_i32(ds41::HIDDEN_SIZE);
        dsp.stage_seed_meta_to_dev(n_tokens, stream)?;
        check_cuda(
            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
            unsafe {
                ffi::ds_cublaslt_mxfp8_gemm_bf16(
                    dsp.main_hidden.as_ptr(),
                    dsp.main_proj.weight.as_ptr(),
                    dsp.main_proj.scale_swizzled.as_ptr(),
                    dsp.main_x_raw.as_ptr().cast_mut(),
                    count_i32(n_tokens),
                    count_i32(dsp.main_proj.n),
                    count_i32(dsp.main_proj.k),
                    s,
                )
            },
            "dspark_main_proj",
        )?;
        check_cuda(
            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
            unsafe {
                ffi::ds_rmsnorm_bf16(
                    dsp.main_x_raw.as_ptr(),
                    dsp.main_norm.as_ptr(),
                    dsp.main_x.as_ptr().cast_mut(),
                    count_i32(n_tokens),
                    d,
                    ds41::RMS_NORM_EPS,
                    s,
                )
            },
            "dspark_main_norm",
        )?;
        for (m_lid, layer) in dsp.layers.iter().enumerate() {
            let win_off = m_lid * self.scratch.max_kv_slots * WINDOW_RING_CAP * ds41::HEAD_DIM;
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "the GEMM launcher computes its slab offsets in the argument list, and those offsets and the lauch are one devic step on the same stream"
                )]
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    if m_lid == 0 {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16(
                            dsp.main_x.as_ptr(),
                            layer.wkv.weight.as_ptr(),
                            layer.wkv.scale_swizzled.as_ptr(),
                            dsp.main_kv_raw.as_ptr().cast_mut(),
                            count_i32(n_tokens),
                            count_i32(layer.wkv.n),
                            count_i32(layer.wkv.k),
                            s,
                        )
                    } else {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                            layer.wkv.weight.as_ptr(),
                            layer.wkv.scale_swizzled.as_ptr(),
                            dsp.main_kv_raw.as_ptr().cast_mut(),
                            count_i32(n_tokens),
                            count_i32(layer.wkv.n),
                            count_i32(layer.wkv.k),
                            s,
                        )
                    }
                },
                "dspark_seed_wkv",
            )?;
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                )]
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    ffi::ds_kv_norm_rope_scatter_strided_bf16(
                        dsp.main_kv_raw.as_ptr(),
                        count_i32(ds41::HEAD_DIM),
                        layer.kv_norm.as_ptr(),
                        self.rope_cos_sin_sw.as_ptr(),
                        dsp.d_seed_pos_dev.as_ptr(),
                        dsp.d_seed_slots_dev.as_ptr(),
                        dsp.window_kv.as_ptr().cast_mut().add(win_off),
                        count_i32(WINDOW_RING_CAP),
                        count_i32(n_tokens),
                        count_i32(ds41::HEAD_DIM),
                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "dspark_seed_kv_scatter",
            )?;
        }
        Ok(())
    }

}
