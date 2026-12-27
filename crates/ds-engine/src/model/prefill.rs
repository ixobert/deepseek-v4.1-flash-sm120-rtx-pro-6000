/// Return of one exact `DSpark-5` decode step: the emited tokens, the updated Engram history, the
/// number of accepted drafts, and `[draft_us, verify_us, 0]` for the trace.
pub(crate) type DsparkDecodeReturn = Result<(Vec<u32>, [i64; 3], usize, [u64; 3])>;

/// Batched twin of [`DsparkDecodeReturn`], one entry per decoded row.
pub(crate) type DsparkBatchDecodeReturn = Result<Vec<(Vec<u32>, [i64; 3], usize, [u64; 3])>>;

use crate::nums::{
    addr_ptr, addr_ptr_mut, byte_u8, count_i32, dim_usize, id_usize, idx_usize, ptr_usize,
    ptr_usize_mut, total_u64, wide_f64,
};

use super::{
    Arc, COMP_KV_FP4_BYTES_PER_POS, COMP_KV_SF_BYTES_PER_POS, Context, DsparkBatchItem, EXP_STRIDE,
    FlightGuard, FlightPhase, FlightSubop, Gb300ModelRunner, Instant, KvDtype,
    MAX_MTP_BOUNCE_SLOTS, MAX_PREFIX_WIN_BLOCKS_PER_SNAP, MAX_WIN_BOUNCE_SLOTS, Ordering,
    PREFILL_DSPARK_TAIL_M, PREFILL_STAGE_MAX_PER_BANK, PREFILL_WIN_RING, PREFIX_WIN_BLOCK,
    PendingWinBlock, PrefetchedEngram, Result, WINDOW_RING_CAP, bf16, check_cuda, ds41, ensure,
    ffi, hash_prefill_tokens, next_uniform_f32, prefill_chunk_needs_dspark_seed,
    prefill_completed_window_blocks, prefill_indexer_compact_plan, size_f32, tp4,
};

/// Typed error returned identically by all TP ranks when Rank 0's background GPU Engram thread
/// fails and broadcasts [`PrefillGpuEngramSync::FAILED`] in lockstep.
///
/// Every rank exits at the exact same layer barrier (`eng_idx = 0` or `1`) before entering the
/// next P2P collective, so this abort is symmetric and must NOT trigger
/// [`tp4::abort_on_asymmetric_p2p_fault`].
#[derive(Debug)]
pub(super) struct SymmetricPrefillEngramAbort {
    eng_idx: usize,
}

impl std::fmt::Display for SymmetricPrefillEngramAbort {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "background GPU Engram population failed for layer {}",
            self.eng_idx
        )
    }
}

impl std::error::Error for SymmetricPrefillEngramAbort {}

/// Returns `true` when `err` represents a symmetric lockstep prefill Engram abort across all ranks.
#[inline]
pub(super) fn is_symmetric_prefill_engram_abort(err: &anyhow::Error) -> bool {
    err.chain()
        .any(<dyn std::error::Error + 'static>::is::<SymmetricPrefillEngramAbort>)
}

/// Lock-free per-layer readiness barrier for Chunk-0 overlapped GPU Engram population.
/// Rank 0's background thread populates `eng_idx = 0` while all 4 GPUs execute Layer 0,
/// and `eng_idx = 1` while all 4 GPUs execute Layers 1..13, eliminating synchronous
/// pre-Layer-0 Engram blocking!
#[derive(Debug)]
pub(super) struct PrefillGpuEngramSync {
    state: [std::sync::atomic::AtomicU8; 2],
}

impl PrefillGpuEngramSync {
    const PENDING: u8 = 0;
    const READY: u8 = 1;
    const FAILED: u8 = 2;

    #[inline]
    pub(super) const fn new() -> Self {
        Self {
            state: [
                std::sync::atomic::AtomicU8::new(Self::PENDING),
                std::sync::atomic::AtomicU8::new(Self::PENDING),
            ],
        }
    }

    #[inline]
    pub(super) fn signal_ready(&self, eng_idx: usize) {
        self.state[eng_idx].store(Self::READY, Ordering::Release);
    }

    /// Transition only still-`PENDING` layers to `FAILED`. Any layer already marked `READY`
    /// remains `READY` so all TP ranks take the exact same lockstep exit path (e.g., if layer 0
    /// succeeded and layer 1 failed, every rank passes Layer 1 `wait(0)` together and fails
    /// together at Layer 14 `wait(1)` without diverging across P2P barriers).
    #[inline]
    pub(super) fn signal_failed(&self) {
        for slot in &self.state {
            let _ = slot.compare_exchange(
                Self::PENDING,
                Self::FAILED,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
        }
    }

    #[inline]
    pub(super) fn wait(&self, eng_idx: usize) -> Result<()> {
        let mut spins = 0u32;
        let state = loop {
            let s = self.state[eng_idx].load(Ordering::Acquire);
            if s != Self::PENDING {
                break s;
            }
            if spins < 256 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                std::thread::yield_now();
            }
        };
        if state != Self::READY {
            return Err(anyhow::Error::new(SymmetricPrefillEngramAbort { eng_idx }));
        }
        Ok(())
    }
}

/// RAII guard that wakes all TP ranks waiting on [`PrefillGpuEngramSync`] if the background
/// GPU Engram thread exits via `Err` or unwinds on panic before signalling both layers ready.
struct PrefillGpuEngramSyncGuard<'a> {
    sync: &'a PrefillGpuEngramSync,
    armed: bool,
}

impl Drop for PrefillGpuEngramSyncGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        if self.armed {
            self.sync.signal_failed();
        }
    }
}

/// Opt-in BF16 wire reduction for prefill FFN `AllReduce` (`DS_PREFILL_FFN_AR_BF16=1`); defaults
/// to exact FP32 wire (`false`) to preserve strict lossless prediction parity across 40 layers.
#[inline]
fn prefill_ffn_ar_bf16() -> bool {
    static PREFILL_FFN_AR_BF16: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *PREFILL_FFN_AR_BF16.get_or_init(|| std::env::var_os("DS_PREFILL_FFN_AR_BF16").is_some())
}

/// Matches `ds_quant_gemm.cu:use_sm120_mxfp4_prefill()` (`DS_PREFILL_MOE_TC32=1` disables SM120
/// MXFP8 prefill MoE in favor of the legacy FP16 TC32 path).
#[inline]
fn prefill_moe_tc32() -> bool {
    static PREFILL_MOE_TC32: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *PREFILL_MOE_TC32.get_or_init(|| {
        std::env::var("DS_PREFILL_MOE_TC32")
            .ok()
            .is_some_and(|v| v.starts_with('1'))
    })
}

/// Optional per-stage prefill timing profiler (`DS_PROFILE_STAGES=1`).
#[inline]
fn prefill_profile_stages() -> bool {
    static PROF_STAGES_FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *PROF_STAGES_FLAG.get_or_init(|| std::env::var_os("DS_PROFILE_STAGES").is_some())
}

/// One sequence's final short-suffix (`1..=128` tokens) item for packed multi-sequence prefill.
#[derive(Debug, Clone, Copy)]
pub struct PackedPrefillItem<'a> {
    /// Active KV slot index (`0..max_batch`).
    pub seq_slot: i32,
    /// Starting prompt position (previous KV `[0..start_pos)` already resident in `seq_slot`).
    pub start_pos: usize,
    /// Remaining prompt suffix tokens (`1 <= tokens.len() <= 128`, always `is_final = true`).
    pub tokens: &'a [u32],
    /// 3-token compressed Engram history immediately preceding `start_pos`.
    pub init_hist: [i64; 3],
    /// Sampling temperature (`<= 1e-4` for greedy argmax).
    pub temperature: f32,
    /// Nucleus top-p threshold.
    pub top_p: f32,
    /// Per-sequence PRNG state.
    pub rng_state: u64,
}

impl Gb300ModelRunner {
    /// Maximum prompt prefill chunk size supported by this runner (`512` with `PrefillScratch`, else `<= 16`).
    #[inline]
    pub fn max_prefill_chunk(&self) -> usize {
        self.prefill_scratch
            .as_ref()
            .map_or_else(|| self.scratch.max_batch.min(16), |p| p.max_m)
    }

    /// Causal multi-token prompt prefill chunk (`tokens.len() <= max_prefill_chunk()`) for one `seq_slot`.
    /// Dispatches `k <= 16` to the warm CUDA-Graph path (taking the intermediate-prefill fast path
    /// when `!is_final`) and `17..=512` to the dedicated large-chunk Tensor Core MXFP4 `MoE` + `FlashMLA`
    /// path (capturing crossed 128-token `WindowBlock`s internally, skipping intermediate LM head,
    /// and seeding `DSpark` KV when needed).
    /// Returns `(last_predicted_token_if_final, final_engram_hist)`.
    #[inline]
    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    /// Encodes each prepared image into an `Arc`-shared `EncodedImage` span for the Layer-0 `h_hc`
    /// injection, reusing the LRU cache for a repited image.
    ///
    /// # Errors
    ///
    /// Fails when the vision encoder is not loaded in this engine, and propagates the devic error
    /// of the `ViT` + Aligner launchers.
    pub fn encode_images(
        &self,
        images: &[ds_frontend::PreparedImage],
        min_pos: usize,
    ) -> Result<Vec<crate::vision::EncodedImage>> {
        let needed: Vec<&ds_frontend::PreparedImage> = images
            .iter()
            .filter(|img| img.start.saturating_add(img.types.len()) > min_pos)
            .collect();
        if needed.is_empty() {
            return Ok(Vec::new());
        }
        let vis = self
            .vision
            .as_ref()
            .context("vision encoder not loaded in this engine")?;
        let _flight = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::VisionEncode, needed.len());
        let mut out = Vec::with_capacity(needed.len());
        for img in needed {
            out.push(vis.encode_image(img, &self.stream)?);
        }
        Ok(out)
    }

    /// Clear one-shot per-step logit-mask and readout-capture flags while preserving any
    /// already-copied `last_readout_hidden_bf16` payload until `extract_readout` / `clear_readout_capture`.
    #[inline]
    fn clear_one_shot_step_flags(&mut self) {
        self.logit_mask_rows = 0;
        self.force_full_logits = false;
        self.capture_readout_hidden = false;
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the prefill chunk needs the slot, the strip range, the tokens, the Engram history and the stream in one call site"
    )]    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "the flags select the devic path (KV, `DSpark`, or graph variant) for the same stage and are consumed as branch conditions at the call site; an enum would add a conversion at every caller without removing the branch"
    )]
    /// Causal multi-token prompt prefill chunk for one `seq_slot`, dispatching `k <= 16` to the warm
    /// CUDA-Graph path and `17..=512` to the large-chunk Tensor Core MXFP4 `MoE` + `FlashMLA` path.
    ///
    /// Returns `(last_predicted_token_if_final, final_engram_hist)`.
    ///
    /// # Errors
    ///
    /// Propagates the devic error of any launcher on the prefill path, and fials when the runner is
    /// not sized for `start_pos + tokens.len()`.
    pub fn forward_real_prefill_chunk(
        &mut self,
        seq_slot: i32,
        start_pos: usize,
        tokens: &[u32],
        next_tokens: Option<&[u32]>,
        init_hist: [i64; 3],
        temperature: f32,
        top_p: f32,
        is_final: bool,
        prompt_len: usize,
        shared_target: Option<usize>,
        encoded_images: Option<&[crate::vision::EncodedImage]>,
        rng_state: &mut u64,
    ) -> Result<(Option<u32>, [i64; 3])> {
        let res = (|| -> Result<(Option<u32>, [i64; 3])> {
            let k = tokens.len();
            let max_k = self.max_prefill_chunk();
            ensure!(k > 0 && k <= max_k, "prefill chunk {k} must be in 1..={max_k}");
            let chunk_end = start_pos.saturating_add(k);
            if let Ok(slot_idx) = usize::try_from(seq_slot) {
                self.invalidate_slot_live_kv_if_below(slot_idx, start_pos);
                self.record_slot_kv_high_water(slot_idx, chunk_end);
            }
            let has_img = encoded_images.is_some_and(|imgs| {
                imgs.iter()
                    .any(|im| im.start < chunk_end && im.start.saturating_add(im.data.span_len) > start_pos)
            });
            // Keep short prompts (k < 64) on the warm B<=16 CUDA-Graph path for lowest short-TTFT
            // and hot-swap warmup; dispatch large chunks (or any chunk with image spans) to PrefillScratch.
            if (k >= 64 || has_img) && self.prefill_scratch.is_some() {
                let (tok, final_hist) = self.forward_real_prefill_large(
                    seq_slot,
                    start_pos,
                    tokens,
                    next_tokens,
                    init_hist,
                    temperature,
                    top_p,
                    is_final,
                    prompt_len,
                    shared_target,
                    encoded_images,
                    rng_state,
                )?;
                return Ok((if is_final { Some(tok) } else { None }, final_hist));
            }
            ensure!(
                !has_img,
                "multimodal prefill requires PrefillScratch (image spans cannot use small-chunk fallback)"
            );
            let seed_dspark =
                is_final || prefill_chunk_needs_dspark_seed(start_pos, k, prompt_len, shared_target);
            ensure!(k <= 16, "prefill chunk {k} > 16 without PrefillScratch");
            let mut pos_ids = [0i32; 16];
            let mut seq_slots = [seq_slot; 16];
            let mut hists = [[0i64; 3]; 16];
            let pad_cid = self
                .engram_hasher
                .as_ref()
                .map_or(2, |h| h.pad_compressed_id());
            let mut cur_h = init_hist;
            for i in 0..k {
                pos_ids[i] = count_i32(start_pos + i);
                seq_slots[i] = seq_slot;
                hists[i] = cur_h;
                let cid = self
                    .engram_hasher
                    .as_deref()
                    .map_or(pad_cid, |h| h.compress_id(tokens[i]));
                cur_h = [cur_h[1], cur_h[2], cid];
            }

            let pred_tok = if is_final {
                let mut temps = [0.0f32; 16];
                let mut top_ps = [1.0f32; 16];
                temps[k - 1] = temperature;
                top_ps[k - 1] = top_p;
                let preds = self.forward_real_step(
                    tokens,
                    &pos_ids[..k],
                    &seq_slots[..k],
                    &hists[..k],
                    &temps[..k],
                    &top_ps[..k],
                    rng_state,
                )?;
                Some(preds[k - 1])
            } else {
                self.forward_real_prefill_step(
                    tokens,
                    &pos_ids[..k],
                    &seq_slots[..k],
                    &hists[..k],
                )?;
                None
            };

            if is_final {
                // `forward_real_step` already overlaps DSpark KV seeding for all b in 1..=16 (H6/LOW-1).
                if self.tp.rank == 0 && self.dspark.is_some() && seq_slot >= 0 {
                    self.mark_slot_mtp_seeded(idx_usize(seq_slot), start_pos, start_pos + k);
                }
            } else if seed_dspark {
                self.dspark_seed_kv(seq_slot, count_i32(start_pos), k)?;
            }
            Ok((pred_tok, cur_h))
        })();
        if is_final && res.is_err() {
            self.clear_one_shot_step_flags();
        }
        res
    }

    /// Dedicated large-chunk (`64 <= k <= PREFILL_MAX_M = 2048`) causal prefill path using
    /// `PrefillScratch` (512-token attention/Engram/shared strips + full-chunk 2048-token split
    /// HBM + 2-bank Copy-Engine-staged cold MXFP4 `MoE` with fused W13+SwiGLU), 2560-slot per-layer
    /// window ring staging, inline 128-token `WindowBlock` capture, L39 post-KV skip on `!is_final`,
    /// and last-token-only LM head on final chunks.
    #[expect(
        clippy::too_many_arguments,
        reason = "the large-chunk prefill needs the slot, the strip range, the tokens, the Engram history and the stream in one call site"
    )]    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "the flags select the devic path (KV, `DSpark`, or graph variant) for the same stage and are consumed as branch conditions at the call site; an enum would add a conversion at every caller without removing the branch"
    )]
    /// Large-chunk prompt prefill: `M = tokens.len() <= 8192` rows through the Tensor Core MXFP4
    /// `MoE`, fused `FlashMLA` prefill attention, and the `DSpark` KV seed at the chunk tail.
    ///
    /// # Errors
    ///
    /// Propagates the devic error of any launcher on the strip path and of the Engram prefetch, and
    /// fials when the strip plan does not fit the allocator's `M <= max_m`.
    pub(super) fn forward_real_prefill_large(
        &mut self,
        seq_slot: i32,
        start_pos: usize,
        tokens: &[u32],
        next_tokens: Option<&[u32]>,
        init_hist: [i64; 3],
        temperature: f32,
        top_p: f32,
        is_final: bool,
        prompt_len: usize,
        shared_target: Option<usize>,
        encoded_images: Option<&[crate::vision::EncodedImage]>,
        rng_state: &mut u64,
    ) -> Result<(u32, [i64; 3])> {
        let res = (|| -> Result<(u32, [i64; 3])> {
        ensure!(
            seq_slot >= 0 && idx_usize(seq_slot) < self.scratch.max_batch,
            "prefill seq_slot ({seq_slot}) out of bounds [0, {})",
            self.scratch.max_batch
        );
        ensure!(
            self.prefill_scratch.is_some(),
            "forward_real_prefill_large requires PrefillScratch"
        );
        let max_k = self.max_prefill_chunk();
        ensure!(
            !tokens.is_empty() && tokens.len() <= max_k,
            "prefill chunk len ({}) out of bounds [1, {max_k}]",
            tokens.len()
        );
        ensure!(
            start_pos + tokens.len() <= self.scratch.max_seq_len,
            "prefill range [{start_pos}..{}) exceeds max_seq_len ({})",
            start_pos + tokens.len(),
            self.scratch.max_seq_len
        );
        if let Ok(slot_idx) = usize::try_from(seq_slot) {
            self.invalidate_slot_live_kv_if_below(slot_idx, start_pos);
            self.record_slot_kv_high_water(slot_idx, start_pos.saturating_add(tokens.len()));
        }
        if self.tp_followers.is_some() || (self.engram_gpu_active && self.engram_gpu_coordinator.is_some()) {
            static PROF_PREFILL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let prof = *PROF_PREFILL.get_or_init(|| std::env::var_os("DS_PROFILE_STEP").is_some());
            let t_pf0 = if prof { Some(Instant::now()) } else { None };
            let k = tokens.len();

            let mut gpu_engram_bank: Option<usize> = None;
            let mut gpu_engram_sync: Option<Arc<PrefillGpuEngramSync>> = None;
            let mut gpu_cur_plan: Option<(usize, Arc<PrefillGpuEngramSync>)> = None;
            let mut gpu_next_plan: Option<(usize, &[u32], [i64; 3], u64)> = None;
            let pregathered: Option<Arc<[Vec<u16>; 2]>> =
                if let (Some(ptrs), Some(hasher)) = (self.engram_table_ptrs, self.engram_hasher.as_deref()) {
                    if self.engram_gpu_active && self.engram_gpu_coordinator.is_some() {
                        let cur_hash = hash_prefill_tokens(tokens);
                        let (max_m, pref_hit) = {
                            let ps = self
                                .prefill_scratch
                                .as_mut()
                                .expect("prefill_scratch checked Some");
                            let hit = ps.prefetched_engram.take().filter(|pref| {
                                !self.in_warmup
                                    && !self.is_probe_mode
                                    && pref.seq_slot == seq_slot
                                    && pref.start_pos == start_pos
                                    && pref.len == k
                                    && pref.init_hist == init_hist
                                    && pref.tokens_hash == cur_hash
                            });
                            (ps.max_m, hit)
                        };
                        let mut end_hist = init_hist;
                        for &tid in &tokens[k.saturating_sub(3)..] {
                            let cid = hasher.compress_id(tid);
                            end_hist = [end_hist[1], end_hist[2], cid];
                        }
                        let bank_idx = if let Some(pref) = pref_hit {
                            // Cross-chunk GPU Engram prefetch HIT: bank is already populated on all 4 GPUs!
                            pref.bank_idx
                        } else {
                            // Chunk-0 / single-chunk miss: overlap `eng_idx=0` behind Layer 0 and
                            // `eng_idx=1` behind Layers 1..13 on the background coordinator thread!
                            let b_idx = self
                                .prefill_scratch
                                .as_ref()
                                .expect("prefill_scratch checked Some")
                                .input_bank_idx;
                            let sync = Arc::new(PrefillGpuEngramSync::new());
                            gpu_engram_sync = Some(Arc::clone(&sync));
                            gpu_cur_plan = Some((b_idx, sync));
                            b_idx
                        };
                        if !self.in_warmup && !self.is_probe_mode && !is_final
                            && let Some(nt) = next_tokens
                            && nt.len() >= 64
                            && nt.len() <= max_m
                        {
                            gpu_next_plan = Some((bank_idx ^ 1, nt, end_hist, hash_prefill_tokens(nt)));
                        }
                        gpu_engram_bank = Some(bank_idx);
                        None
                    } else {
                        let mut hists = Vec::with_capacity(k);
                        let mut cur_h = init_hist;
                        for &tid in tokens {
                            hists.push(cur_h);
                            let cid = hasher.compress_id(tid);
                            cur_h = [cur_h[1], cur_h[2], cid];
                        }
                        let elems = k * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM;
                        let mut v0 = vec![0u16; elems];
                        let mut v1 = vec![0u16; elems];
                        for (eng_idx, dst_vec) in [(&mut v0), (&mut v1)].into_iter().enumerate() {
                            let (w_addr, w_len, s_addr, s_len) = ptrs[eng_idx];
                            #[expect(
                                clippy::multiple_unsafe_ops_per_block,
                                reason = "forming immutable weight and scale byte views over the store-owned mmap for one layer"
                            )]
                            // SAFETY: `self.store` owns the immutable mmap backing these views.
                            let (w_bytes, s_bytes) = unsafe {
                                (
                                    std::slice::from_raw_parts(addr_ptr::<u8>(w_addr), w_len),
                                    std::slice::from_raw_parts(addr_ptr::<u8>(s_addr), s_len),
                                )
                            };
                            // SAFETY: `u16` and `bf16` share identical size and alignment.
                            let out_bf16: &mut [bf16] = unsafe {
                                std::slice::from_raw_parts_mut(dst_vec.as_mut_ptr().cast::<bf16>(), elems)
                            };
                            hasher.hash_and_gather_dequant_bf16(
                                eng_idx,
                                tokens,
                                &hists,
                                w_bytes,
                                s_bytes,
                                out_bf16,
                            )?;
                        }
                        Some(Arc::new([v0, v1]))
                    }
                } else {
                    None
                };

            let t_after_eng = if prof { Some(Instant::now()) } else { None };
            let rng_snap = *rng_state;
            let in_warmup = self.in_warmup;
            let engram_fds = self.engram_table_fds;
            let bg_gpu_engram = if (gpu_cur_plan.is_some() || gpu_next_plan.is_some())
                && let (Some(ptrs), Some(hasher)) = (self.engram_table_ptrs, self.engram_hasher.clone())
            {
                self.engram_gpu_coordinator
                    .take()
                    .map(|coord| (coord, gpu_cur_plan, gpu_next_plan, ptrs, engram_fds, hasher))
            } else {
                None
            };
            let had_bg_gpu_engram = bg_gpu_engram.is_some();
            let mut bg_gpu_coord_ret: Option<super::engram_gpu::GpuEngramCoordinator> = None;
            let mut bg_gpu_panicked = false;
            let bg_gpu_prefetched_ok = std::sync::atomic::AtomicBool::new(false);

            let mut out = std::thread::scope(|scope| {
                let bg_handle = bg_gpu_engram.map(|(mut coord, cur_plan, next_plan, ptrs, fds, hasher)| {
                    let ok_ref = &bg_gpu_prefetched_ok;
                    scope.spawn(move || {
                        let mut cur_ok = true;
                        if let Some((b_idx, cur_sync)) = cur_plan {
                            let mut sync_guard = PrefillGpuEngramSyncGuard {
                                sync: &cur_sync,
                                armed: true,
                            };
                            let res = (|| -> Result<()> {
                                coord.sync_prefill_bank_all_ranks(b_idx)?;
                                let mut chists = Vec::with_capacity(k);
                                let mut ch = init_hist;
                                for &tid in tokens {
                                    chists.push(ch);
                                    let cid = hasher.compress_id(tid);
                                    ch = [ch[1], ch[2], cid];
                                }
                                for eng_idx in 0..2 {
                                    let (w_addr, w_len, s_addr, s_len) = ptrs[eng_idx];
                                    #[expect(
                                        clippy::multiple_unsafe_ops_per_block,
                                        reason = "forming immutable weight and scale byte views over the store-owned mmap for one layer"
                                    )]
                                    // SAFETY: `self.store` owns the immutable mmap backing these views.
                                    let (w_bytes, s_bytes) = unsafe {
                                        (
                                            std::slice::from_raw_parts(addr_ptr::<u8>(w_addr), w_len),
                                            std::slice::from_raw_parts(addr_ptr::<u8>(s_addr), s_len),
                                        )
                                    };
                                    let w_pread = fds.map(|f| f[eng_idx]);
                                    let stream_kind = if eng_idx == 1 {
                                        super::engram_gpu::EngramStreamKind::PrefillBackground
                                    } else {
                                        super::engram_gpu::EngramStreamKind::HighPriority
                                    };
                                    coord.populate_prefill_layer(
                                        b_idx,
                                        eng_idx,
                                        tokens,
                                        &chists,
                                        &hasher,
                                        w_bytes,
                                        s_bytes,
                                        w_pread,
                                        stream_kind,
                                    )?;
                                    cur_sync.signal_ready(eng_idx);
                                }
                                Ok(())
                            })();
                            if res.is_ok() {
                                sync_guard.armed = false;
                            } else {
                                cur_ok = false;
                            }
                            drop(sync_guard);
                        }
                        if cur_ok && let Some((nb_idx, nt, init_nh, _)) = next_plan {
                            let ok = (|| -> Result<()> {
                                coord.sync_prefill_bank_all_ranks(nb_idx)?;
                                let nk = nt.len();
                                let mut nhists = Vec::with_capacity(nk);
                                let mut ch = init_nh;
                                for &tid in nt {
                                    nhists.push(ch);
                                    let cid = hasher.compress_id(tid);
                                    ch = [ch[1], ch[2], cid];
                                }
                                for eng_idx in 0..2 {
                                    let (w_addr, w_len, s_addr, s_len) = ptrs[eng_idx];
                                    #[expect(
                                        clippy::multiple_unsafe_ops_per_block,
                                        reason = "forming immutable weight and scale byte views over the store-owned mmap for one layer"
                                    )]
                                    // SAFETY: `self.store` owns the immutable mmap backing these views.
                                    let (w_bytes, s_bytes) = unsafe {
                                        (
                                            std::slice::from_raw_parts(addr_ptr::<u8>(w_addr), w_len),
                                            std::slice::from_raw_parts(addr_ptr::<u8>(s_addr), s_len),
                                        )
                                    };
                                    let w_pread = fds.map(|f| f[eng_idx]);
                                    coord.populate_prefill_layer(
                                        nb_idx,
                                        eng_idx,
                                        nt,
                                        &nhists,
                                        &hasher,
                                        w_bytes,
                                        s_bytes,
                                        w_pread,
                                        super::engram_gpu::EngramStreamKind::PrefillBackground,
                                    )?;
                                }
                                Ok(())
                            })()
                            .is_ok();
                            if ok {
                                ok_ref.store(true, std::sync::atomic::Ordering::Release);
                            }
                        }
                        coord
                    })
                });

                if let Some(ref followers) = self.tp_followers
                    && let Err(e) = followers.send_all(|| tp4::TpCmd::ForwardRealPrefillLarge {
                        seq_slot,
                        start_pos,
                        tokens: tokens.to_vec(),
                        init_hist,
                        temperature,
                        top_p,
                        is_final,
                        prompt_len,
                        shared_target,
                        rng_state: rng_snap,
                        in_warmup,
                        pregathered_engram: pregathered.clone(),
                        gpu_engram_bank,
                        gpu_engram_sync: gpu_engram_sync.clone(),
                        encoded_images: encoded_images.map(<[crate::vision::EncodedImage]>::to_vec),
                    })
                {
                    if let Some(h) = bg_handle {
                        match h.join() {
                            Ok(c) => bg_gpu_coord_ret = Some(c),
                            Err(_) => bg_gpu_panicked = true,
                        }
                    }
                    return Err(e);
                }
                let res = self.forward_real_prefill_large_impl(
                    seq_slot,
                    start_pos,
                    tokens,
                    None,
                    init_hist,
                    temperature,
                    top_p,
                    is_final,
                    prompt_len,
                    shared_target,
                    encoded_images,
                    rng_state,
                    pregathered.as_deref(),
                    gpu_engram_bank,
                    gpu_engram_sync.as_deref(),
                );
                let step_out = if let Some(ref followers) = self.tp_followers {
                    let f_res = followers.wait_all();
                    res.and_then(|v| f_res.map(|()| v))
                } else {
                    res
                };
                if let Some(h) = bg_handle {
                    match h.join() {
                        Ok(c) => bg_gpu_coord_ret = Some(c),
                        Err(_) => bg_gpu_panicked = true,
                    }
                }
                step_out
            });
            if let Some(coord) = bg_gpu_coord_ret {
                self.engram_gpu_coordinator = Some(coord);
            } else if had_bg_gpu_engram || bg_gpu_panicked {
                // Coordinator was moved into the background thread and never returned (panic);
                // disable GPU Engram across all ranks so no later chunk reads stale `engram_emb_dev`.
                tracing::error!(
                    "background GPU Engram thread terminated without returning coordinator; disabling GPU Engram across all ranks"
                );
                if let Err(disable_err) = self.disable_engram_gpu_world() {
                    tracing::error!(
                        error = %disable_err,
                        "failed to cleanly disable GPU Engram across all ranks after background panic"
                    );
                }
                if out.is_ok() {
                    out = Err(anyhow::anyhow!(
                        "background GPU Engram thread panicked; disabled GPU Engram across all ranks"
                    ));
                }
            }
            if out.is_ok()
                && bg_gpu_prefetched_ok.load(std::sync::atomic::Ordering::Acquire)
                && let Some((nb_idx, nt, end_hist, n_hash)) = gpu_next_plan
                && let Some(ref mut ps) = self.prefill_scratch
            {
                ps.prefetched_engram = Some(PrefetchedEngram {
                    bank_idx: nb_idx,
                    seq_slot,
                    start_pos: start_pos + k,
                    len: nt.len(),
                    init_hist: end_hist,
                    tokens_hash: n_hash,
                });
            }
            if let (Some(t0), Some(te)) = (t_pf0, t_after_eng) {
                tracing::info!(
                    start_pos,
                    k,
                    is_final,
                    engram_ms = format_args!("{:.2}", te.duration_since(t0).as_secs_f64() * 1000.0),
                    gpu_ms = format_args!("{:.2}", te.elapsed().as_secs_f64() * 1000.0),
                    total_ms = format_args!("{:.2}", t0.elapsed().as_secs_f64() * 1000.0),
                    "PROFILE_PREFILL_CHUNK"
                );
            }
            out
        } else {
            self.forward_real_prefill_large_impl(
                seq_slot,
                start_pos,
                tokens,
                next_tokens,
                init_hist,
                temperature,
                top_p,
                is_final,
                prompt_len,
                shared_target,
                encoded_images,
                rng_state,
                None,
                None,
                None,
            )
        }
        })();
        if is_final && res.is_err() {
            self.clear_one_shot_step_flags();
        }
        res
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the large-chunk prefill implementation threads slot, range, tokens, optional pregathered Engram, and sampling state"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "linear 40-layer prefill strip sequence with stream ordering invariants"
    )]
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "flags select terminal/KV path variants"
    )]
    pub(super) fn forward_real_prefill_large_impl(
        &mut self,
        seq_slot: i32,
        start_pos: usize,
        tokens: &[u32],
        next_tokens: Option<&[u32]>,
        init_hist: [i64; 3],
        temperature: f32,
        top_p: f32,
        is_final: bool,
        prompt_len: usize,
        shared_target: Option<usize>,
        encoded_images: Option<&[crate::vision::EncodedImage]>,
        rng_state: &mut u64,
        pregathered_engram: Option<&[Vec<u16>; 2]>,
        gpu_engram_bank: Option<usize>,
        gpu_engram_sync: Option<&PrefillGpuEngramSync>,
    ) -> Result<(u32, [i64; 3])> {
        // Consume one-shot final-chunk readout/mask flags at entry so early `?` errors cannot
        // leak armed flags into a later batch (`HIGH-1`).
        let (masked, capture_hidden) = if is_final {
            let m = std::mem::take(&mut self.logit_mask_rows) > 0;
            self.force_full_logits = false;
            let ch = std::mem::take(&mut self.capture_readout_hidden);
            (m, ch)
        } else {
            (false, false)
        };
        let k = tokens.len();
        ensure!(
            seq_slot >= 0 && idx_usize(seq_slot) < self.scratch.max_batch,
            "prefill seq_slot ({seq_slot}) out of bounds [0, {})",
            self.scratch.max_batch
        );
        let seq_slot_u = idx_usize(seq_slot);
        ensure!(
            start_pos + k <= self.scratch.max_seq_len,
            "prefill range [{start_pos}..{}) exceeds max_seq_len ({})",
            start_pos + k,
            self.scratch.max_seq_len
        );
        let mut p2p_guard = tp4::P2pCollectiveGuard::for_followers(
            "ForwardRealPrefillLarge",
            self.tp_followers.as_ref(),
        );

        // Commit any background hot-swaps completed before this chunk so expert tables stay consistent.
        if !self.pending_swaps.is_empty() {
            self.commit_completed_hot_swaps()?;
        }
        let flight = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::PrefillLarge, k);
        flight.set_subop(FlightSubop::EngramGather);

        let pad_cid = self
            .engram_hasher
            .as_ref()
            .map_or(2, |h| h.pad_compressed_id());
        let mut hists = Vec::with_capacity(k);
        let mut cur_h = init_hist;
        for &tid in tokens {
            hists.push(cur_h);
            let cid = self
                .engram_hasher
                .as_deref()
                .map_or(pad_cid, |h| h.compress_id(tid));
            cur_h = [cur_h[1], cur_h[2], cid];
        }

        let n_layers = self.layers.len();
        let blk_elems = PREFIX_WIN_BLOCK * ds41::HEAD_DIM;
        let win_blk_elems = n_layers * blk_elems;
        let mtp_blk_elems = ds41::NUM_MTP_LAYERS * blk_elems;
        let strip_m = self
            .prefill_scratch
            .as_ref()
            .expect("prefill_scratch checked Some")
            .strip_m;
        let need_dspark_seed = self.dspark.is_some()
            && (self.in_warmup
                || is_final
                || prefill_chunk_needs_dspark_seed(start_pos, k, prompt_len, shared_target));
        let dspark_tail_m = k.min(PREFILL_DSPARK_TAIL_M.min(strip_m));
        let dspark_tail_off = k - dspark_tail_m;

        let existing_blocks = self.slot_total_win_blocks(seq_slot_u);
        let block_ids = if self.is_probe_mode || self.in_warmup {
            Vec::new()
        } else {
            prefill_completed_window_blocks(
                existing_blocks,
                start_pos,
                k,
                prompt_len,
                MAX_PREFIX_WIN_BLOCKS_PER_SNAP,
            )
        };
        debug_assert!(block_ids.len() <= MAX_WIN_BOUNCE_SLOTS, "the staging capacity must hold the request");
        let mut block_mtp_slots: Vec<Option<usize>> = Vec::with_capacity(block_ids.len());
        let mut next_mtp_slot = 0usize;
        for &b_idx in &block_ids {
            let blk_start = b_idx * PREFIX_WIN_BLOCK;
            if need_dspark_seed
                && blk_start >= start_pos + dspark_tail_off
                && next_mtp_slot < MAX_MTP_BOUNCE_SLOTS
            {
                block_mtp_slots.push(Some(next_mtp_slot));
                next_mtp_slot += 1;
            } else {
                block_mtp_slots.push(None);
            }
        }

        // Claim the next reusable pinned bounce bank and drain ONLY its older DMA (already finished
        // from 2 chunks ago -> plain Grace Vec<u16> copy, ZERO per-block cudaHostAlloc / stream.sync!).
        let wb_bank_idx = if block_ids.is_empty() {
            None
        } else if let Some(ref mut pool) = self.win_bounce {
            let b_idx = pool.next_bank;
            pool.drain_bank(b_idx, &mut self.slot_win_blocks)?;
            pool.next_bank = b_idx ^ 1;
            Some(b_idx)
        } else {
            None
        };

        // 1. Claim the ping-pong PrefillInputBank (reusing cross-chunk prefetched Engram if the
        //    previous chunk already gathered it into this bank behind 350ms of GPU compute!) and
        //    schedule next-chunk Engram prefetch into the alternate bank on the same worker thread.
        let cur_tokens_hash = hash_prefill_tokens(tokens);
        let engram_table_ptrs = self.engram_table_ptrs;
        let engram_hasher = self.engram_hasher.as_deref();
        let can_engram = engram_table_ptrs.is_some() && engram_hasher.is_some();
        let (in_bank_idx, engram_dst_ptrs, engram_prefetched, next_prefetch_plan) = {
            let prefill = self
                .prefill_scratch
                .as_mut()
                .expect("prefill_scratch checked Some");
            ensure!(
                k <= prefill.max_m,
                "prefill k={k} exceeds PrefillScratch max_m={}",
                prefill.max_m
            );
            let pref_opt = prefill.prefetched_engram.take();
            let (idx, hit) = if let Some(forced_idx) = gpu_engram_bank {
                prefill.input_bank_idx = forced_idx ^ 1;
                (forced_idx, true)
            } else {
                match pref_opt {
                    Some(pref)
                        if can_engram
                            && !self.in_warmup
                            && !self.is_probe_mode
                            && pref.seq_slot == seq_slot
                            && pref.start_pos == start_pos
                            && pref.len == k
                            && pref.init_hist == init_hist
                            && pref.tokens_hash == cur_tokens_hash =>
                    {
                        prefill.input_bank_idx = pref.bank_idx ^ 1;
                        (pref.bank_idx, true)
                    }
                    _ => {
                        let i = prefill.input_bank_idx;
                        prefill.input_bank_idx = i ^ 1;
                        (i, false)
                    }
                }
            };
            {
                let bank = &mut prefill.input_banks[idx];
                if bank.in_flight {
                    bank.done_ev.sync()?;
                    bank.in_flight = false;
                    bank.in_flight_images.clear();
                }
                bank.in_flight_images.clear();
                if let Some(imgs) = encoded_images {
                    let chunk_end = start_pos.saturating_add(k);
                    for im in imgs {
                        if im.start < chunk_end && im.start.saturating_add(im.data.span_len) > start_pos {
                            bank.in_flight_images.push(im.clone());
                        }
                    }
                }
                bank.d_token_ids.as_mut_slice()[..k].copy_from_slice(tokens);
                let pos_sl = bank.d_pos_ids.as_mut_slice();
                let slot_sl = bank.d_seq_slots.as_mut_slice();
                for i in 0..k {
                    pos_sl[i] = count_i32(start_pos + i);
                    slot_sl[i] = seq_slot;
                }
                if let Some(eng) = pregathered_engram
                    && let Some(ref mut uva) = bank.engram_emb_uva
                {
                    let elems = k * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM;
                    uva[0].as_mut_slice()[..elems].copy_from_slice(&eng[0][..elems]);
                    uva[1].as_mut_slice()[..elems].copy_from_slice(&eng[1][..elems]);
                }
            }
            let ptrs = if let Some(ref mut uva) = prefill.input_banks[idx].engram_emb_uva {
                [
                    uva[0].as_mut_slice().as_mut_ptr(),
                    uva[1].as_mut_slice().as_mut_ptr(),
                ]
            } else {
                [std::ptr::null_mut(), std::ptr::null_mut()]
            };
            let next_plan = if gpu_engram_bank.is_none()
                && can_engram
                && !self.in_warmup
                && !self.is_probe_mode
                && !is_final
            {
                next_tokens.and_then(|nt| {
                    if nt.len() >= 64 && nt.len() <= prefill.max_m {
                        let nb_idx = idx ^ 1;
                        let nb = &mut prefill.input_banks[nb_idx];
                        let need_sync = nb.in_flight;
                        nb.engram_emb_uva.as_mut().map(|uva| {
                            let n_ptrs = [
                                ptr_usize_mut(uva[0].as_mut_slice().as_mut_ptr()),
                                ptr_usize_mut(uva[1].as_mut_slice().as_mut_ptr()),
                            ];
                            (nb_idx, need_sync, n_ptrs, nt, hash_prefill_tokens(nt))
                        })
                    } else {
                        None
                    }
                })
            } else {
                None
            };
            (idx, ptrs, hit, next_plan)
        };
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        let engram_elems = k * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM;
        let engram_dst_addrs = [ptr_usize(engram_dst_ptrs[0]), ptr_usize(engram_dst_ptrs[1])];
        let cur_engram_done = !can_engram || engram_prefetched || pregathered_engram.is_some();
        let engram_ready = [
            std::sync::atomic::AtomicBool::new(cur_engram_done),
            std::sync::atomic::AtomicBool::new(cur_engram_done),
        ];
        let engram_err: parking_lot::Mutex<Option<anyhow::Error>> = parking_lot::Mutex::new(None);
        let next_prefetched_ok = std::sync::atomic::AtomicBool::new(false);
        let wait_engram = |eng_idx: usize| -> Result<()> {
            while !engram_ready[eng_idx].load(std::sync::atomic::Ordering::Acquire) {
                std::thread::yield_now();
            }
            if let Some(err) = engram_err.lock().take() {
                return Err(err);
            }
            Ok(())
        };

        // 2. Execute all 40 layers while scoped background threads overlap:
        //    (a) CPU Engram gather/prefetch (when GPU Engram cache is inactive), and
        //    (b) rank-0 `WinBlockBouncePool::drain_bank` on the idle alternate bank (`bi ^ 1`, or
        //        both banks when this chunk does not capture blocks) so 335 MiB THP alloc + copy
        //        never stalls Layer 0 on subsequent chunks!
        flight.set_subop(FlightSubop::GpuExec);
        let win_bounce_win_ptr: *mut u16 = wb_bank_idx
            .and_then(|bi| self.win_bounce.as_ref().map(|p| p.banks[bi].window_kv.as_ptr().cast_mut()))
            .unwrap_or(std::ptr::null_mut());
        let win_bounce_mtp_ptr: *mut u16 = wb_bank_idx
            .and_then(|bi| self.win_bounce.as_ref().map(|p| p.banks[bi].mtp_window_kv.as_ptr().cast_mut()))
            .unwrap_or(std::ptr::null_mut());
        let bg_win_drain_mode: Option<usize> = self.win_bounce.as_ref().and_then(|pool| {
            if let Some(bi) = wb_bank_idx {
                let other = bi ^ 1;
                if pool.banks[other].dma_in_flight || !pool.banks[other].pending.is_empty() {
                    Some(other)
                } else {
                    None
                }
            } else if pool.banks.iter().any(|b| b.dma_in_flight || !b.pending.is_empty()) {
                Some(usize::MAX)
            } else {
                None
            }
        });
        let mut bg_win_state = if bg_win_drain_mode.is_some() {
            Some((
                self.win_bounce.take().expect("win_bounce checked Some"),
                std::mem::take(&mut self.slot_win_blocks),
            ))
        } else {
            None
        };
        let mut bg_win_res: Result<()> = Ok(());

        let scope_res = {
        let prefill = self
            .prefill_scratch
            .as_ref()
            .expect("prefill_scratch checked Some");
        let in_bank = &prefill.input_banks[in_bank_idx];
        let s = self.stream.raw();
        let aux = self.aux_stream.raw();
        let swap_s = self.swap_stream.raw();
        let d_u = ds41::HIDDEN_SIZE;
        let hc_u = ds41::HC_MULT;
        let d = count_i32(d_u);
        let hc = count_i32(hc_u);
        let m = count_i32(k);
        let qr_kv_stride = count_i32(ds41::Q_LORA_RANK + ds41::HEAD_DIM);
        let h_a = prefill.h_hc.as_ptr().cast_mut();
        let h_b = prefill.h_hc_alt.as_ptr().cast_mut();
        let pm_a = prefill.pre_mix.as_ptr().cast_mut();
        let pm_b = prefill.next_pre_mix.as_ptr().cast_mut();
        let max_b = self.scratch.max_batch;
        let win_ring_elems = WINDOW_RING_CAP * ds41::HEAD_DIM;
        let topk_row = ds41::SLIDING_WINDOW + ds41::INDEX_TOPK;
        let idx_q_row = ds41::INDEX_N_HEADS * ds41::INDEX_HEAD_DIM;
        let eng_row = ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM;

        let hists_sl = &hists[..k];
        std::thread::scope(|scope| -> Result<()> {
            let bg_win_res_ref = &mut bg_win_res;
            if let (Some(mode), Some((pool, slot_win_blocks))) =
                (bg_win_drain_mode, bg_win_state.as_mut())
            {
                scope.spawn(move || {
                    *bg_win_res_ref = if mode == usize::MAX {
                        pool.drain_all(slot_win_blocks)
                    } else {
                        pool.drain_bank(mode, slot_win_blocks)
                    };
                });
            }
            if let (Some(ptrs), Some(hasher)) = (engram_table_ptrs, engram_hasher)
                && (!cur_engram_done || next_prefetch_plan.is_some()) {
                    let ready_ref = &engram_ready;
                    let err_ref = &engram_err;
                    let next_ok_ref = &next_prefetched_ok;
                    let next_done_ev = next_prefetch_plan
                        .map(|(nb_idx, need_sync, _, _, _)| (need_sync, &prefill.input_banks[nb_idx].done_ev));
                    let next_job = next_prefetch_plan.map(|(_, _, n_ptrs, nt, _)| (n_ptrs, nt, cur_h));
                    scope.spawn(move || {
                        if !cur_engram_done {
                            for eng_idx in 0..2 {
                                let (w_addr, w_len, s_addr, s_len) = ptrs[eng_idx];
                                #[expect(
                                    clippy::multiple_unsafe_ops_per_block,
                                    reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                                )]
                                // SAFETY: the view was derived from a live `UVa`/mmap slab of exactly this length, so it covers initialised bytys the slab owns.
                                let (w_bytes, s_bytes) = unsafe {
                                    (
                                        std::slice::from_raw_parts(addr_ptr::<u8>(w_addr), w_len),
                                        std::slice::from_raw_parts(addr_ptr::<u8>(s_addr), s_len),
                                    )
                                };
                                // SAFETY: the view was derived from a live `UVa`/mmap slab of exactly this length, so it covers initialised bytys the slab owns.
                                let out_bf16: &mut [bf16] = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        addr_ptr_mut::<u16>(engram_dst_addrs[eng_idx]).cast::<bf16>(),
                                        engram_elems,
                                    )
                                };
                                if let Err(e) = hasher.hash_and_gather_dequant_bf16(
                                    eng_idx,
                                    tokens,
                                    hists_sl,
                                    w_bytes,
                                    s_bytes,
                                    out_bf16,
                                ) {
                                    *err_ref.lock() = Some(e);
                                }
                                std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                                ready_ref[eng_idx].store(true, std::sync::atomic::Ordering::Release);
                            }
                        }
                        if let Some((n_ptrs, nt, init_nh)) = next_job {
                            if let Some((true, ev)) = next_done_ev
                                && ev.sync().is_err() {
                                    return;
                                }
                            let nk = nt.len();
                            let mut nhists = Vec::with_capacity(nk);
                            let mut ch = init_nh;
                            for &tid in nt {
                                nhists.push(ch);
                                let cid = hasher.compress_id(tid);
                                ch = [ch[1], ch[2], cid];
                            }
                            let n_elems = nk * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM;
                            let mut ok = true;
                            for eng_idx in 0..2 {
                                let (w_addr, w_len, s_addr, s_len) = ptrs[eng_idx];
                                #[expect(
                                    clippy::multiple_unsafe_ops_per_block,
                                    reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                                )]
                                // SAFETY: the view was derived from a live `UVa`/mmap slab of exactly this length, so it covers initialised bytys the slab owns.
                                let (w_bytes, s_bytes) = unsafe {
                                    (
                                        std::slice::from_raw_parts(addr_ptr::<u8>(w_addr), w_len),
                                        std::slice::from_raw_parts(addr_ptr::<u8>(s_addr), s_len),
                                    )
                                };
                                // SAFETY: the view was derived from a live `UVa`/mmap slab of exactly this length, so it covers initialised bytys the slab owns.
                                let out_bf16: &mut [bf16] = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        addr_ptr_mut::<u16>(n_ptrs[eng_idx]).cast::<bf16>(),
                                        n_elems,
                                    )
                                };
                                if hasher
                                    .hash_and_gather_dequant_bf16(
                                        eng_idx,
                                        nt,
                                        &nhists,
                                        w_bytes,
                                        s_bytes,
                                        out_bf16,
                                    )
                                    .is_err()
                                {
                                    ok = false;
                                    break;
                                }
                            }
                            if ok {
                                std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                                next_ok_ref.store(true, std::sync::atomic::Ordering::Release);
                            }
                        }
                    });
                }

            let active_layers = n_layers;
            let prof_stages = prefill_profile_stages()
                && k >= 4096
                && (start_pos == 0
                    || start_pos == 49_152
                    || start_pos == 114_688
                    || start_pos == 237_568);
            // 2-Way Micro-Batch Compute || PCIe Gen5 P2P AllReduce Overlap:
            // Splits `k >= 2048` into two disjoint halves A (`[0..m_a)`) and B (`[m_a..k)`),
            // running compute on Normal-priority `prefill_compute_stream` while High-priority
            // `self.stream` executes 16-CTA ring-bijection P2P AllReduces (exact FP32 FFN AR +
            // BF16 Attn AR + DP Indexer AllGather) concurrently across all 4 GPUs in lockstep!
            let use_microbatch = self.tp.world_size > 1
                && k >= 2048
                && k <= strip_m
                && !prefill_moe_tc32()
                && self.layers.iter().all(|l| l.uva_expert_slab.is_none());

            if use_microbatch {
                let m_a = (k / 2) & !1usize;
                let m_b = k - m_a;
                debug_assert!(
                    m_a >= 1024 && m_b >= 1024 && m_b >= dspark_tail_m,
                    "micro-batch halves must hold DSpark tail"
                );
                // Verify each half's `h_hc` slice (`m_half * 4 * 5120 * 2B = 40,960 B/tok`) holds
                // both SM120 MXFP8 MoE scratch sub-regions without overlap (H2):
                // - `moe_a_s` `[0 .. d_u * 2)` (`10,240 B/tok`): `a_fp8 + a_sf` = `5,120 + 160 = 5,280 B/tok`
                // - `moe_act_s` `[d_u * 2 .. hc_u * d_u * 2)` (`30,720 B/tok`): `act_fp8 + act_sf` = `6*2304 + 6*72 = 14,256 B/tok`
                // Total peak footprint inside `h_a_s` = `10,240 + 14,256 = 24,496 B/tok <= 40,960 B/tok`.
                let moe_a_mxfp8_bytes_per_tok = d_u + d_u / ds41::FP8_BLOCK_SIZE;
                let moe_act_mxfp8_bytes_per_tok = ds41::NUM_EXPERTS_PER_TOK
                    * (self.moe_inter_local + self.moe_inter_local / ds41::FP8_BLOCK_SIZE);
                debug_assert!(
                    moe_a_mxfp8_bytes_per_tok <= d_u * 2,
                    "micro-batch moe_a_s slice must hold a_fp8 + a_sf without overlapping moe_act_s"
                );
                debug_assert!(
                    d_u * 2 + moe_act_mxfp8_bytes_per_tok <= hc_u * d_u * 2,
                    "micro-batch half h_hc slab must hold moe_a_s offset + act_fp8 + act_sf"
                );
                let halves: [(usize, usize); 2] = [(0, m_a), (m_a, m_b)];
                let cs = &self.prefill_compute_stream;
                let cs_raw = cs.raw();
                let ps_st = &self.stream;
                let ps_raw = ps_st.raw();
                let local_heads = ds41::NUM_ATTENTION_HEADS / self.tp.world_size;
                let local_o_groups = ds41::O_GROUPS / self.tp.world_size;
                let use_bf16_wire = prefill_ffn_ar_bf16();

                let mb_res: Result<()> = (|| -> Result<()> {
                // Fork `prefill_compute_stream` after any prior work queued on `self.stream`.
                self.ev_mb_sync.record(ps_st)?;
                self.ev_mb_sync.wait_on(cs)?;

                // Layer-0 prelude (all k tokens) on `cs`.
                in_bank.stage_meta_to_dev(k, cs)?;
                check_cuda(
                    // SAFETY: disjoint device ranges owned by `PrefillScratch`, queued on `cs`.
                    unsafe {
                        ffi::ds_cuda_memcpy_d2d(
                            pm_a.cast(),
                            prefill.d_init_pre.as_ptr().cast(),
                            k * hc_u * 4,
                            cs_raw,
                        )
                    },
                    "prefill_mb_init_pre_mix",
                )?;
                if let Some(ref embed) = self.embed_weight {
                    check_cuda(
                        // SAFETY: live device/UVA buffers sized for `k`, queued on `cs`.
                        unsafe {
                            ffi::ds_embed_expand_hc_bf16(
                                in_bank.d_token_ids_dev.as_ptr(),
                                embed.as_ptr(),
                                h_a,
                                m,
                                d,
                                hc,
                                cs_raw,
                            )
                        },
                        "prefill_mb_embed_expand_hc",
                    )?;
                }
                if let Some(imgs) = encoded_images {
                    // SAFETY: `h_a` is live for the full chunk on `cs`.
                    unsafe {
                        crate::vision::inject_images_into_chunk(imgs, start_pos, k, h_a, cs)?;
                    }
                }

                let win_slot_ptr_for = |lid: usize| -> *mut u16 {
                    let off = (lid * max_b + seq_slot_u) * win_ring_elems;
                    // SAFETY: fixed offset within `scratch.window_kv`.
                    unsafe { self.scratch.window_kv.as_ptr().cast_mut().add(off) }
                };

                let win_kv_prepare = |lid: usize| -> Result<()> {
                    let win_slot_ptr = win_slot_ptr_for(lid);
                    check_cuda(
                        // SAFETY: valid device slabs queued on `cs`.
                        unsafe {
                            ffi::ds_prefill_window_kv_prepare_bf16(
                                win_slot_ptr,
                                prefill.prefill_win_kv.as_ptr().cast_mut(),
                                count_i32(start_pos),
                                count_i32(ds41::SLIDING_WINDOW),
                                count_i32(WINDOW_RING_CAP),
                                count_i32(PREFILL_WIN_RING),
                                count_i32(ds41::HEAD_DIM),
                                cs_raw,
                            )
                        },
                        "prefill_mb_win_kv_prepare",
                    )
                };

                let extract_dspark_tail = |lid: usize| -> Result<()> {
                    debug_assert!(
                        self.layers[lid].indexer.is_none(),
                        "L37..L39 must not read cand_blocks"
                    );
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "offset into `h_a` and kernel launch on `cs`"
                        )]
                        // SAFETY: `dspark_tail_off >= m_a`, `h_a[B]` just written by `Post_HC(B, lid-1)`.
                        unsafe {
                            ffi::ds_extract_hc_mean_bf16(
                                h_a.add(dspark_tail_off * hc_u * d_u),
                                prefill.dspark_main_hidden_ptr(),
                                count_i32(lid - 37),
                                3,
                                count_i32(dspark_tail_m),
                                d,
                                hc,
                                cs_raw,
                            )
                        },
                        "prefill_mb_dspark_extract_hc_mean",
                    )
                };

                let run_engram_half = |lid: usize, half_idx: usize| -> Result<()> {
                    let layer = &self.layers[lid];
                    if let Some(ref eng) = layer.engram {
                        if half_idx == 0 {
                            if let Some(gsync) = gpu_engram_sync {
                                // Flush both compute and P2P pushbuffers so GPUs finish Layer 0/1..13 while waiting!
                                let _ = cs.is_idle();
                                let _ = ps_st.is_idle();
                                gsync.wait(eng.layer_hash_idx)?;
                            }
                            wait_engram(eng.layer_hash_idx)?;
                        }
                        let (so, sub_m) = halves[half_idx];
                        debug_assert!(
                            sub_m * eng.wkv.n <= prefill.q_or_shared.len(),
                            "engram kv_proj shard ({sub_m} x {}) exceeds q_or_shared len {}",
                            eng.wkv.n,
                            prefill.q_or_shared.len()
                        );
                        check_cuda(
                            #[expect(
                                clippy::multiple_unsafe_ops_per_block,
                                reason = "engram offset and GEMM launch on `cs`"
                            )]
                            // SAFETY: live device buffers sized for `k`, queued on `cs`.
                            unsafe {
                                ffi::ds_cublaslt_mxfp8_gemm_bf16(
                                    in_bank
                                        .engram_emb_ptr(eng.layer_hash_idx, self.engram_gpu_active)
                                        .add(so * eng_row),
                                    eng.wkv.weight.as_ptr(),
                                    eng.wkv.scale_swizzled.as_ptr(),
                                    prefill.q_or_shared.as_ptr().cast_mut(),
                                    count_i32(sub_m),
                                    count_i32(eng.wkv.n),
                                    count_i32(eng.wkv.k),
                                    cs_raw,
                                )
                            },
                            "prefill_mb_engram_wkv",
                        )?;
                        if self.engram_wkv_sharded {
                            // Strictly serialize P2P Engram gate onto `ps_st` in lockstep across all 4 ranks!
                            self.ev_mb_idx_ready.record(cs)?;
                            self.ev_mb_idx_ready.wait_on(ps_st)?;
                            check_cuda(
                                #[expect(
                                    clippy::multiple_unsafe_ops_per_block,
                                    reason = "offset into `h_a`/`d_token_ids` and P2P gate launch on `ps_st`"
                                )]
                                // SAFETY: disjoint half `[so..so+sub_m)` of `h_a`, serialized via
                                // `ev_mb_idx_ready`/`ev_mb_idx_done` onto `ps_st`.
                                unsafe {
                                    ffi::ds_p2p_engram_gate_sharded_bf16(
                                        count_i32(self.tp.rank),
                                        h_a.add(so * hc_u * d_u),
                                        prefill.q_or_shared.as_ptr(),
                                        eng.q_weight.as_ptr(),
                                        eng.k_weight.as_ptr(),
                                        in_bank.d_token_ids_dev.as_ptr().add(so),
                                        ds41::IMAGE_TOKEN_ID,
                                        count_i32(sub_m),
                                        d,
                                        hc,
                                        ds41::RMS_NORM_EPS,
                                        ps_raw,
                                    )
                                },
                                "prefill_mb_engram_gate_sharded",
                            )?;
                            self.ev_mb_idx_done.record(ps_st)?;
                            self.ev_mb_idx_done.wait_on(cs)?;
                        } else {
                            check_cuda(
                                #[expect(
                                    clippy::multiple_unsafe_ops_per_block,
                                    reason = "offset into `h_a`/`d_token_ids` and kernel launch on `cs`"
                                )]
                                // SAFETY: disjoint half `[so..so+sub_m)` of `h_a`, queued on `cs`.
                                unsafe {
                                    ffi::ds_engram_gate_masked_bf16(
                                        h_a.add(so * hc_u * d_u),
                                        prefill.q_or_shared.as_ptr(),
                                        eng.q_weight.as_ptr(),
                                        eng.k_weight.as_ptr(),
                                        in_bank.d_token_ids_dev.as_ptr().add(so),
                                        ds41::IMAGE_TOKEN_ID,
                                        count_i32(sub_m),
                                        d,
                                        hc,
                                        ds41::RMS_NORM_EPS,
                                        cs_raw,
                                    )
                                },
                                "prefill_mb_engram_gate",
                            )?;
                        }
                        if half_idx == 1 && eng.layer_hash_idx == 1 {
                            // Both halves finished Layer-14 Engram reads -> release bank for next chunk!
                            in_bank.engram_done_ev.record(cs)?;
                        }
                    }
                    Ok(())
                };

                let run_attn_compute_half = |lid: usize, half_idx: usize| -> Result<()> {
                    let layer = &self.layers[lid];
                    let rope_ptr = if layer.compress_ratio == 0 {
                        self.rope_cos_sin_sw.as_ptr()
                    } else {
                        self.rope_cos_sin.as_ptr()
                    };
                    let (comp_bf16_ptr, comp_fp4_ptr, comp_sf_ptr, max_comp, topk) =
                        if let Some(src) = layer.kv_src_idx {
                            let clen = self.scratch.compress_max_lens[src];
                            let topk_val = count_i32(ds41::SLIDING_WINDOW + ds41::INDEX_TOPK);
                            match self.scratch.kv_dtype {
                                KvDtype::Bf16 => (
                                    // SAFETY: fixed offset within `compress_kv[src]`.
                                    unsafe {
                                        self.scratch.compress_kv[src]
                                            .as_ptr()
                                            .add(seq_slot_u * clen * ds41::HEAD_DIM)
                                    },
                                    std::ptr::null(),
                                    std::ptr::null(),
                                    count_i32(clen),
                                    topk_val,
                                ),
                                KvDtype::Fp4 => (
                                    std::ptr::null(),
                                    // SAFETY: fixed offset within `compress_kv_fp4[src]`.
                                    unsafe {
                                        self.scratch.compress_kv_fp4[src]
                                            .as_ptr()
                                            .add(seq_slot_u * clen * COMP_KV_FP4_BYTES_PER_POS)
                                    },
                                    // SAFETY: fixed offset within `compress_kv_sf[src]`.
                                    unsafe {
                                        self.scratch.compress_kv_sf[src]
                                            .as_ptr()
                                            .add(seq_slot_u * clen * COMP_KV_SF_BYTES_PER_POS)
                                    },
                                    count_i32(clen),
                                    topk_val,
                                ),
                            }
                        } else {
                            (
                                std::ptr::null(),
                                std::ptr::null(),
                                std::ptr::null(),
                                0,
                                count_i32(ds41::SLIDING_WINDOW),
                            )
                        };
                    let (so, sub_m) = halves[half_idx];
                    let sm = count_i32(sub_m);
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "computing disjoint half-slab device pointers within `PrefillScratch`"
                    )]
                    // SAFETY: all offsets lie strictly within `[0..k)` of `PrefillScratch`.
                    let (h_a_s, h_norm_s, sub_out_s, pm_a_s, pos_strip, slot_s, topk_s, cand_s) =
                        unsafe {
                            (
                                h_a.add(so * hc_u * d_u),
                                prefill.h_norm.as_ptr().cast_mut().add(so * d_u),
                                prefill.sub_out.as_ptr().cast_mut().add(so * d_u),
                                pm_a.add(so * hc_u),
                                in_bank.d_pos_ids_dev.as_ptr().add(so),
                                in_bank.d_seq_slots_dev.as_ptr().add(so),
                                prefill.d_active_topk_idxs.as_ptr().cast_mut().add(so * topk_row),
                                prefill
                                    .cand_blocks
                                    .as_ptr()
                                    .cast_mut()
                                    .add(so * ds41::CANDIDATE_TOPK_BLOCKS),
                            )
                        };

                    check_cuda(
                        // SAFETY: disjoint half `[so..so+sub_m)`, queued on `cs`.
                        unsafe {
                            ffi::ds_hc_pre_rmsnorm_mxfp8_bf16(
                                h_a_s,
                                pm_a_s,
                                layer.attn_norm.as_ptr(),
                                h_norm_s,
                                sm,
                                d,
                                hc,
                                ds41::RMS_NORM_EPS,
                                cs_raw,
                            )
                        },
                        "prefill_mb_hc_pre_attn_norm",
                    )?;
                    check_cuda(
                        // SAFETY: single-stream cuBLASLt ownership on `cs`.
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                                layer.wq_a_kv.weight.as_ptr(),
                                layer.wq_a_kv.scale_swizzled.as_ptr(),
                                prefill.qr.as_ptr().cast_mut(),
                                sm,
                                count_i32(layer.wq_a_kv.n),
                                count_i32(layer.wq_a_kv.k),
                                cs_raw,
                            )
                        },
                        "prefill_mb_wq_a_kv",
                    )?;
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "offset into `qr` and KV scatter launch on `cs`"
                        )]
                        // SAFETY: `PREFILL_WIN_RING = 8448 >= 128 + 8192`, zero collision between A & B.
                        unsafe {
                            ffi::ds_kv_norm_rope_scatter_strided_bf16(
                                prefill.qr.as_ptr().add(ds41::Q_LORA_RANK),
                                qr_kv_stride,
                                layer.kv_norm.as_ptr(),
                                rope_ptr,
                                pos_strip,
                                prefill.d_zero_slots.as_ptr(),
                                prefill.prefill_win_kv.as_ptr().cast_mut(),
                                count_i32(PREFILL_WIN_RING),
                                sm,
                                count_i32(ds41::HEAD_DIM),
                                count_i32(ds41::QK_ROPE_HEAD_DIM),
                                ds41::RMS_NORM_EPS,
                                cs_raw,
                            )
                        },
                        "prefill_mb_kv_scatter",
                    )?;

                    if let Some(ref idx) = layer.indexer {
                        if let Some(ref comp) = layer.compressor {
                            check_cuda(
                                // SAFETY: live scratch buffers on `cs`.
                                unsafe {
                                    ffi::ds_cublaslt_bf16_gemm_f32(
                                        h_norm_s,
                                        comp.wkv.as_ptr(),
                                        prefill.comp_kv_f32.as_ptr().cast_mut(),
                                        sm,
                                        count_i32(ds41::HEAD_DIM),
                                        d,
                                        cs_raw,
                                    )
                                },
                                "prefill_mb_comp_wkv",
                            )?;
                            let (sc_ptr, kv_st_ptr, sc_st_ptr) = if let Some(ref wg) = comp.wgate {
                                check_cuda(
                                    // SAFETY: live scratch buffers on `cs`.
                                    unsafe {
                                        ffi::ds_cublaslt_bf16_gemm_f32(
                                            h_norm_s,
                                            wg.as_ptr(),
                                            prefill.comp_sc_f32.as_ptr().cast_mut(),
                                            sm,
                                            count_i32(ds41::HEAD_DIM),
                                            d,
                                            cs_raw,
                                        )
                                    },
                                    "prefill_mb_comp_wgate",
                                )?;
                                (
                                    prefill.comp_sc_f32.as_ptr(),
                                    self.scratch.comp_kv_state[comp.kv_src_idx].as_ptr().cast_mut(),
                                    self.scratch.comp_sc_state[comp.kv_src_idx].as_ptr().cast_mut(),
                                )
                            } else {
                                (std::ptr::null(), std::ptr::null_mut(), std::ptr::null_mut())
                            };
                            check_cuda(
                                // SAFETY: Half A always precedes Half B on `cs` -> causal state exact!
                                unsafe {
                                    ffi::ds_compressor_pool_norm_bf16(
                                        prefill.comp_kv_f32.as_ptr(),
                                        sc_ptr,
                                        comp.norm.as_ptr(),
                                        kv_st_ptr,
                                        sc_st_ptr,
                                        pos_strip,
                                        slot_s,
                                        prefill.comp_latent.as_ptr().cast_mut(),
                                        sm,
                                        count_i32(ds41::HEAD_DIM),
                                        count_i32(comp.ratio),
                                        ds41::RMS_NORM_EPS,
                                        cs_raw,
                                    )
                                },
                                "prefill_mb_compressor_pool_norm",
                            )?;
                            let wk = idx.wk.as_ref().expect("kv source indexer owns wk");
                            let kn = idx.k_norm.as_ref().expect("kv source indexer owns k_norm");
                            check_cuda(
                                // SAFETY: live scratch buffers on `cs`.
                                unsafe {
                                    ffi::ds_cublaslt_bf16_gemm_f32(
                                        prefill.comp_latent.as_ptr(),
                                        wk.as_ptr(),
                                        prefill.idx_k_raw_f32.as_ptr().cast_mut(),
                                        sm,
                                        count_i32(ds41::INDEX_HEAD_DIM),
                                        count_i32(ds41::HEAD_DIM),
                                        cs_raw,
                                    )
                                },
                                "prefill_mb_indexer_wk",
                            )?;
                            check_cuda(
                                match self.scratch.kv_dtype {
                                    KvDtype::Bf16 => {
                                        // SAFETY: live UVM KV slabs on `cs`.
                                        unsafe {
                                            ffi::ds_indexer_append_k_and_rope_latent_bf16(
                                                prefill.idx_k_raw_f32.as_ptr(),
                                                kn.as_ptr(),
                                                prefill.comp_latent.as_ptr(),
                                                rope_ptr,
                                                pos_strip,
                                                slot_s,
                                                self.scratch.index_k[comp.kv_src_idx]
                                                    .as_ptr()
                                                    .cast_mut(),
                                                self.scratch.compress_kv[comp.kv_src_idx]
                                                    .as_ptr()
                                                    .cast_mut(),
                                                count_i32(
                                                    self.scratch.compress_max_lens[comp.kv_src_idx],
                                                ),
                                                sm,
                                                count_i32(comp.ratio),
                                                count_i32(ds41::HEAD_DIM),
                                                count_i32(ds41::INDEX_HEAD_DIM),
                                                count_i32(ds41::QK_ROPE_HEAD_DIM),
                                                ds41::RMS_NORM_EPS,
                                                cs_raw,
                                            )
                                        }
                                    }
                                    KvDtype::Fp4 => {
                                        // SAFETY: live UVM FP4/SF KV slabs on `cs`.
                                        unsafe {
                                            ffi::ds_indexer_append_k_and_rope_latent_fp4(
                                                prefill.idx_k_raw_f32.as_ptr(),
                                                kn.as_ptr(),
                                                prefill.comp_latent.as_ptr(),
                                                rope_ptr,
                                                pos_strip,
                                                slot_s,
                                                self.scratch.index_k_fp4[comp.kv_src_idx]
                                                    .as_ptr()
                                                    .cast_mut(),
                                                self.scratch.index_k_sf[comp.kv_src_idx]
                                                    .as_ptr()
                                                    .cast_mut(),
                                                self.scratch.compress_kv_fp4[comp.kv_src_idx]
                                                    .as_ptr()
                                                    .cast_mut(),
                                                self.scratch.compress_kv_sf[comp.kv_src_idx]
                                                    .as_ptr()
                                                    .cast_mut(),
                                                sm,
                                                count_i32(
                                                    self.scratch.compress_max_lens[comp.kv_src_idx],
                                                ),
                                                count_i32(comp.ratio),
                                                count_i32(ds41::HEAD_DIM),
                                                count_i32(ds41::INDEX_HEAD_DIM),
                                                count_i32(ds41::QK_ROPE_HEAD_DIM),
                                                ds41::RMS_NORM_EPS,
                                                cs_raw,
                                            )
                                        }
                                    }
                                },
                                "prefill_mb_indexer_append_k",
                            )?;
                        }
                        check_cuda(
                            // SAFETY: live scratch buffers on `cs`.
                            unsafe {
                                ffi::ds_cublaslt_bf16_gemm_f32(
                                    h_norm_s,
                                    idx.weights_proj.as_ptr(),
                                    prefill.idx_w_f32.as_ptr().cast_mut(),
                                    sm,
                                    count_i32(ds41::INDEX_N_HEADS),
                                    d,
                                    cs_raw,
                                )
                            },
                            "prefill_mb_indexer_weights_proj",
                        )?;
                        check_cuda(
                            // SAFETY: live scratch buffers on `cs`.
                            unsafe {
                                ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                                    prefill.qr.as_ptr(),
                                    qr_kv_stride,
                                    layer.q_norm.as_ptr(),
                                    layer.wq_b.weight.as_ptr(),
                                    layer.wq_b.scale_swizzled.as_ptr(),
                                    prefill.q_or_shared.as_ptr().cast_mut(),
                                    sm,
                                    count_i32(layer.wq_b.n),
                                    count_i32(layer.wq_b.k),
                                    ds41::RMS_NORM_EPS,
                                    cs_raw,
                                )
                            },
                            "prefill_mb_q_norm_wq_b_idx",
                        )?;
                        check_cuda(
                            // SAFETY: live scratch buffers on `cs`.
                            unsafe {
                                ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                                    idx.wq_b.weight.as_ptr(),
                                    idx.wq_b.scale_swizzled.as_ptr(),
                                    prefill.idx_q_bf16.as_ptr().cast_mut(),
                                    sm,
                                    count_i32(idx.wq_b.n),
                                    count_i32(idx.wq_b.k),
                                    cs_raw,
                                )
                            },
                            "prefill_mb_indexer_wq_b",
                        )?;
                        check_cuda(
                            // SAFETY: live scratch buffers on `cs`.
                            unsafe {
                                ffi::ds_rope_bf16(
                                    prefill.idx_q_bf16.as_ptr().cast_mut(),
                                    rope_ptr,
                                    pos_strip,
                                    sm,
                                    count_i32(ds41::INDEX_N_HEADS),
                                    count_i32(ds41::INDEX_HEAD_DIM),
                                    count_i32(ds41::QK_ROPE_HEAD_DIM),
                                    0,
                                    cs_raw,
                                )
                            },
                            "prefill_mb_indexer_rope_q",
                        )?;
                        let cand_mode = match lid {
                            ds41::CANDIDATE_SOURCE_LAYER_ID => 1,
                            layer_id if layer_id > ds41::CANDIDATE_SOURCE_LAYER_ID => 2,
                            _ => 0,
                        };
                        let max_cand_blocks = self
                            .scratch
                            .max_seq_len
                            .div_ceil(ds41::CANDIDATE_BLOCK_SIZE);
                        let max_pos_in_strip = start_pos + so + sub_m.saturating_sub(1);
                        let comp_len_max = (max_pos_in_strip + 1) / idx.ratio.max(1);
                        debug_assert!(
                            cand_mode == 0 || idx.ratio == 1,
                            "DP-indexer cand_blocks sharding requires idx.ratio == 1 across L20 (cand_mode=1) and L24..36 (cand_mode=2), got ratio={} at layer {lid}",
                            idx.ratio
                        );
                        let use_dp_indexer =
                            sub_m >= 512 && comp_len_max > 4096 && topk_row.is_multiple_of(4);
                        let (rank_tok_off, rank_tok_len) = if use_dp_indexer {
                            let chunk = sub_m.div_ceil(self.tp.world_size);
                            let r0 = (self.tp.rank * chunk).min(sub_m);
                            let r1 = (r0 + chunk).min(sub_m);
                            (r0, r1 - r0)
                        } else {
                            (0, sub_m)
                        };
                        if rank_tok_len > 0 {
                            let max_pos_for_rank =
                                start_pos + so + rank_tok_off + rank_tok_len - 1;
                            let (score_stride, cand_block_stride, idx_batch) =
                                prefill_indexer_compact_plan(
                                    max_pos_for_rank,
                                    rank_tok_len,
                                    idx.ratio,
                                    self.scratch.compress_max_lens[idx.kv_src_idx],
                                    cand_mode,
                                    self.scratch.idx_score_scratch.len(),
                                    self.scratch.cand_block_scores.len(),
                                );
                            let mut off = 0usize;
                            while off < rank_tok_len {
                                let sub = (rank_tok_len - off).min(idx_batch);
                                let tok_off = rank_tok_off + off;
                                check_cuda(
                                    match self.scratch.kv_dtype {
                                        KvDtype::Bf16 => {
                                            #[expect(
                                                clippy::multiple_unsafe_ops_per_block,
                                                reason = "indexer slice offsets and launch on `cs`"
                                            )]
                                            // SAFETY: live device buffers sized for `sub_m`, queued on `cs`.
                                            unsafe {
                                                ffi::ds_indexer_score_topk_candidates_ring_strided_bf16(
                                                    prefill
                                                        .idx_q_bf16
                                                        .as_ptr()
                                                        .add(tok_off * idx_q_row),
                                                    prefill
                                                        .idx_w_f32
                                                        .as_ptr()
                                                        .add(tok_off * ds41::INDEX_N_HEADS),
                                                    self.scratch.index_k[idx.kv_src_idx].as_ptr(),
                                                    pos_strip.add(tok_off),
                                                    slot_s.add(tok_off),
                                                    self.scratch.idx_score_scratch.as_ptr().cast_mut(),
                                                    self.scratch.cand_block_scores.as_ptr().cast_mut(),
                                                    cand_s.add(tok_off * ds41::CANDIDATE_TOPK_BLOCKS),
                                                    topk_s.add(tok_off * topk_row),
                                                    count_i32(sub),
                                                    count_i32(ds41::SLIDING_WINDOW),
                                                    count_i32(PREFILL_WIN_RING),
                                                    count_i32(ds41::INDEX_TOPK),
                                                    count_i32(idx.ratio),
                                                    count_i32(
                                                        self.scratch.compress_max_lens
                                                            [idx.kv_src_idx],
                                                    ),
                                                    count_i32(score_stride),
                                                    count_i32(max_cand_blocks),
                                                    count_i32(cand_block_stride),
                                                    count_i32(ds41::CANDIDATE_TOPK_BLOCKS),
                                                    count_i32(ds41::CANDIDATE_BLOCK_SIZE),
                                                    cand_mode,
                                                    count_i32(ds41::INDEX_N_HEADS),
                                                    count_i32(ds41::INDEX_HEAD_DIM),
                                                    cs_raw,
                                                )
                                            }
                                        }
                                        KvDtype::Fp4 => {
                                            #[expect(
                                                clippy::multiple_unsafe_ops_per_block,
                                                reason = "indexer slice offsets and MXFP4 launch on `cs`"
                                            )]
                                            // SAFETY: live device & MXFP4 index_k buffers sized for `sub_m`, queued on `cs`.
                                            unsafe {
                                                ffi::ds_indexer_score_topk_candidates_ring_strided_mxfp4(
                                                    prefill
                                                        .idx_q_bf16
                                                        .as_ptr()
                                                        .add(tok_off * idx_q_row),
                                                    prefill
                                                        .idx_w_f32
                                                        .as_ptr()
                                                        .add(tok_off * ds41::INDEX_N_HEADS),
                                                    self.scratch.index_k_fp4[idx.kv_src_idx]
                                                        .as_ptr(),
                                                    self.scratch.index_k_sf[idx.kv_src_idx].as_ptr(),
                                                    pos_strip.add(tok_off),
                                                    slot_s.add(tok_off),
                                                    self.scratch.idx_score_scratch.as_ptr().cast_mut(),
                                                    self.scratch.cand_block_scores.as_ptr().cast_mut(),
                                                    cand_s.add(tok_off * ds41::CANDIDATE_TOPK_BLOCKS),
                                                    topk_s.add(tok_off * topk_row),
                                                    count_i32(sub),
                                                    count_i32(ds41::SLIDING_WINDOW),
                                                    count_i32(PREFILL_WIN_RING),
                                                    count_i32(ds41::INDEX_TOPK),
                                                    count_i32(idx.ratio),
                                                    count_i32(
                                                        self.scratch.compress_max_lens
                                                            [idx.kv_src_idx],
                                                    ),
                                                    count_i32(score_stride),
                                                    count_i32(max_cand_blocks),
                                                    count_i32(cand_block_stride),
                                                    count_i32(ds41::CANDIDATE_TOPK_BLOCKS),
                                                    count_i32(ds41::CANDIDATE_BLOCK_SIZE),
                                                    cand_mode,
                                                    count_i32(ds41::INDEX_N_HEADS),
                                                    count_i32(ds41::INDEX_HEAD_DIM),
                                                    cs_raw,
                                                )
                                            }
                                        }
                                    },
                                    "prefill_mb_indexer_score_topk",
                                )?;
                                off += sub;
                            }
                        }
                        if use_dp_indexer {
                            // Strictly serialize all P2P ops on `ps_st` in identical lockstep order!
                            self.ev_mb_idx_ready.record(cs)?;
                            self.ev_mb_idx_ready.wait_on(ps_st)?;
                            check_cuda(
                                // SAFETY: `topk_s` holds rank's slice; ring-bijection AG runs on `ps_st`.
                                unsafe {
                                    ffi::ds_p2p_allgather_rows_i32(
                                        count_i32(self.tp.rank),
                                        topk_s,
                                        sm,
                                        count_i32(topk_row),
                                        ps_raw,
                                    )
                                },
                                "prefill_mb_indexer_p2p_allgather_topk",
                            )?;
                            self.ev_mb_idx_done.record(ps_st)?;
                            self.ev_mb_idx_done.wait_on(cs)?;
                        }
                    } else {
                        check_cuda(
                            // SAFETY: live scratch buffers on `cs`.
                            unsafe {
                                ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                                    prefill.qr.as_ptr(),
                                    qr_kv_stride,
                                    layer.q_norm.as_ptr(),
                                    layer.wq_b.weight.as_ptr(),
                                    layer.wq_b.scale_swizzled.as_ptr(),
                                    prefill.q_or_shared.as_ptr().cast_mut(),
                                    sm,
                                    count_i32(layer.wq_b.n),
                                    count_i32(layer.wq_b.k),
                                    ds41::RMS_NORM_EPS,
                                    cs_raw,
                                )
                            },
                            "prefill_mb_q_norm_wq_b",
                        )?;
                        if layer.compress_ratio == 0 {
                            check_cuda(
                                // SAFETY: live scratch buffers on `cs`.
                                unsafe {
                                    ffi::ds_build_window_topk_idxs_ring(
                                        pos_strip,
                                        topk_s,
                                        sm,
                                        count_i32(ds41::SLIDING_WINDOW),
                                        count_i32(PREFILL_WIN_RING),
                                        cs_raw,
                                    )
                                },
                                "prefill_mb_build_window_topk_idxs",
                            )?;
                        }
                    }

                    check_cuda(
                        match self.scratch.kv_dtype {
                            KvDtype::Bf16 => {
                                // SAFETY: live scratch & KV slabs on `cs`.
                                unsafe {
                                    ffi::ds_sparse_mla_attn_rope_dual_mxfp8(
                                        prefill.q_or_shared.as_ptr(),
                                        prefill.prefill_win_kv.as_ptr(),
                                        comp_bf16_ptr,
                                        prefill.d_zero_slots.as_ptr(),
                                        layer.attn_sink.as_ptr(),
                                        topk_s,
                                        rope_ptr,
                                        pos_strip,
                                        sm,
                                        count_i32(local_heads),
                                        count_i32(ds41::HEAD_DIM),
                                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                                        count_i32(local_o_groups),
                                        count_i32(PREFILL_WIN_RING),
                                        max_comp,
                                        topk,
                                        size_f32(ds41::HEAD_DIM).sqrt().recip(),
                                        cs_raw,
                                    )
                                }
                            }
                            KvDtype::Fp4 => {
                                // SAFETY: live scratch & pre-offset NVFP4 KV/SF slabs on `cs`.
                                unsafe {
                                    ffi::ds_sparse_mla_attn_rope_dual_nvfp4_mxfp8(
                                        prefill.q_or_shared.as_ptr(),
                                        prefill.prefill_win_kv.as_ptr(),
                                        comp_fp4_ptr,
                                        comp_sf_ptr,
                                        prefill.d_zero_slots.as_ptr(),
                                        layer.attn_sink.as_ptr(),
                                        topk_s,
                                        rope_ptr,
                                        pos_strip,
                                        sm,
                                        count_i32(local_heads),
                                        count_i32(ds41::HEAD_DIM),
                                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                                        count_i32(local_o_groups),
                                        count_i32(PREFILL_WIN_RING),
                                        max_comp,
                                        topk,
                                        size_f32(ds41::HEAD_DIM).sqrt().recip(),
                                        cs_raw,
                                    )
                                }
                            }
                        },
                        "prefill_mb_sparse_mla",
                    )?;
                    check_cuda(
                        // SAFETY: live scratch buffers on `cs`.
                        unsafe {
                            ffi::ds_cublaslt_grouped_wo_a_mxfp8_prequant(
                                layer.wo_a.weight.as_ptr(),
                                layer.wo_a.scale_swizzled.as_ptr(),
                                prefill.o_lora.as_ptr().cast_mut(),
                                sm,
                                count_i32(local_o_groups),
                                count_i32(ds41::O_LORA_RANK),
                                count_i32(local_heads * ds41::HEAD_DIM / local_o_groups),
                                cs_raw,
                            )
                        },
                        "prefill_mb_grouped_wo_a",
                    )?;
                    check_cuda(
                        // SAFETY: writes disjoint `sub_out[so..so+sub_m)` on `cs`.
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16(
                                prefill.o_lora.as_ptr(),
                                layer.wo_b.weight.as_ptr(),
                                layer.wo_b.scale_swizzled.as_ptr(),
                                sub_out_s,
                                sm,
                                count_i32(layer.wo_b.n),
                                count_i32(layer.wo_b.k),
                                cs_raw,
                            )
                        },
                        "prefill_mb_wo_b",
                    )?;
                    self.ev_mb_attn_ready[half_idx].record(cs)?;
                    Ok(())
                };

                let launch_attn_ar_half = |half_idx: usize| -> Result<()> {
                    let (so, sub_m) = halves[half_idx];
                    let sm = count_i32(sub_m);
                    // SAFETY: disjoint half `[so..so+sub_m)` of `sub_out`.
                    let sub_out_s = unsafe { prefill.sub_out.as_ptr().cast_mut().add(so * d_u) };
                    self.ev_mb_attn_ready[half_idx].wait_on(ps_st)?;
                    check_cuda(
                        // SAFETY: `sub_out_s` holds `[sub_m, HIDDEN_SIZE]` BF16 partial attention output.
                        unsafe {
                            ffi::ds_p2p_allreduce_bf16(
                                count_i32(self.tp.rank),
                                sub_out_s,
                                std::ptr::null(),
                                sub_out_s,
                                sm * d,
                                ps_raw,
                            )
                        },
                        "prefill_mb_tp_allreduce_attn",
                    )?;
                    self.ev_mb_attn_done[half_idx].record(ps_st)?;
                    Ok(())
                };

                let run_hc_attn_mixes_half = |lid: usize, half_idx: usize| -> Result<()> {
                    let layer = &self.layers[lid];
                    let (so, sub_m) = halves[half_idx];
                    let sm = count_i32(sub_m);
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "half offsets into HC buffers and kernel launch on `cs`"
                        )]
                        // SAFETY: disjoint half `[so..so+sub_m)` of `h_a`, `pm_b`, `post_mix`, `comb_mix`.
                        unsafe {
                            ffi::ds_hc_mixes_sinkhorn_bf16(
                                h_a.add(so * hc_u * d_u),
                                layer.hc_attn_fn.as_ptr(),
                                layer.hc_attn_scale.as_ptr(),
                                layer.hc_attn_base.as_ptr(),
                                pm_b.add(so * hc_u),
                                prefill.post_mix.as_ptr().cast_mut().add(so * hc_u),
                                prefill.comb_mix.as_ptr().cast_mut().add(so * hc_u * hc_u),
                                sm,
                                d,
                                hc,
                                count_i32(ds41::HC_SINKHORN_ITERS),
                                ds41::RMS_NORM_EPS,
                                ds41::HC_EPS,
                                cs_raw,
                            )
                        },
                        "prefill_mb_hc_attn_mixes",
                    )
                };

                let run_hc_ffn_mixes_half = |lid: usize, half_idx: usize| -> Result<()> {
                    let layer = &self.layers[lid];
                    let (so, sub_m) = halves[half_idx];
                    let sm = count_i32(sub_m);
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "half offsets into HC buffers and kernel launch on `cs`"
                        )]
                        // SAFETY: disjoint half `[so..so+sub_m)` of `h_b`, `pm_a`, `post_mix`, `comb_mix`.
                        unsafe {
                            ffi::ds_hc_mixes_sinkhorn_bf16(
                                h_b.add(so * hc_u * d_u),
                                layer.hc_ffn_fn.as_ptr(),
                                layer.hc_ffn_scale.as_ptr(),
                                layer.hc_ffn_base.as_ptr(),
                                pm_a.add(so * hc_u),
                                prefill.post_mix.as_ptr().cast_mut().add(so * hc_u),
                                prefill.comb_mix.as_ptr().cast_mut().add(so * hc_u * hc_u),
                                sm,
                                d,
                                hc,
                                count_i32(ds41::HC_SINKHORN_ITERS),
                                ds41::RMS_NORM_EPS,
                                ds41::HC_EPS,
                                cs_raw,
                            )
                        },
                        "prefill_mb_hc_ffn_mixes",
                    )
                };

                let run_ffn_compute_half =
                    |lid: usize, half_idx: usize, need_hc_attn_mixes: bool| -> Result<()> {
                    let layer = &self.layers[lid];
                    let (so, sub_m) = halves[half_idx];
                    let sm = count_i32(sub_m);
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "computing disjoint half-slab device pointers for FFN + MoE scratch"
                    )]
                    // SAFETY: disjoint half `[so..so+sub_m)` across all full-chunk buffers.
                    let (
                        h_a_s,
                        h_b_strip,
                        h_norm_s,
                        sub_out_s,
                        sub_out_f32_s,
                        pm_b_strip,
                        post_s,
                        comb_s,
                        moe_a_s,
                        moe_act_s,
                        moe_weights_s,
                        moe_indices_s,
                    ) = unsafe {
                        let ha = h_a.add(so * hc_u * d_u);
                        (
                            ha,
                            h_b.add(so * hc_u * d_u),
                            prefill.h_norm.as_ptr().cast_mut().add(so * d_u),
                            prefill.sub_out.as_ptr().cast_mut().add(so * d_u),
                            prefill.sub_out_f32.as_ptr().cast_mut().add(so * d_u),
                            pm_b.add(so * hc_u),
                            prefill.post_mix.as_ptr().cast_mut().add(so * hc_u),
                            prefill.comb_mix.as_ptr().cast_mut().add(so * hc_u * hc_u),
                            ha,
                            ha.add(sub_m * d_u),
                            prefill
                                .moe_weights
                                .as_ptr()
                                .cast_mut()
                                .add(so * ds41::NUM_EXPERTS_PER_TOK),
                            prefill
                                .moe_indices
                                .as_ptr()
                                .cast_mut()
                                .add(so * ds41::NUM_EXPERTS_PER_TOK),
                        )
                    };

                    if need_hc_attn_mixes {
                        // Independent of `Attn_AR(half)` — runs before waiting on `ev_mb_attn_done`!
                        run_hc_attn_mixes_half(lid, half_idx)?;
                    }
                    self.ev_mb_attn_done[half_idx].wait_on(cs)?;
                    check_cuda(
                        // SAFETY: consumes `sub_out_s` & `h_a_s`, writes `h_b_strip` & `h_norm_s` + aux FP8.
                        unsafe {
                            ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                                sub_out_s,
                                std::ptr::null_mut(),
                                h_a_s,
                                post_s,
                                comb_s,
                                h_b_strip,
                                pm_b_strip,
                                layer.ffn_norm.as_ptr(),
                                h_norm_s,
                                sm,
                                0,
                                0,
                                4,
                                ds41::RMS_NORM_EPS,
                                cs_raw,
                            )
                        },
                        "prefill_mb_hc_post_attn_pre_ffn_norm",
                    )?;
                    // Router gate projection on `cs` BEFORE forking shared-FFN cuBLASLt onto `aux_stream`
                    // (keeps single-stream cuBLASLt handle sequencing while overlapping shared_w13/swiglu/w2
                    // with routed MoE `gate_topk + quant + hist_tiles + scatter + w13/w2`!).
                    check_cuda(
                        // SAFETY: live scratch on `cs`.
                        unsafe {
                            ffi::ds_cublaslt_bf16_gemm_f32(
                                h_norm_s,
                                layer.gate_weight.as_ptr(),
                                prefill.gate_logits.as_ptr().cast_mut(),
                                sm,
                                count_i32(ds41::N_ROUTED_EXPERTS),
                                d,
                                cs_raw,
                            )
                        },
                        "prefill_mb_moe_gate_proj",
                    )?;
                    self.ev_fork_shared.record(cs)?;
                    self.ev_fork_shared.wait_on(&self.aux_stream)?;
                    // Shared expert on `aux_stream` -> `sub_out_s` (disjoint from routed MoE `sub_out_f32_s`!)
                    check_cuda(
                        // SAFETY: reads prequant aux FP8 written immediately above; `aux_stream` owns `act_fp8_aux`/`ffn_gate`.
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                                layer.shared_w13.weight.as_ptr(),
                                layer.shared_w13.scale_swizzled.as_ptr(),
                                prefill.ffn_gate.as_ptr().cast_mut(),
                                sm,
                                count_i32(layer.shared_w13.n),
                                count_i32(layer.shared_w13.k),
                                aux,
                            )
                        },
                        "prefill_mb_shared_w13",
                    )?;
                    check_cuda(
                        // SAFETY: live scratch on `aux_stream`.
                        unsafe {
                            ffi::ds_swiglu_stacked_mxfp8_aux(
                                prefill.ffn_gate.as_ptr(),
                                sm,
                                count_i32(layer.shared_w2.k),
                                ds41::SWIGLU_LIMIT,
                                aux,
                            )
                        },
                        "prefill_mb_shared_swiglu",
                    )?;
                    check_cuda(
                        // SAFETY: `sub_out_s` is free after `hc_post_attn`, disjoint from other half & MoE!
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                                layer.shared_w2.weight.as_ptr(),
                                layer.shared_w2.scale_swizzled.as_ptr(),
                                sub_out_s,
                                sm,
                                count_i32(layer.shared_w2.n),
                                count_i32(layer.shared_w2.k),
                                aux,
                            )
                        },
                        "prefill_mb_shared_w2",
                    )?;
                    check_cuda(
                        // SAFETY: pre-seeds disjoint `sub_out_f32_s` on `aux_stream` BEFORE `moe_w2` waits `ev_join_ffn`!
                        // Eliminates `cudaMemsetAsync(0)` + `add_bf16_to_f32` (23.5 GB/chunk dead GDDR7 traffic)!
                        unsafe { ffi::ds_bf16_to_f32(sub_out_s, sub_out_f32_s, sm * d, aux) },
                        "prefill_mb_shared_to_f32_aux",
                    )?;
                    self.ev_join_ffn.record(&self.aux_stream)?;
                    // Router TopK + Routed MXFP4 MoE on `cs` concurrently with shared FFN on `aux_stream`!
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "offset into `d_token_ids` and router topk launch on `cs`"
                        )]
                        // SAFETY: live scratch on `cs`.
                        unsafe {
                            if !in_bank.in_flight_images.is_empty()
                                && let Some(ref bias_vl) = layer.gate_bias_vl
                            {
                                ffi::ds_moe_gate_topk_vl(
                                    prefill.gate_logits.as_ptr(),
                                    layer.gate_bias.as_ptr(),
                                    bias_vl.as_ptr(),
                                    in_bank.d_token_ids_dev.as_ptr().add(so),
                                    moe_weights_s,
                                    moe_indices_s,
                                    sm,
                                    count_i32(ds41::N_ROUTED_EXPERTS),
                                    count_i32(ds41::NUM_EXPERTS_PER_TOK),
                                    ds41::ROUTED_SCALING_FACTOR,
                                    ds41::IMAGE_TOKEN_ID,
                                    1,
                                    cs_raw,
                                )
                            } else {
                                ffi::ds_moe_gate_topk(
                                    prefill.gate_logits.as_ptr(),
                                    layer.gate_bias.as_ptr(),
                                    moe_weights_s,
                                    moe_indices_s,
                                    sm,
                                    count_i32(ds41::N_ROUTED_EXPERTS),
                                    count_i32(ds41::NUM_EXPERTS_PER_TOK),
                                    ds41::ROUTED_SCALING_FACTOR,
                                    cs_raw,
                                )
                            }
                        },
                        "prefill_mb_moe_gate_topk",
                    )?;
                    // Routed MXFP4 MoE for this half: quant + hist + scatter + W13 run concurrently with
                    // `aux_stream` shared FFN + `bf16_to_f32`, then `cs` waits `ev_join_ffn` right before W2!
                    check_cuda(
                        // SAFETY: `h_a_s` is dead after `hc_post_attn` and holds `40960 B/tok`
                        // (`moe_a_s`: `5280 <= 10240 B/tok`; `moe_act_s`: `14256 <= 30720 B/tok`,
                        // peak offset `24496 <= 40960 B/tok` for SM120 MXFP8); strictly disjoint
                        // from the other half's `h_a`!
                        unsafe {
                            ffi::ds_moe_prefill_mxfp4_prepare_and_hbm(
                                h_norm_s,
                                layer.expert_ptr_table.as_ptr(),
                                layer.expert_hbm_mask.as_ptr(),
                                moe_indices_s,
                                moe_weights_s,
                                moe_a_s,
                                moe_act_s,
                                sub_out_f32_s,
                                prefill.moe_group_ws.as_ptr().cast_mut(),
                                prefill.d_cold_meta_uva.as_ptr().cast_mut(),
                                std::ptr::null_mut(),
                                self.ev_join_ffn.raw(),
                                0, // `sub_out_f32_s` is pre-seeded by `aux_stream` before W2 waits `ev_join_ffn`!
                                sm,
                                count_i32(ds41::NUM_EXPERTS_PER_TOK),
                                count_i32(layer.n_routed_experts),
                                d,
                                count_i32(self.moe_inter_local),
                                ds41::SWIGLU_LIMIT,
                                cs_raw,
                            )
                        },
                        "prefill_mb_moe_hbm",
                    )?;
                    self.ev_mb_ffn_ready[half_idx].record(cs)?;
                    Ok(())
                };

                let launch_ffn_ar_half = |half_idx: usize| -> Result<()> {
                    let (so, sub_m) = halves[half_idx];
                    let sm = count_i32(sub_m);
                    // SAFETY: disjoint half `[so..so+sub_m)` of `sub_out_f32`.
                    let sub_out_f32_s =
                        unsafe { prefill.sub_out_f32.as_ptr().cast_mut().add(so * d_u) };
                    self.ev_mb_ffn_ready[half_idx].wait_on(ps_st)?;
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "two mutually exclusive FFI branches select exact FP32 or opt-in BF16 wire AllReduce"
                        )]
                        // SAFETY: exact FP32 AllReduce (default) on High-priority `ps_st`.
                        unsafe {
                            if use_bf16_wire {
                                ffi::ds_p2p_allreduce_f32_via_bf16(
                                    count_i32(self.tp.rank),
                                    sub_out_f32_s,
                                    sub_out_f32_s,
                                    sm * d,
                                    ps_raw,
                                )
                            } else {
                                ffi::ds_p2p_allreduce_f32(
                                    count_i32(self.tp.rank),
                                    sub_out_f32_s,
                                    sub_out_f32_s,
                                    sm * d,
                                    ps_raw,
                                )
                            }
                        },
                        "prefill_mb_tp_allreduce_ffn",
                    )?;
                    self.ev_mb_ffn_done[half_idx].record(ps_st)?;
                    Ok(())
                };

                let run_post_hc_half = |half_idx: usize| -> Result<()> {
                    let (so, sub_m) = halves[half_idx];
                    let sm = count_i32(sub_m);
                    self.ev_mb_ffn_done[half_idx].wait_on(cs)?;
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "half offsets into HC buffers and post-HC launch on `cs`"
                        )]
                        // SAFETY: disjoint half `[so..so+sub_m)` after `FFN_AR(half)` completed.
                        unsafe {
                            ffi::ds_hc_post_add_f32_bf16(
                                std::ptr::null(),
                                prefill.sub_out_f32.as_ptr().cast_mut().add(so * d_u),
                                h_b.add(so * hc_u * d_u),
                                prefill.post_mix.as_ptr().add(so * hc_u),
                                prefill.comb_mix.as_ptr().add(so * hc_u * hc_u),
                                h_a.add(so * hc_u * d_u),
                                sm,
                                d,
                                hc,
                                cs_raw,
                            )
                        },
                        "prefill_mb_hc_post_ffn_add_f32",
                    )
                };

                let launch_win_kv_aux = |lid: usize| -> Result<()> {
                    let win_slot_ptr = win_slot_ptr_for(lid);
                    self.ev_fork_attn.record(cs)?;
                    self.ev_fork_attn.wait_on(&self.aux_stream)?;
                    if !win_bounce_win_ptr.is_null() {
                        let chunk_end = start_pos + k;
                        for (bounce_slot, &b_idx) in block_ids.iter().enumerate() {
                            let b_end = (b_idx + 1) * PREFIX_WIN_BLOCK;
                            if b_end > start_pos && b_end <= chunk_end {
                                let ring_blk_off =
                                    ((b_idx * PREFIX_WIN_BLOCK) % PREFILL_WIN_RING) * ds41::HEAD_DIM;
                                let dst_off = bounce_slot * win_blk_elems + lid * blk_elems;
                                check_cuda(
                                    #[expect(
                                        clippy::multiple_unsafe_ops_per_block,
                                        reason = "ring/bounce offsets and async D2H on `aux_stream`"
                                    )]
                                    // SAFETY: `PREFILL_WIN_RING >= 128 + 8192` keeps all `k` tokens intact!
                                    unsafe {
                                        ffi::ds_cuda_memcpy_d2h(
                                            win_bounce_win_ptr.add(dst_off).cast(),
                                            prefill.prefill_win_kv.as_ptr().add(ring_blk_off).cast(),
                                            blk_elems * 2,
                                            aux,
                                        )
                                    },
                                    "prefill_mb_blk_save_win_kv",
                                )?;
                            }
                        }
                    }
                    check_cuda(
                        // SAFETY: live KV ring buffers on `aux_stream`.
                        unsafe {
                            ffi::ds_prefill_window_kv_commit_bf16(
                                prefill.prefill_win_kv.as_ptr(),
                                win_slot_ptr,
                                count_i32(start_pos),
                                m,
                                count_i32(PREFILL_WIN_RING),
                                count_i32(WINDOW_RING_CAP),
                                count_i32(ds41::HEAD_DIM),
                                aux,
                            )
                        },
                        "prefill_mb_win_kv_commit_aux",
                    )?;
                    self.ev_join_kv.record(&self.aux_stream)?;
                    Ok(())
                };

                let run_last_kv_only_half = |lid: usize, half_idx: usize| -> Result<()> {
                    let layer = &self.layers[lid];
                    let rope_ptr = if layer.compress_ratio == 0 {
                        self.rope_cos_sin_sw.as_ptr()
                    } else {
                        self.rope_cos_sin.as_ptr()
                    };
                    let (so, sub_m) = halves[half_idx];
                    let sm = count_i32(sub_m);
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "half offsets for last-layer KV-only fast path on `cs`"
                        )]
                        // SAFETY: live scratch buffers on `cs`.
                        unsafe {
                            ffi::ds_hc_pre_rmsnorm_mxfp8_bf16(
                                h_a.add(so * hc_u * d_u),
                                pm_a.add(so * hc_u),
                                layer.attn_norm.as_ptr(),
                                prefill.h_norm.as_ptr().cast_mut().add(so * d_u),
                                sm,
                                d,
                                hc,
                                ds41::RMS_NORM_EPS,
                                cs_raw,
                            )
                        },
                        "prefill_mb_last_pre_attn_norm",
                    )?;
                    check_cuda(
                        // SAFETY: live scratch buffers on `cs`.
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                                layer.wq_a_kv.weight.as_ptr(),
                                layer.wq_a_kv.scale_swizzled.as_ptr(),
                                prefill.qr.as_ptr().cast_mut(),
                                sm,
                                count_i32(layer.wq_a_kv.n),
                                count_i32(layer.wq_a_kv.k),
                                cs_raw,
                            )
                        },
                        "prefill_mb_last_wq_a_kv",
                    )?;
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "offset into `qr`/`d_pos_ids` for last-layer KV scatter on `cs`"
                        )]
                        // SAFETY: live scratch buffers on `cs`.
                        unsafe {
                            ffi::ds_kv_norm_rope_scatter_strided_bf16(
                                prefill.qr.as_ptr().add(ds41::Q_LORA_RANK),
                                qr_kv_stride,
                                layer.kv_norm.as_ptr(),
                                rope_ptr,
                                in_bank.d_pos_ids_dev.as_ptr().add(so),
                                prefill.d_zero_slots.as_ptr(),
                                prefill.prefill_win_kv.as_ptr().cast_mut(),
                                count_i32(PREFILL_WIN_RING),
                                sm,
                                count_i32(ds41::HEAD_DIM),
                                count_i32(ds41::QK_ROPE_HEAD_DIM),
                                ds41::RMS_NORM_EPS,
                                cs_raw,
                            )
                        },
                        "prefill_mb_last_kv_scatter",
                    )
                };

                // Prelude: prepare Layer 0 window KV + compute Half A attention + precompute HC-attn mixes(A, 0).
                win_kv_prepare(0)?;
                run_attn_compute_half(0, 0)?;
                run_hc_attn_mixes_half(0, 0)?;

                for lid in 0..active_layers {
                    let is_last = lid + 1 == n_layers;
                    flight.set_layer(Some(byte_u8(lid)));
                    flight.set_subop(FlightSubop::GpuExec);

                    // Step 1: Attn_AR(A, lid) on `ps_st` || Post_HC(B, lid-1) + Engram(B, lid) + Attn(B, lid) on `cs`
                    launch_attn_ar_half(0)?;
                    if lid > 0 {
                        run_post_hc_half(1)?;
                    }
                    if need_dspark_seed && (37..=39).contains(&lid) {
                        extract_dspark_tail(lid)?;
                    }
                    run_engram_half(lid, 1)?;
                    run_attn_compute_half(lid, 1)?;

                    // Both halves finished writing `prefill_win_kv[lid]` -> D2H + commit on `aux_stream`!
                    launch_win_kv_aux(lid)?;

                    // Step 2: Attn_AR(B, lid) on `ps_st` || FFN_Compute(A, lid) on `cs`
                    // (`hc_attn_mixes(A, lid)` already precomputed in Step 4 of `lid-1`, `hc_ffn_mixes(A, lid)` deferred to Step 4!)
                    launch_attn_ar_half(1)?;
                    run_ffn_compute_half(lid, 0, false)?;

                    // Step 3: FFN_AR(A, lid) on `ps_st` || FFN_Compute(B, lid) on `cs`
                    // (`hc_ffn_mixes(B, lid)` deferred to Step 4's free idle bubble behind `FFN_AR(B, lid)`!)
                    launch_ffn_ar_half(0)?;
                    run_ffn_compute_half(lid, 1, true)?;

                    // Step 4: FFN_AR(B, lid) on `ps_st` || hc_ffn(A) + Post_HC(A) + NextAttn(A) + hc_attn(A, next) + hc_ffn(B) on `cs`
                    launch_ffn_ar_half(1)?;
                    if is_last {
                        if is_final {
                            run_hc_ffn_mixes_half(lid, 1)?;
                        }
                        self.ev_join_kv.wait_on(cs)?;
                        self.ev_mb_ffn_done[1].wait_on(cs)?;
                        if is_final {
                            let last = k - 1;
                            check_cuda(
                                #[expect(
                                    clippy::multiple_unsafe_ops_per_block,
                                    reason = "final-token offsets for Layer-39 final norm on `cs`"
                                )]
                                // SAFETY: `last = k - 1` lies in Half B, `FFN_AR(B, 39)` just completed.
                                unsafe {
                                    ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                                        std::ptr::null(),
                                        prefill.sub_out_f32.as_ptr().cast_mut().add(last * d_u),
                                        h_b.add(last * hc_u * d_u),
                                        prefill.post_mix.as_ptr().add(last * hc_u),
                                        prefill.comb_mix.as_ptr().add(last * hc_u * hc_u),
                                        h_a.add(last * hc_u * d_u),
                                        pm_a.add(last * hc_u),
                                        self.final_norm.as_ptr(),
                                        prefill.h_norm.as_ptr().cast_mut(),
                                        1,
                                        1,
                                        0,
                                        0,
                                        ds41::RMS_NORM_EPS,
                                        cs_raw,
                                    )
                                },
                                "prefill_mb_hc_post_ffn_final_norm_last",
                            )?;
                        }
                        break;
                    }

                    let next_lid = lid + 1;
                    let next_is_last = next_lid + 1 == n_layers;
                    // Run `hc_ffn_mixes(A, lid)` BEFORE waiting on `FFN_AR(A)` -> hides any `FFN_AR(A)` tail!
                    run_hc_ffn_mixes_half(lid, 0)?;
                    run_post_hc_half(0)?;
                    self.ev_join_kv.wait_on(cs)?;
                    win_kv_prepare(next_lid)?;

                    if next_is_last && !is_final && self.layers[next_lid].compressor.is_none() {
                        // Overlap Layer 39 KV-only Half A + `hc_ffn_mixes(B, 38)` behind `FFN_AR(B, 38)`!
                        run_last_kv_only_half(next_lid, 0)?;
                        run_hc_ffn_mixes_half(lid, 1)?;
                        run_post_hc_half(1)?;
                        if need_dspark_seed {
                            extract_dspark_tail(next_lid)?;
                        }
                        run_last_kv_only_half(next_lid, 1)?;
                        launch_win_kv_aux(next_lid)?;
                        self.ev_join_kv.wait_on(cs)?;
                        break;
                    }

                    run_engram_half(next_lid, 0)?;
                    run_attn_compute_half(next_lid, 0)?;
                    // Fill Step 4's free idle bubble behind `FFN_AR(B, lid)` with BOTH:
                    // - `hc_attn_mixes(A, next_lid)` (takes it off Step 2's critical path!)
                    // - `hc_ffn_mixes(B, lid)` (takes it off Step 3's critical path!)
                    run_hc_attn_mixes_half(next_lid, 0)?;
                    run_hc_ffn_mixes_half(lid, 1)?;
                }

                // Rejoin `prefill_compute_stream` back onto `self.stream` for post-loop LM head / DSpark / done_ev.
                self.ev_mb_sync.record(cs)?;
                self.ev_mb_sync.wait_on(ps_st)?;
                Ok(())
                })();
                if let Err(err) = mb_res {
                    if self.tp_followers.is_some() && !is_symmetric_prefill_engram_abort(&err) {
                        tp4::abort_on_asymmetric_p2p_fault(
                            "ForwardRealPrefillLarge",
                            0,
                            &format!("Rank 0 micro-batch prefill failed: {err:#}"),
                        );
                    }
                    // Drain all three participating streams before propagating the error so no
                    // async kernel on `prefill_compute_stream` or `aux_stream` can race with
                    // subsequent requests or scratch reuse on `self.stream`.
                    let _ = self.prefill_compute_stream.sync();
                    let _ = self.aux_stream.sync();
                    let _ = self.stream.sync();
                    return Err(err);
                }
            } else {
            for lid in 0..active_layers {
            let prof_lid = prof_stages && matches!(lid, 0 | 1 | 2 | 14 | 20 | 26);
            let t_pf_l0 = if prof_lid { self.stream.sync()?; Some(Instant::now()) } else { None };
            let mut eng_wkv_acc_us = 0u64;
            let mut qkv_acc_us = 0u64;
            let mut comp_acc_us = 0u64;
            let mut qproj_acc_us = 0u64;
            let mut idx_acc_us = 0u64;
            let mut mla_acc_us = 0u64;
            let mut oproj_acc_us = 0u64;
            let mut attn_ar_acc_us = 0u64;
            let mut hc_attn_acc_us = 0u64;
            let mut shared_acc_us = 0u64;
            flight.set_layer(Some(byte_u8(lid)));
            flight.set_subop(FlightSubop::GpuExec);
            let layer = &self.layers[lid];
            let is_last = lid + 1 == n_layers;
            let rope_ptr = if layer.compress_ratio == 0 {
                self.rope_cos_sin_sw.as_ptr()
            } else {
                self.rope_cos_sin.as_ptr()
            };

            if lid == 0 {
                in_bank.stage_meta_to_dev(k, &self.stream)?;
                check_cuda(
                    // SAFETY: the copy runs between two ranges that are live for the whole call, each side owning the bytys it moves, and it is queued on their own stream.
                    unsafe {
                        ffi::ds_cuda_memcpy_d2d(
                            pm_a.cast(),
                            prefill.d_init_pre.as_ptr().cast(),
                            k * hc_u * 4,
                            s,
                        )
                    },
                    "prefill_init_pre_mix",
                )?;
                if let Some(ref embed) = self.embed_weight {
                    check_cuda(
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_embed_expand_hc_bf16(
                                in_bank.d_token_ids_dev.as_ptr(),
                                embed.as_ptr(),
                                h_a,
                                m,
                                d,
                                hc,
                                s,
                            )
                        },
                        "prefill_embed_expand_hc",
                    )?;
                }
                if let Some(imgs) = encoded_images {
                    // SAFETY: `h_a` is this strip's GPU-first-touched `h_hc` HBM buffer, live for
                    // the whole strip and only read after the stream-ordered kernels finish.
                    unsafe {
                        crate::vision::inject_images_into_chunk(
                            imgs,
                            start_pos,
                            k,
                            h_a,
                            &self.stream,
                        )?;
                    }
                }
            }

            // Engram at layers 1 & 14 in <=strip_m strips (reusing q_or_shared!).
            if let Some(ref eng) = layer.engram {
                let t_eng0 = if prof_lid { self.stream.sync()?; Some(Instant::now()) } else { None };
                if let Some(gsync) = gpu_engram_sync {
                    // Flush Layer-0/1..13 pushbuffer immediately so GPU executes while waiting for Engram.
                    let _ = self.stream.is_idle();
                    gsync.wait(eng.layer_hash_idx)?;
                }
                wait_engram(eng.layer_hash_idx)?;
                let mut so = 0usize;
                while so < k {
                    let sub_m = (k - so).min(strip_m);
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "the GEMM launcher computes its slab offsets in the argument list, and those offsets and the lauch are one devic step on the same stream"
                        )]
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16(
                                in_bank
                                    .engram_emb_ptr(eng.layer_hash_idx, self.engram_gpu_active)
                                    .add(so * eng_row),
                                eng.wkv.weight.as_ptr(),
                                eng.wkv.scale_swizzled.as_ptr(),
                                prefill.q_or_shared.as_ptr().cast_mut(),
                                count_i32(sub_m),
                                count_i32(eng.wkv.n),
                                count_i32(eng.wkv.k),
                                s,
                            )
                        },
                        "prefill_engram_wkv",
                    )?;
                    if self.engram_wkv_sharded {
                        check_cuda(
                            #[expect(
                                clippy::multiple_unsafe_ops_per_block,
                                reason = "strip offset arithmetic and P2P gate launch are one stream step"
                            )]
                            // SAFETY: live device buffers sized for `k` on stream `s`, with `engram.wkv` sharded across TP=4.
                            unsafe {
                                ffi::ds_p2p_engram_gate_sharded_bf16(
                                    count_i32(self.tp.rank),
                                    h_a.add(so * hc_u * d_u),
                                    prefill.q_or_shared.as_ptr(),
                                    eng.q_weight.as_ptr(),
                                    eng.k_weight.as_ptr(),
                                    in_bank.d_token_ids_dev.as_ptr().add(so),
                                    ds41::IMAGE_TOKEN_ID,
                                    count_i32(sub_m),
                                    d,
                                    hc,
                                    ds41::RMS_NORM_EPS,
                                    s,
                                )
                            },
                            "prefill_engram_gate_sharded",
                        )?;
                    } else {
                        check_cuda(
                            #[expect(
                                clippy::multiple_unsafe_ops_per_block,
                                reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                            )]
                            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                            unsafe {
                                ffi::ds_engram_gate_masked_bf16(
                                    h_a.add(so * hc_u * d_u),
                                    prefill.q_or_shared.as_ptr(),
                                    eng.q_weight.as_ptr(),
                                    eng.k_weight.as_ptr(),
                                    in_bank.d_token_ids_dev.as_ptr().add(so),
                                    ds41::IMAGE_TOKEN_ID,
                                    count_i32(sub_m),
                                    d,
                                    hc,
                                    ds41::RMS_NORM_EPS,
                                    s,
                                )
                            },
                            "prefill_engram_gate",
                        )?;
                    }
                    so += sub_m;
                }
                if eng.layer_hash_idx == 1 {
                    // Layer 14 is the final consumer of `engram_emb_dev`; signal 25 layers early so
                    // cross-chunk GPU Engram prefetch can immediately reuse this bank on the next chunk!
                    in_bank.engram_done_ev.record(&self.stream)?;
                }
                if let Some(te) = t_eng0 {
                    self.stream.sync()?;
                    eng_wkv_acc_us += total_u64(te.elapsed().as_micros());
                }
            }

            // Extract DSpark target hidden h.mean(dim=2) for trailing <=512 tokens at L37..L39.
            // `dspark_main_hidden_ptr()` aliases `cand_blocks` which is dead after L36!
            if need_dspark_seed && (37..=39).contains(&lid) {
                debug_assert!(layer.indexer.is_none(), "L37..L39 must not read cand_blocks");
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                    )]
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_extract_hc_mean_bf16(
                            h_a.add(dspark_tail_off * hc_u * d_u),
                            prefill.dspark_main_hidden_ptr(),
                            count_i32(lid - 37),
                            3,
                            count_i32(dspark_tail_m),
                            d,
                            hc,
                            s,
                        )
                    },
                    "prefill_dspark_extract_hc_mean",
                )?;
            }

            // Stage prior 128-token sliding window into 2560-slot per-layer prefill ring ONCE per layer.
            let win_slot_off = (lid * max_b + seq_slot_u) * win_ring_elems;
            let win_slot_ptr =
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                unsafe { self.scratch.window_kv.as_ptr().cast_mut().add(win_slot_off) };
            check_cuda(
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    ffi::ds_prefill_window_kv_prepare_bf16(
                        win_slot_ptr,
                        prefill.prefill_win_kv.as_ptr().cast_mut(),
                        count_i32(start_pos),
                        count_i32(ds41::SLIDING_WINDOW),
                        count_i32(WINDOW_RING_CAP),
                        count_i32(PREFILL_WIN_RING),
                        count_i32(ds41::HEAD_DIM),
                        s,
                    )
                },
                "prefill_win_kv_prepare",
            )?;

            // Fast path on Layer 39 when !is_final: write ONLY window_kv[39] + pending WindowBlocks,
            // skipping dead Layer-39 attention, shared expert, MoE (incl. 54 cold experts!), and norms.
            if is_last && !is_final && layer.compressor.is_none() {
                let mut so = 0usize;
                while so < k {
                    let sub_m = (k - so).min(strip_m);
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                        )]
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_hc_pre_rmsnorm_mxfp8_bf16(
                                h_a.add(so * hc_u * d_u),
                                pm_a.add(so * hc_u),
                                layer.attn_norm.as_ptr(),
                                prefill.h_norm.as_ptr().cast_mut().add(so * d_u),
                                count_i32(sub_m),
                                d,
                                hc,
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "prefill_last_pre_attn_norm",
                    )?;
                    check_cuda(
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                                layer.wq_a_kv.weight.as_ptr(),
                                layer.wq_a_kv.scale_swizzled.as_ptr(),
                                prefill.qr.as_ptr().cast_mut(),
                                count_i32(sub_m),
                                count_i32(layer.wq_a_kv.n),
                                count_i32(layer.wq_a_kv.k),
                                s,
                            )
                        },
                        "prefill_last_wq_a_kv",
                    )?;
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                        )]
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_kv_norm_rope_scatter_strided_bf16(
                                prefill.qr.as_ptr().add(ds41::Q_LORA_RANK),
                                qr_kv_stride,
                                layer.kv_norm.as_ptr(),
                                rope_ptr,
                                in_bank.d_pos_ids_dev.as_ptr().add(so),
                                prefill.d_zero_slots.as_ptr(),
                                prefill.prefill_win_kv.as_ptr().cast_mut(),
                                count_i32(PREFILL_WIN_RING),
                                count_i32(sub_m),
                                count_i32(ds41::HEAD_DIM),
                                count_i32(ds41::QK_ROPE_HEAD_DIM),
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "prefill_last_kv_scatter",
                    )?;
                    if !win_bounce_win_ptr.is_null() {
                        let strip_start = start_pos + so;
                        let strip_end = strip_start + sub_m;
                        for (bounce_slot, &b_idx) in block_ids.iter().enumerate() {
                            let b_end = (b_idx + 1) * PREFIX_WIN_BLOCK;
                            if b_end > strip_start && b_end <= strip_end {
                                let ring_blk_off =
                                    ((b_idx * PREFIX_WIN_BLOCK) % PREFILL_WIN_RING) * ds41::HEAD_DIM;
                                let dst_off = bounce_slot * win_blk_elems + lid * blk_elems;
                                check_cuda(
                                    #[expect(
                                        clippy::multiple_unsafe_ops_per_block,
                                        reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                                    )]
                                    // SAFETY: the copy runs between two ranges that are live for the whole call, each side owning the bytys it moves, and it is queued on their own stream.
                                    unsafe {
                                        ffi::ds_cuda_memcpy_d2h(
                                            win_bounce_win_ptr.add(dst_off).cast(),
                                            prefill.prefill_win_kv.as_ptr().add(ring_blk_off).cast(),
                                            blk_elems * 2,
                                            s,
                                        )
                                    },
                                    "prefill_last_blk_save_win_kv",
                                )?;
                            }
                        }
                    }
                    so += sub_m;
                }
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_prefill_window_kv_commit_bf16(
                            prefill.prefill_win_kv.as_ptr(),
                            win_slot_ptr,
                            count_i32(start_pos),
                            m,
                            count_i32(PREFILL_WIN_RING),
                            count_i32(WINDOW_RING_CAP),
                            count_i32(ds41::HEAD_DIM),
                            s,
                        )
                    },
                    "prefill_last_win_kv_commit",
                )?;
                break;
            }

            // STEP B: Causal <=strip_m strips for Attention + Compressor/Indexer + MLA + wo + Shared Expert.
            // DeepSeek-V4.1 LLM attention is strictly causal across both text and image tokens
            // (matching official `inference/model.py` and vLLM `deepseek_v4_1`; only the ViT is bidirectional).
            let (comp_bf16_ptr, comp_fp4_ptr, comp_sf_ptr, max_comp, topk) =
                if let Some(src) = layer.kv_src_idx {
                    let clen = self.scratch.compress_max_lens[src];
                    let topk_val = count_i32(ds41::SLIDING_WINDOW + ds41::INDEX_TOPK);
                    match self.scratch.kv_dtype {
                        KvDtype::Bf16 => (
                            // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                            unsafe {
                                self.scratch.compress_kv[src]
                                    .as_ptr()
                                    .add(seq_slot_u * clen * ds41::HEAD_DIM)
                            },
                            std::ptr::null(),
                            std::ptr::null(),
                            count_i32(clen),
                            topk_val,
                        ),
                        KvDtype::Fp4 => (
                            std::ptr::null(),
                            // SAFETY: fixed per-slot offset inside `compress_kv_fp4[src]`.
                            unsafe {
                                self.scratch.compress_kv_fp4[src]
                                    .as_ptr()
                                    .add(seq_slot_u * clen * COMP_KV_FP4_BYTES_PER_POS)
                            },
                            // SAFETY: fixed per-slot offset inside `compress_kv_sf[src]`.
                            unsafe {
                                self.scratch.compress_kv_sf[src]
                                    .as_ptr()
                                    .add(seq_slot_u * clen * COMP_KV_SF_BYTES_PER_POS)
                            },
                            count_i32(clen),
                            topk_val,
                        ),
                    }
                } else {
                    (
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                        0,
                        count_i32(ds41::SLIDING_WINDOW),
                    )
                };

            let mut aux_d2h_pending = false;
            let mut so = 0usize;
            while so < k {
                let sub_m = (k - so).min(strip_m);
                let sm = count_i32(sub_m);
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                let h_a_s = unsafe { h_a.add(so * hc_u * d_u) };
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                let h_b_strip = unsafe { h_b.add(so * hc_u * d_u) };
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                let h_norm_s = unsafe { prefill.h_norm.as_ptr().cast_mut().add(so * d_u) };
                let sub_out_s = prefill.sub_out.as_ptr().cast_mut();
                if aux_d2h_pending {
                    self.ev_join_kv.wait_on(&self.stream)?;
                    aux_d2h_pending = false;
                }
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                let pm_a_s = unsafe { pm_a.add(so * hc_u) };
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                let pm_b_strip = unsafe { pm_b.add(so * hc_u) };
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                let post_s = unsafe { prefill.post_mix.as_ptr().cast_mut().add(so * hc_u) };
                let comb_s =
                    // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                    unsafe { prefill.comb_mix.as_ptr().cast_mut().add(so * hc_u * hc_u) };
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                let pos_strip = unsafe { in_bank.d_pos_ids_dev.as_ptr().add(so) };
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                let slot_s = unsafe { in_bank.d_seq_slots_dev.as_ptr().add(so) };
                let topk_s =
                    // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                    unsafe { prefill.d_active_topk_idxs.as_ptr().cast_mut().add(so * topk_row) };
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                let cand_s = unsafe {
                    prefill.cand_blocks.as_ptr().cast_mut()
                        .add(so * ds41::CANDIDATE_TOPK_BLOCKS)
                };

                // 1. Pre-attention norm + MXFP8 quant for this strip
                let t_qkv0 = if prof_lid { self.stream.sync()?; Some(Instant::now()) } else { None };
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_hc_pre_rmsnorm_mxfp8_bf16(
                            h_a_s,
                            pm_a_s,
                            layer.attn_norm.as_ptr(),
                            h_norm_s,
                            sm,
                            d,
                            hc,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "prefill_hc_pre_attn_norm",
                )?;

                // 2. wq_a_kv + KV scatter + Compressor + Indexer K-append directly on main_stream
                //    (eliminates redundant cross-stream event syncs on SM-saturated 1024-tok strips!).
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                            layer.wq_a_kv.weight.as_ptr(),
                            layer.wq_a_kv.scale_swizzled.as_ptr(),
                            prefill.qr.as_ptr().cast_mut(),
                            sm,
                            count_i32(layer.wq_a_kv.n),
                            count_i32(layer.wq_a_kv.k),
                            s,
                        )
                    },
                    "prefill_wq_a_kv",
                )?;
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                    )]
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_kv_norm_rope_scatter_strided_bf16(
                            prefill.qr.as_ptr().add(ds41::Q_LORA_RANK),
                            qr_kv_stride,
                            layer.kv_norm.as_ptr(),
                            rope_ptr,
                            pos_strip,
                            prefill.d_zero_slots.as_ptr(),
                            prefill.prefill_win_kv.as_ptr().cast_mut(),
                            count_i32(PREFILL_WIN_RING),
                            sm,
                            count_i32(ds41::HEAD_DIM),
                            count_i32(ds41::QK_ROPE_HEAD_DIM),
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "prefill_kv_norm_rope_scatter",
                )?;
                if let Some(tq) = t_qkv0 {
                    self.stream.sync()?;
                    qkv_acc_us += total_u64(tq.elapsed().as_micros());
                }
                let t_comp0 = if prof_lid { self.stream.sync()?; Some(Instant::now()) } else { None };
                if let Some(ref idx) = layer.indexer {
                    if let Some(ref comp) = layer.compressor {
                        check_cuda(
                            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                            unsafe {
                                ffi::ds_cublaslt_bf16_gemm_f32(
                                    h_norm_s,
                                    comp.wkv.as_ptr(),
                                    prefill.comp_kv_f32.as_ptr().cast_mut(),
                                    sm,
                                    count_i32(ds41::HEAD_DIM),
                                    d,
                                    s,
                                )
                            },
                            "prefill_comp_wkv",
                        )?;
                        let (sc_ptr, kv_st_ptr, sc_st_ptr) = if let Some(ref wg) = comp.wgate {
                            check_cuda(
                                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                                unsafe {
                                    ffi::ds_cublaslt_bf16_gemm_f32(
                                        h_norm_s,
                                        wg.as_ptr(),
                                        prefill.comp_sc_f32.as_ptr().cast_mut(),
                                        sm,
                                        count_i32(ds41::HEAD_DIM),
                                        d,
                                        s,
                                    )
                                },
                                "prefill_comp_wgate",
                            )?;
                            (
                                prefill.comp_sc_f32.as_ptr(),
                                self.scratch.comp_kv_state[comp.kv_src_idx].as_ptr().cast_mut(),
                                self.scratch.comp_sc_state[comp.kv_src_idx].as_ptr().cast_mut(),
                            )
                        } else {
                            (std::ptr::null(), std::ptr::null_mut(), std::ptr::null_mut())
                        };
                        check_cuda(
                            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                            unsafe {
                                ffi::ds_compressor_pool_norm_bf16(
                                    prefill.comp_kv_f32.as_ptr(),
                                    sc_ptr,
                                    comp.norm.as_ptr(),
                                    kv_st_ptr,
                                    sc_st_ptr,
                                    pos_strip,
                                    slot_s,
                                    prefill.comp_latent.as_ptr().cast_mut(),
                                    sm,
                                    count_i32(ds41::HEAD_DIM),
                                    count_i32(comp.ratio),
                                    ds41::RMS_NORM_EPS,
                                    s,
                                )
                            },
                            "prefill_compressor_pool_norm",
                        )?;
                        let wk = idx.wk.as_ref().expect("kv source indexer owns wk");
                        let kn = idx.k_norm.as_ref().expect("kv source indexer owns k_norm");
                        check_cuda(
                            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                            unsafe {
                                ffi::ds_cublaslt_bf16_gemm_f32(
                                    prefill.comp_latent.as_ptr(),
                                    wk.as_ptr(),
                                    prefill.idx_k_raw_f32.as_ptr().cast_mut(),
                                    sm,
                                    count_i32(ds41::INDEX_HEAD_DIM),
                                    count_i32(ds41::HEAD_DIM),
                                    s,
                                )
                            },
                            "prefill_indexer_wk",
                        )?;
                        check_cuda(
                            match self.scratch.kv_dtype {
                                KvDtype::Bf16 => {
                                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                                    unsafe {
                                        ffi::ds_indexer_append_k_and_rope_latent_bf16(
                                            prefill.idx_k_raw_f32.as_ptr(),
                                            kn.as_ptr(),
                                            prefill.comp_latent.as_ptr(),
                                            rope_ptr,
                                            pos_strip,
                                            slot_s,
                                            self.scratch.index_k[comp.kv_src_idx]
                                                .as_ptr()
                                                .cast_mut(),
                                            self.scratch.compress_kv[comp.kv_src_idx]
                                                .as_ptr()
                                                .cast_mut(),
                                            count_i32(
                                                self.scratch.compress_max_lens[comp.kv_src_idx],
                                            ),
                                            sm,
                                            count_i32(comp.ratio),
                                            count_i32(ds41::HEAD_DIM),
                                            count_i32(ds41::INDEX_HEAD_DIM),
                                            count_i32(ds41::QK_ROPE_HEAD_DIM),
                                            ds41::RMS_NORM_EPS,
                                            s,
                                        )
                                    }
                                }
                                KvDtype::Fp4 => {
                                    // SAFETY: live UVM FP4/SF KV slabs sized for `max_batch` / `max_comp_len` on `s`.
                                    unsafe {
                                        ffi::ds_indexer_append_k_and_rope_latent_fp4(
                                            prefill.idx_k_raw_f32.as_ptr(),
                                            kn.as_ptr(),
                                            prefill.comp_latent.as_ptr(),
                                            rope_ptr,
                                            pos_strip,
                                            slot_s,
                                            self.scratch.index_k_fp4[comp.kv_src_idx]
                                                .as_ptr()
                                                .cast_mut(),
                                            self.scratch.index_k_sf[comp.kv_src_idx]
                                                .as_ptr()
                                                .cast_mut(),
                                            self.scratch.compress_kv_fp4[comp.kv_src_idx]
                                                .as_ptr()
                                                .cast_mut(),
                                            self.scratch.compress_kv_sf[comp.kv_src_idx]
                                                .as_ptr()
                                                .cast_mut(),
                                            sm,
                                            count_i32(
                                                self.scratch.compress_max_lens[comp.kv_src_idx],
                                            ),
                                            count_i32(comp.ratio),
                                            count_i32(ds41::HEAD_DIM),
                                            count_i32(ds41::INDEX_HEAD_DIM),
                                            count_i32(ds41::QK_ROPE_HEAD_DIM),
                                            ds41::RMS_NORM_EPS,
                                            s,
                                        )
                                    }
                                }
                            },
                            "prefill_indexer_append_k",
                        )?;
                    }
                    check_cuda(
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_cublaslt_bf16_gemm_f32(
                                h_norm_s,
                                idx.weights_proj.as_ptr(),
                                prefill.idx_w_f32.as_ptr().cast_mut(),
                                sm,
                                count_i32(ds41::INDEX_N_HEADS),
                                d,
                                s,
                            )
                        },
                        "prefill_indexer_weights_proj",
                    )?;
                }
                if let Some(tc) = t_comp0 {
                    self.stream.sync()?;
                    comp_acc_us += total_u64(tc.elapsed().as_micros());
                }

                // 3. Fused 1-pass q_norm + MXFP8 quant -> wq_b (+ prequant idx.wq_b on 8 indexer layers!)
                let t_qp0 = if prof_lid { self.stream.sync()?; Some(Instant::now()) } else { None };
                if let Some(ref idx) = layer.indexer {
                    check_cuda(
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                                prefill.qr.as_ptr(),
                                qr_kv_stride,
                                layer.q_norm.as_ptr(),
                                layer.wq_b.weight.as_ptr(),
                                layer.wq_b.scale_swizzled.as_ptr(),
                                prefill.q_or_shared.as_ptr().cast_mut(),
                                sm,
                                count_i32(layer.wq_b.n),
                                count_i32(layer.wq_b.k),
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "prefill_q_norm_wq_b_idx_fused",
                    )?;
                    check_cuda(
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                                idx.wq_b.weight.as_ptr(),
                                idx.wq_b.scale_swizzled.as_ptr(),
                                prefill.idx_q_bf16.as_ptr().cast_mut(),
                                sm,
                                count_i32(idx.wq_b.n),
                                count_i32(idx.wq_b.k),
                                s,
                            )
                        },
                        "prefill_indexer_wq_b_prequant",
                    )?;
                    check_cuda(
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_rope_bf16(
                                prefill.idx_q_bf16.as_ptr().cast_mut(),
                                rope_ptr,
                                pos_strip,
                                sm,
                                count_i32(ds41::INDEX_N_HEADS),
                                count_i32(ds41::INDEX_HEAD_DIM),
                                count_i32(ds41::QK_ROPE_HEAD_DIM),
                                0,
                                s,
                            )
                        },
                        "prefill_indexer_rope_q",
                    )?;
                    if let Some(tqp) = t_qp0 {
                        self.stream.sync()?;
                        qproj_acc_us += total_u64(tqp.elapsed().as_micros());
                    }
                    let t_idx0 = if prof_lid { self.stream.sync()?; Some(Instant::now()) } else { None };
                    let cand_mode = match lid {
                        ds41::CANDIDATE_SOURCE_LAYER_ID => 1,
                        layer_id if layer_id > ds41::CANDIDATE_SOURCE_LAYER_ID => 2,
                        _ => 0,
                    };
                    let max_cand_blocks = self
                        .scratch
                        .max_seq_len
                        .div_ceil(ds41::CANDIDATE_BLOCK_SIZE);
                    let max_pos_in_strip = start_pos + so + sub_m.saturating_sub(1);
                    let comp_len_max = (max_pos_in_strip + 1) / idx.ratio.max(1);
                    debug_assert!(
                        cand_mode == 0 || idx.ratio == 1,
                        "DP-indexer cand_blocks sharding requires idx.ratio == 1 across L20 (cand_mode=1) and L24..36 (cand_mode=2), got ratio={} at layer {lid}",
                        idx.ratio
                    );
                    // TP=4 sequence-sharded Lightning Indexer: every rank holds identical `idx_q_bf16`,
                    // `idx_w_f32`, and `index_k`, so each rank computes `1/ws` of the rows (`4x` less
                    // FLOPs & memory BW!) and AllGathers `[sub_m, 640]` `topk_idxs` (~0.35 ms at 8K).
                    // Since L20 (`cand_mode=1`) and L24/28/32/36 (`cand_mode=2`) share identical `sub_m`,
                    // `max_pos_in_strip`, and `idx.ratio=1`, each rank locally produces & consumes its
                    // own `[rank_tok_off .. rank_tok_off + rank_tok_len)` rows of `cand_blocks` with
                    // ZERO `cand_blocks` PCIe traffic!
                    let use_dp_indexer = self.tp.world_size > 1
                        && sub_m >= 512
                        && comp_len_max > 4096
                        && topk_row.is_multiple_of(4);
                    let (rank_tok_off, rank_tok_len) = if use_dp_indexer {
                        let chunk = sub_m.div_ceil(self.tp.world_size);
                        let r0 = (self.tp.rank * chunk).min(sub_m);
                        let r1 = (r0 + chunk).min(sub_m);
                        (r0, r1 - r0)
                    } else {
                        (0, sub_m)
                    };
                    if rank_tok_len > 0 {
                        let max_pos_for_rank = start_pos + so + rank_tok_off + rank_tok_len - 1;
                        let (score_stride, cand_block_stride, idx_batch) =
                            prefill_indexer_compact_plan(
                                max_pos_for_rank,
                                rank_tok_len,
                                idx.ratio,
                                self.scratch.compress_max_lens[idx.kv_src_idx],
                                cand_mode,
                                self.scratch.idx_score_scratch.len(),
                                self.scratch.cand_block_scores.len(),
                            );
                        let mut off = 0usize;
                        while off < rank_tok_len {
                            let sub = (rank_tok_len - off).min(idx_batch);
                            let tok_off = rank_tok_off + off;
                            check_cuda(
                                match self.scratch.kv_dtype {
                                    KvDtype::Bf16 => {
                                        #[expect(
                                            clippy::multiple_unsafe_ops_per_block,
                                            reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                                        )]
                                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                                        unsafe {
                                            ffi::ds_indexer_score_topk_candidates_ring_strided_bf16(
                                                prefill.idx_q_bf16.as_ptr().add(tok_off * idx_q_row),
                                                prefill
                                                    .idx_w_f32
                                                    .as_ptr()
                                                    .add(tok_off * ds41::INDEX_N_HEADS),
                                                self.scratch.index_k[idx.kv_src_idx].as_ptr(),
                                                pos_strip.add(tok_off),
                                                slot_s.add(tok_off),
                                                self.scratch.idx_score_scratch.as_ptr().cast_mut(),
                                                self.scratch.cand_block_scores.as_ptr().cast_mut(),
                                                cand_s.add(tok_off * ds41::CANDIDATE_TOPK_BLOCKS),
                                                topk_s.add(tok_off * topk_row),
                                                count_i32(sub),
                                                count_i32(ds41::SLIDING_WINDOW),
                                                count_i32(PREFILL_WIN_RING),
                                                count_i32(ds41::INDEX_TOPK),
                                                count_i32(idx.ratio),
                                                count_i32(
                                                    self.scratch.compress_max_lens[idx.kv_src_idx],
                                                ),
                                                count_i32(score_stride),
                                                count_i32(max_cand_blocks),
                                                count_i32(cand_block_stride),
                                                count_i32(ds41::CANDIDATE_TOPK_BLOCKS),
                                                count_i32(ds41::CANDIDATE_BLOCK_SIZE),
                                                cand_mode,
                                                count_i32(ds41::INDEX_N_HEADS),
                                                count_i32(ds41::INDEX_HEAD_DIM),
                                                s,
                                            )
                                        }
                                    }
                                    KvDtype::Fp4 => {
                                        #[expect(
                                            clippy::multiple_unsafe_ops_per_block,
                                            reason = "indexer slice offsets and MXFP4 launch on `s`"
                                        )]
                                        // SAFETY: live device & MXFP4 index_k slabs sized for `sub`, queued on `s`.
                                        unsafe {
                                            ffi::ds_indexer_score_topk_candidates_ring_strided_mxfp4(
                                                prefill.idx_q_bf16.as_ptr().add(tok_off * idx_q_row),
                                                prefill
                                                    .idx_w_f32
                                                    .as_ptr()
                                                    .add(tok_off * ds41::INDEX_N_HEADS),
                                                self.scratch.index_k_fp4[idx.kv_src_idx].as_ptr(),
                                                self.scratch.index_k_sf[idx.kv_src_idx].as_ptr(),
                                                pos_strip.add(tok_off),
                                                slot_s.add(tok_off),
                                                self.scratch.idx_score_scratch.as_ptr().cast_mut(),
                                                self.scratch.cand_block_scores.as_ptr().cast_mut(),
                                                cand_s.add(tok_off * ds41::CANDIDATE_TOPK_BLOCKS),
                                                topk_s.add(tok_off * topk_row),
                                                count_i32(sub),
                                                count_i32(ds41::SLIDING_WINDOW),
                                                count_i32(PREFILL_WIN_RING),
                                                count_i32(ds41::INDEX_TOPK),
                                                count_i32(idx.ratio),
                                                count_i32(
                                                    self.scratch.compress_max_lens[idx.kv_src_idx],
                                                ),
                                                count_i32(score_stride),
                                                count_i32(max_cand_blocks),
                                                count_i32(cand_block_stride),
                                                count_i32(ds41::CANDIDATE_TOPK_BLOCKS),
                                                count_i32(ds41::CANDIDATE_BLOCK_SIZE),
                                                cand_mode,
                                                count_i32(ds41::INDEX_N_HEADS),
                                                count_i32(ds41::INDEX_HEAD_DIM),
                                                s,
                                            )
                                        }
                                    }
                                },
                                "prefill_indexer_score_topk_strip",
                            )?;
                            off += sub;
                        }
                    }
                    if use_dp_indexer {
                        check_cuda(
                            // SAFETY: `topk_s` holds `[sub_m, topk_row]` i32 with rank `self.tp.rank`'s
                            // slice populated; ring-bijection AllGather fills all peer slices identically.
                            unsafe {
                                ffi::ds_p2p_allgather_rows_i32(
                                    count_i32(self.tp.rank),
                                    topk_s,
                                    sm,
                                    count_i32(topk_row),
                                    s,
                                )
                            },
                            "prefill_indexer_p2p_allgather_topk",
                        )?;
                    }
                    if let Some(ti) = t_idx0 {
                        self.stream.sync()?;
                        idx_acc_us += total_u64(ti.elapsed().as_micros());
                    }
                } else {
                    check_cuda(
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                                prefill.qr.as_ptr(),
                                qr_kv_stride,
                                layer.q_norm.as_ptr(),
                                layer.wq_b.weight.as_ptr(),
                                layer.wq_b.scale_swizzled.as_ptr(),
                                prefill.q_or_shared.as_ptr().cast_mut(),
                                sm,
                                count_i32(layer.wq_b.n),
                                count_i32(layer.wq_b.k),
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "prefill_q_norm_wq_b",
                    )?;
                    if layer.compress_ratio == 0 {
                        check_cuda(
                            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                            unsafe {
                                ffi::ds_build_window_topk_idxs_ring(
                                    pos_strip,
                                    topk_s,
                                    sm,
                                    count_i32(ds41::SLIDING_WINDOW),
                                    count_i32(PREFILL_WIN_RING),
                                    s,
                                )
                            },
                            "prefill_build_window_topk_idxs",
                        )?;
                    }
                    if let Some(tqp) = t_qp0 {
                        self.stream.sync()?;
                        qproj_acc_us += total_u64(tqp.elapsed().as_micros());
                    }
                }

                // 4. Tensor Core Sparse MLA + grouped_wo_a + wo_b + (TP AllReduce) + hc_attn_mixes
                let local_heads = ds41::NUM_ATTENTION_HEADS / self.tp.world_size;
                let local_o_groups = ds41::O_GROUPS / self.tp.world_size;
                let t_mla0 = if prof_lid { self.stream.sync()?; Some(Instant::now()) } else { None };
                check_cuda(
                    match self.scratch.kv_dtype {
                        KvDtype::Bf16 => {
                            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                            unsafe {
                                ffi::ds_sparse_mla_attn_rope_dual_mxfp8(
                                    prefill.q_or_shared.as_ptr(),
                                    prefill.prefill_win_kv.as_ptr(),
                                    comp_bf16_ptr,
                                    prefill.d_zero_slots.as_ptr(),
                                    layer.attn_sink.as_ptr(),
                                    topk_s,
                                    rope_ptr,
                                    pos_strip,
                                    sm,
                                    count_i32(local_heads),
                                    count_i32(ds41::HEAD_DIM),
                                    count_i32(ds41::QK_ROPE_HEAD_DIM),
                                    count_i32(local_o_groups),
                                    count_i32(PREFILL_WIN_RING),
                                    max_comp,
                                    topk,
                                    size_f32(ds41::HEAD_DIM).sqrt().recip(),
                                    s,
                                )
                            }
                        }
                        KvDtype::Fp4 => {
                            // SAFETY: live scratch & pre-offset NVFP4 KV/SF slabs sized for this strip on `s`.
                            unsafe {
                                ffi::ds_sparse_mla_attn_rope_dual_nvfp4_mxfp8(
                                    prefill.q_or_shared.as_ptr(),
                                    prefill.prefill_win_kv.as_ptr(),
                                    comp_fp4_ptr,
                                    comp_sf_ptr,
                                    prefill.d_zero_slots.as_ptr(),
                                    layer.attn_sink.as_ptr(),
                                    topk_s,
                                    rope_ptr,
                                    pos_strip,
                                    sm,
                                    count_i32(local_heads),
                                    count_i32(ds41::HEAD_DIM),
                                    count_i32(ds41::QK_ROPE_HEAD_DIM),
                                    count_i32(local_o_groups),
                                    count_i32(PREFILL_WIN_RING),
                                    max_comp,
                                    topk,
                                    size_f32(ds41::HEAD_DIM).sqrt().recip(),
                                    s,
                                )
                            }
                        }
                    },
                    "prefill_sparse_mla_attn_mxfp8",
                )?;
                if let Some(tm) = t_mla0 {
                    self.stream.sync()?;
                    mla_acc_us += total_u64(tm.elapsed().as_micros());
                }
                let t_op0 = if prof_lid { self.stream.sync()?; Some(Instant::now()) } else { None };
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_cublaslt_grouped_wo_a_mxfp8_prequant(
                            layer.wo_a.weight.as_ptr(),
                            layer.wo_a.scale_swizzled.as_ptr(),
                            prefill.o_lora.as_ptr().cast_mut(),
                            sm,
                            count_i32(local_o_groups),
                            count_i32(ds41::O_LORA_RANK),
                            count_i32(local_heads * ds41::HEAD_DIM / local_o_groups),
                            s,
                        )
                    },
                    "prefill_grouped_wo_a",
                )?;
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16(
                            prefill.o_lora.as_ptr(),
                            layer.wo_b.weight.as_ptr(),
                            layer.wo_b.scale_swizzled.as_ptr(),
                            sub_out_s,
                            sm,
                            count_i32(layer.wo_b.n),
                            count_i32(layer.wo_b.k),
                            s,
                        )
                    },
                    "prefill_wo_b",
                )?;
                if let Some(top) = t_op0 {
                    self.stream.sync()?;
                    oproj_acc_us += total_u64(top.elapsed().as_micros());
                }
                if self.tp.world_size > 1 {
                    let t_ar0 = if prof_lid { self.stream.sync()?; Some(Instant::now()) } else { None };
                    check_cuda(
                        // SAFETY: `sub_out_s` holds `[sub_m, HIDDEN_SIZE]` BF16 partial attention output.
                        unsafe {
                            ffi::ds_p2p_allreduce_bf16(
                                count_i32(self.tp.rank),
                                sub_out_s,
                                std::ptr::null(),
                                sub_out_s,
                                sm * d,
                                s,
                            )
                        },
                        "prefill_tp_allreduce_attn",
                    )?;
                    if let Some(ta) = t_ar0 {
                        self.stream.sync()?;
                        attn_ar_acc_us += total_u64(ta.elapsed().as_micros());
                    }
                }
                let t_hca0 = if prof_lid { self.stream.sync()?; Some(Instant::now()) } else { None };
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_hc_mixes_sinkhorn_bf16(
                            h_a_s,
                            layer.hc_attn_fn.as_ptr(),
                            layer.hc_attn_scale.as_ptr(),
                            layer.hc_attn_base.as_ptr(),
                            pm_b_strip,
                            post_s,
                            comb_s,
                            sm,
                            d,
                            hc,
                            count_i32(ds41::HC_SINKHORN_ITERS),
                            ds41::RMS_NORM_EPS,
                            ds41::HC_EPS,
                            s,
                        )
                    },
                    "prefill_hc_attn_mixes",
                )?;

                // 5. Fused hc_post_attn + hc_pre_ffn_norm + MXFP8 aux quant (out_extra=4)
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                            sub_out_s,
                            std::ptr::null_mut(),
                            h_a_s,
                            post_s,
                            comb_s,
                            h_b_strip,
                            pm_b_strip,
                            layer.ffn_norm.as_ptr(),
                            h_norm_s,
                            sm,
                            0,
                            0,
                            4,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "prefill_hc_post_attn_pre_ffn_norm",
                )?;
                if let Some(thc) = t_hca0 {
                    self.stream.sync()?;
                    hc_attn_acc_us += total_u64(thc.elapsed().as_micros());
                }

                // 6. Shared Expert (reading prequant act_fp8_aux) + hc_ffn_mixes directly on main_stream
                let t_sh0 = if prof_lid { self.stream.sync()?; Some(Instant::now()) } else { None };
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                            layer.shared_w13.weight.as_ptr(),
                            layer.shared_w13.scale_swizzled.as_ptr(),
                            prefill.ffn_gate.as_ptr().cast_mut(),
                            sm,
                            count_i32(layer.shared_w13.n),
                            count_i32(layer.shared_w13.k),
                            s,
                        )
                    },
                    "prefill_shared_w13",
                )?;
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_swiglu_stacked_mxfp8_aux(
                            prefill.ffn_gate.as_ptr(),
                            sm,
                            count_i32(layer.shared_w2.k),
                            ds41::SWIGLU_LIMIT,
                            s,
                        )
                    },
                    "prefill_shared_swiglu",
                )?;
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                            layer.shared_w2.weight.as_ptr(),
                            layer.shared_w2.scale_swizzled.as_ptr(),
                            sub_out_s,
                            sm,
                            count_i32(layer.shared_w2.n),
                            count_i32(layer.shared_w2.k),
                            s,
                        )
                    },
                    "prefill_shared_w2",
                )?;
                // Convert shared-expert strip BF16 -> full-chunk sub_out_f32 directly on s (race-free,
                // saves 75 MiB sub_out HBM + eliminates 160 MiB memset/layer!).
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                    )]
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_bf16_to_f32(
                            sub_out_s,
                            prefill.sub_out_f32.as_ptr().cast_mut().add(so * d_u),
                            sm * d,
                            s,
                        )
                    },
                    "prefill_shared_to_f32",
                )?;
                // Capture any 128-token WindowBlocks completed during this strip from rolling 1536-slot ring
                // asynchronously on aux_stream so main_stream never drains compute for D2H copies!
                if !win_bounce_win_ptr.is_null() {
                    let strip_start = start_pos + so;
                    let strip_end = strip_start + sub_m;
                    let mut launched_any = false;
                    for (bounce_slot, &b_idx) in block_ids.iter().enumerate() {
                        let b_end = (b_idx + 1) * PREFIX_WIN_BLOCK;
                        if b_end > strip_start && b_end <= strip_end {
                            if !launched_any {
                                self.ev_fork_attn.record(&self.stream)?;
                                self.ev_fork_attn.wait_on(&self.aux_stream)?;
                                launched_any = true;
                            }
                            let ring_blk_off =
                                ((b_idx * PREFIX_WIN_BLOCK) % PREFILL_WIN_RING) * ds41::HEAD_DIM;
                            let dst_off = bounce_slot * win_blk_elems + lid * blk_elems;
                            check_cuda(
                                #[expect(
                                    clippy::multiple_unsafe_ops_per_block,
                                    reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                                )]
                                // SAFETY: the copy runs between two ranges that are live for the whole call, each side owning the bytys it moves, and it is queued on their own stream.
                                unsafe {
                                    ffi::ds_cuda_memcpy_d2h(
                                        win_bounce_win_ptr.add(dst_off).cast(),
                                        prefill.prefill_win_kv.as_ptr().add(ring_blk_off).cast(),
                                        blk_elems * 2,
                                        aux,
                                    )
                                },
                                "prefill_blk_save_win_kv_strip",
                            )?;
                        }
                    }
                    if launched_any {
                        self.ev_join_kv.record(&self.aux_stream)?;
                        aux_d2h_pending = true;
                    }
                }
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_hc_mixes_sinkhorn_bf16(
                            h_b_strip,
                            layer.hc_ffn_fn.as_ptr(),
                            layer.hc_ffn_scale.as_ptr(),
                            layer.hc_ffn_base.as_ptr(),
                            pm_a_s,
                            post_s,
                            comb_s,
                            sm,
                            d,
                            hc,
                            count_i32(ds41::HC_SINKHORN_ITERS),
                            ds41::RMS_NORM_EPS,
                            ds41::HC_EPS,
                            s,
                        )
                    },
                    "prefill_hc_ffn_mixes",
                )?;
                if let Some(ts) = t_sh0 {
                    self.stream.sync()?;
                    shared_acc_us += total_u64(ts.elapsed().as_micros());
                }

                so += sub_m;
            }
            let t_after_strips = if prof_lid { self.stream.sync()?; Some(Instant::now()) } else { None };

            // Overlap trailing 256-token window_kv commit on aux_stream behind full-chunk MoE!
            self.ev_fork_attn.record(&self.stream)?;
            self.ev_fork_attn.wait_on(&self.aux_stream)?;
            check_cuda(
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    ffi::ds_prefill_window_kv_commit_bf16(
                        prefill.prefill_win_kv.as_ptr(),
                        win_slot_ptr,
                        count_i32(start_pos),
                        m,
                        count_i32(PREFILL_WIN_RING),
                        count_i32(WINDOW_RING_CAP),
                        count_i32(ds41::HEAD_DIM),
                        aux,
                    )
                },
                "prefill_win_kv_commit_aux",
            )?;
            self.ev_join_kv.record(&self.aux_stream)?;

            // STEP C: FULL k-TOKEN ROUTED MXFP4 MoE (up to k=8192!)
            // Router gate GEMM + TopK run in <=strip_m strips reusing strip-sized gate_logits!
            let mut g_so = 0usize;
            while g_so < k {
                let sub_m = (k - g_so).min(strip_m);
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                    )]
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            prefill.h_norm.as_ptr().add(g_so * d_u),
                            layer.gate_weight.as_ptr(),
                            prefill.gate_logits.as_ptr().cast_mut(),
                            count_i32(sub_m),
                            count_i32(ds41::N_ROUTED_EXPERTS),
                            d,
                            s,
                        )
                    },
                    "prefill_moe_gate_proj",
                )?;
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "the MoE launcher reads the expert slab through offsets computed in its argument list, so the arithmetic and the lauch are one devic step"
                    )]
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        if !in_bank.in_flight_images.is_empty()
                            && let Some(ref bias_vl) = layer.gate_bias_vl
                        {
                            ffi::ds_moe_gate_topk_vl(
                                prefill.gate_logits.as_ptr(),
                                layer.gate_bias.as_ptr(),
                                bias_vl.as_ptr(),
                                in_bank.d_token_ids_dev.as_ptr().add(g_so),
                                prefill.moe_weights.as_ptr().cast_mut()
                                    .add(g_so * ds41::NUM_EXPERTS_PER_TOK),
                                prefill.moe_indices.as_ptr().cast_mut()
                                    .add(g_so * ds41::NUM_EXPERTS_PER_TOK),
                                count_i32(sub_m),
                                count_i32(ds41::N_ROUTED_EXPERTS),
                                count_i32(ds41::NUM_EXPERTS_PER_TOK),
                                ds41::ROUTED_SCALING_FACTOR,
                                ds41::IMAGE_TOKEN_ID,
                                1,
                                s,
                            )
                        } else {
                            ffi::ds_moe_gate_topk(
                                prefill.gate_logits.as_ptr(),
                                layer.gate_bias.as_ptr(),
                                prefill.moe_weights.as_ptr().cast_mut()
                                    .add(g_so * ds41::NUM_EXPERTS_PER_TOK),
                                prefill.moe_indices.as_ptr().cast_mut()
                                    .add(g_so * ds41::NUM_EXPERTS_PER_TOK),
                                count_i32(sub_m),
                                count_i32(ds41::N_ROUTED_EXPERTS),
                                count_i32(ds41::NUM_EXPERTS_PER_TOK),
                                ds41::ROUTED_SCALING_FACTOR,
                                s,
                            )
                        }
                    },
                    "prefill_moe_gate_topk",
                )?;
                g_so += sub_m;
            }

            // Stage 1: Prepare MXFP8/FP16 activations, split HBM/Cold tiles, record ev_routes_ready
            // (ONLY when UVA cold experts exist!), and launch ALL HBM-resident experts accumulating
            // directly onto shared-expert sub_out_f32!
            let has_uva_cold = layer.uva_expert_slab.is_some();
            check_cuda(
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    ffi::ds_moe_prefill_mxfp4_prepare_and_hbm(
                        prefill.h_norm.as_ptr(),
                        layer.expert_ptr_table.as_ptr(),
                        layer.expert_hbm_mask.as_ptr(),
                        prefill.moe_indices.as_ptr(),
                        prefill.moe_weights.as_ptr(),
                        prefill.moe_a_f16_ptr(),
                        prefill.moe_act_f16_ptr(),
                        prefill.sub_out_f32.as_ptr().cast_mut(),
                        prefill.moe_group_ws.as_ptr().cast_mut(),
                        prefill.d_cold_meta_uva.as_ptr().cast_mut(),
                        if has_uva_cold {
                            prefill.ev_routes_ready.raw()
                        } else {
                            std::ptr::null_mut()
                        },
                        std::ptr::null_mut(),
                        0, // sub_out_f32 already holds shared_w2 output in FP32!
                        m,
                        count_i32(ds41::NUM_EXPERTS_PER_TOK),
                        count_i32(layer.n_routed_experts),
                        d,
                        count_i32(self.moe_inter_local),
                        ds41::SWIGLU_LIMIT,
                        s,
                    )
                },
                "prefill_moe_prepare_and_hbm",
            )?;
            let n_uva = if has_uva_cold {
                // Flush pushbuffer immediately so GPU executes HBM MoE while CPU wakes on ev_routes_ready!
                let _ = self.stream.is_idle();
                flight.set_subop(FlightSubop::RoutesSync);
                prefill.ev_routes_ready.sync()?;
                flight.set_subop(FlightSubop::ColdStage);
                let cold_meta = prefill.d_cold_meta_uva.as_slice();
                idx_usize(cold_meta[0].max(0)).min(ds41::N_ROUTED_EXPERTS)
            } else {
                0
            };
            let cold_meta = prefill.d_cold_meta_uva.as_slice();
            if n_uva > 0 {
                if let (Some(stage_slab), Some(uva_slab)) =
                    (prefill.cold_stage_slab.as_ref(), layer.uva_expert_slab.as_ref())
                {
                    let num_banks = prefill.cold_stage_banks;
                    let per_bank = prefill.cold_stage_per_bank.min(PREFILL_STAGE_MAX_PER_BANK);
                    let mut u_idx = 0usize;
                    while u_idx < n_uva {
                        let b_end = (u_idx + per_bank).min(n_uva);
                        let b_len = b_end - u_idx;
                        let mut se = [-1i32; 16];
                        let mut uva_slots = [-1i16; 16];
                        let mut all_backed = true;
                        for j in 0..b_len {
                            let e_cold = cold_meta[1 + u_idx + j];
                            se[j] = e_cold;
                            if e_cold >= 0
                                && idx_usize(e_cold) < layer.uva_backing_slot.len()
                                && layer.uva_backing_slot[idx_usize(e_cold)] >= 0
                            {
                                uva_slots[j] = layer.uva_backing_slot[idx_usize(e_cold)];
                            } else {
                                all_backed = false;
                            }
                        }
                        let t_start = cold_meta[1 + ds41::N_ROUTED_EXPERTS + u_idx];
                        let t_end = cold_meta[1 + 2 * ds41::N_ROUTED_EXPERTS + (b_end - 1)];

                        if all_backed && per_bank > 0 && num_banks >= 2 {
                            let cursor = prefill.stage_bank_cursor.fetch_add(1, Ordering::Relaxed);
                            let bank = cursor % num_banks;
                            if prefill.stage_bank_used[bank].load(Ordering::Relaxed) {
                                prefill.ev_stage_comp_done[bank].wait_on(&self.swap_stream)?;
                            }
                            // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                            let bank_base = unsafe {
                                stage_slab.as_ptr().add(bank * per_bank * EXP_STRIDE)
                            };
                            for (j, uva_slot) in uva_slots[..b_len].iter().enumerate() {                                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                                let dst_p = unsafe { bank_base.cast_mut().add(j * EXP_STRIDE) };
                                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                                let src_p = unsafe {
                                    uva_slab
                                        .as_ptr()
                                        .add(dim_usize(*uva_slot) * EXP_STRIDE)
                                };
                                check_cuda(
                                    // SAFETY: the copy runs between two ranges that are live for the whole call, each side owning the bytys it moves, and it is queued on their own stream.
                                    unsafe {
                                        ffi::ds_cuda_memcpy_h2d(
                                            dst_p.cast(),
                                            src_p.cast(),
                                            EXP_STRIDE,
                                            swap_s,
                                        )
                                    },
                                    "prefill_cold_stage_h2d",
                                )?;
                            }
                            prefill.ev_stage_dma_done[bank].record(&self.swap_stream)?;
                            prefill.ev_stage_dma_done[bank].wait_on(&self.stream)?;
                            check_cuda(
                                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                                unsafe {
                                    ffi::ds_moe_prefill_mxfp4_cold_range(
                                        prefill.moe_a_f16_ptr(),
                                        layer.expert_ptr_table.as_ptr(),
                                        bank_base,
                                        se.as_ptr(),
                                        count_i32(b_len),
                                        prefill.moe_weights.as_ptr(),
                                        prefill.moe_act_f16_ptr(),
                                        prefill.sub_out_f32.as_ptr().cast_mut(),
                                        prefill.moe_group_ws.as_ptr(),
                                        t_start,
                                        t_end,
                                        m,
                                        count_i32(ds41::NUM_EXPERTS_PER_TOK),
                                        d,
                                        count_i32(self.moe_inter_local),
                                        ds41::SWIGLU_LIMIT,
                                        s,
                                    )
                                },
                                "prefill_moe_cold_staged",
                            )?;
                            prefill.ev_stage_comp_done[bank].record(&self.stream)?;
                            prefill.stage_bank_used[bank].store(true, Ordering::Relaxed);
                        } else {
                            check_cuda(
                                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                                unsafe {
                                    ffi::ds_moe_prefill_mxfp4_cold_range(
                                        prefill.moe_a_f16_ptr(),
                                        layer.expert_ptr_table.as_ptr(),
                                        std::ptr::null(),
                                        std::ptr::null(),
                                        0,
                                        prefill.moe_weights.as_ptr(),
                                        prefill.moe_act_f16_ptr(),
                                        prefill.sub_out_f32.as_ptr().cast_mut(),
                                        prefill.moe_group_ws.as_ptr(),
                                        t_start,
                                        t_end,
                                        m,
                                        count_i32(ds41::NUM_EXPERTS_PER_TOK),
                                        d,
                                        count_i32(self.moe_inter_local),
                                        ds41::SWIGLU_LIMIT,
                                        s,
                                    )
                                },
                                "prefill_moe_cold_direct_batch",
                            )?;
                        }
                        u_idx = b_end;
                    }
                } else {
                    let t_start = cold_meta[1 + ds41::N_ROUTED_EXPERTS];
                    let t_end = cold_meta[1 + 2 * ds41::N_ROUTED_EXPERTS + (n_uva - 1)];
                    check_cuda(
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_moe_prefill_mxfp4_cold_range(
                                prefill.moe_a_f16_ptr(),
                                layer.expert_ptr_table.as_ptr(),
                                std::ptr::null(),
                                std::ptr::null(),
                                0,
                                prefill.moe_weights.as_ptr(),
                                prefill.moe_act_f16_ptr(),
                                prefill.sub_out_f32.as_ptr().cast_mut(),
                                prefill.moe_group_ws.as_ptr(),
                                t_start,
                                t_end,
                                m,
                                count_i32(ds41::NUM_EXPERTS_PER_TOK),
                                d,
                                count_i32(self.moe_inter_local),
                                ds41::SWIGLU_LIMIT,
                                s,
                            )
                        },
                        "prefill_moe_cold_direct",
                    )?;
                }
            }

            // Reduce partial shared_w2 + EP routed MoE FP32 sums across all TP/EP ranks!
            // Default to exact FP32 wire (`ds_p2p_allreduce_f32`) to preserve strict lossless
            // prediction parity across 40 layers on long prompts; opt-in BF16 wire via
            // `DS_PREFILL_FFN_AR_BF16=1`.
            let t_after_moe = if prof_lid { self.stream.sync()?; Some(Instant::now()) } else { None };
            if self.tp.world_size > 1 {
                let use_bf16_wire = prefill_ffn_ar_bf16();
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "two mutually exclusive FFI branches select exact FP32 or opt-in BF16 wire AllReduce"
                    )]
                    // SAFETY: `prefill.sub_out_f32` holds `[k, HIDDEN_SIZE]` FP32 local FFN sum.
                    unsafe {
                        if use_bf16_wire {
                            ffi::ds_p2p_allreduce_f32_via_bf16(
                                count_i32(self.tp.rank),
                                prefill.sub_out_f32.as_ptr(),
                                prefill.sub_out_f32.as_ptr().cast_mut(),
                                m * d,
                                s,
                            )
                        } else {
                            ffi::ds_p2p_allreduce_f32(
                                count_i32(self.tp.rank),
                                prefill.sub_out_f32.as_ptr(),
                                prefill.sub_out_f32.as_ptr().cast_mut(),
                                m * d,
                                s,
                            )
                        }
                    },
                    "prefill_tp_allreduce_ffn",
                )?;
            }
            let t_after_ffn_ar = if prof_lid { self.stream.sync()?; Some(Instant::now()) } else { None };

            // Ensure aux_stream win_kv_commit + WindowBlock D2H finished before next layer reuses prefill_win_kv!
            self.ev_join_kv.wait_on(&self.stream)?;

            // STEP D: Post-MoE HC (sub_out_f32 already holds shared_w2 + routed MoE in FP32, so sub_out=NULL;
            // on last layer when is_final, computes fused final_norm for ONLY the final token k-1!).
            if is_last {
                if is_final {
                    let last = k - 1;
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                        )]
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                                std::ptr::null(),
                                prefill.sub_out_f32.as_ptr().cast_mut().add(last * d_u),
                                h_b.add(last * hc_u * d_u),
                                prefill.post_mix.as_ptr().add(last * hc_u),
                                prefill.comb_mix.as_ptr().add(last * hc_u * hc_u),
                                h_a.add(last * hc_u * d_u),
                                pm_a.add(last * hc_u),
                                self.final_norm.as_ptr(),
                                prefill.h_norm.as_ptr().cast_mut(),
                                1,
                                1,
                                0,
                                0,
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "prefill_hc_post_ffn_final_norm_last",
                    )?;
                }
            } else {
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_hc_post_add_f32_bf16(
                            std::ptr::null(),
                            prefill.sub_out_f32.as_ptr().cast_mut(),
                            h_b,
                            prefill.post_mix.as_ptr(),
                            prefill.comb_mix.as_ptr(),
                            h_a,
                            m,
                            d,
                            hc,
                            s,
                        )
                    },
                    "prefill_hc_post_ffn_add_f32",
                )?;
            }
            if let (Some(t0), Some(ts), Some(tm), Some(tar)) = (t_pf_l0, t_after_strips, t_after_moe, t_after_ffn_ar) {
                self.stream.sync()?;
                let t_end = Instant::now();
                if self.tp.rank == 0 {
                    tracing::info!(
                        start_pos,
                        lid,
                        k,
                        layer_ms = format_args!("{:.2}", t_end.duration_since(t0).as_secs_f64() * 1e3),
                        eng_wkv_ms = format_args!("{:.2}", wide_f64(eng_wkv_acc_us) / 1e3),
                        qkv_ms = format_args!("{:.2}", wide_f64(qkv_acc_us) / 1e3),
                        comp_ms = format_args!("{:.2}", wide_f64(comp_acc_us) / 1e3),
                        qproj_ms = format_args!("{:.2}", wide_f64(qproj_acc_us) / 1e3),
                        idx_ms = format_args!("{:.2}", wide_f64(idx_acc_us) / 1e3),
                        mla_ms = format_args!("{:.2}", wide_f64(mla_acc_us) / 1e3),
                        oproj_ms = format_args!("{:.2}", wide_f64(oproj_acc_us) / 1e3),
                        attn_ar_ms = format_args!("{:.2}", wide_f64(attn_ar_acc_us) / 1e3),
                        hc_attn_ms = format_args!("{:.2}", wide_f64(hc_attn_acc_us) / 1e3),
                        shared_hc_ms = format_args!("{:.2}", wide_f64(shared_acc_us) / 1e3),
                        gate_moe_ms = format_args!("{:.2}", tm.duration_since(ts).as_secs_f64() * 1e3),
                        ffn_ar_ms = format_args!("{:.2}", tar.duration_since(tm).as_secs_f64() * 1e3),
                        post_hc_ms = format_args!("{:.2}", t_end.duration_since(tar).as_secs_f64() * 1e3),
                        "PROFILE_PREFILL_LAYER"
                    );
                }
            }
            }
            }
            Ok(())
        })
        };
        if let Some((pool, slot_win_blocks)) = bg_win_state {
            self.win_bounce = Some(pool);
            self.slot_win_blocks = slot_win_blocks;
        }
        if let Err(ref err) = scope_res {
            if is_symmetric_prefill_engram_abort(err) {
                p2p_guard.disarm();
            } else {
                p2p_guard.fault(err);
            }
            // Drain any in-flight GPU work on `aux_stream` / `swap_stream` / `stream` (covers both
            // micro-batch and non-micro-batch early returns before `in_bank` / cold staging scratch
            // can be reused, `LOW-2`).
            let _ = self.aux_stream.sync();
            let _ = self.swap_stream.sync();
            let _ = self.stream.sync();
        }
        scope_res?;
        if let Err(ref err) = bg_win_res {
            p2p_guard.fault(err);
        }
        bg_win_res?;

        let prefill = self
            .prefill_scratch
            .as_ref()
            .expect("prefill_scratch checked Some");
        let in_bank = &prefill.input_banks[in_bank_idx];
        let s = self.stream.raw();
        let d_u = ds41::HIDDEN_SIZE;
        let d = count_i32(d_u);
        let max_b = self.scratch.max_batch;
        let win_ring_elems = WINDOW_RING_CAP * ds41::HEAD_DIM;

        // 3. Final-token-only LM head (skipped completely on intermediate chunks!)
        if is_final
            && let Some(ref head) = self.head_weight {
                if self.tp.world_size > 1 {
                    let local_vocab = ds41::VOCAB_SIZE / self.tp.world_size;
                    check_cuda(
                        // SAFETY: sharded `[local_vocab, d]` head GEMM writes `[1, local_vocab]` into `local_logits`.
                        unsafe {
                            ffi::ds_cublaslt_bf16_gemm_f32(
                                prefill.h_norm.as_ptr(),
                                head.as_ptr(),
                                self.scratch.local_logits.as_ptr().cast_mut(),
                                1,
                                count_i32(local_vocab),
                                d,
                                s,
                            )
                        },
                        "prefill_lm_head_last_tok_sharded",
                    )?;
                    check_cuda(
                        // SAFETY: gather 1 row (129 KB/rank) into Rank 0's full `scratch.logits`
                        // so greedy, stochastic, and masked prefill post-processing are all uniform.
                        unsafe {
                            ffi::ds_p2p_gather_logits_rank0_f32(
                                count_i32(self.tp.rank),
                                self.scratch.local_logits.as_ptr(),
                                self.scratch.logits.as_ptr().cast_mut(),
                                1,
                                count_i32(local_vocab),
                                s,
                            )
                        },
                        "prefill_lm_head_p2p_gather_rank0",
                    )?;
                } else {
                    check_cuda(
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_cublaslt_bf16_gemm_f32(
                                prefill.h_norm.as_ptr(),
                                head.as_ptr(),
                                self.scratch.logits.as_ptr().cast_mut(),
                                1,
                                count_i32(ds41::VOCAB_SIZE),
                                d,
                                s,
                            )
                        },
                        "prefill_lm_head_last_tok",
                    )?;
                }
                if self.tp.rank == 0 {
                    check_cuda(
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_argmax_f32(
                                self.scratch.logits.as_ptr(),
                                self.scratch.out_ids.as_ptr().cast_mut(),
                                1,
                                count_i32(ds41::VOCAB_SIZE),
                                s,
                            )
                        },
                        "prefill_argmax_last_tok",
                    )?;
                }
                if capture_hidden && self.tp.rank == 0 {
                    let mut h_bf16 = vec![0u16; ds41::HIDDEN_SIZE];
                    prefill.h_norm.copy_prefix_to_host(&mut h_bf16, &self.stream)?;
                    self.last_readout_hidden_bf16 = h_bf16;
                }
            }

        // 4. Tail-only DSpark KV seeding (<=512 trailing tokens from dspark_main_hidden,
        //    running in power-of-2 strips <= strip_m so cuBLASLt uses pre-warmed algos!).
        if need_dspark_seed
            && let Some(ref dsp) = self.dspark {
                let mut so = 0usize;
                while so < dspark_tail_m {
                    let sub_m = (dspark_tail_m - so).min(strip_m);
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "the GEMM launcher computes its slab offsets in the argument list, and those offsets and the lauch are one devic step on the same stream"
                        )]
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16(
                                prefill.dspark_main_hidden_ptr().add(so * 3 * d_u),
                                dsp.main_proj.weight.as_ptr(),
                                dsp.main_proj.scale_swizzled.as_ptr(),
                                prefill.sub_out.as_ptr().cast_mut().add(so * d_u),
                                count_i32(sub_m),
                                count_i32(dsp.main_proj.n),
                                count_i32(dsp.main_proj.k),
                                s,
                            )
                        },
                        "prefill_dspark_main_proj",
                    )?;
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                        )]
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_rmsnorm_bf16(
                                prefill.sub_out.as_ptr().add(so * d_u),
                                dsp.main_norm.as_ptr(),
                                prefill.h_norm.as_ptr().cast_mut().add(so * d_u),
                                count_i32(sub_m),
                                d,
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "prefill_dspark_main_norm",
                    )?;
                    so += sub_m;
                }
                for (m_lid, dlayer) in dsp.layers.iter().enumerate() {
                    let mtp_slot_off = (m_lid * max_b + seq_slot_u) * win_ring_elems;
                    let mtp_slot_ptr =
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        unsafe { dsp.window_kv.as_ptr().cast_mut().add(mtp_slot_off) };
                    check_cuda(
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_prefill_window_kv_prepare_bf16(
                                mtp_slot_ptr,
                                prefill.prefill_win_kv.as_ptr().cast_mut(),
                                count_i32(start_pos + dspark_tail_off),
                                count_i32(ds41::SLIDING_WINDOW),
                                count_i32(WINDOW_RING_CAP),
                                count_i32(PREFILL_WIN_RING),
                                count_i32(ds41::HEAD_DIM),
                                s,
                            )
                        },
                        "prefill_dspark_win_prepare",
                    )?;
                    let mut so = 0usize;
                    while so < dspark_tail_m {
                        let sub_m = (dspark_tail_m - so).min(strip_m);
                        check_cuda(
                            #[expect(
                                clippy::multiple_unsafe_ops_per_block,
                                reason = "the GEMM launcher computes its slab offsets in the argument list, and those offsets and the lauch are one devic step on the same stream"
                            )]
                            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                            unsafe {
                                ffi::ds_cublaslt_mxfp8_gemm_bf16(
                                    prefill.h_norm.as_ptr().add(so * d_u),
                                    dlayer.wkv.weight.as_ptr(),
                                    dlayer.wkv.scale_swizzled.as_ptr(),
                                    prefill.comp_latent.as_ptr().cast_mut(),
                                    count_i32(sub_m),
                                    count_i32(dlayer.wkv.n),
                                    count_i32(dlayer.wkv.k),
                                    s,
                                )
                            },
                            "prefill_dspark_seed_wkv",
                        )?;
                        check_cuda(
                            #[expect(
                                clippy::multiple_unsafe_ops_per_block,
                                reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                            )]
                            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                            unsafe {
                                ffi::ds_kv_norm_rope_scatter_strided_bf16(
                                    prefill.comp_latent.as_ptr(),
                                    count_i32(ds41::HEAD_DIM),
                                    dlayer.kv_norm.as_ptr(),
                                    self.rope_cos_sin_sw.as_ptr(),
                                    in_bank.d_pos_ids_dev.as_ptr().add(dspark_tail_off + so),
                                    prefill.d_zero_slots.as_ptr(),
                                    prefill.prefill_win_kv.as_ptr().cast_mut(),
                                    count_i32(PREFILL_WIN_RING),
                                    count_i32(sub_m),
                                    count_i32(ds41::HEAD_DIM),
                                    count_i32(ds41::QK_ROPE_HEAD_DIM),
                                    ds41::RMS_NORM_EPS,
                                    s,
                                )
                            },
                            "prefill_dspark_kv_scatter",
                        )?;
                        so += sub_m;
                    }
                    check_cuda(
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_prefill_window_kv_commit_bf16(
                                prefill.prefill_win_kv.as_ptr(),
                                mtp_slot_ptr,
                                count_i32(start_pos + dspark_tail_off),
                                count_i32(dspark_tail_m),
                                count_i32(PREFILL_WIN_RING),
                                count_i32(WINDOW_RING_CAP),
                                count_i32(ds41::HEAD_DIM),
                                s,
                            )
                        },
                        "prefill_dspark_win_commit",
                    )?;
                    if !win_bounce_mtp_ptr.is_null() {
                        for (bounce_slot, &b_idx) in block_ids.iter().enumerate() {
                            if let Some(ms) = block_mtp_slots[bounce_slot] {
                                let ring_blk_off =
                                    ((b_idx * PREFIX_WIN_BLOCK) % PREFILL_WIN_RING) * ds41::HEAD_DIM;
                                let dst_off = ms * mtp_blk_elems + m_lid * blk_elems;
                                check_cuda(
                                    #[expect(
                                        clippy::multiple_unsafe_ops_per_block,
                                        reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                                    )]
                                    // SAFETY: the copy runs between two ranges that are live for the whole call, each side owning the bytys it moves, and it is queued on their own stream.
                                    unsafe {
                                        ffi::ds_cuda_memcpy_d2h(
                                            win_bounce_mtp_ptr.add(dst_off).cast(),
                                            prefill.prefill_win_kv.as_ptr().add(ring_blk_off).cast(),
                                            blk_elems * 2,
                                            s,
                                        )
                                    },
                                    "prefill_blk_save_mtp_win_kv",
                                )?;
                            }
                        }
                    }
                }
            }

        // Record completion events on main_stream (all aux_stream WindowBlock D2H copies already
        // joined via ev_join_kv, and DSpark MTP D2H copies ran on main_stream).
        in_bank.done_ev.record(&self.stream)?;
        if let (Some(bi), Some(pool)) = (wb_bank_idx, self.win_bounce.as_mut()) {
            let bank = &mut pool.banks[bi];
            bank.ready_ev.record(&self.stream)?;
            bank.dma_in_flight = true;
            for (bounce_slot, &block_idx) in block_ids.iter().enumerate() {
                bank.pending.push(PendingWinBlock {
                    seq_slot: seq_slot_u,
                    block_idx,
                    bounce_slot,
                    mtp_bounce_slot: block_mtp_slots[bounce_slot],
                });
            }
        }
        if let Some(ref mut ps) = self.prefill_scratch {
            ps.input_banks[in_bank_idx].in_flight = true;
            if let Some((nb_idx, _, _, nt, n_hash)) = next_prefetch_plan
                && next_prefetched_ok.load(std::sync::atomic::Ordering::Acquire) {
                    ps.input_banks[nb_idx].in_flight = false;
                    ps.input_banks[nb_idx].in_flight_images.clear();
                    ps.prefetched_engram = Some(PrefetchedEngram {
                        bank_idx: nb_idx,
                        seq_slot,
                        start_pos: start_pos + k,
                        len: nt.len(),
                        init_hist: cur_h,
                        tokens_hash: n_hash,
                    });
                }
        }

        let mut pred_tok = 0u32;
        if is_final {
            flight.set_layer(None);
            flight.set_subop(FlightSubop::StreamSync);
            if let Err(err) = self.stream.sync() {
                p2p_guard.fault(&err);
                return Err(err);
            }
            p2p_guard.disarm();
            if let Some(ref mut ps) = self.prefill_scratch {
                ps.input_banks[in_bank_idx].in_flight = false;
                ps.input_banks[in_bank_idx].in_flight_images.clear();
            }
            flight.set_subop(FlightSubop::WinBounceDrain);
            self.flush_pending_win_blocks()?;
            self.prefill_async_in_flight = false;
            if self.head_weight.is_some() && self.tp.rank == 0 {
                if masked {
                    let s = self.stream.raw();
                    let logits_ptr = self.scratch.logits.as_ptr().cast_mut();
                    let mask_ptr = self.scratch.d_logit_mask.as_ptr();
                    let vocab_i32 = crate::nums::count_i32(ds41::VOCAB_SIZE);
                    // SAFETY: `logits_ptr` holds `[1, VOCAB_SIZE]` F32 on HBM and `mask_ptr` holds `[1, LOGIT_MASK_WORDS]` U32 in Grace UVA.
                    let rc = unsafe { ffi::ds_apply_logit_mask_f32(logits_ptr, mask_ptr, 1, vocab_i32, s) };
                    check_cuda(rc, "prefill_apply_logit_mask_f32")?;
                    if temperature <= 1e-4 {
                        let out_ptr = self.scratch.out_ids.as_mut_ptr();
                        // SAFETY: `logits_ptr` and `out_ptr` are valid for 1 row on `s`.
                        let rc_am = unsafe { ffi::ds_argmax_f32(logits_ptr, out_ptr, 1, vocab_i32, s) };
                        check_cuda(rc_am, "prefill_argmax_masked")?;
                        self.stream.sync()?;
                    }
                }
                if temperature <= 1e-4 {
                    pred_tok = self.scratch.out_ids.as_slice()[0];
                    self.validate_output_tokens("forward_real_prefill_large", &[pred_tok])?;
                } else {
                    let mut sampled = [0u32; 1];
                    self.sample_logits_on_gpu(
                        1,
                        &[temperature],
                        &[top_p],
                        std::slice::from_mut(rng_state),
                        &mut sampled,
                    )?;
                    pred_tok = sampled[0];
                    self.validate_output_tokens("forward_real_prefill_large_sample", &[pred_tok])?;
                }
            }
        } else {
            // Non-blocking intermediate chunk: flush pushbuffer doorbell so GPU finishes Layer 38/39
            // while Grace CPU advances to drain older bounce bank & prepare the next chunk!
            self.prefill_async_in_flight = true;
            let _ = self.stream.is_idle();
            p2p_guard.disarm();
        }

        if need_dspark_seed && self.tp.rank == 0 {
            self.mark_slot_mtp_seeded(seq_slot_u, start_pos + dspark_tail_off, start_pos + k);
        }
        self.step_arena.reset();
        Ok((pred_tok, cur_h))
    }

    /// Exact distribution-preserving DSpark-5 single-stream speculative decode step:
    /// - `temperature <= 1e-4`: greedy drafting + exact argmax verification (bit-identical).
    /// - `temperature > 1e-4`: probabilistic drafting (`J-M-Recipes` Card BR4) + on-GPU exact
    ///   FP64-guarded speculative rejection sampling (`vLLM #60945`/`#61161` guards).
    ///
    /// Returns `(emitted_tokens (1..=6), updated_engram_hist, n_accepted_drafts, [draft_us, verify_us, 0])`.    /// # Errors
    ///
    /// Propagates the devic, allocator, or shape error of the operation described above.
    #[expect(
        clippy::too_many_arguments,
        reason = "the B=1 decode needs the slot, the position, the current token, the Engram history and the sampling knobs in one call site"
    )]    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "the flags select the devic path (KV, `DSpark`, or graph variant) for the same stage and are consumed as branch conditions at the call site; an enum would add a conversion at every caller without removing the branch"
    )]
    /// Exact `B = 1` `DSpark-5` decode step with non-greedy probabilistic draft and FP64-guarded
    /// rejection sampling.
    ///
    /// # Errors
    ///
    /// Fails when `DSpark` is not loaded or the row exceeds the runner's token bounds, and
    /// propagates the devic error of the decode launchers.
    pub fn forward_real_dspark_decode_b1(
        &mut self,
        seq_slot: i32,
        pos: usize,
        tok_cur: u32,
        init_hist: [i64; 3],
        max_emit: usize,
        ignore_eos: bool,
        temperature: f32,
        top_p: f32,
        rng_state: &mut u64,
    ) -> DsparkDecodeReturn {
        ensure!(pos > 0 && pos + 6 < self.scratch.max_seq_len);        self.flush_async_prefill()?;
        let flight = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::DecodeDspark, 6);
        flight.set_subop(FlightSubop::DsparkDraft);
        let t0 = Instant::now();
        let stochastic = temperature > 1e-4;
        let draft = if stochastic {
            self.dspark_draft_5_prob(seq_slot, count_i32(pos - 1), tok_cur, temperature, top_p, rng_state)?
        } else {
            self.dspark_draft_5(seq_slot, count_i32(pos - 1), tok_cur)?
        };
        flight.set_subop(FlightSubop::DsparkVerify);
        let draft_us = total_u64(t0.elapsed().as_micros());
        let t1 = Instant::now();
        let verify_tids = [tok_cur, draft[0], draft[1], draft[2], draft[3], draft[4]];
        let verify_pos = [
            count_i32(pos),
            count_i32(pos + 1),
            count_i32(pos + 2),
            count_i32(pos + 3),
            count_i32(pos + 4),
            count_i32(pos + 5),
        ];
        let verify_slots = [seq_slot; 6];
        let pad_cid = self
            .engram_hasher
            .as_ref()
            .map_or(2, |h| h.pad_compressed_id());
        let mut hists = [[0i64; 3]; 6];
        let mut after_hists = [[0i64; 3]; 6];
        let mut cur_h = init_hist;
        for i in 0..6 {
            hists[i] = cur_h;
            let cid = self
                .engram_hasher
                .as_deref()
                .map_or(pad_cid, |h| h.compress_id(verify_tids[i]));
            cur_h = [cur_h[1], cur_h[2], cid];
            after_hists[i] = cur_h;
        }
        let mut emitted = Vec::with_capacity(6);
        let mut n_accepted = 0usize;
        if stochastic && self.head_weight.is_some() {
            let (raw_count, raw_tokens) = self.forward_real_verify_prob_b6(
                &verify_tids,
                &verify_pos,
                &verify_slots,
                &hists,
                temperature,
                top_p,
                rng_state,
            )?;
            for (k, &tok) in raw_tokens[..raw_count].iter().enumerate() {                emitted.push(tok);
                let is_eos = !ignore_eos && tok == ds41::EOS_TOKEN_ID;
                if is_eos || emitted.len() >= max_emit {
                    break;
                }
                if k + 1 < raw_count {
                    n_accepted += 1;
                }
            }
        } else {
            // Run B=6 verify graph (populates exact [6, vocab] F32 target logits in `self.scratch.logits`
            // + seeds DSpark KV on aux_stream).
            let target_preds = self.forward_real_step(
                &verify_tids,
                &verify_pos,
                &verify_slots,
                &hists,
                &[0.0; 6],
                &[1.0; 6],
                rng_state,
            )?;
            for k in 0..6 {
                let pred = target_preds[k];
                emitted.push(pred);
                let is_eos = !ignore_eos && pred == ds41::EOS_TOKEN_ID;
                if is_eos || emitted.len() >= max_emit {
                    break;
                }
                if k < 5 && pred == draft[k] {
                    n_accepted += 1;
                } else {
                    break;
                }
            }
        }
        let verify_us = total_u64(t1.elapsed().as_micros());
        let consumed = emitted.len();
        // Clamp `slot_mtp_valid_range` to `[.. pos + consumed)` so rejected draft tokens (or
        // `EOS`/`max_emit` truncation) can never overhang `seq.pos` or bridge a future gap.
        self.clamp_slot_mtp_valid_end(idx_usize(seq_slot), pos.saturating_add(consumed));
        // DSpark KV for all accepted positions already seeded on aux_stream behind Layer 39 lm_head!
        Ok((emitted, after_hists[consumed - 1], n_accepted, [draft_us, verify_us, 0]))
    }

    /// Batched multi-stream exact `DSpark` speculative decode for `B in 2..=6`:
    ///   - `B = 2`: `k = 5` drafts/seq (`12` verify tokens in `real_graphs[&12]`)
    ///   - `B = 3`: `k = 4` drafts/seq (`15` verify tokens in `real_graphs[&15]`)
    ///   - `B = 4`: `k = 3` drafts/seq (`16` verify tokens in `real_graphs[&16]`)
    ///   - `B = 5`: `k = 2` drafts/seq (`15` verify tokens in `real_graphs[&15]`)
    ///   - `B = 6`: `k = 1` draft/seq  (`12` verify tokens in `real_graphs[&12]`)
    ///
    /// Preserves exact greedy (`T <= 1e-4`) and exact probabilistic rejection (`T > 1e-4`) per stream!
    ///
    /// # Errors
    ///    /// Propagates the devic, allocator, or shape error of the operation described above.
    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    pub fn forward_real_dspark_decode_batch(
        &mut self,
        items: &mut [DsparkBatchItem],
    ) -> DsparkBatchDecodeReturn {
        let nb = items.len();
        let Some(k_drafts) = super::dspark_batch_k_drafts(nb, self.scratch.max_batch) else {
            anyhow::bail!(
                "dspark batch size {nb} unsupported for max_batch={}",
                self.scratch.max_batch
            );
        };
        let stride = k_drafts + 1;
        let total_toks = nb * stride;
        ensure!(total_toks <= self.scratch.max_batch);
        ensure!(nb <= super::DSPARK_BATCH_MAX_STREAMS);
        ensure!(nb * k_drafts <= super::DSPARK_BATCH_MAX_DRAFT_LOGITS);
        self.flush_async_prefill()?;
        let flight = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::DecodeDspark, total_toks);
        flight.set_subop(FlightSubop::DsparkDraft);

        let t0 = Instant::now();
        let mut all_drafts: Vec<[u32; 5]> = Vec::with_capacity(nb);
        let vocab = ds41::VOCAB_SIZE;
        let all_greedy = items.iter().all(|it| it.temperature <= 1e-4);
        let all_stochastic = items.iter().all(|it| it.temperature > 1e-4);
        if all_greedy {
            let max_s = self
                .dspark
                .as_ref()
                .map_or(1, |dsp| dsp.max_draft_streams_for(k_drafts).max(1));
            let n_chunks = nb.div_ceil(max_s);
            let mut off = 0usize;
            for c_idx in 0..n_chunks {
                let rem = nb - off;
                let sz = rem.div_ceil(n_chunks - c_idx);
                let end = off + sz;
                let mut chunk_args = Vec::with_capacity(sz);
                for it in &items[off..end] {
                    ensure!(it.pos > 0 && it.pos + stride < self.scratch.max_seq_len);
                    chunk_args.push((it.seq_slot, count_i32(it.pos - 1), it.tok_cur));
                }
                let chunk_drafts = self.dspark_draft_batch_greedy(&chunk_args, k_drafts)?;
                all_drafts.extend(chunk_drafts);
                off = end;
            }
        } else if all_stochastic
            && self
                .dspark
                .as_ref()
                .is_some_and(|dsp| dsp.max_draft_streams_for(k_drafts) >= 2)
        {
            let max_s = self
                .dspark
                .as_ref()
                .map_or(1, |dsp| dsp.max_draft_streams_for(k_drafts).max(1));
            let n_chunks = nb.div_ceil(max_s);
            let mut off = 0usize;
            for c_idx in 0..n_chunks {
                let rem = nb - off;
                let sz = rem.div_ceil(n_chunks - c_idx);
                let end = off + sz;
                if sz >= 2 {
                    let mut chunk_args = Vec::with_capacity(sz);
                    for it in &mut items[off..end] {
                        ensure!(it.pos > 0 && it.pos + stride < self.scratch.max_seq_len);
                        let mut u5 = [0.0f32; 5];
                        for slot in &mut u5 {
                            *slot = next_uniform_f32(&mut it.rng_state);
                        }
                        chunk_args.push((
                            it.seq_slot,
                            count_i32(it.pos - 1),
                            it.tok_cur,
                            it.temperature,
                            it.top_p,
                            u5,
                        ));
                    }
                    let chunk_drafts = self.dspark_draft_batch_prob(&chunk_args, k_drafts, off)?;
                    {
                        let dsp = self.dspark.as_mut().context("dspark not loaded")?;
                        let b_ids = dsp.d_batch_draft_ids.as_mut_slice();
                        for (local_i, d) in chunk_drafts.iter().enumerate() {
                            let s_idx = off + local_i;
                            b_ids[s_idx * k_drafts..(s_idx + 1) * k_drafts]
                                .copy_from_slice(&d[..k_drafts]);
                        }
                    }
                    all_drafts.extend(chunk_drafts);
                } else {
                    let it = &mut items[off];
                    ensure!(it.pos > 0 && it.pos + stride < self.scratch.max_seq_len);
                    let d = self.dspark_draft_k_prob(
                        it.seq_slot,
                        count_i32(it.pos - 1),
                        it.tok_cur,
                        it.temperature,
                        it.top_p,
                        &mut it.rng_state,
                        k_drafts,
                        Some(off),
                    )?;
                    let dsp = self.dspark.as_mut().context("dspark not loaded")?;
                    let b_ids = dsp.d_batch_draft_ids.as_mut_slice();
                    b_ids[off * k_drafts..(off + 1) * k_drafts].copy_from_slice(&d[..k_drafts]);
                    all_drafts.push(d);
                }
                off = end;
            }
        } else {
            for (s_idx, it) in items.iter_mut().enumerate() {
                ensure!(it.pos > 0 && it.pos + stride < self.scratch.max_seq_len);
                let draft = if it.temperature > 1e-4 {
                    let d = self.dspark_draft_k_prob(
                        it.seq_slot,
                        count_i32(it.pos - 1),
                        it.tok_cur,
                        it.temperature,
                        it.top_p,
                        &mut it.rng_state,
                        k_drafts,
                        Some(s_idx),
                    )?;
                    let dsp = self.dspark.as_mut().context("dspark not loaded")?;
                    let b_ids = dsp.d_batch_draft_ids.as_mut_slice();
                    b_ids[s_idx * k_drafts..(s_idx + 1) * k_drafts].copy_from_slice(&d[..k_drafts]);
                    d
                } else {
                    self.dspark_draft_5(it.seq_slot, count_i32(it.pos - 1), it.tok_cur)?
                };
                all_drafts.push(draft);
            }
        }
        let draft_us = total_u64(t0.elapsed().as_micros());

        flight.set_subop(FlightSubop::DsparkVerify);
        let t1 = Instant::now();
        let pad_cid = self
            .engram_hasher
            .as_ref()
            .map_or(2, |h| h.pad_compressed_id());
        let mut verify_tids = Vec::with_capacity(total_toks);
        let mut verify_pos = Vec::with_capacity(total_toks);
        let mut verify_slots = Vec::with_capacity(total_toks);
        let mut hists = Vec::with_capacity(total_toks);
        let mut after_hists: Vec<Vec<[i64; 3]>> = Vec::with_capacity(nb);
        for (s_idx, it) in items.iter().enumerate() {
            let mut cur_h = it.init_hist;
            let mut seq_after = Vec::with_capacity(stride);
            for j in 0..stride {
                let tid = if j == 0 {
                    it.tok_cur
                } else {
                    all_drafts[s_idx][j - 1]
                };
                verify_tids.push(tid);
                verify_pos.push(count_i32(it.pos + j));
                verify_slots.push(it.seq_slot);
                hists.push(cur_h);
                let cid = self
                    .engram_hasher
                    .as_deref()
                    .map_or(pad_cid, |h| h.compress_id(tid));
                cur_h = [cur_h[1], cur_h[2], cid];
                seq_after.push(cur_h);
            }
            after_hists.push(seq_after);
        }
        let any_stochastic = items.iter().any(|it| it.temperature > 1e-4);
        let all_stochastic = any_stochastic && items.iter().all(|it| it.temperature > 1e-4);
        let target_preds = if all_stochastic && self.tp.world_size > 1 {
            // Fused Layer-39 AllGather inside `real_allgather_graphs[&total_toks]`!
            // Eliminates dead argmax + extra `TpCmd::AllGatherLogits` round-trip!
            self.forward_real_step_allgather_only(&verify_tids, &verify_pos, &verify_slots, &hists)?;
            Vec::new()
        } else {
            let zero_temps = vec![0.0f32; total_toks];
            let one_top_ps = vec![1.0f32; total_toks];
            let mut dummy_rng = 0u64;
            self.forward_real_step(
                &verify_tids,
                &verify_pos,
                &verify_slots,
                &hists,
                &zero_temps,
                &one_top_ps,
                &mut dummy_rng,
            )?
        };

        // Batch ALL stochastic rejection sampling in ONE 9-kernel zero-FP64 GPU wave (was 10*nb launches!).
        if any_stochastic {
            if self.tp.world_size > 1 && !all_stochastic {
                self.gather_full_logits(total_toks)?;
            }
            let dsp = self.dspark.as_mut().context("dspark not loaded")?;
            let p = dsp.d_reject_params.as_mut_slice();
            for (s_idx, it) in items.iter_mut().enumerate() {
                let base = s_idx * 8;
                if it.temperature > 1e-4 {
                    p[base] = it.temperature;
                    p[base + 1] = it.top_p;
                    for i in 0..5 {
                        p[base + 2 + i] = next_uniform_f32(&mut it.rng_state);
                    }
                    p[base + 7] = next_uniform_f32(&mut it.rng_state);
                } else {
                    p[base] = 0.0;
                    p[base + 1] = 1.0;
                }
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            check_cuda(
                // SAFETY: batched multi-stream rejection sampling across all `nb <= 16` streams
                // reusing stashed draft meta in `ws->meta[64 .. 64 + nb * k_drafts]`.
                unsafe {
                    ffi::ds_dspark_reject_sample_batch_reuse_f32(
                        self.scratch.logits.as_ptr(),
                        dsp.draft_logits_batch.as_ptr(),
                        dsp.d_batch_draft_ids.as_ptr(),
                        dsp.d_reject_params.as_ptr(),
                        dsp.d_reject_tokens.as_mut_ptr(),
                        dsp.d_reject_count.as_mut_ptr(),
                        count_i32(nb),
                        count_i32(k_drafts),
                        64,
                        count_i32(vocab),
                        self.stream.raw(),
                    )
                },
                "ds_dspark_reject_sample_batch_reuse_f32",
            )?;
            self.stream.sync()?;
        }

        let mut results = Vec::with_capacity(nb);
        for (s_idx, it) in items.iter_mut().enumerate() {
            let mut emitted = Vec::with_capacity(stride);
            let mut n_accepted = 0usize;
            if it.temperature > 1e-4 {
                let (raw_count, raw_tokens) = {
                    let dsp = self.dspark.as_ref().context("dspark not loaded")?;
                    let cnt = id_usize(dsp.d_reject_count.as_slice()[s_idx]).clamp(1, stride);
                    let mut toks = [0u32; 6];
                    toks.copy_from_slice(&dsp.d_reject_tokens.as_slice()[s_idx * 6..(s_idx + 1) * 6]);
                    (cnt, toks)
                };
                self.validate_output_tokens("dspark_batch_reject", &raw_tokens[..raw_count])?;
                for (k, &tok) in raw_tokens[..raw_count].iter().enumerate() {
                    emitted.push(tok);
                    let is_eos = !it.ignore_eos && tok == ds41::EOS_TOKEN_ID;
                    if is_eos || emitted.len() >= it.max_emit {
                        break;
                    }
                    if k + 1 < raw_count {
                        n_accepted += 1;
                    }
                }
            } else {
                let pred_slice = &target_preds[s_idx * stride..(s_idx + 1) * stride];
                let draft = &all_drafts[s_idx];
                for k in 0..stride {
                    let pred = pred_slice[k];
                    emitted.push(pred);
                    let is_eos = !it.ignore_eos && pred == ds41::EOS_TOKEN_ID;
                    if is_eos || emitted.len() >= it.max_emit {
                        break;
                    }
                    if k < k_drafts && pred == draft[k] {
                        n_accepted += 1;
                    } else {
                        break;
                    }
                }
            }
            let consumed = emitted.len();
            self.clamp_slot_mtp_valid_end(idx_usize(it.seq_slot), it.pos.saturating_add(consumed));
            results.push((emitted, after_hists[s_idx][consumed - 1], n_accepted, [draft_us, 0, 0]));
        }
        let verify_us = total_u64(t1.elapsed().as_micros());
        for r in &mut results {
            r.3[1] = verify_us;
        }
        Ok(results)
    }

    /// Maximum total packed tokens supported by [`Self::forward_real_prefill_packed_batch`] (`0` if unsupported).
    #[inline]
    pub fn max_packed_suffix_prefill_tokens(&self) -> usize {
        let Some(ref ps) = self.prefill_scratch else {
            return 0;
        };
        if self.is_probe_mode || self.layers.iter().any(|l| l.uva_expert_slab.is_some()) {
            return 0;
        }
        let dspark_cap = (ps.cand_blocks.len() * 4) / (3 * ds41::HIDDEN_SIZE * 2);
        ps.max_m.min(dspark_cap).min(2048)
    }

    /// Packed multi-sequence final short-suffix prefill (`1..=128` tokens per sequence, all `is_final = true`).
    ///
    /// Runs `N >= 2` concurrent sequences' remaining prompt suffixes (`<= 128` tokens each, guaranteeing zero
    /// wraparound of the 256-slot `window_kv` ring!) through ONE single batched 40-layer pass, ONE batched
    /// `[N, vocab]` LM head + sampling, and ONE batched DSpark KV seed — slashing `c8_6k`/`c16_6k`/`c8_64k`
    /// TTFT and eliminating `N - 1` serial 40-layer passes + under-batched ramp-up steps!
    ///
    /// Returns `Vec<(pred_token, final_engram_hist, updated_rng_state)>` matching `items` order.
    ///
    /// # Errors
    /// Propagates CUDA launch/sync errors or invalid item bounds.
    #[expect(
        clippy::too_many_lines,
        reason = "linear packed-batch coordinator matching forward_real_prefill_large"
    )]
    pub fn forward_real_prefill_packed_batch(
        &mut self,
        items: &[PackedPrefillItem<'_>],
    ) -> Result<Vec<(u32, [i64; 3], u64)>> {
        self.clear_one_shot_step_flags();
        let n_seqs = items.len();
        ensure!(
            n_seqs >= 1 && n_seqs <= self.scratch.max_batch,
            "packed prefill n_seqs={n_seqs} out of bounds [1, {}]",
            self.scratch.max_batch
        );
        let max_total = self.max_packed_suffix_prefill_tokens();
        ensure!(max_total > 0, "packed prefill requires HBM-resident PrefillScratch");

        let total_k: usize = items.iter().map(|it| it.tokens.len()).sum();
        ensure!(
            total_k > 0 && total_k <= max_total,
            "packed prefill total_k={total_k} exceeds cap {max_total}"
        );
        self.flush_async_prefill()?;

        static PROF_PREFILL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let prof = *PROF_PREFILL.get_or_init(|| std::env::var_os("DS_PROFILE_STEP").is_some());
        let t_pf0 = if prof { Some(Instant::now()) } else { None };

        let pad_cid = self
            .engram_hasher
            .as_ref()
            .map_or(2, |h| h.pad_compressed_id());
        let mut flat_tokens = Vec::with_capacity(total_k);
        let mut flat_pos_ids = Vec::with_capacity(total_k);
        let mut flat_seq_slots = Vec::with_capacity(total_k);
        let mut flat_hists = Vec::with_capacity(total_k);
        let mut last_tok_idxs = Vec::with_capacity(n_seqs);
        let mut end_hists = Vec::with_capacity(n_seqs);
        let mut temps = Vec::with_capacity(n_seqs);
        let mut top_ps = Vec::with_capacity(n_seqs);
        let mut rngs = Vec::with_capacity(n_seqs);

        for it in items {
            let len = it.tokens.len();
            ensure!(
                len >= 1 && len <= ds41::SLIDING_WINDOW,
                "packed prefill item len={len} must be in 1..={}",
                ds41::SLIDING_WINDOW
            );
            ensure!(
                it.seq_slot >= 0 && idx_usize(it.seq_slot) < self.scratch.max_batch,
                "packed prefill seq_slot={} out of bounds",
                it.seq_slot
            );
            let slot_u = idx_usize(it.seq_slot);
            ensure!(
                it.start_pos + len <= self.scratch.max_seq_len,
                "packed prefill range [{}..{}) exceeds max_seq_len {}",
                it.start_pos,
                it.start_pos + len,
                self.scratch.max_seq_len
            );
            if it.start_pos == 0 {
                self.reset_slot_prefix_blocks(slot_u);
            } else {
                self.invalidate_slot_live_kv_if_below(slot_u, it.start_pos);
            }
            self.record_slot_kv_high_water(slot_u, it.start_pos + len);

            let base_idx = flat_tokens.len();
            let mut cur_h = it.init_hist;
            for (j, &tid) in it.tokens.iter().enumerate() {
                flat_tokens.push(tid);
                flat_pos_ids.push(count_i32(it.start_pos + j));
                flat_seq_slots.push(it.seq_slot);
                flat_hists.push(cur_h);
                let cid = self
                    .engram_hasher
                    .as_deref()
                    .map_or(pad_cid, |h| h.compress_id(tid));
                cur_h = [cur_h[1], cur_h[2], cid];
            }
            last_tok_idxs.push(base_idx + len - 1);
            end_hists.push(cur_h);
            temps.push(it.temperature);
            top_ps.push(it.top_p);
            rngs.push(it.rng_state);
        }

        let all_greedy = temps.iter().all(|&t| t <= 1e-4);

        // Populate Engram across all TP ranks once for the entire packed batch.
        let mut gpu_engram_bank: Option<usize> = None;
        let pregathered: Option<Arc<[Vec<u16>; 2]>> =
            if let (Some(ptrs), Some(hasher)) = (self.engram_table_ptrs, self.engram_hasher.as_deref()) {
                if self.engram_gpu_active && self.engram_gpu_coordinator.is_some() {
                    let bank_idx = {
                        let ps = self
                            .prefill_scratch
                            .as_mut()
                            .expect("prefill_scratch checked Some");
                        ps.prefetched_engram = None;
                        ps.input_bank_idx
                    };
                    let coord = self
                        .engram_gpu_coordinator
                        .as_mut()
                        .expect("checked Some above");
                    coord.sync_prefill_bank_all_ranks(bank_idx)?;
                    for eng_idx in 0..2 {
                        let (w_addr, w_len, s_addr, s_len) = ptrs[eng_idx];
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "forming immutable weight and scale byte views over the store-owned mmap for one layer"
                        )]
                        // SAFETY: `self.store` owns the immutable mmap backing these views.
                        let (w_bytes, s_bytes) = unsafe {
                            (
                                std::slice::from_raw_parts(addr_ptr::<u8>(w_addr), w_len),
                                std::slice::from_raw_parts(addr_ptr::<u8>(s_addr), s_len),
                            )
                        };
                        let w_pread = self.engram_table_fds.map(|f| f[eng_idx]);
                        coord.populate_prefill_layer(
                            bank_idx,
                            eng_idx,
                            &flat_tokens,
                            &flat_hists,
                            hasher,
                            w_bytes,
                            s_bytes,
                            w_pread,
                            super::engram_gpu::EngramStreamKind::HighPriority,
                        )?;
                    }
                    gpu_engram_bank = Some(bank_idx);
                    None
                } else {
                    let elems = total_k * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM;
                    let mut v0 = vec![0u16; elems];
                    let mut v1 = vec![0u16; elems];
                    for (eng_idx, dst_vec) in [(&mut v0), (&mut v1)].into_iter().enumerate() {
                        let (w_addr, w_len, s_addr, s_len) = ptrs[eng_idx];
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "forming immutable weight and scale byte views over the store-owned mmap for one layer"
                        )]
                        // SAFETY: `self.store` owns the immutable mmap backing these views.
                        let (w_bytes, s_bytes) = unsafe {
                            (
                                std::slice::from_raw_parts(addr_ptr::<u8>(w_addr), w_len),
                                std::slice::from_raw_parts(addr_ptr::<u8>(s_addr), s_len),
                            )
                        };
                        // SAFETY: `u16` and `bf16` share identical size and alignment.
                        let out_bf16: &mut [bf16] = unsafe {
                            std::slice::from_raw_parts_mut(dst_vec.as_mut_ptr().cast::<bf16>(), elems)
                        };
                        hasher.hash_and_gather_dequant_bf16(
                            eng_idx,
                            &flat_tokens,
                            &flat_hists,
                            w_bytes,
                            s_bytes,
                            out_bf16,
                        )?;
                    }
                    Some(Arc::new([v0, v1]))
                }
            } else {
                None
            };

        let t_after_eng = if prof { Some(Instant::now()) } else { None };
        if let Some(ref followers) = self.tp_followers {
            followers.send_all(|| tp4::TpCmd::ForwardRealPrefillPackedBatch {
                flat_tokens: flat_tokens.clone(),
                flat_pos_ids: flat_pos_ids.clone(),
                flat_seq_slots: flat_seq_slots.clone(),
                last_tok_idxs: last_tok_idxs.clone(),
                all_greedy,
                pregathered_engram: pregathered.clone(),
                gpu_engram_bank,
            })?;
        }
        let mut p2p_guard = tp4::P2pCollectiveGuard::for_followers(
            "ForwardRealPrefillPackedBatch",
            self.tp_followers.as_ref(),
        );
        let res = self.forward_real_prefill_packed_batch_impl(
            &flat_tokens,
            &flat_pos_ids,
            &flat_seq_slots,
            &last_tok_idxs,
            all_greedy,
            pregathered.as_deref(),
            gpu_engram_bank,
        );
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

        // Sample or read greedy argmax outputs for all `n_seqs` sequences on rank 0.
        let mut pred_toks = vec![0u32; n_seqs];
        if self.head_weight.is_some() && self.tp.rank == 0 {
            if all_greedy {
                pred_toks.copy_from_slice(&self.scratch.out_ids.as_slice()[..n_seqs]);
                self.validate_output_tokens("forward_real_prefill_packed_batch", &pred_toks)?;
            } else {
                self.sample_logits_on_gpu(n_seqs, &temps, &top_ps, &mut rngs, &mut pred_toks)?;
                self.validate_output_tokens("forward_real_prefill_packed_batch_sample", &pred_toks)?;
            }
        }
        if self.tp.rank == 0 && self.dspark.is_some() {
            for it in items {
                let slot_u = idx_usize(it.seq_slot);
                self.mark_slot_mtp_seeded(slot_u, it.start_pos, it.start_pos + it.tokens.len());
            }
        }

        if let (Some(t0), Some(te)) = (t_pf0, t_after_eng) {
            tracing::info!(
                n_seqs,
                total_k,
                engram_ms = format_args!("{:.2}", te.duration_since(t0).as_secs_f64() * 1000.0),
                gpu_ms = format_args!("{:.2}", te.elapsed().as_secs_f64() * 1000.0),
                total_ms = format_args!("{:.2}", t0.elapsed().as_secs_f64() * 1000.0),
                "PROFILE_PREFILL_PACKED_BATCH"
            );
        }

        let mut out = Vec::with_capacity(n_seqs);
        for i in 0..n_seqs {
            out.push((pred_toks[i], end_hists[i], rngs[i]));
        }
        Ok(out)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "packed multi-sequence prefill implementation threads flat token/pos/slot arrays and pregathered Engram"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "linear 40-layer packed prefill sequence matching forward_real_prefill_large_impl"
    )]
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "single greedy-mode toggle matching forward_real_prefill_large_impl"
    )]
    pub(super) fn forward_real_prefill_packed_batch_impl(
        &mut self,
        flat_tokens: &[u32],
        flat_pos_ids: &[i32],
        flat_seq_slots: &[i32],
        last_tok_idxs: &[usize],
        all_greedy: bool,
        pregathered_engram: Option<&[Vec<u16>; 2]>,
        gpu_engram_bank: Option<usize>,
    ) -> Result<()> {
        self.clear_one_shot_step_flags();
        let k = flat_tokens.len();
        let n_seqs = last_tok_idxs.len();
        if !self.pending_swaps.is_empty() {
            self.commit_completed_hot_swaps()?;
        }
        let flight = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::PrefillLarge, k);
        flight.set_subop(FlightSubop::GpuExec);

        let in_bank_idx = {
            let prefill = self
                .prefill_scratch
                .as_mut()
                .expect("prefill_scratch checked Some");
            prefill.prefetched_engram = None;
            let idx = if let Some(forced) = gpu_engram_bank {
                prefill.input_bank_idx = forced ^ 1;
                forced
            } else {
                let i = prefill.input_bank_idx;
                prefill.input_bank_idx = i ^ 1;
                i
            };
            let bank = &mut prefill.input_banks[idx];
            if bank.in_flight {
                bank.done_ev.sync()?;
                bank.in_flight = false;
                bank.in_flight_images.clear();
            }
            bank.in_flight_images.clear();
            bank.d_token_ids.as_mut_slice()[..k].copy_from_slice(flat_tokens);
            bank.d_pos_ids.as_mut_slice()[..k].copy_from_slice(flat_pos_ids);
            bank.d_seq_slots.as_mut_slice()[..k].copy_from_slice(flat_seq_slots);
            if let Some(eng) = pregathered_engram
                && let Some(ref mut uva) = bank.engram_emb_uva
            {
                let elems = k * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM;
                uva[0].as_mut_slice()[..elems].copy_from_slice(&eng[0][..elems]);
                uva[1].as_mut_slice()[..elems].copy_from_slice(&eng[1][..elems]);
            }
            idx
        };
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        let prefill = self
            .prefill_scratch
            .as_ref()
            .expect("prefill_scratch checked Some");
        let in_bank = &prefill.input_banks[in_bank_idx];
        let s = self.stream.raw();
        let n_layers = self.layers.len();
        let strip_m = prefill.strip_m;
        let d_u = ds41::HIDDEN_SIZE;
        let hc_u = ds41::HC_MULT;
        let d = count_i32(d_u);
        let hc = count_i32(hc_u);
        let m = count_i32(k);
        let qr_kv_stride = count_i32(ds41::Q_LORA_RANK + ds41::HEAD_DIM);
        let h_a = prefill.h_hc.as_ptr().cast_mut();
        let h_b = prefill.h_hc_alt.as_ptr().cast_mut();
        let pm_a = prefill.pre_mix.as_ptr().cast_mut();
        let pm_b = prefill.next_pre_mix.as_ptr().cast_mut();
        let max_b = self.scratch.max_batch;
        let win_ring_elems = WINDOW_RING_CAP * ds41::HEAD_DIM;
        let topk_row = ds41::SLIDING_WINDOW + ds41::INDEX_TOPK;
        let idx_q_row = ds41::INDEX_N_HEADS * ds41::INDEX_HEAD_DIM;
        let eng_row = ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM;
        let local_heads = ds41::NUM_ATTENTION_HEADS / self.tp.world_size;
        let local_o_groups = ds41::O_GROUPS / self.tp.world_size;
        let need_dspark_seed = self.dspark.is_some();

        for lid in 0..n_layers {
            flight.set_layer(Some(byte_u8(lid)));
            let layer = &self.layers[lid];
            let is_last = lid + 1 == n_layers;
            let rope_ptr = if layer.compress_ratio == 0 {
                self.rope_cos_sin_sw.as_ptr()
            } else {
                self.rope_cos_sin.as_ptr()
            };

            if lid == 0 {
                in_bank.stage_meta_to_dev(k, &self.stream)?;
                check_cuda(
                    // SAFETY: live device buffers sized for `k <= max_m`.
                    unsafe {
                        ffi::ds_cuda_memcpy_d2d(
                            pm_a.cast(),
                            prefill.d_init_pre.as_ptr().cast(),
                            k * hc_u * 4,
                            s,
                        )
                    },
                    "packed_prefill_init_pre_mix",
                )?;
                if let Some(ref embed) = self.embed_weight {
                    check_cuda(
                        // SAFETY: live device buffers sized for `k <= max_m`.
                        unsafe {
                            ffi::ds_embed_expand_hc_bf16(
                                in_bank.d_token_ids_dev.as_ptr(),
                                embed.as_ptr(),
                                h_a,
                                m,
                                d,
                                hc,
                                s,
                            )
                        },
                        "packed_prefill_embed_expand_hc",
                    )?;
                }
            }

            if let Some(ref eng) = layer.engram {
                let mut so = 0usize;
                while so < k {
                    let sub_m = (k - so).min(strip_m);
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "strip offset arithmetic and GEMM launch are one stream step"
                        )]
                        // SAFETY: live device buffers sized for `k <= max_m`.
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16(
                                in_bank
                                    .engram_emb_ptr(eng.layer_hash_idx, self.engram_gpu_active)
                                    .add(so * eng_row),
                                eng.wkv.weight.as_ptr(),
                                eng.wkv.scale_swizzled.as_ptr(),
                                prefill.q_or_shared.as_ptr().cast_mut(),
                                count_i32(sub_m),
                                count_i32(eng.wkv.n),
                                count_i32(eng.wkv.k),
                                s,
                            )
                        },
                        "packed_prefill_engram_wkv",
                    )?;
                    if self.engram_wkv_sharded {
                        check_cuda(
                            #[expect(
                                clippy::multiple_unsafe_ops_per_block,
                                reason = "strip offset arithmetic and P2P gate launch are one stream step"
                            )]
                            // SAFETY: live device buffers sized for `k <= max_m`, with `engram.wkv` sharded across TP=4.
                            unsafe {
                                ffi::ds_p2p_engram_gate_sharded_bf16(
                                    count_i32(self.tp.rank),
                                    h_a.add(so * hc_u * d_u),
                                    prefill.q_or_shared.as_ptr(),
                                    eng.q_weight.as_ptr(),
                                    eng.k_weight.as_ptr(),
                                    in_bank.d_token_ids_dev.as_ptr().add(so),
                                    ds41::IMAGE_TOKEN_ID,
                                    count_i32(sub_m),
                                    d,
                                    hc,
                                    ds41::RMS_NORM_EPS,
                                    s,
                                )
                            },
                            "packed_prefill_engram_gate_sharded",
                        )?;
                    } else {
                        check_cuda(
                            #[expect(
                                clippy::multiple_unsafe_ops_per_block,
                                reason = "strip offset arithmetic and kernel launch are one stream step"
                            )]
                            // SAFETY: live device buffers sized for `k <= max_m`.
                            unsafe {
                                ffi::ds_engram_gate_masked_bf16(
                                    h_a.add(so * hc_u * d_u),
                                    prefill.q_or_shared.as_ptr(),
                                    eng.q_weight.as_ptr(),
                                    eng.k_weight.as_ptr(),
                                    in_bank.d_token_ids_dev.as_ptr().add(so),
                                    ds41::IMAGE_TOKEN_ID,
                                    count_i32(sub_m),
                                    d,
                                    hc,
                                    ds41::RMS_NORM_EPS,
                                    s,
                                )
                            },
                            "packed_prefill_engram_gate",
                        )?;
                    }
                    so += sub_m;
                }
                if eng.layer_hash_idx == 1 {
                    in_bank.engram_done_ev.record(&self.stream)?;
                }
            }

            if need_dspark_seed && (37..=39).contains(&lid) {
                debug_assert!(layer.indexer.is_none(), "L37..L39 must not read cand_blocks");
                check_cuda(
                    // SAFETY: `dspark_main_hidden_ptr()` aliases `cand_blocks` and holds `total_k <= dspark_cap`.
                    unsafe {
                        ffi::ds_extract_hc_mean_bf16(
                            h_a,
                            prefill.dspark_main_hidden_ptr(),
                            count_i32(lid - 37),
                            3,
                            m,
                            d,
                            hc,
                            s,
                        )
                    },
                    "packed_prefill_dspark_extract_hc_mean",
                )?;
            }

            // Directly address per-slot 256-slot `window_kv[lid]` (zero wraparound because each seq has len <= 128!).
            // SAFETY: `lid * max_b * win_ring_elems` is the exact start of layer `lid`'s slot ring slab.
            let win_layer_ptr = unsafe {
                self.scratch
                    .window_kv
                    .as_ptr()
                    .cast_mut()
                    .add(lid * max_b * win_ring_elems)
            };
            let (comp_bf16_ptr, comp_fp4_ptr, comp_sf_ptr, max_comp, topk) =
                if let Some(src) = layer.kv_src_idx {
                    let clen = self.scratch.compress_max_lens[src];
                    let topk_val = count_i32(ds41::SLIDING_WINDOW + ds41::INDEX_TOPK);
                    match self.scratch.kv_dtype {
                        KvDtype::Bf16 => (
                            self.scratch.compress_kv[src].as_ptr(),
                            std::ptr::null(),
                            std::ptr::null(),
                            count_i32(clen),
                            topk_val,
                        ),
                        KvDtype::Fp4 => (
                            std::ptr::null(),
                            self.scratch.compress_kv_fp4[src].as_ptr(),
                            self.scratch.compress_kv_sf[src].as_ptr(),
                            count_i32(clen),
                            topk_val,
                        ),
                    }
                } else {
                    (
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                        0,
                        count_i32(ds41::SLIDING_WINDOW),
                    )
                };

            let mut so = 0usize;
            while so < k {
                let sub_m = (k - so).min(strip_m);
                let sm = count_i32(sub_m);
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "grouped strip pointer offsets share the same so < k bounds invariant"
                )]
                // SAFETY: strip slices stay strictly within `[0..k)`.
                let (h_a_s, h_b_strip, h_norm_s, pm_a_s, pm_b_strip, post_s, comb_s, pos_strip, slot_s, topk_s, cand_s) = unsafe {
                    (
                        h_a.add(so * hc_u * d_u),
                        h_b.add(so * hc_u * d_u),
                        prefill.h_norm.as_ptr().cast_mut().add(so * d_u),
                        pm_a.add(so * hc_u),
                        pm_b.add(so * hc_u),
                        prefill.post_mix.as_ptr().cast_mut().add(so * hc_u),
                        prefill.comb_mix.as_ptr().cast_mut().add(so * hc_u * hc_u),
                        in_bank.d_pos_ids_dev.as_ptr().add(so),
                        in_bank.d_seq_slots_dev.as_ptr().add(so),
                        prefill.d_active_topk_idxs.as_ptr().cast_mut().add(so * topk_row),
                        prefill.cand_blocks.as_ptr().cast_mut().add(so * ds41::CANDIDATE_TOPK_BLOCKS),
                    )
                };
                let sub_out_s = prefill.sub_out.as_ptr().cast_mut();

                check_cuda(
                    // SAFETY: live buffers sized for `sub_m <= strip_m`.
                    unsafe {
                        ffi::ds_hc_pre_rmsnorm_mxfp8_bf16(
                            h_a_s,
                            pm_a_s,
                            layer.attn_norm.as_ptr(),
                            h_norm_s,
                            sm,
                            d,
                            hc,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "packed_prefill_hc_pre_attn_norm",
                )?;
                check_cuda(
                    // SAFETY: live buffers sized for `sub_m <= strip_m`.
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                            layer.wq_a_kv.weight.as_ptr(),
                            layer.wq_a_kv.scale_swizzled.as_ptr(),
                            prefill.qr.as_ptr().cast_mut(),
                            sm,
                            count_i32(layer.wq_a_kv.n),
                            count_i32(layer.wq_a_kv.k),
                            s,
                        )
                    },
                    "packed_prefill_wq_a_kv",
                )?;
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "pointer offset and kernel launch are one stream step"
                    )]
                    // SAFETY: scatters directly into per-slot `window_kv[lid]` with `WINDOW_RING_CAP=256`.
                    unsafe {
                        ffi::ds_kv_norm_rope_scatter_strided_bf16(
                            prefill.qr.as_ptr().add(ds41::Q_LORA_RANK),
                            qr_kv_stride,
                            layer.kv_norm.as_ptr(),
                            rope_ptr,
                            pos_strip,
                            slot_s,
                            win_layer_ptr,
                            count_i32(WINDOW_RING_CAP),
                            sm,
                            count_i32(ds41::HEAD_DIM),
                            count_i32(ds41::QK_ROPE_HEAD_DIM),
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "packed_prefill_kv_scatter",
                )?;
                if let Some(ref idx) = layer.indexer {
                    if let Some(ref comp) = layer.compressor {
                        check_cuda(
                            // SAFETY: live buffers sized for `sub_m <= strip_m`.
                            unsafe {
                                ffi::ds_cublaslt_bf16_gemm_f32(
                                    h_norm_s,
                                    comp.wkv.as_ptr(),
                                    prefill.comp_kv_f32.as_ptr().cast_mut(),
                                    sm,
                                    count_i32(ds41::HEAD_DIM),
                                    d,
                                    s,
                                )
                            },
                            "packed_prefill_comp_wkv",
                        )?;
                        let (sc_ptr, kv_st_ptr, sc_st_ptr) = if let Some(ref wg) = comp.wgate {
                            check_cuda(
                                // SAFETY: live buffers sized for `sub_m <= strip_m`.
                                unsafe {
                                    ffi::ds_cublaslt_bf16_gemm_f32(
                                        h_norm_s,
                                        wg.as_ptr(),
                                        prefill.comp_sc_f32.as_ptr().cast_mut(),
                                        sm,
                                        count_i32(ds41::HEAD_DIM),
                                        d,
                                        s,
                                    )
                                },
                                "packed_prefill_comp_wgate",
                            )?;
                            (
                                prefill.comp_sc_f32.as_ptr(),
                                self.scratch.comp_kv_state[comp.kv_src_idx].as_ptr().cast_mut(),
                                self.scratch.comp_sc_state[comp.kv_src_idx].as_ptr().cast_mut(),
                            )
                        } else {
                            (std::ptr::null(), std::ptr::null_mut(), std::ptr::null_mut())
                        };
                        check_cuda(
                            // SAFETY: `compressor_pool_norm_bf16` checks `seq_slots[tok±1] == seq_slot && pos±1`.
                            unsafe {
                                ffi::ds_compressor_pool_norm_bf16(
                                    prefill.comp_kv_f32.as_ptr(),
                                    sc_ptr,
                                    comp.norm.as_ptr(),
                                    kv_st_ptr,
                                    sc_st_ptr,
                                    pos_strip,
                                    slot_s,
                                    prefill.comp_latent.as_ptr().cast_mut(),
                                    sm,
                                    count_i32(ds41::HEAD_DIM),
                                    count_i32(comp.ratio),
                                    ds41::RMS_NORM_EPS,
                                    s,
                                )
                            },
                            "packed_prefill_compressor_pool_norm",
                        )?;
                        let wk = idx.wk.as_ref().expect("kv source indexer owns wk");
                        let kn = idx.k_norm.as_ref().expect("kv source indexer owns k_norm");
                        check_cuda(
                            // SAFETY: live buffers sized for `sub_m <= strip_m`.
                            unsafe {
                                ffi::ds_cublaslt_bf16_gemm_f32(
                                    prefill.comp_latent.as_ptr(),
                                    wk.as_ptr(),
                                    prefill.idx_k_raw_f32.as_ptr().cast_mut(),
                                    sm,
                                    count_i32(ds41::INDEX_HEAD_DIM),
                                    count_i32(ds41::HEAD_DIM),
                                    s,
                                )
                            },
                            "packed_prefill_indexer_wk",
                        )?;
                        check_cuda(
                            match self.scratch.kv_dtype {
                                KvDtype::Bf16 => {
                                    // SAFETY: appends per-token `(slot_s, pos_strip)` into `index_k`/`compress_kv`.
                                    unsafe {
                                        ffi::ds_indexer_append_k_and_rope_latent_bf16(
                                            prefill.idx_k_raw_f32.as_ptr(),
                                            kn.as_ptr(),
                                            prefill.comp_latent.as_ptr(),
                                            rope_ptr,
                                            pos_strip,
                                            slot_s,
                                            self.scratch.index_k[comp.kv_src_idx]
                                                .as_ptr()
                                                .cast_mut(),
                                            self.scratch.compress_kv[comp.kv_src_idx]
                                                .as_ptr()
                                                .cast_mut(),
                                            count_i32(
                                                self.scratch.compress_max_lens[comp.kv_src_idx],
                                            ),
                                            sm,
                                            count_i32(comp.ratio),
                                            count_i32(ds41::HEAD_DIM),
                                            count_i32(ds41::INDEX_HEAD_DIM),
                                            count_i32(ds41::QK_ROPE_HEAD_DIM),
                                            ds41::RMS_NORM_EPS,
                                            s,
                                        )
                                    }
                                }
                                KvDtype::Fp4 => {
                                    // SAFETY: appends per-token `(slot_s, pos_strip)` into FP4/SF `index_k`/`compress_kv`.
                                    unsafe {
                                        ffi::ds_indexer_append_k_and_rope_latent_fp4(
                                            prefill.idx_k_raw_f32.as_ptr(),
                                            kn.as_ptr(),
                                            prefill.comp_latent.as_ptr(),
                                            rope_ptr,
                                            pos_strip,
                                            slot_s,
                                            self.scratch.index_k_fp4[comp.kv_src_idx]
                                                .as_ptr()
                                                .cast_mut(),
                                            self.scratch.index_k_sf[comp.kv_src_idx]
                                                .as_ptr()
                                                .cast_mut(),
                                            self.scratch.compress_kv_fp4[comp.kv_src_idx]
                                                .as_ptr()
                                                .cast_mut(),
                                            self.scratch.compress_kv_sf[comp.kv_src_idx]
                                                .as_ptr()
                                                .cast_mut(),
                                            sm,
                                            count_i32(
                                                self.scratch.compress_max_lens[comp.kv_src_idx],
                                            ),
                                            count_i32(comp.ratio),
                                            count_i32(ds41::HEAD_DIM),
                                            count_i32(ds41::INDEX_HEAD_DIM),
                                            count_i32(ds41::QK_ROPE_HEAD_DIM),
                                            ds41::RMS_NORM_EPS,
                                            s,
                                        )
                                    }
                                }
                            },
                            "packed_prefill_indexer_append_k",
                        )?;
                    }
                    check_cuda(
                        // SAFETY: live buffers sized for `sub_m <= strip_m`.
                        unsafe {
                            ffi::ds_cublaslt_bf16_gemm_f32(
                                h_norm_s,
                                idx.weights_proj.as_ptr(),
                                prefill.idx_w_f32.as_ptr().cast_mut(),
                                sm,
                                count_i32(ds41::INDEX_N_HEADS),
                                d,
                                s,
                            )
                        },
                        "packed_prefill_indexer_weights_proj",
                    )?;
                    check_cuda(
                        // SAFETY: live buffers sized for `sub_m <= strip_m`.
                        unsafe {
                            ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                                prefill.qr.as_ptr(),
                                qr_kv_stride,
                                layer.q_norm.as_ptr(),
                                layer.wq_b.weight.as_ptr(),
                                layer.wq_b.scale_swizzled.as_ptr(),
                                prefill.q_or_shared.as_ptr().cast_mut(),
                                sm,
                                count_i32(layer.wq_b.n),
                                count_i32(layer.wq_b.k),
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "packed_prefill_q_norm_wq_b_idx",
                    )?;
                    check_cuda(
                        // SAFETY: live buffers sized for `sub_m <= strip_m`.
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                                idx.wq_b.weight.as_ptr(),
                                idx.wq_b.scale_swizzled.as_ptr(),
                                prefill.idx_q_bf16.as_ptr().cast_mut(),
                                sm,
                                count_i32(idx.wq_b.n),
                                count_i32(idx.wq_b.k),
                                s,
                            )
                        },
                        "packed_prefill_indexer_wq_b",
                    )?;
                    check_cuda(
                        // SAFETY: live buffers sized for `sub_m <= strip_m`.
                        unsafe {
                            ffi::ds_rope_bf16(
                                prefill.idx_q_bf16.as_ptr().cast_mut(),
                                rope_ptr,
                                pos_strip,
                                sm,
                                count_i32(ds41::INDEX_N_HEADS),
                                count_i32(ds41::INDEX_HEAD_DIM),
                                count_i32(ds41::QK_ROPE_HEAD_DIM),
                                0,
                                s,
                            )
                        },
                        "packed_prefill_indexer_rope_q",
                    )?;
                    let cand_mode = match lid {
                        ds41::CANDIDATE_SOURCE_LAYER_ID => 1,
                        layer_id if layer_id > ds41::CANDIDATE_SOURCE_LAYER_ID => 2,
                        _ => 0,
                    };
                    let max_cand_blocks = self
                        .scratch
                        .max_seq_len
                        .div_ceil(ds41::CANDIDATE_BLOCK_SIZE);
                    let max_pos_in_strip = flat_pos_ids[so..so + sub_m]
                        .iter()
                        .copied()
                        .max()
                        .unwrap_or(0)
                        .max(0);
                    let (score_stride, cand_block_stride, idx_batch) =
                        prefill_indexer_compact_plan(
                            idx_usize(max_pos_in_strip),
                            sub_m,
                            idx.ratio,
                            self.scratch.compress_max_lens[idx.kv_src_idx],
                            cand_mode,
                            self.scratch.idx_score_scratch.len(),
                            self.scratch.cand_block_scores.len(),
                        );
                    let mut off = 0usize;
                    while off < sub_m {
                        let sub = (sub_m - off).min(idx_batch);
                        check_cuda(
                            match self.scratch.kv_dtype {
                                KvDtype::Bf16 => {
                                    #[expect(
                                        clippy::multiple_unsafe_ops_per_block,
                                        reason = "sub-batch offset arithmetic and indexer launch are one stream step"
                                    )]
                                    // SAFETY: live buffers sized for `sub <= idx_batch`, ring_cap = WINDOW_RING_CAP.
                                    unsafe {
                                        ffi::ds_indexer_score_topk_candidates_ring_strided_bf16(
                                            prefill.idx_q_bf16.as_ptr().add(off * idx_q_row),
                                            prefill
                                                .idx_w_f32
                                                .as_ptr()
                                                .add(off * ds41::INDEX_N_HEADS),
                                            self.scratch.index_k[idx.kv_src_idx].as_ptr(),
                                            pos_strip.add(off),
                                            slot_s.add(off),
                                            self.scratch.idx_score_scratch.as_ptr().cast_mut(),
                                            self.scratch.cand_block_scores.as_ptr().cast_mut(),
                                            cand_s.add(off * ds41::CANDIDATE_TOPK_BLOCKS),
                                            topk_s.add(off * topk_row),
                                            count_i32(sub),
                                            count_i32(ds41::SLIDING_WINDOW),
                                            count_i32(WINDOW_RING_CAP),
                                            count_i32(ds41::INDEX_TOPK),
                                            count_i32(idx.ratio),
                                            count_i32(
                                                self.scratch.compress_max_lens[idx.kv_src_idx],
                                            ),
                                            count_i32(score_stride),
                                            count_i32(max_cand_blocks),
                                            count_i32(cand_block_stride),
                                            count_i32(ds41::CANDIDATE_TOPK_BLOCKS),
                                            count_i32(ds41::CANDIDATE_BLOCK_SIZE),
                                            cand_mode,
                                            count_i32(ds41::INDEX_N_HEADS),
                                            count_i32(ds41::INDEX_HEAD_DIM),
                                            s,
                                        )
                                    }
                                }
                                KvDtype::Fp4 => {
                                    #[expect(
                                        clippy::multiple_unsafe_ops_per_block,
                                        reason = "sub-batch offset arithmetic and MXFP4 indexer launch are one stream step"
                                    )]
                                    // SAFETY: live buffers & MXFP4 index_k slabs sized for `sub <= idx_batch`, ring_cap = WINDOW_RING_CAP.
                                    unsafe {
                                        ffi::ds_indexer_score_topk_candidates_ring_strided_mxfp4(
                                            prefill.idx_q_bf16.as_ptr().add(off * idx_q_row),
                                            prefill
                                                .idx_w_f32
                                                .as_ptr()
                                                .add(off * ds41::INDEX_N_HEADS),
                                            self.scratch.index_k_fp4[idx.kv_src_idx].as_ptr(),
                                            self.scratch.index_k_sf[idx.kv_src_idx].as_ptr(),
                                            pos_strip.add(off),
                                            slot_s.add(off),
                                            self.scratch.idx_score_scratch.as_ptr().cast_mut(),
                                            self.scratch.cand_block_scores.as_ptr().cast_mut(),
                                            cand_s.add(off * ds41::CANDIDATE_TOPK_BLOCKS),
                                            topk_s.add(off * topk_row),
                                            count_i32(sub),
                                            count_i32(ds41::SLIDING_WINDOW),
                                            count_i32(WINDOW_RING_CAP),
                                            count_i32(ds41::INDEX_TOPK),
                                            count_i32(idx.ratio),
                                            count_i32(
                                                self.scratch.compress_max_lens[idx.kv_src_idx],
                                            ),
                                            count_i32(score_stride),
                                            count_i32(max_cand_blocks),
                                            count_i32(cand_block_stride),
                                            count_i32(ds41::CANDIDATE_TOPK_BLOCKS),
                                            count_i32(ds41::CANDIDATE_BLOCK_SIZE),
                                            cand_mode,
                                            count_i32(ds41::INDEX_N_HEADS),
                                            count_i32(ds41::INDEX_HEAD_DIM),
                                            s,
                                        )
                                    }
                                }
                            },
                            "packed_prefill_indexer_score_topk",
                        )?;
                        off += sub;
                    }
                } else {
                    check_cuda(
                        // SAFETY: live buffers sized for `sub_m <= strip_m`.
                        unsafe {
                            ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                                prefill.qr.as_ptr(),
                                qr_kv_stride,
                                layer.q_norm.as_ptr(),
                                layer.wq_b.weight.as_ptr(),
                                layer.wq_b.scale_swizzled.as_ptr(),
                                prefill.q_or_shared.as_ptr().cast_mut(),
                                sm,
                                count_i32(layer.wq_b.n),
                                count_i32(layer.wq_b.k),
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "packed_prefill_q_norm_wq_b",
                    )?;
                    if layer.compress_ratio == 0 {
                        check_cuda(
                            // SAFETY: per-token `pos_strip` mapped into `WINDOW_RING_CAP = 256`.
                            unsafe {
                                ffi::ds_build_window_topk_idxs_ring(
                                    pos_strip,
                                    topk_s,
                                    sm,
                                    count_i32(ds41::SLIDING_WINDOW),
                                    count_i32(WINDOW_RING_CAP),
                                    s,
                                )
                            },
                            "packed_prefill_build_window_topk",
                        )?;
                    }
                }

                check_cuda(
                    match self.scratch.kv_dtype {
                        KvDtype::Bf16 => {
                            // SAFETY: multi-sequence `slot_s` + `pos_strip` over per-slot `win_layer_ptr` & `comp_bf16_ptr`.
                            unsafe {
                                ffi::ds_sparse_mla_attn_rope_dual_mxfp8(
                                    prefill.q_or_shared.as_ptr(),
                                    win_layer_ptr,
                                    comp_bf16_ptr,
                                    slot_s,
                                    layer.attn_sink.as_ptr(),
                                    topk_s,
                                    rope_ptr,
                                    pos_strip,
                                    sm,
                                    count_i32(local_heads),
                                    count_i32(ds41::HEAD_DIM),
                                    count_i32(ds41::QK_ROPE_HEAD_DIM),
                                    count_i32(local_o_groups),
                                    count_i32(WINDOW_RING_CAP),
                                    max_comp,
                                    topk,
                                    size_f32(ds41::HEAD_DIM).sqrt().recip(),
                                    s,
                                )
                            }
                        }
                        KvDtype::Fp4 => {
                            // SAFETY: multi-sequence `slot_s` + `pos_strip` over per-slot `win_layer_ptr` & NVFP4 `comp_{fp4,sf}_ptr`.
                            unsafe {
                                ffi::ds_sparse_mla_attn_rope_dual_nvfp4_mxfp8(
                                    prefill.q_or_shared.as_ptr(),
                                    win_layer_ptr,
                                    comp_fp4_ptr,
                                    comp_sf_ptr,
                                    slot_s,
                                    layer.attn_sink.as_ptr(),
                                    topk_s,
                                    rope_ptr,
                                    pos_strip,
                                    sm,
                                    count_i32(local_heads),
                                    count_i32(ds41::HEAD_DIM),
                                    count_i32(ds41::QK_ROPE_HEAD_DIM),
                                    count_i32(local_o_groups),
                                    count_i32(WINDOW_RING_CAP),
                                    max_comp,
                                    topk,
                                    size_f32(ds41::HEAD_DIM).sqrt().recip(),
                                    s,
                                )
                            }
                        }
                    },
                    "packed_prefill_sparse_mla",
                )?;
                check_cuda(
                    // SAFETY: live buffers sized for `sub_m <= strip_m`.
                    unsafe {
                        ffi::ds_cublaslt_grouped_wo_a_mxfp8_prequant(
                            layer.wo_a.weight.as_ptr(),
                            layer.wo_a.scale_swizzled.as_ptr(),
                            prefill.o_lora.as_ptr().cast_mut(),
                            sm,
                            count_i32(local_o_groups),
                            count_i32(ds41::O_LORA_RANK),
                            count_i32(local_heads * ds41::HEAD_DIM / local_o_groups),
                            s,
                        )
                    },
                    "packed_prefill_grouped_wo_a",
                )?;
                check_cuda(
                    // SAFETY: live buffers sized for `sub_m <= strip_m`.
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16(
                            prefill.o_lora.as_ptr(),
                            layer.wo_b.weight.as_ptr(),
                            layer.wo_b.scale_swizzled.as_ptr(),
                            sub_out_s,
                            sm,
                            count_i32(layer.wo_b.n),
                            count_i32(layer.wo_b.k),
                            s,
                        )
                    },
                    "packed_prefill_wo_b",
                )?;
                if self.tp.world_size > 1 {
                    check_cuda(
                        // SAFETY: `[sub_m, HIDDEN_SIZE]` BF16 attention AllReduce.
                        unsafe {
                            ffi::ds_p2p_allreduce_bf16(
                                count_i32(self.tp.rank),
                                sub_out_s,
                                std::ptr::null(),
                                sub_out_s,
                                sm * d,
                                s,
                            )
                        },
                        "packed_prefill_tp_ar_attn",
                    )?;
                }
                check_cuda(
                    // SAFETY: live buffers sized for `sub_m <= strip_m`.
                    unsafe {
                        ffi::ds_hc_mixes_sinkhorn_bf16(
                            h_a_s,
                            layer.hc_attn_fn.as_ptr(),
                            layer.hc_attn_scale.as_ptr(),
                            layer.hc_attn_base.as_ptr(),
                            pm_b_strip,
                            post_s,
                            comb_s,
                            sm,
                            d,
                            hc,
                            count_i32(ds41::HC_SINKHORN_ITERS),
                            ds41::RMS_NORM_EPS,
                            ds41::HC_EPS,
                            s,
                        )
                    },
                    "packed_prefill_hc_attn_mixes",
                )?;
                check_cuda(
                    // SAFETY: live buffers sized for `sub_m <= strip_m`.
                    unsafe {
                        ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                            sub_out_s,
                            std::ptr::null_mut(),
                            h_a_s,
                            post_s,
                            comb_s,
                            h_b_strip,
                            pm_b_strip,
                            layer.ffn_norm.as_ptr(),
                            h_norm_s,
                            sm,
                            0,
                            0,
                            4,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "packed_prefill_hc_post_attn_pre_ffn",
                )?;
                check_cuda(
                    // SAFETY: live buffers sized for `sub_m <= strip_m`.
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                            layer.shared_w13.weight.as_ptr(),
                            layer.shared_w13.scale_swizzled.as_ptr(),
                            prefill.ffn_gate.as_ptr().cast_mut(),
                            sm,
                            count_i32(layer.shared_w13.n),
                            count_i32(layer.shared_w13.k),
                            s,
                        )
                    },
                    "packed_prefill_shared_w13",
                )?;
                check_cuda(
                    // SAFETY: live buffers sized for `sub_m <= strip_m`.
                    unsafe {
                        ffi::ds_swiglu_stacked_mxfp8_aux(
                            prefill.ffn_gate.as_ptr(),
                            sm,
                            count_i32(layer.shared_w2.k),
                            ds41::SWIGLU_LIMIT,
                            s,
                        )
                    },
                    "packed_prefill_shared_swiglu",
                )?;
                check_cuda(
                    // SAFETY: live buffers sized for `sub_m <= strip_m`.
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                            layer.shared_w2.weight.as_ptr(),
                            layer.shared_w2.scale_swizzled.as_ptr(),
                            sub_out_s,
                            sm,
                            count_i32(layer.shared_w2.n),
                            count_i32(layer.shared_w2.k),
                            s,
                        )
                    },
                    "packed_prefill_shared_w2",
                )?;
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "strip offset arithmetic and kernel launch are one stream step"
                    )]
                    // SAFETY: live buffers sized for `k <= max_m`.
                    unsafe {
                        ffi::ds_bf16_to_f32(
                            sub_out_s,
                            prefill.sub_out_f32.as_ptr().cast_mut().add(so * d_u),
                            sm * d,
                            s,
                        )
                    },
                    "packed_prefill_shared_to_f32",
                )?;
                check_cuda(
                    // SAFETY: live buffers sized for `sub_m <= strip_m`.
                    unsafe {
                        ffi::ds_hc_mixes_sinkhorn_bf16(
                            h_b_strip,
                            layer.hc_ffn_fn.as_ptr(),
                            layer.hc_ffn_scale.as_ptr(),
                            layer.hc_ffn_base.as_ptr(),
                            pm_a_s,
                            post_s,
                            comb_s,
                            sm,
                            d,
                            hc,
                            count_i32(ds41::HC_SINKHORN_ITERS),
                            ds41::RMS_NORM_EPS,
                            ds41::HC_EPS,
                            s,
                        )
                    },
                    "packed_prefill_hc_ffn_mixes",
                )?;
                so += sub_m;
            }

            // Full packed k-token routed MXFP4 MoE across all N sequences in ONE pass!
            let mut g_so = 0usize;
            while g_so < k {
                let sub_m = (k - g_so).min(strip_m);
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "strip offset arithmetic and GEMM launch are one stream step"
                    )]
                    // SAFETY: live buffers sized for `k <= max_m`.
                    unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            prefill.h_norm.as_ptr().add(g_so * d_u),
                            layer.gate_weight.as_ptr(),
                            prefill.gate_logits.as_ptr().cast_mut(),
                            count_i32(sub_m),
                            count_i32(ds41::N_ROUTED_EXPERTS),
                            d,
                            s,
                        )
                    },
                    "packed_prefill_moe_gate_proj",
                )?;
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "strip offset arithmetic and kernel launch are one stream step"
                    )]
                    // SAFETY: live buffers sized for `k <= max_m`.
                    unsafe {
                        ffi::ds_moe_gate_topk(
                            prefill.gate_logits.as_ptr(),
                            layer.gate_bias.as_ptr(),
                            prefill.moe_weights.as_ptr().cast_mut().add(g_so * ds41::NUM_EXPERTS_PER_TOK),
                            prefill.moe_indices.as_ptr().cast_mut().add(g_so * ds41::NUM_EXPERTS_PER_TOK),
                            count_i32(sub_m),
                            count_i32(ds41::N_ROUTED_EXPERTS),
                            count_i32(ds41::NUM_EXPERTS_PER_TOK),
                            ds41::ROUTED_SCALING_FACTOR,
                            s,
                        )
                    },
                    "packed_prefill_moe_gate_topk",
                )?;
                g_so += sub_m;
            }

            check_cuda(
                // SAFETY: HBM-only MoE forward accumulating directly onto `sub_out_f32`.
                unsafe {
                    ffi::ds_moe_prefill_mxfp4_prepare_and_hbm(
                        prefill.h_norm.as_ptr(),
                        layer.expert_ptr_table.as_ptr(),
                        layer.expert_hbm_mask.as_ptr(),
                        prefill.moe_indices.as_ptr(),
                        prefill.moe_weights.as_ptr(),
                        prefill.moe_a_f16_ptr(),
                        prefill.moe_act_f16_ptr(),
                        prefill.sub_out_f32.as_ptr().cast_mut(),
                        prefill.moe_group_ws.as_ptr().cast_mut(),
                        prefill.d_cold_meta_uva.as_ptr().cast_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        0,
                        m,
                        count_i32(ds41::NUM_EXPERTS_PER_TOK),
                        count_i32(layer.n_routed_experts),
                        d,
                        count_i32(self.moe_inter_local),
                        ds41::SWIGLU_LIMIT,
                        s,
                    )
                },
                "packed_prefill_moe_hbm",
            )?;

            if self.tp.world_size > 1 {
                let use_bf16_wire = prefill_ffn_ar_bf16();
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "two mutually exclusive FFI branches select exact FP32 or opt-in BF16 wire AllReduce"
                    )]
                    // SAFETY: exact FP32 FFN AllReduce (matches single-seq prefill contract).
                    unsafe {
                        if use_bf16_wire {
                            ffi::ds_p2p_allreduce_f32_via_bf16(
                                count_i32(self.tp.rank),
                                prefill.sub_out_f32.as_ptr(),
                                prefill.sub_out_f32.as_ptr().cast_mut(),
                                m * d,
                                s,
                            )
                        } else {
                            ffi::ds_p2p_allreduce_f32(
                                count_i32(self.tp.rank),
                                prefill.sub_out_f32.as_ptr(),
                                prefill.sub_out_f32.as_ptr().cast_mut(),
                                m * d,
                                s,
                            )
                        }
                    },
                    "packed_prefill_tp_ar_ffn",
                )?;
            }

            if is_last {
                // Compute final norm for all `n_seqs` sequence-ending tokens contiguously into `h_norm[0..n_seqs]`.
                for (seq_i, &last) in last_tok_idxs.iter().enumerate() {
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "last-token offset arithmetic and kernel launch are one stream step"
                        )]
                        // SAFETY: `last < k`, `seq_i < n_seqs <= max_batch <= max_m`.
                        unsafe {
                            ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                                std::ptr::null(),
                                prefill.sub_out_f32.as_ptr().cast_mut().add(last * d_u),
                                h_b.add(last * hc_u * d_u),
                                prefill.post_mix.as_ptr().add(last * hc_u),
                                prefill.comb_mix.as_ptr().add(last * hc_u * hc_u),
                                h_a.add(last * hc_u * d_u),
                                pm_a.add(last * hc_u),
                                self.final_norm.as_ptr(),
                                prefill.h_norm.as_ptr().cast_mut().add(seq_i * d_u),
                                1,
                                1,
                                0,
                                0,
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "packed_prefill_final_norm_row",
                    )?;
                }
            } else {
                check_cuda(
                    // SAFETY: live buffers sized for `k <= max_m`.
                    unsafe {
                        ffi::ds_hc_post_add_f32_bf16(
                            std::ptr::null(),
                            prefill.sub_out_f32.as_ptr().cast_mut(),
                            h_b,
                            prefill.post_mix.as_ptr(),
                            prefill.comb_mix.as_ptr(),
                            h_a,
                            m,
                            d,
                            hc,
                            s,
                        )
                    },
                    "packed_prefill_hc_post_ffn_add_f32",
                )?;
            }
        }

        // Batched `[n_seqs, VOCAB_SIZE]` LM head + Rank-0 gather (+ Rank-0 argmax if all greedy).
        if let Some(ref head) = self.head_weight {
            if self.tp.world_size > 1 {
                let local_vocab = ds41::VOCAB_SIZE / self.tp.world_size;
                check_cuda(
                    // SAFETY: `h_norm[0..n_seqs]` -> `local_logits[0..n_seqs]`, `n_seqs <= max_batch`.
                    unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            prefill.h_norm.as_ptr(),
                            head.as_ptr(),
                            self.scratch.local_logits.as_ptr().cast_mut(),
                            count_i32(n_seqs),
                            count_i32(local_vocab),
                            d,
                            s,
                        )
                    },
                    "packed_prefill_lm_head_sharded",
                )?;
                check_cuda(
                    // SAFETY: gather `[n_seqs, local_vocab]` across TP4 into Rank 0's `scratch.logits`.
                    unsafe {
                        ffi::ds_p2p_gather_logits_rank0_f32(
                            count_i32(self.tp.rank),
                            self.scratch.local_logits.as_ptr(),
                            self.scratch.logits.as_ptr().cast_mut(),
                            count_i32(n_seqs),
                            count_i32(local_vocab),
                            s,
                        )
                    },
                    "packed_prefill_lm_head_gather_rank0",
                )?;
            } else {
                check_cuda(
                    // SAFETY: `h_norm[0..n_seqs]` -> `logits[0..n_seqs]`.
                    unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            prefill.h_norm.as_ptr(),
                            head.as_ptr(),
                            self.scratch.logits.as_ptr().cast_mut(),
                            count_i32(n_seqs),
                            count_i32(ds41::VOCAB_SIZE),
                            d,
                            s,
                        )
                    },
                    "packed_prefill_lm_head",
                )?;
            }
            if all_greedy && self.tp.rank == 0 {
                check_cuda(
                    // SAFETY: `logits[0..n_seqs]` -> `out_ids[0..n_seqs]` on Rank 0.
                    unsafe {
                        ffi::ds_argmax_f32(
                            self.scratch.logits.as_ptr(),
                            self.scratch.out_ids.as_ptr().cast_mut(),
                            count_i32(n_seqs),
                            count_i32(ds41::VOCAB_SIZE),
                            s,
                        )
                    },
                    "packed_prefill_argmax",
                )?;
            }
        }

        // Batched DSpark KV seeding directly into per-slot `dsp.window_kv[m_lid]` (`WINDOW_RING_CAP = 256`).
        if need_dspark_seed
            && let Some(ref dsp) = self.dspark
        {
            let mut so = 0usize;
            while so < k {
                let sub_m = (k - so).min(strip_m);
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "strip offset arithmetic and GEMM launch are one stream step"
                    )]
                    // SAFETY: `sub_out` is `[strip_m, d]` (reused per strip), `h_norm` is `[max_m, d]`.
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16(
                            prefill.dspark_main_hidden_ptr().add(so * 3 * d_u),
                            dsp.main_proj.weight.as_ptr(),
                            dsp.main_proj.scale_swizzled.as_ptr(),
                            prefill.sub_out.as_ptr().cast_mut(),
                            count_i32(sub_m),
                            count_i32(dsp.main_proj.n),
                            count_i32(dsp.main_proj.k),
                            s,
                        )
                    },
                    "packed_prefill_dspark_main_proj",
                )?;
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "strip offset arithmetic and norm launch are one stream step"
                    )]
                    // SAFETY: writes normalized DSpark hidden strip into `h_norm[so..so+sub_m]`.
                    unsafe {
                        ffi::ds_rmsnorm_bf16(
                            prefill.sub_out.as_ptr(),
                            dsp.main_norm.as_ptr(),
                            prefill.h_norm.as_ptr().cast_mut().add(so * d_u),
                            count_i32(sub_m),
                            d,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "packed_prefill_dspark_main_norm",
                )?;
                so += sub_m;
            }
            for (m_lid, dlayer) in dsp.layers.iter().enumerate() {
                // SAFETY: base of MTP layer `m_lid`'s per-slot window ring slab.
                let mtp_layer_ptr = unsafe {
                    dsp.window_kv
                        .as_ptr()
                        .cast_mut()
                        .add(m_lid * max_b * win_ring_elems)
                };
                let mut so = 0usize;
                while so < k {
                    let sub_m = (k - so).min(strip_m);
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "strip offset arithmetic and GEMM launch are one stream step"
                        )]
                        // SAFETY: live buffers sized for `sub_m <= strip_m`.
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16(
                                prefill.h_norm.as_ptr().add(so * d_u),
                                dlayer.wkv.weight.as_ptr(),
                                dlayer.wkv.scale_swizzled.as_ptr(),
                                prefill.comp_latent.as_ptr().cast_mut(),
                                count_i32(sub_m),
                                count_i32(dlayer.wkv.n),
                                count_i32(dlayer.wkv.k),
                                s,
                            )
                        },
                        "packed_prefill_dspark_wkv",
                    )?;
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "strip offset arithmetic and scatter launch are one stream step"
                        )]
                        // SAFETY: scatters directly into per-slot `dsp.window_kv[m_lid]` (`WINDOW_RING_CAP=256`).
                        unsafe {
                            ffi::ds_kv_norm_rope_scatter_strided_bf16(
                                prefill.comp_latent.as_ptr(),
                                count_i32(ds41::HEAD_DIM),
                                dlayer.kv_norm.as_ptr(),
                                self.rope_cos_sin_sw.as_ptr(),
                                in_bank.d_pos_ids_dev.as_ptr().add(so),
                                in_bank.d_seq_slots_dev.as_ptr().add(so),
                                mtp_layer_ptr,
                                count_i32(WINDOW_RING_CAP),
                                count_i32(sub_m),
                                count_i32(ds41::HEAD_DIM),
                                count_i32(ds41::QK_ROPE_HEAD_DIM),
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "packed_prefill_dspark_kv_scatter",
                    )?;
                    so += sub_m;
                }
            }
        }

        in_bank.done_ev.record(&self.stream)?;
        flight.set_layer(None);
        flight.set_subop(FlightSubop::StreamSync);
        self.stream.sync()?;
        if let Some(ref mut ps) = self.prefill_scratch {
            ps.input_banks[in_bank_idx].in_flight = false;
            ps.input_banks[in_bank_idx].in_flight_images.clear();
        }
        self.prefill_async_in_flight = false;
        Ok(())
    }
}

#[cfg(test)]
mod prefill_sync_tests {
    use super::{PrefillGpuEngramSync, PrefillGpuEngramSyncGuard};

    #[test]
    fn guard_drop_signals_failed_for_both_layers() {
        let sync = PrefillGpuEngramSync::new();
        {
            let _guard = PrefillGpuEngramSyncGuard {
                sync: &sync,
                armed: true,
            };
            // Drop without disarming (models early Err return or unwinding panic).
        }
        assert!(
            sync.wait(0).is_err(),
            "layer 0 wait must wake with Err after armed guard drops"
        );
        assert!(
            sync.wait(1).is_err(),
            "layer 1 wait must wake with Err after armed guard drops"
        );
    }

    #[test]
    fn guard_drop_after_partial_ready_still_signals_failed() {
        let sync = PrefillGpuEngramSync::new();
        {
            let _guard = PrefillGpuEngramSyncGuard {
                sync: &sync,
                armed: true,
            };
            sync.signal_ready(0);
            // Fails before layer 1 completes.
        }
        assert!(
            sync.wait(0).is_ok(),
            "layer 0 wait must remain Ok after layer 0 completed so all TP ranks stay in lockstep until layer 14"
        );
        assert!(
            sync.wait(1).is_err(),
            "layer 1 wait must wake with Err when guard drops after layer 0"
        );
    }

    #[test]
    fn disarmed_guard_preserves_ready_ok() {
        let sync = PrefillGpuEngramSync::new();
        {
            let mut guard = PrefillGpuEngramSyncGuard {
                sync: &sync,
                armed: true,
            };
            sync.signal_ready(0);
            sync.signal_ready(1);
            guard.armed = false;
        }
        assert!(
            sync.wait(0).is_ok(),
            "layer 0 wait must succeed when guard was disarmed"
        );
        assert!(
            sync.wait(1).is_ok(),
            "layer 1 wait must succeed when guard was disarmed"
        );
    }
}
