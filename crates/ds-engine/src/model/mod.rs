//! DeepSeek-V4.1-Flash-1017 GPU model loader and SM103 forward executor on DGX Station GB300.
//!
//! Uses `ds_cuda::PinnedArena` (`std::alloc::Allocator` over coherent Grace NVLink-C2C UVA RAM)
//! for zero-churn per-step metadata staging, `HBM3e` for dense + hot experts, Grace UVA for cold
//! MXFP4 experts, and Grace CPU mmap for the 189 GiB Engram tables.

use std::collections::{HashMap, VecDeque};

use crate::alined::alined_slice;
use crate::nums::{
    addr_ptr_mut, count_i32, dim_i16, id_f32, id_usize, idx_usize, ptr_usize,
    ptr_usize_mut, size_f32, size_f64, token_u32, wide_f32,};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::time::Instant;

use crate::metrics::{EngineMetrics, FlightPhase, FlightSubop};

struct FlightGuard {
    metrics: Option<Arc<EngineMetrics>>,
}

impl FlightGuard {
    #[inline]
    fn enter(metrics: Option<&Arc<EngineMetrics>>, phase: FlightPhase, batch: usize) -> Self {
        let cloned = metrics.cloned();
        if let Some(ref m) = cloned {
            m.enter_flight(phase, batch);
        }
        Self { metrics: cloned }
    }

    #[inline]
    fn set_layer(&self, layer: Option<u8>) {
        if let Some(ref m) = self.metrics {
            m.set_flight_layer(layer);
        }
    }

    #[inline]
    fn set_subop(&self, subop: FlightSubop) {
        if let Some(ref m) = self.metrics {
            m.set_flight_subop(subop);
        }
    }
}

impl Drop for FlightGuard {
    #[inline]
    fn drop(&mut self) {
        if let Some(ref m) = self.metrics {
            m.leave_flight();
        }
    }
}

#[inline]
unsafe fn uva_store_release(ptr: *mut u32, val: u32) {
    // SAFETY: the caller passes a live `u32` flag cell it owns, and this is one release
    // atomic store to it.
    unsafe {
        (&*ptr.cast::<AtomicU32>()).store(val, Ordering::Release);
    }
}

/// Multi-rank RAII guard ensuring both Engram readiness flag words (`eng_idx = 0, 1`) on Rank 0
/// and all TP followers are release-stored to `epoch` on early `Err`, unwind panic, or explicit
/// signaling so no GPU ever deadlocks inside `ds_wait_uva_flag_u32` (`CRITICAL-1c`).
pub(crate) struct EngramFlagGuard {
    ready_ptr: *mut u32,
    follower_ready_ptrs: [usize; 3],
    n_followers: usize,
    epoch: u32,
    done0: bool,
    done1: bool,
}

impl EngramFlagGuard {
    /// Construct a multi-rank guard from Rank 0's `d_engram_ready` pointer and optional TP followers.
    #[inline]
    fn new(
        ready_ptr: *mut u32,
        followers: Option<&tp4::TpFollowers>,
        epoch: u32,
    ) -> Self {
        let mut ptrs = [0usize; 3];
        let mut n = 0usize;
        if let Some(f) = followers {
            for sink in f.engram_sinks().iter().take(3) {
                ptrs[n] = sink.ready_ptr;
                n += 1;
            }
        }
        Self::from_raw(ready_ptr, &ptrs[..n], epoch)
    }

    /// Construct a guard directly from Rank 0's ready-flag pointer and exposed follower addresses.
    #[inline]
    pub(crate) fn from_raw(ready_ptr: *mut u32, follower_ready_ptrs: &[usize], epoch: u32) -> Self {
        let mut ptrs = [0usize; 3];
        let n = follower_ready_ptrs.len().min(3);
        ptrs[..n].copy_from_slice(&follower_ready_ptrs[..n]);
        Self {
            ready_ptr,
            follower_ready_ptrs: ptrs,
            n_followers: n,
            epoch,
            done0: false,
            done1: false,
        }
    }

    /// Mark Engram layer `eng_idx` (`0` or `1`) as already populated and signaled across all ranks.
    #[inline]
    pub(crate) const fn mark_done(&mut self, eng_idx: usize) {
        if eng_idx == 0 {
            self.done0 = true;
        } else {
            self.done1 = true;
        }
    }

    #[inline]
    fn signal_layer(&self, eng_idx: usize) {
        // SAFETY: `self.ready_ptr` points to Rank 0's live 2-word `d_engram_ready` pinned array
        // and `eng_idx < 2`.
        let rp0 = unsafe { self.ready_ptr.add(eng_idx) };
        // SAFETY: `rp0` is a live `u32` flag cell owned by Rank 0; release-store unblocks GPU 0.
        unsafe {
            uva_store_release(rp0, self.epoch);
        }
        for &addr in &self.follower_ready_ptrs[..self.n_followers] {
            let base = std::ptr::with_exposed_provenance_mut::<u32>(addr);
            // SAFETY: each follower's `d_engram_ready` is a live 2-word pinned host array kept
            // alive for the entire lifetime of `TpFollowers`, and `eng_idx < 2`.
            let rp = unsafe { base.add(eng_idx) };
            // SAFETY: `rp` points to that follower's live pinned host ready flag word.
            unsafe {
                uva_store_release(rp, self.epoch);
            }
        }
    }

    #[inline]
    fn signal_remaining(&mut self) {
        if !self.done0 {
            self.signal_layer(0);
            self.done0 = true;
        }
        if !self.done1 {
            self.signal_layer(1);
            self.done1 = true;
        }
    }

    /// Release-store `epoch` to every unsignaled Engram layer across Rank 0 and all followers,
    /// then disarm the guard so its `Drop` is a no-op.
    #[inline]
    pub(crate) fn signal_and_disarm(mut self) {
        self.signal_remaining();
    }
}

impl Drop for EngramFlagGuard {
    #[inline]
    fn drop(&mut self) {
        self.signal_remaining();
    }
}

use anyhow::{Context, Result, bail, ensure};
use ds_config::ds41;
use ds_engram::EngramHasher;
use rayon::prelude::*;
use ds_cuda::{
    CudaEvent, CudaGraphExec, CudaStream, DeviceBuf, Gb300Device, PinnedArena, StreamPriority,
    UvaAtsBuf, UvaPinnedBuf, check_cuda, ffi,
};
use ds_weights::SafetensorsStore;
use half::bf16;
use tracing::info;

/// Hard SM103 kernel batch bound (`ARGMAX_MAX_M = 64` in `ds_moe.cu` and 64-entry
/// shared-memory grouping tables in `ds_moe.cu` / `ds_megakernel.cu` / `ds_cublaslt.cu`).
pub const MAX_RUNNER_TOKENS: usize = 64;

/// Maximum tokens per large-chunk prefill step (`PrefillScratch` sized up to M=8192 with graceful
/// HBM-checked fallback to 4096/2048/512, keeping >= 384 MiB reserve & >= 2x4 cold-staging banks!).
pub const PREFILL_MAX_M: usize = 8192;

/// Sub-strip token width for attention, Engram, shared expert, and cuBLASLt GEMMs inside
/// `forward_real_prefill_large` so strip buffers (`q_or_shared`, `act_fp8`, `HC_PARTIALS_CAP`,
/// `sub_out`, `gate_logits`) run at 1024 tokens (8 strips per M=8192 chunk -> higher cuBLASLt
/// MFU & 2x fewer launches) while routed `MXFP4` `MoE` executes across the full `M <= 8192` chunk!
pub const PREFILL_ATTN_STRIP_M: usize = 8192;
/// Trailing token cap for `DSpark` KV seeding on large prefill chunks (covers `WINDOW_RING_CAP=256`).
const PREFILL_DSPARK_TAIL_M: usize = 512;

/// Compact rolling per-layer prefill sliding-window ring capacity: `8448` is at least
/// `SLIDING_WINDOW` (`128`) plus `PREFILL_ATTN_STRIP_M` (`8192`) = `8320`, and an exact
/// of both `128` (`PREFIX_WIN_BLOCK`) and `256` (`WINDOW_RING_CAP`). Inline `WindowBlock`
/// `D2H` capture saves 128-token blocks cleanly with `prefill_win_kv` at only 8.25 MiB!
const PREFILL_WIN_RING: usize = 8448;

/// Maximum cold Grace-UVA experts staged per HBM ping-pong bank (`up to 3 ring banks x 16 experts`).
const PREFILL_STAGE_MAX_PER_BANK: usize = 16;
const PREFILL_STAGE_MAX_BANKS: usize = 3;
/// HBM safety headroom kept strictly free after `PrefillScratch` + cold staging for CUDA graphs/runtime.
const PREFILL_HBM_RESERVE_BYTES: usize = 384 * 1024 * 1024;

/// Sliding-window KV ring capacity (`256 >= SLIDING_WINDOW (128) + MAX_RUNNER_TOKENS (64)`).
/// Prevents ring-slot overwrite collisions during causal multi-token prefill/verify chunks!
pub const WINDOW_RING_CAP: usize = 256;

/// Even-pair compressor state ring capacity (`32` even pairs = `64` consecutive tokens).
/// Enables race-free causal multi-token compressor pooling and zero-cost `DSpark` rollback!
pub const COMP_STATE_RING: usize = 32;

/// NVFP4 compressed KV payload bytes per compressed position (`HEAD_DIM / 2 = 256`, two E2M1 nibbles per byte).
pub const COMP_KV_FP4_BYTES_PER_POS: usize = ds41::HEAD_DIM / 2;
/// NVFP4 compressed KV scale-factor bytes per compressed position (`HEAD_DIM / 16 = 32`, one E4M3 scale per 16 values).
pub const COMP_KV_SF_BYTES_PER_POS: usize = ds41::HEAD_DIM / 16;
/// MXFP4 Lightning Indexer key payload bytes per compressed position (`INDEX_HEAD_DIM / 2 = 64`).
pub const INDEX_K_FP4_BYTES_PER_POS: usize = ds41::INDEX_HEAD_DIM / 2;
/// MXFP4 Lightning Indexer key scale-factor bytes per compressed position (`INDEX_HEAD_DIM / 32 = 4`, one UE8M0 scale per 32 values).
pub const INDEX_K_SF_BYTES_PER_POS: usize = ds41::INDEX_HEAD_DIM / 32;
/// BF16 compressed KV + Lightning Indexer bytes per raw token per GPU (`2560 + 640`).
const KV_BYTES_PER_RAW_TOK_BF16: usize = 3_200;
/// Official native FP4 (`NVFP4` `compress_kv` + `MXFP4` `index_k`) bytes per raw token per GPU (`720 + 170`).
const KV_BYTES_PER_RAW_TOK_FP4: usize = 890;

/// Storage dtype for compressed MLA KV (`compress_kv`) and Lightning Indexer keys (`index_k`).
///
/// Sliding-window KV (`window_kv`, 128 tokens) always remains native BF16.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_enums,
    reason = "closed two-valued KV storage dtype (BF16 vs official NVFP4/MXFP4)"
)]
pub enum KvDtype {
    /// Native BF16 (`3,200 B/raw_tok`, `3.125 GiB` per 1M stream).
    Bf16,
    /// Official DeepSeek-V4.1 native FP4: NVFP4 `compress_kv` + MXFP4 `index_k`
    /// (`890 B/raw_tok`, `0.869 GiB` per 1M stream).
    Fp4,
}

impl KvDtype {
    /// Compressed KV + Lightning Indexer bytes per raw token per GPU for this storage dtype.
    #[inline]
    pub const fn bytes_per_raw_tok(self) -> usize {
        match self {
            Self::Bf16 => KV_BYTES_PER_RAW_TOK_BF16,
            Self::Fp4 => KV_BYTES_PER_RAW_TOK_FP4,
        }
    }
}

/// Parse `DS_KV_DTYPE` into a [`KvDtype`].
///
/// Accepts `"fp4"` / `"nvfp4"` (`KvDtype::Fp4`, default when unset or empty) and `"bf16"`
/// (`KvDtype::Bf16`), case-insensitively. Unknown values log a warning and fall back to
/// `KvDtype::Fp4`.
pub fn parse_kv_dtype(raw: Option<&str>) -> KvDtype {
    let Some(trimmed) = raw.map(str::trim).filter(|v| !v.is_empty()) else {
        return KvDtype::Fp4;
    };
    if trimmed.eq_ignore_ascii_case("fp4") || trimmed.eq_ignore_ascii_case("nvfp4") {
        KvDtype::Fp4
    } else if trimmed.eq_ignore_ascii_case("bf16") {
        KvDtype::Bf16
    } else {
        tracing::warn!(
            value = trimmed,
            "Unrecognized DS_KV_DTYPE; falling back to default KvDtype::Fp4"
        );
        KvDtype::Fp4
    }
}

/// Read `DS_KV_DTYPE` from the process environment (defaulting to [`KvDtype::Fp4`]).
pub fn configured_kv_dtype() -> KvDtype {
    let raw = std::env::var("DS_KV_DTYPE").ok();
    parse_kv_dtype(raw.as_deref())
}

/// Full native DeepSeek-V4.1-Flash-1017 per-request context window (`1,048,576` tokens = 1M).
/// Backed by demand-paged ATS-coherent Grace-C2C UVA compressed MLA KV + Indexer K (4 KV source
/// layers `[2, 8, 14, 20]`, ratios `[2, 2, 2, 1]`: `0.869 GiB` per 1M stream in official native
/// `NVFP4`/`MXFP4` or `3.125 GiB` in `BF16`), full 1M `YaRN` + SW `RoPE` tables, and exact
/// Layer-20 two-level candidate block pre-filtering.
pub const GB300_ACTUAL_MAX_CONTEXT_TOKENS: usize = 1_048_576;

/// Parallel in-place `YaRN` `RoPE` interleaved `(cos, sin)` builder directly into a `UvaAtsBuf<f32>`
/// with hot positions `[0..32_768)` GPU-first-touched onto 5 TB/s `HBM3e` (NUMA Node 1) and
/// bit-exact CPU `cos`/`sin` populated via DMA (0-ULP identical to CPU reference!), while tail
/// positions `[32_768..1M)` live in Grace `LPDDR5x` (NUMA Node 0).
#[expect(
    clippy::too_many_arguments,
    reason = "the RoPE precompute needs the head dim, the token count, the slot base, the base and the stream in one call site"
)]
fn precompute_yarn_cos_sin_ats_hbm_hot(    rope_dim: usize,
    max_pos: usize,
    original_seq_len: usize,
    base: f32,
    factor: f32,
    beta_fast: f32,
    beta_slow: f32,
    stream: &CudaStream,
) -> Result<UvaAtsBuf<f32>> {
    let half = rope_dim / 2;
    let mut freqs = vec![0.0f32; half];
    for (i, freq) in freqs.iter_mut().enumerate() {
        *freq = 1.0 / base.powf(size_f32(2 * i) / size_f32(rope_dim));
    }    if original_seq_len > 0 {
        let corrected_dim = |rotations: f32| -> f32 {
            size_f32(rope_dim)
                * (size_f32(original_seq_len) / (rotations * 2.0 * std::f32::consts::PI)).ln()
                / (2.0 * base.ln())
        };
        let low = corrected_dim(beta_fast).floor().max(0.0);
        let high = corrected_dim(beta_slow).ceil().min(size_f32(rope_dim - 1));
        let span = (high - low).max(1e-3);
        for (i, f) in freqs.iter_mut().enumerate() {
            let ramp = ((size_f32(i) - low) / span).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            *f = (*f / factor) * (1.0 - smooth) + (*f) * smooth;
        }
    }

    let mut buf = UvaAtsBuf::<f32>::alloc(max_pos * rope_dim)?;
    let gpu_hot = max_pos.min(32_768);
    if max_pos > gpu_hot {
        buf.as_mut_slice()[gpu_hot * rope_dim..]
            .par_chunks_exact_mut(rope_dim)
            .enumerate()
            .for_each(|(off, row)| {
                let p = size_f32(gpu_hot + off);
                for i in 0..half {
                    let theta = p * freqs[i];
                    row[i * 2] = theta.cos();
                    row[i * 2 + 1] = theta.sin();
                }
            });
    }
    check_cuda(
        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
        unsafe {
            ffi::ds_zero_u16_strided(
                buf.as_mut_ptr().cast::<u16>(),
                gpu_hot * rope_dim * 2,
                gpu_hot * rope_dim * 2,
                1,
                stream.raw(),
            )
        },
        "gpu_prefault_rope",
    )?;
    let mut hot_stage = UvaPinnedBuf::<f32>::alloc(gpu_hot * rope_dim)?;
    hot_stage
        .as_mut_slice()
        .par_chunks_exact_mut(rope_dim)
        .enumerate()
        .for_each(|(pos, row)| {
            let p = size_f32(pos);
            for i in 0..half {
                let theta = p * freqs[i];
                row[i * 2] = theta.cos();
                row[i * 2 + 1] = theta.sin();
            }
        });
    check_cuda(
        // SAFETY: the copy runs between two ranges that are live for the whole call, each side owning the bytys it moves, and it is queued on their own stream.
        unsafe {
            ffi::ds_cuda_memcpy_default(
                buf.as_mut_ptr().cast(),
                hot_stage.as_ptr().cast(),
                gpu_hot * rope_dim * std::mem::size_of::<f32>(),
                stream.raw(),
            )
        },
        "dma_hot_rope",
    )?;
    stream.sync()?;
    Ok(buf)
}

pub(crate) fn validate_forward_step_inputs(
    token_ids: &[u32],
    pos_ids: &[i32],
    max_batch: usize,
    max_pos_len: usize,
) -> Result<()> {
    let n_tokens = token_ids.len();
    ensure!(
        n_tokens > 0,
        "runner forward_step requires n_tokens > 0 (got 0)"
    );
    ensure!(
        n_tokens <= MAX_RUNNER_TOKENS,
        "runner forward_step n_tokens ({n_tokens}) exceeds SM103 kernel bound ({MAX_RUNNER_TOKENS})"
    );
    ensure!(
        n_tokens <= max_batch,
        "runner forward_step n_tokens ({n_tokens}) exceeds runner max_batch ({max_batch})"
    );
    ensure!(
        pos_ids.len() == n_tokens,
        "runner forward_step pos_ids.len() ({}) != token_ids.len() ({n_tokens})",
        pos_ids.len()
    );
    for (i, &tid) in token_ids.iter().enumerate() {
        ensure!(
            id_usize(tid) < ds41::VOCAB_SIZE,
            "runner forward_step token_ids[{i}] ({tid:#x}) out of vocab bounds [0, {})",
            ds41::VOCAB_SIZE
        );
    }
    for (i, &pos) in pos_ids.iter().enumerate() {
        ensure!(
            pos >= 0 && idx_usize(pos) < max_pos_len,
            "runner forward_step pos_ids[{i}] ({pos}) out of bounds [0, {max_pos_len})"
        );
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "the paged-KV step needs its row shape, positions, KV table and stream in one call site, and a struct would add a hot-path allocation"
)]
pub(crate) fn validate_forward_real_step_inputs(
    token_ids: &[u32],
    pos_ids: &[i32],
    seq_slots: &[i32],
    engram_histories: &[[i64; 3]],
    temperatures: &[f32],
    top_ps: &[f32],
    max_batch: usize,
    max_kv_slots: usize,
    max_seq_len: usize,
) -> Result<()> {
    let n_tokens = token_ids.len();
    ensure!(
        n_tokens > 0,
        "runner forward_real_step requires n_tokens > 0 (got 0)"
    );
    ensure!(
        n_tokens <= MAX_RUNNER_TOKENS,
        "runner forward_real_step n_tokens ({n_tokens}) exceeds SM103 kernel bound ({MAX_RUNNER_TOKENS})"
    );
    ensure!(
        n_tokens <= max_batch,
        "runner forward_real_step n_tokens ({n_tokens}) exceeds runner max_batch ({max_batch})"
    );
    ensure!(
        pos_ids.len() == n_tokens,
        "runner forward_real_step pos_ids.len() ({}) != token_ids.len() ({n_tokens})",
        pos_ids.len()
    );
    ensure!(
        seq_slots.len() == n_tokens,
        "runner forward_real_step seq_slots.len() ({}) != token_ids.len() ({n_tokens})",
        seq_slots.len()
    );
    ensure!(
        engram_histories.len() == n_tokens,
        "runner forward_real_step engram_histories.len() ({}) != token_ids.len() ({n_tokens})",
        engram_histories.len()
    );
    ensure!(
        temperatures.len() == n_tokens,
        "runner forward_real_step temperatures.len() ({}) != token_ids.len() ({n_tokens})",
        temperatures.len()
    );
    ensure!(
        top_ps.len() == n_tokens,
        "runner forward_real_step top_ps.len() ({}) != token_ids.len() ({n_tokens})",
        top_ps.len()
    );
    for (i, &tid) in token_ids.iter().enumerate() {
        ensure!(
            id_usize(tid) < ds41::VOCAB_SIZE,
            "runner forward_real_step token_ids[{i}] ({tid:#x}) out of vocab bounds [0, {})",
            ds41::VOCAB_SIZE
        );
    }
    for (i, &slot) in seq_slots.iter().enumerate() {
        ensure!(
            slot >= 0 && idx_usize(slot) < max_kv_slots,
            "runner forward_real_step seq_slots[{i}] ({slot}) out of bounds [0, {max_kv_slots})"
        );
    }
    for (i, &pos) in pos_ids.iter().enumerate() {
        ensure!(
            pos >= 0 && idx_usize(pos) < max_seq_len,
            "runner forward_real_step pos_ids[{i}] ({pos}) out of bounds [0, {max_seq_len})"
        );
    }
    Ok(())
}

#[derive(Debug)]
/// One FP8 (E4M3) block-scaled weight with its Blackwell-swizzled `UE8M0` scale view.
pub struct Fp8Weight {
    /// `[N, K]` `F8_E4M3`
    pub weight: DeviceBuf<u8>,
    /// `[N/32, K/32]` `F8_E8M0`
    pub scale: DeviceBuf<u8>,
    /// Blackwell 128x4 swizzled `VEC32_UE8M0` for cuBLASLt tcgen05!
    pub scale_swizzled: DeviceBuf<u8>,
    /// `N` rows of the `[N, K]` `FP8` weight.
    pub n: usize,
    /// `K` cols of the `[N, K]` `FP8` weight.
    pub k: usize,
}

// Exact 256-byte-aligned contiguous layout for ONE full MXFP4 routed expert (18,800,640 bytes, 0 padding!)
const EXP_W1_BYTES: usize = ds41::MOE_INTERMEDIATE_SIZE * (ds41::HIDDEN_SIZE / 2); // 5,898,240
const EXP_W1_SC_BYTES: usize = ds41::MOE_INTERMEDIATE_SIZE * (ds41::HIDDEN_SIZE / 32); // 368,640
const EXP_W2_BYTES: usize = ds41::HIDDEN_SIZE * (ds41::MOE_INTERMEDIATE_SIZE / 2); // 5,898,240
const EXP_W2_SC_BYTES: usize = ds41::HIDDEN_SIZE * (ds41::MOE_INTERMEDIATE_SIZE / 32); // 368,640
const EXP_W3_BYTES: usize = EXP_W1_BYTES;
const EXP_W3_SC_BYTES: usize = EXP_W1_SC_BYTES;

const EXP_W1_OFF: usize = 0;
const EXP_W1_SC_OFF: usize = EXP_W1_OFF + EXP_W1_BYTES;
const EXP_W2_OFF: usize = EXP_W1_SC_OFF + EXP_W1_SC_BYTES;
const EXP_W2_SC_OFF: usize = EXP_W2_OFF + EXP_W2_BYTES;
const EXP_W3_OFF: usize = EXP_W2_SC_OFF + EXP_W2_SC_BYTES;
const EXP_W3_SC_OFF: usize = EXP_W3_OFF + EXP_W3_BYTES;
const EXP_STRIDE: usize = EXP_W3_SC_OFF + EXP_W3_SC_BYTES; // 18,800,640 B

// Exact 256-byte-aligned contiguous layout for ONE TP=4 sharded MXFP4 expert (`inter_local = 576`, 4,700,160 B = EXP_STRIDE / 4).
const EXP_SHARD_INTER_TP4: usize = ds41::MOE_INTERMEDIATE_SIZE / 4; // 576
const EXP_SHARD_W1_BYTES: usize = EXP_SHARD_INTER_TP4 * (ds41::HIDDEN_SIZE / 2); // 1,474,560
const EXP_SHARD_W1_SC_BYTES: usize = EXP_SHARD_INTER_TP4 * (ds41::HIDDEN_SIZE / 32); // 92,160
const EXP_SHARD_W2_BYTES: usize = ds41::HIDDEN_SIZE * (EXP_SHARD_INTER_TP4 / 2); // 1,474,560
const EXP_SHARD_W2_SC_BYTES: usize = ds41::HIDDEN_SIZE * (EXP_SHARD_INTER_TP4 / 32); // 92,160
const EXP_SHARD_W3_BYTES: usize = EXP_SHARD_W1_BYTES;
const EXP_SHARD_W3_SC_BYTES: usize = EXP_SHARD_W1_SC_BYTES;

const EXP_SHARD_W1_OFF: usize = 0;
const EXP_SHARD_W1_SC_OFF: usize = EXP_SHARD_W1_OFF + EXP_SHARD_W1_BYTES;
const EXP_SHARD_W2_OFF: usize = EXP_SHARD_W1_SC_OFF + EXP_SHARD_W1_SC_BYTES;
const EXP_SHARD_W2_SC_OFF: usize = EXP_SHARD_W2_OFF + EXP_SHARD_W2_BYTES;
const EXP_SHARD_W3_OFF: usize = EXP_SHARD_W2_SC_OFF + EXP_SHARD_W2_SC_BYTES;
const EXP_SHARD_W3_SC_OFF: usize = EXP_SHARD_W3_OFF + EXP_SHARD_W3_BYTES;
const EXP_SHARD_STRIDE: usize = EXP_SHARD_W3_SC_OFF + EXP_SHARD_W3_SC_BYTES; // 4,700,160 B

const _: () = {
    assert!(EXP_SHARD_STRIDE == 4_700_160, "TP=4 expert shard stride must be 4,700,160 B");
    assert!(EXP_SHARD_STRIDE * 4 == EXP_STRIDE, "4x TP=4 shard stride must equal full EXP_STRIDE");
    assert!(
        ds41::N_ROUTED_EXPERTS * EXP_SHARD_STRIDE == (ds41::N_ROUTED_EXPERTS / 4) * EXP_STRIDE,
        "384 sharded experts must consume 0 B extra VRAM vs 96 full EP=4 experts"
    );
    assert!(EXP_SHARD_W1_OFF.is_multiple_of(256), "w1 shard offset must be 256B-aligned");
    assert!(EXP_SHARD_W1_SC_OFF.is_multiple_of(256), "w1.scale shard offset must be 256B-aligned");
    assert!(EXP_SHARD_W2_OFF.is_multiple_of(256), "w2 shard offset must be 256B-aligned");
    assert!(EXP_SHARD_W2_SC_OFF.is_multiple_of(256), "w2.scale shard offset must be 256B-aligned");
    assert!(EXP_SHARD_W3_OFF.is_multiple_of(256), "w3 shard offset must be 256B-aligned");
    assert!(EXP_SHARD_W3_SC_OFF.is_multiple_of(256), "w3.scale shard offset must be 256B-aligned");
    assert!(EXP_SHARD_STRIDE.is_multiple_of(256), "shard stride must be 256B-aligned");
};

/// Contiguous byte layout for a single routed `MXFP4` expert slot (either full `2304` or TP-sharded `inter_local`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ExpertSlotLayout {
    w1_off: usize,
    w1_bytes: usize,
    w1_sc_off: usize,
    w1_sc_bytes: usize,
    w2_off: usize,
    w2_bytes: usize,
    w2_sc_off: usize,
    w2_sc_bytes: usize,
    w3_off: usize,
    w3_bytes: usize,
    w3_sc_off: usize,
    w3_sc_bytes: usize,
    stride: usize,
}

impl ExpertSlotLayout {
    #[inline]
    const fn for_inter(inter_local: usize) -> Self {
        let w1_bytes = inter_local * (ds41::HIDDEN_SIZE / 2);
        let w1_sc_bytes = inter_local * (ds41::HIDDEN_SIZE / 32);
        let w2_bytes = ds41::HIDDEN_SIZE * (inter_local / 2);
        let w2_sc_bytes = ds41::HIDDEN_SIZE * (inter_local / 32);
        let w3_bytes = w1_bytes;
        let w3_sc_bytes = w1_sc_bytes;
        let w1_off = 0;
        let w1_sc_off = w1_off + w1_bytes;
        let w2_off = w1_sc_off + w1_sc_bytes;
        let w2_sc_off = w2_off + w2_bytes;
        let w3_off = w2_sc_off + w2_sc_bytes;
        let w3_sc_off = w3_off + w3_bytes;
        let stride = w3_sc_off + w3_sc_bytes;
        Self {
            w1_off,
            w1_bytes,
            w1_sc_off,
            w1_sc_bytes,
            w2_off,
            w2_bytes,
            w2_sc_off,
            w2_sc_bytes,
            w3_off,
            w3_bytes,
            w3_sc_off,
            w3_sc_bytes,
            stride,
        }
    }
}

/// Routed `MoE` sharding strategy resolved once per model load and shared across rank 0,
/// follower ranks `1..world_size`, all 40 backbone layers, and `DSpark` MTP layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MoeShardMode {
    /// Full unsharded experts (`world_size == 1`) or EP (`e % world_size == rank`, `inter_dim = 2304`).
    FullOrEp,
    /// TP-sharded experts across all ranks (`384 x 576`/GPU backbone, `128 x 576`/GPU `DSpark`).
    TpSharded,
}

impl MoeShardMode {
    #[inline]
    #[must_use]
    pub(crate) const fn is_tp_sharded(self) -> bool {
        matches!(self, Self::TpSharded)
    }
}

/// Pure policy deciding whether multi-GPU routed `MoE` uses TP-sharded experts (`384 x 576`/GPU on
/// TP=4, zero straggler skew, zero extra VRAM, zero extra `AllReduces`) instead of EP (`96 x 2304`/GPU).
///
/// Returns `false` for `world_size == 1`, indivisible `MOE_INTERMEDIATE_SIZE / world_size` (or not
/// a multiple of 64), `DS_MOE_EP_MODE=1`, or `DS_PREFILL_MOE_TC32=1*` (TC32 prefill requires
/// `inter_dim % 256 == 0`).
#[inline]
#[must_use]
pub(crate) fn should_use_tp_sharded_moe(
    world_size: usize,
    ep_mode_env: Option<&str>,
    tc32_env: Option<&str>,
) -> bool {
    world_size > 1
        && ds41::MOE_INTERMEDIATE_SIZE.is_multiple_of(world_size)
        && (ds41::MOE_INTERMEDIATE_SIZE / world_size).is_multiple_of(64)
        && ep_mode_env != Some("1")
        && !tc32_env.is_some_and(|v| v.starts_with('1'))
}

/// Resolve the single-source-of-truth [`MoeShardMode`] once per model load from process environment.
#[must_use]
pub(crate) fn resolve_moe_shard_mode(world_size: usize) -> MoeShardMode {
    let ep_mode_env = std::env::var("DS_MOE_EP_MODE").ok();
    let tc32_env = std::env::var("DS_PREFILL_MOE_TC32").ok();
    let want_tp = should_use_tp_sharded_moe(
        world_size,
        ep_mode_env.as_deref(),
        tc32_env.as_deref(),
    );
    if !want_tp
        && world_size > 1
        && ep_mode_env.as_deref() != Some("1")
        && tc32_env.as_deref().is_some_and(|v| v.starts_with('1'))
    {
        tracing::warn!(
            world_size,
            "DS_PREFILL_MOE_TC32=1 disables SM120 MXFP4 prefill (TC32 requires inter_dim % 256 == 0); falling back from TP-sharded MoE (576) to EP (2304)"
        );
    }
    if want_tp {
        MoeShardMode::TpSharded
    } else {
        MoeShardMode::FullOrEp
    }
}

/// Engram `wkv` (`[25600, 6144]` FP8 block-32) sharding strategy resolved once per model load
/// and shared across rank 0, follower ranks `1..world_size`, and layers `{1, 14}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EngramWkvShardMode {
    /// Replicated full `[25600, 6144]` `engram.wkv` on every GPU (`world_size != 4` or `DS_ENGRAM_WKV_REPLICATED=1`).
    Replicated,
    /// TP=4 block-row-sharded `[6400, 6144]`/GPU (`5 x 1280` rows/rank, `-243 MiB/GPU`) with fused P2P gate.
    TpSharded,
}

impl EngramWkvShardMode {
    #[inline]
    #[must_use]
    pub(crate) const fn is_tp_sharded(self) -> bool {
        matches!(self, Self::TpSharded)
    }
}

/// Pure policy deciding whether `layers.{1,14}.engram.wkv` uses TP=4 block-row sharding
/// (`5 x 1280 = 6400` rows/GPU, exact FP8 block-32 & SM120 128-row alignment) instead of replication.
///
/// Rollback toggle: `DS_ENGRAM_WKV_REPLICATED=1`.
#[inline]
#[must_use]
pub(crate) fn should_use_tp_sharded_engram_wkv(
    world_size: usize,
    env_replicated: Option<&str>,
) -> bool {
    world_size == 4
        && ds41::HIDDEN_SIZE.is_multiple_of(world_size)
        && (ds41::HIDDEN_SIZE / world_size).is_multiple_of(32)
        && !env_replicated.is_some_and(|v| v.starts_with('1'))
}

/// Resolve the single-source-of-truth [`EngramWkvShardMode`] once per model load from process environment.
#[must_use]
pub(crate) fn resolve_engram_wkv_shard_mode(world_size: usize) -> EngramWkvShardMode {
    let replicated_env = std::env::var("DS_ENGRAM_WKV_REPLICATED").ok();
    if should_use_tp_sharded_engram_wkv(world_size, replicated_env.as_deref()) {
        EngramWkvShardMode::TpSharded
    } else {
        EngramWkvShardMode::Replicated
    }
}

#[derive(Debug)]
/// The Engram tables of one source layer (layer 1 or layer 14) in Grace-CPU mmap form.
pub struct EngramLayerWeights {
    /// 0 for layer 1, 1 for layer 14
    pub layer_hash_idx: usize,
    /// `[25600, 6144]` replicated or `[6400, 6144]` TP=4 block-row-sharded `F8_E4M3`
    pub wkv: Fp8Weight,
    /// `[4, 5120]` `BF16`
    pub q_weight: DeviceBuf<u16>,
    /// `[4, 5120]` `BF16`
    pub k_weight: DeviceBuf<u16>,
}

#[derive(Debug)]
/// The compressed-MLA source projections of one of the four compressed layers (`2`, `8`, `14`, `20`).
pub struct CompressorWeights {
    /// 2 for layers 2,8,14; 1 for layer 20
    pub ratio: usize,
    /// 0..3
    pub kv_src_idx: usize,
    /// `[512, 5120]` `BF16`
    pub wkv: DeviceBuf<u16>,
    /// `[512, 5120]` `BF16` (when ratio == 2)
    pub wgate: Option<DeviceBuf<u16>>,
    /// `[512]` `BF16`
    pub norm: DeviceBuf<u16>,
}

#[derive(Debug)]
/// The Lightning-Indexer weights that pick the top-k KV blocks of one compressed layer.
pub struct IndexerWeights {
    /// `[4096, 1280]` `F8_E4M3`
    pub wq_b: Fp8Weight,
    /// `[32, 5120]` `BF16`
    pub weights_proj: DeviceBuf<u16>,
    /// `[128, 512]` `BF16` (`owns_k` layers 2,8,14,20)
    pub wk: Option<DeviceBuf<u16>>,
    /// `[128]` `BF16`
    pub k_norm: Option<DeviceBuf<u16>>,
    /// 0..3
    pub kv_src_idx: usize,
    /// Compress ratio of the owner layer (2 for layers 2/8/14, 1 for layer 20).
    pub ratio: usize,
}

#[derive(Debug)]
/// Every weight set of one backbone layer: attention, shared expert, `MoE` slabs and the optional/// Engram / compressor / indexer sub-weights.
pub struct LayerWeights {
    /// Model layer index (`0..40`).
    pub layer_id: usize,
    /// 0 for L0..1, 2 for L2..19, 1 for L20..39
    pub compress_ratio: usize,
    /// None for L0..1, Some(0..3) for L2..39
    pub kv_src_idx: Option<usize>,
    /// Engram tables of layers 1 and 14, absent on every other layer.
    pub engram: Option<EngramLayerWeights>,
    /// Compressed MLA source projections, absent on layers 0..1.
    pub compressor: Option<CompressorWeights>,
    /// Indexer weights, absent on layers 0..1.
    pub indexer: Option<IndexerWeights>,
    /// PRe-norm `BF16` weight `[5120]` of the attention branch.
    pub attn_norm: DeviceBuf<u16>,
    /// PRe-norm `BF16` weight `[5120]` of the routed-FFN branch.
    pub ffn_norm: DeviceBuf<u16>,
    /// Hyper-conection mix funtion `F32` of the attention branch.
    pub hc_attn_fn: DeviceBuf<f32>,
    /// Hyper-conection mix scale `F32` of the attention branch.
    pub hc_attn_scale: DeviceBuf<f32>,
    /// Hyper-conection mix base `F32` of the attention branch.
    pub hc_attn_base: DeviceBuf<f32>,
    /// Hyper-conection mix funtion `F32` of the routed-FFN branch.
    pub hc_ffn_fn: DeviceBuf<f32>,
    /// Hyper-conection mix scale `F32` of the routed-FFN branch.
    pub hc_ffn_scale: DeviceBuf<f32>,
    /// Hyper-conection mix base `F32` of the routed-FFN branch.
    pub hc_ffn_base: DeviceBuf<f32>,
    // Attention
    /// Stacked `[1792, 5120]` = [`wq_a`(1280); wkv(512)] for ONE contention-free `GEMM`!
    pub wq_a_kv: Fp8Weight,
    /// QKV `QK`-norm `BF16` weight `[5120]`.
    pub q_norm: DeviceBuf<u16>,
    /// Down projection of the QKV attention branch (`FP8`).
    pub wq_b: Fp8Weight,
    /// KV-norm `BF16` weight `[512]`.
    pub kv_norm: DeviceBuf<u16>,
    /// PRe-computed attention sink logits `F32` `[64]`.
    pub attn_sink: DeviceBuf<f32>,
    /// Up projection of the attention output branch (`FP8`).
    pub wo_a: Fp8Weight,
    /// Down projection of the attention output branch (`FP8`).
    pub wo_b: Fp8Weight,
    // MoE
    /// `[384, 5120]` `BF16`
    pub gate_weight: DeviceBuf<u16>,
    /// `[384]` F32
    pub gate_bias: DeviceBuf<f32>,
    /// `[384]` F32 optional vision sentinel router bias (`layers.{l}.ffn.gate.bias_vl`).
    pub gate_bias_vl: Option<DeviceBuf<f32>>,
    /// Down projection of the shared expert (`FP8`).
    pub shared_w2: Fp8Weight,
    /// Stacked `[4608, 5120]` for ONE cuBLASLt `MXFP8` call!
    pub shared_w13: Fp8Weight,
    // ONE contiguous HBM slab + ONE contiguous Grace-C2C UVA slab per layer (zero cudaMalloc fragmentation!)
    /// One contiguous `HBM3e` slab holding every hot routed expert of this layer.
    pub hbm_expert_slab: Option<DeviceBuf<u8>>,
    /// One contiguous Grace-`UVa` slab holding every cold routed expert of this layer.
    pub uva_expert_slab: Option<UvaPinnedBuf<u8>>,
    /// Routed expert count of this layer (384 backbone, 128 `DSpark`).
    pub n_routed_experts: usize,
    /// Expert pointer indirection patched per step by `ds_patch_expert_tables`.
    pub expert_ptr_table: DeviceBuf<ffi::DsMxfp4ExpertPtrs>,
    /// 6 x u64 = 48B (384-bit HBM residency mask!)
    pub expert_hbm_mask: DeviceBuf<u64>,
    // Zero-stall 2-phase async DMA hot-swap residency state (immutable Grace-UVA shadow backing!)
    /// Expert ids currently resident in `HBM3e`, in pointer-table order.
    pub hbm_ids: Vec<usize>,
    /// [`n_routed_experts`] >=0 if currently in HBM slot, -1 if in UVA
    pub hbm_slot_of: Vec<i16>,
    /// [`n_routed_experts`] immutable Grace-UVA slot for cold+shadow experts (-1 for unbacked hot)
    pub uva_backing_slot: Vec<i16>,
    /// next lazy spare UVA slot for on-demand evicted hot expert backing
    pub uva_next_spare_slot: usize,
    /// total slots allocated in `uva_expert_slab` (cold + spare)
    pub uva_total_slots: usize,
    /// Host-shadow hotness mask of the `HBM3e` experts, one bit per expert.
    pub hbm_mask_host: [u64; 6],
    /// Per-expert `UVa` miss counters driving the hot-swap policy.
    pub uva_miss_hits: Vec<u16>,
    /// Per-expert decayed activity counters driving the hot-swap policy.
    pub expert_activity: Vec<u16>,
    /// Per-expert step stamp of the last access, used for eviction order.
    pub expert_last_seen: Vec<u32>,
    /// `HBM3e` slot below which a resident expert is not candidated for a swap.
    pub swap_floor_slot: usize,
    /// Rotating cursor that keeps eviction fair across the resident experts.
    pub evict_cursor: usize,
}

/// Reusable GPU activation scratch buffers (allocated once at startup -> zero runtime `cudaMalloc`!).
#[derive(Debug)]
pub struct ScratchBuffers {
    /// Packed per-step token rows the activation/verify scratch buffers were sized for.
    pub max_batch: usize,
    /// Concurrent KV slots (`1..=max_batch`) the per-slot KV slabs (`window_kv`, `compress_kv*`,
    /// `index_k*`, `comp_*_state`) were sized for.
    pub max_kv_slots: usize,
    /// `[B, 4, 5120]`
    pub h_hc: DeviceBuf<u16>,
    /// `[B, 4, 5120]`
    pub h_hc_alt: DeviceBuf<u16>,
    /// `[B, 5120]`
    pub h_flat: DeviceBuf<u16>,
    /// `[B, 5120]`
    pub h_norm: DeviceBuf<u16>,
    /// `[B, 4]`
    pub pre_mix: DeviceBuf<f32>,
    /// `[B, 4]`
    pub post_mix: DeviceBuf<f32>,
    /// `[B, 16]`
    pub comb_mix: DeviceBuf<f32>,
    /// `[B, 4]`
    pub next_pre_mix: DeviceBuf<f32>,
    /// `[B, 1280]`
    pub qr: DeviceBuf<u16>,
    /// `[B, 64 * 512 = 32768]`
    pub q: DeviceBuf<u16>,
    /// `[B, 512]`
    pub kv_cur: DeviceBuf<u16>,
    /// `[B, 32768]`
    pub attn_out: DeviceBuf<u16>,
    /// `[B, 8192]`
    pub o_lora: DeviceBuf<u16>,
    /// `[B, 5120]`
    pub sub_out: DeviceBuf<u16>,
    /// `[B, 384]`
    pub gate_logits: DeviceBuf<f32>,
    /// `[B, 6]` `HBM3e` (zero NVLink-C2C round-trip!)
    pub moe_weights: DeviceBuf<f32>,
    /// `[B, 6]` `HBM3e` (zero NVLink-C2C round-trip!)
    pub moe_indices: DeviceBuf<i32>,
    /// `[B, 4608]` (holds stacked w13 output!)
    pub ffn_gate: DeviceBuf<u16>,
    /// `[B, 2304]`
    pub ffn_up: DeviceBuf<u16>,
    /// `[B, 2304]`
    pub ffn_act: DeviceBuf<u16>,
    /// `[B, 6, 2304]`
    pub moe_act: DeviceBuf<u16>,
    /// `[B, 5120]`
    pub sub_out_f32: DeviceBuf<f32>,
    /// [`max_batch` * 6, 5120] deterministic zero-atomic W2 partials
    pub moe_w2_partial_f32: DeviceBuf<f32>,
    /// `[4096]`
    pub moe_group_ws: DeviceBuf<i32>,
    /// `[B, 5120]`
    pub expert_out: DeviceBuf<u16>,
    /// `[num_layers, max_kv_slots, 256, 512]`
    pub window_kv: DeviceBuf<u16>,
    /// `[B, vocab]`
    pub logits: DeviceBuf<f32>,
    /// `[B, vocab / tp]` local shard logits when `tp.world_size > 1`
    pub local_logits: DeviceBuf<f32>,
    /// `[B]` local shard argmax value for 1-CTA P2P argmax reduce
    pub d_local_argmax_val: DeviceBuf<f32>,
    /// `[B]` local shard global token ID for 1-CTA P2P argmax reduce
    pub d_local_argmax_idx: DeviceBuf<u32>,
    // ATS-coherent Grace-Blackwell NVLink-C2C UVA buffers (ZERO cudaMemcpyAsync per step!)
    /// `[B]`
    pub out_ids: UvaPinnedBuf<u32>,
    /// `[B]` on-GPU top-p/temperature sampler params (0 HBM)
    pub d_sample_temps: UvaPinnedBuf<f32>,
    /// `[B]`
    pub d_sample_top_ps: UvaPinnedBuf<f32>,
    /// `[B]`
    pub d_sample_rng_u: UvaPinnedBuf<f32>,
    /// `[B, ceil(VOCAB_SIZE / 32)]` optional structured-output allowed-token bitmask (Grace UVA, 0 HBM).
    pub d_logit_mask: UvaPinnedBuf<u32>,
    /// `[B]` host-pinned staging for token IDs (copied to `d_token_ids_dev` at step start)
    pub d_token_ids: UvaPinnedBuf<u32>,
    /// `[B]` host-pinned staging for position IDs (copied to `d_pos_ids_dev` at step start)
    pub d_pos_ids: UvaPinnedBuf<i32>,
    /// `[B]` GDDR7 device mirror of `d_token_ids` (zero `PCIe` reads across 40 layers on SM120)
    pub d_token_ids_dev: DeviceBuf<u32>,
    /// `[B]` GDDR7 device mirror of `d_pos_ids` (zero `PCIe` reads across 40 layers on SM120)
    pub d_pos_ids_dev: DeviceBuf<i32>,
    /// `[B]` GDDR7 device mirror of `d_seq_slots` (zero `PCIe` reads across 40 layers on SM120)
    pub d_seq_slots_dev: DeviceBuf<i32>,
    /// `[B, 4]`
    pub d_init_pre: DeviceBuf<f32>,
    /// `[B, 8]`
    pub d_win_idxs: DeviceBuf<i32>,
    /// [`num_layers` * 8] ATS Grace-UVA cold miss telemetry
    pub d_layer_uva_miss: UvaPinnedBuf<i32>,
    /// [`num_layers` * 6] ATS 384-bit expert activity mask/layer
    pub d_layer_used_mask: UvaPinnedBuf<u64>,
    // Real full-model inference KV, Engram, Compressor & Indexer buffers
    /// Longest per-row token span the scratch buffers were sized for.
    pub max_seq_len: usize,
    /// `[B]`
    pub d_seq_slots: UvaPinnedBuf<i32>,
    /// `[B, 128 + 512 = 640]`
    pub d_active_topk_idxs: DeviceBuf<i32>,
    /// `[B, 6144]` x 2 (layers 1 & 14, Grace UVA fallback when GPU Engram cache is disabled)
    pub engram_emb_uva: [UvaPinnedBuf<u16>; 2],
    /// `[B, 6144]` x 2 (layers 1 & 14, local 1.8 TB/s GDDR7 target for Sharded Hot-Engram Cache)
    pub engram_emb_dev: Option<[DeviceBuf<u16>; 2]>,
    /// `[2]` ATS-coherent epoch flags for overlapped Engram
    pub d_engram_ready: UvaPinnedBuf<u32>,
    /// `[1]` ATS-coherent expected epoch
    pub d_engram_expected: UvaPinnedBuf<u32>,
    /// `[B, 25600]`
    pub engram_kv_proj: DeviceBuf<u16>,
    /// `[B, 1280]`
    pub qr_norm: DeviceBuf<u16>,
    /// `[B, 512]`
    pub comp_kv_f32: DeviceBuf<f32>,
    /// `[B, 512]`
    pub comp_sc_f32: DeviceBuf<f32>,
    /// `[B, 512]`
    pub comp_latent: DeviceBuf<u16>,
    /// `[B, 128]`
    pub idx_k_raw_f32: DeviceBuf<f32>,
    /// `[B, 4096]`
    pub idx_q_bf16: DeviceBuf<u16>,
    /// `[B, 32]`
    pub idx_w_f32: DeviceBuf<f32>,
    /// [B, `max_seq_len`] (64 MiB HBM at B=16, 1M)
    pub idx_score_scratch: DeviceBuf<f32>,
    /// [B, `max_seq_len` / 8] (8 MiB HBM for Layer 20)
    pub cand_block_scores: DeviceBuf<f32>,
    /// `[B, 2048]` (128 KiB HBM for Layers 24/28/32/36)
    pub cand_blocks: DeviceBuf<i32>,
    /// Active compressed KV & Lightning Indexer storage dtype (`Bf16` vs official `Fp4`).
    pub kv_dtype: KvDtype,
    /// 4 KV sources in ATS Grace UVA (`Bf16` mode): `[max_kv_slots, max_comp_len[src], 512]`
    pub compress_kv: Vec<UvaAtsBuf<u16>>,
    /// 4 NVFP4 KV sources in ATS Grace UVA (`Fp4` mode): `[max_kv_slots, max_comp_len[src], 256]`
    pub compress_kv_fp4: Vec<UvaAtsBuf<u8>>,
    /// 4 NVFP4 KV scale factors in ATS Grace UVA (`Fp4` mode): `[max_kv_slots, max_comp_len[src], 32]` (E4M3 per 16)
    pub compress_kv_sf: Vec<UvaAtsBuf<u8>>,
    /// `[524288, 524288, 524288, 1048576]`
    pub compress_max_lens: [usize; 4],
    /// 4 owners in ATS Grace UVA (`Bf16` mode): `[max_kv_slots, max_comp_len[src], 128]`
    pub index_k: Vec<UvaAtsBuf<u16>>,
    /// 4 MXFP4 owners in ATS Grace UVA (`Fp4` mode): `[max_kv_slots, max_comp_len[src], 64]`
    pub index_k_fp4: Vec<UvaAtsBuf<u8>>,
    /// 4 MXFP4 owner scale factors in ATS Grace UVA (`Fp4` mode): `[max_kv_slots, max_comp_len[src], 4]` (UE8M0 per 32)
    pub index_k_sf: Vec<UvaAtsBuf<u8>>,
    /// 3 ratio=2 sources: `[max_kv_slots, 32, 512]`
    pub comp_kv_state: Vec<DeviceBuf<f32>>,
    /// 3 ratio=2 sources: `[max_kv_slots, 32, 512]`
    pub comp_sc_state: Vec<DeviceBuf<f32>>,
}

impl ScratchBuffers {
    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    /// Allocates the per-step scratch set: activations, paged KV scratch, staging buffers and the
    /// prefill stage banks, in one `HBM3e`/`Uva` budget.
    ///
    /// # Errors
    ///
    /// Fails when `max_batch` leaves `1..=MAX_RUNNER_TOKENS` or `max_kv_slots` leaves
    /// `1..=max_batch`, and propagates the `HBM3e`/`Uva` allocator error of any buffer that cannot
    /// be sized.
    pub fn alloc(
        num_layers: usize,
        max_batch: usize,
        max_kv_slots: usize,
        vocab_size: usize,
        kv_dtype: KvDtype,
    ) -> Result<Self> {
        ensure!(
            max_batch > 0 && max_batch <= MAX_RUNNER_TOKENS,
            "ScratchBuffers::alloc max_batch ({max_batch}) must be in 1..={MAX_RUNNER_TOKENS}"
        );
        ensure!(
            max_kv_slots > 0 && max_kv_slots <= max_batch,
            "ScratchBuffers::alloc max_kv_slots ({max_kv_slots}) must be in 1..={max_batch}"
        );
        let d = ds41::HIDDEN_SIZE;
        let hc = ds41::HC_MULT;
        let inter = ds41::MOE_INTERMEDIATE_SIZE;
        let q_dim = ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM;
        let o_dim = ds41::O_GROUPS * ds41::O_LORA_RANK;
        let full = num_layers > 1;
        let max_seq_len = if full { GB300_ACTUAL_MAX_CONTEXT_TOKENS } else { 128 };
        let compress_max_lens = [
            max_seq_len / 2,
            max_seq_len / 2,
            max_seq_len / 2,
            max_seq_len,
        ];
        let mut compress_kv = Vec::new();
        let mut compress_kv_fp4 = Vec::new();
        let mut compress_kv_sf = Vec::new();
        let mut index_k = Vec::new();
        let mut index_k_fp4 = Vec::new();
        let mut index_k_sf = Vec::new();
        let mut comp_kv_state = Vec::new();
        let mut comp_sc_state = Vec::new();
        if full {
            for (src, &clen) in compress_max_lens.iter().enumerate() {
                match kv_dtype {
                    KvDtype::Bf16 => {
                        compress_kv.push(UvaAtsBuf::alloc(max_kv_slots * clen * ds41::HEAD_DIM)?);
                        index_k.push(UvaAtsBuf::alloc(max_kv_slots * clen * ds41::INDEX_HEAD_DIM)?);
                    }
                    KvDtype::Fp4 => {
                        compress_kv_fp4.push(UvaAtsBuf::alloc(
                            max_kv_slots * clen * COMP_KV_FP4_BYTES_PER_POS,
                        )?);
                        compress_kv_sf.push(UvaAtsBuf::alloc(
                            max_kv_slots * clen * COMP_KV_SF_BYTES_PER_POS,
                        )?);
                        index_k_fp4.push(UvaAtsBuf::alloc(
                            max_kv_slots * clen * INDEX_K_FP4_BYTES_PER_POS,
                        )?);
                        index_k_sf.push(UvaAtsBuf::alloc(
                            max_kv_slots * clen * INDEX_K_SF_BYTES_PER_POS,
                        )?);
                    }
                }
                if src < 3 {
                    comp_kv_state.push(DeviceBuf::alloc(
                        max_kv_slots * COMP_STATE_RING * ds41::HEAD_DIM,
                    )?);
                    comp_sc_state.push(DeviceBuf::alloc(
                        max_kv_slots * COMP_STATE_RING * ds41::HEAD_DIM,
                    )?);
                }
            }
        }
        let max_cand_blocks = if full {
            max_seq_len.div_ceil(ds41::CANDIDATE_BLOCK_SIZE)
        } else {
            1
        };

        Ok(Self {
            max_batch,
            max_kv_slots,
            h_hc: DeviceBuf::alloc(max_batch * hc * d)?,
            h_hc_alt: DeviceBuf::alloc(max_batch * hc * d)?,
            h_flat: DeviceBuf::alloc(max_batch * d)?,
            h_norm: DeviceBuf::alloc(max_batch * d)?,
            pre_mix: DeviceBuf::alloc(max_batch * hc)?,
            post_mix: DeviceBuf::alloc(max_batch * hc)?,
            comb_mix: DeviceBuf::alloc(max_batch * hc * hc)?,
            next_pre_mix: DeviceBuf::alloc(max_batch * hc)?,
            qr: DeviceBuf::alloc(max_batch * (ds41::Q_LORA_RANK + ds41::HEAD_DIM))?,
            q: DeviceBuf::alloc(max_batch * q_dim)?,
            kv_cur: DeviceBuf::alloc(max_batch * ds41::HEAD_DIM)?,
            attn_out: DeviceBuf::alloc(max_batch * q_dim)?,
            o_lora: DeviceBuf::alloc(max_batch * o_dim)?,
            sub_out: DeviceBuf::alloc(max_batch * d)?,
            gate_logits: DeviceBuf::alloc(max_batch * ds41::N_ROUTED_EXPERTS)?,
            moe_weights: DeviceBuf::alloc(max_batch * ds41::NUM_EXPERTS_PER_TOK)?,
            moe_indices: DeviceBuf::alloc(max_batch * ds41::NUM_EXPERTS_PER_TOK)?,
            ffn_gate: DeviceBuf::alloc(max_batch * inter * 2)?,
            ffn_up: DeviceBuf::alloc(max_batch * inter)?,
            ffn_act: DeviceBuf::alloc(max_batch * inter)?,
            moe_act: DeviceBuf::alloc(max_batch * ds41::NUM_EXPERTS_PER_TOK * inter)?,
            sub_out_f32: DeviceBuf::alloc(max_batch * d)?,
            moe_w2_partial_f32: DeviceBuf::alloc(max_batch * ds41::NUM_EXPERTS_PER_TOK * d)?,
            moe_group_ws: DeviceBuf::alloc(8192)?,
            expert_out: DeviceBuf::alloc(max_batch * d)?,
            window_kv: DeviceBuf::alloc(
                num_layers * max_kv_slots * WINDOW_RING_CAP * ds41::HEAD_DIM,
            )?,
            logits: DeviceBuf::alloc(max_batch * vocab_size)?,
            local_logits: DeviceBuf::alloc(max_batch * vocab_size.div_ceil(2))?,
            d_local_argmax_val: DeviceBuf::alloc(max_batch)?,
            d_local_argmax_idx: DeviceBuf::alloc(max_batch)?,
            out_ids: UvaPinnedBuf::alloc(max_batch)?,
            d_sample_temps: UvaPinnedBuf::alloc(max_batch)?,
            d_sample_top_ps: UvaPinnedBuf::alloc(max_batch)?,
            d_sample_rng_u: UvaPinnedBuf::alloc(max_batch)?,
            d_logit_mask: UvaPinnedBuf::alloc(
                max_batch.max(16) * crate::structured::LOGIT_MASK_WORDS,
            )?,
            d_token_ids: UvaPinnedBuf::alloc(max_batch)?,
            d_pos_ids: UvaPinnedBuf::alloc(max_batch)?,
            d_token_ids_dev: DeviceBuf::alloc(max_batch)?,
            d_pos_ids_dev: DeviceBuf::alloc(max_batch)?,
            d_seq_slots_dev: DeviceBuf::alloc(max_batch)?,
            d_init_pre: DeviceBuf::alloc(max_batch * hc)?,
            d_win_idxs: DeviceBuf::alloc(max_batch * 8)?,
            d_layer_uva_miss: {
                let mut m = UvaPinnedBuf::alloc(num_layers.max(1) * 8)?;
                m.as_mut_slice().fill(-1);
                m
            },
            d_layer_used_mask: {
                let mut u = UvaPinnedBuf::alloc(num_layers.max(1) * 6)?;
                u.as_mut_slice().fill(0);
                u
            },
            max_seq_len,
            d_seq_slots: UvaPinnedBuf::alloc(max_batch)?,
            d_active_topk_idxs: DeviceBuf::alloc(max_batch * (ds41::SLIDING_WINDOW + ds41::INDEX_TOPK))?,
            engram_emb_uva: [
                UvaPinnedBuf::alloc(if full { max_batch * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM } else { 1 })?,
                UvaPinnedBuf::alloc(if full { max_batch * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM } else { 1 })?,
            ],
            engram_emb_dev: None,
            d_engram_ready: {
                let mut f = UvaPinnedBuf::alloc(2)?;
                f.as_mut_slice().fill(0);
                f
            },
            d_engram_expected: {
                let mut f = UvaPinnedBuf::alloc(1)?;
                f.as_mut_slice().fill(0);
                f
            },
            engram_kv_proj: DeviceBuf::alloc(if full { max_batch * (hc + 1) * d } else { 1 })?,
            qr_norm: DeviceBuf::alloc(max_batch * ds41::Q_LORA_RANK)?,
            comp_kv_f32: DeviceBuf::alloc(max_batch * ds41::HEAD_DIM)?,
            comp_sc_f32: DeviceBuf::alloc(max_batch * ds41::HEAD_DIM)?,
            comp_latent: DeviceBuf::alloc(max_batch * ds41::HEAD_DIM)?,
            idx_k_raw_f32: DeviceBuf::alloc(max_batch * ds41::INDEX_HEAD_DIM)?,
            idx_q_bf16: DeviceBuf::alloc(max_batch * ds41::INDEX_N_HEADS * ds41::INDEX_HEAD_DIM)?,
            idx_w_f32: DeviceBuf::alloc(max_batch * ds41::INDEX_N_HEADS)?,
            idx_score_scratch: DeviceBuf::alloc(max_batch * max_seq_len)?,
            cand_block_scores: DeviceBuf::alloc(max_batch * max_cand_blocks)?,
            cand_blocks: DeviceBuf::alloc(if full {
                max_batch * ds41::CANDIDATE_TOPK_BLOCKS
            } else {
                1
            })?,
            kv_dtype,
            compress_kv,
            compress_kv_fp4,
            compress_kv_sf,
            compress_max_lens,
            index_k,
            index_k_fp4,
            index_k_sf,
            comp_kv_state,
            comp_sc_state,
        })
    }

    /// Return the active `[B, 6144]` BF16 Engram embedding pointer for `eng_idx` (`0` or `1`):
    /// local GDDR7 when `use_gpu_dev` is active, otherwise pinned UVA fallback.
    #[inline]
    pub fn engram_emb_ptr(&self, eng_idx: usize, use_gpu_dev: bool) -> *const u16 {
        if use_gpu_dev
            && let Some(ref dev) = self.engram_emb_dev
        {
            return dev[eng_idx].as_ptr();
        }
        self.engram_emb_uva[eng_idx].as_ptr()
    }

    /// Stages `[token_ids, pos_ids]` from pinned host staging into GDDR7 device mirrors on
    /// `stream` (100% CUDA Graph capturable; eliminates uncached multi-GPU `PCIe` reads across
    /// all 40 layers on SM120).
    ///
    /// # Errors
    /// Propagates any CUDA async H2D memcpy error or bounds mismatch.
    pub fn stage_step_meta_to_dev(&self, b: usize, stream: &CudaStream) -> Result<()> {
        ensure!(
            b <= self.d_token_ids.len() && b <= self.d_pos_ids.len(),
            "stage_step_meta_to_dev b={b} exceeds scratch capacity {}",
            self.d_token_ids.len()
        );
        let bytes = b * 4;
        if bytes == 0 {
            return Ok(());
        }
        let s = stream.raw();
        check_cuda(
            // SAFETY: pinned host staging and GDDR7 device mirror are both live and sized `>= b`.
            unsafe {
                ffi::ds_cuda_memcpy_h2d(
                    self.d_token_ids_dev.as_ptr().cast_mut().cast(),
                    self.d_token_ids.as_ptr().cast(),
                    bytes,
                    s,
                )
            },
            "stage_token_ids_h2d",
        )?;
        check_cuda(
            // SAFETY: pinned host staging and GDDR7 device mirror are both live and sized `>= b`.
            unsafe {
                ffi::ds_cuda_memcpy_h2d(
                    self.d_pos_ids_dev.as_ptr().cast_mut().cast(),
                    self.d_pos_ids.as_ptr().cast(),
                    bytes,
                    s,
                )
            },
            "stage_pos_ids_h2d",
        )?;
        Ok(())
    }

    /// Stages `[token_ids, pos_ids, seq_slots]` into GDDR7 device mirrors on `stream`.
    ///
    /// # Errors
    /// Propagates any CUDA async H2D memcpy error or bounds mismatch.
    pub fn stage_real_step_meta_to_dev(&self, b: usize, stream: &CudaStream) -> Result<()> {
        self.stage_step_meta_to_dev(b, stream)?;
        ensure!(
            b <= self.d_seq_slots.len(),
            "stage_real_step_meta_to_dev b={b} exceeds seq_slots capacity {}",
            self.d_seq_slots.len()
        );
        let bytes = b * 4;
        if bytes == 0 {
            return Ok(());
        }
        check_cuda(
            // SAFETY: pinned host staging and GDDR7 device mirror are both live and sized `>= b`.
            unsafe {
                ffi::ds_cuda_memcpy_h2d(
                    self.d_seq_slots_dev.as_ptr().cast_mut().cast(),
                    self.d_seq_slots.as_ptr().cast(),
                    bytes,
                    stream.raw(),
                )
            },
            "stage_seq_slots_h2d",
        )?;
        Ok(())
    }
}

/// Double-buffered Grace UVA pinned input bank for zero-bubble pipelined large-chunk prefill (0 HBM).
#[derive(Debug)]
pub struct PrefillInputBank {
    /// [`max_m`]
    pub d_token_ids: UvaPinnedBuf<u32>,
    /// [`max_m`]
    pub d_pos_ids: UvaPinnedBuf<i32>,
    /// [`max_m`]
    pub d_seq_slots: UvaPinnedBuf<i32>,
    /// [`max_m`] GDDR7 device mirror of `d_token_ids` (zero `PCIe` reads across 40 prefill layers)
    pub d_token_ids_dev: DeviceBuf<u32>,
    /// [`max_m`] GDDR7 device mirror of `d_pos_ids` (zero `PCIe` reads across 40 prefill layers)
    pub d_pos_ids_dev: DeviceBuf<i32>,
    /// [`max_m`] GDDR7 device mirror of `d_seq_slots` (zero `PCIe` reads across 40 prefill layers)
    pub d_seq_slots_dev: DeviceBuf<i32>,
    /// [`max_m` * 6144] x 2 (pinned UVA fallback; `None` when GPU Engram cache is active -> saves 1.50 GiB pinned RAM)
    pub engram_emb_uva: Option<[UvaPinnedBuf<u16>; 2]>,
    /// [`max_m` * 6144] x 2 (local 1.8 TB/s GDDR7 target for Sharded Hot-Engram Cache)
    pub engram_emb_dev: Option<[DeviceBuf<u16>; 2]>,
    /// Event signalled once this bank's staged input has been consumed.
    pub done_ev: CudaEvent,
    /// Event signalled right after Layer 14 finishes reading `engram_emb_dev` (25 layers earlier than `done_ev`).
    pub engram_done_ev: CudaEvent,
    /// Reports whether this bank currently holds an in-flight prefill.
    pub in_flight: bool,
    /// `EncodedImage` UVA handles retained until `done_ev`/`stream` sync completes (CRIT-2).
    pub in_flight_images: Vec<crate::vision::EncodedImage>,
}

impl PrefillInputBank {
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "single toggle controls optional UVA Engram staging allocation"
    )]
    fn alloc(max_m: usize, alloc_engram_uva: bool) -> Result<Self> {
        let eng_elems = max_m * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM;
        let engram_emb_uva = if alloc_engram_uva {
            Some([UvaPinnedBuf::alloc(eng_elems)?, UvaPinnedBuf::alloc(eng_elems)?])
        } else {
            None
        };
        Ok(Self {
            d_token_ids: UvaPinnedBuf::alloc(max_m)?,
            d_pos_ids: UvaPinnedBuf::alloc(max_m)?,
            d_seq_slots: UvaPinnedBuf::alloc(max_m)?,
            d_token_ids_dev: DeviceBuf::alloc(max_m)?,
            d_pos_ids_dev: DeviceBuf::alloc(max_m)?,
            d_seq_slots_dev: DeviceBuf::alloc(max_m)?,
            engram_emb_uva,
            engram_emb_dev: None,
            done_ev: CudaEvent::new()?,
            engram_done_ev: CudaEvent::new()?,
            in_flight: false,
            in_flight_images: Vec::new(),
        })
    }

    /// Stages `[token_ids, pos_ids, seq_slots]` for `k` tokens into GDDR7 device mirrors on `stream`.
    ///
    /// # Errors
    /// Propagates any CUDA async H2D memcpy error or bounds mismatch.
    pub fn stage_meta_to_dev(&self, k: usize, stream: &CudaStream) -> Result<()> {
        ensure!(
            k <= self.d_token_ids.len()
                && k <= self.d_pos_ids.len()
                && k <= self.d_seq_slots.len(),
            "stage_meta_to_dev k={k} exceeds PrefillInputBank capacity {}",
            self.d_token_ids.len()
        );
        let bytes = k * 4;
        if bytes == 0 {
            return Ok(());
        }
        let s = stream.raw();
        check_cuda(
            // SAFETY: pinned host staging and GDDR7 device mirror are both live and sized `>= k`.
            unsafe {
                ffi::ds_cuda_memcpy_h2d(
                    self.d_token_ids_dev.as_ptr().cast_mut().cast(),
                    self.d_token_ids.as_ptr().cast(),
                    bytes,
                    s,
                )
            },
            "prefill_stage_token_ids_h2d",
        )?;
        check_cuda(
            // SAFETY: pinned host staging and GDDR7 device mirror are both live and sized `>= k`.
            unsafe {
                ffi::ds_cuda_memcpy_h2d(
                    self.d_pos_ids_dev.as_ptr().cast_mut().cast(),
                    self.d_pos_ids.as_ptr().cast(),
                    bytes,
                    s,
                )
            },
            "prefill_stage_pos_ids_h2d",
        )?;
        check_cuda(
            // SAFETY: pinned host staging and GDDR7 device mirror are both live and sized `>= k`.
            unsafe {
                ffi::ds_cuda_memcpy_h2d(
                    self.d_seq_slots_dev.as_ptr().cast_mut().cast(),
                    self.d_seq_slots.as_ptr().cast(),
                    bytes,
                    s,
                )
            },
            "prefill_stage_seq_slots_h2d",
        )?;
        Ok(())
    }

    /// Ensure the pinned UVA Engram fallback buffers exist (used when GPU Engram cache is inactive).
    ///
    /// # Errors
    /// Propagates CUDA pinned host allocation errors.
    pub fn ensure_engram_uva(&mut self, max_m: usize) -> Result<()> {
        if self.engram_emb_uva.is_none() {
            let eng_elems = max_m * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM;
            self.engram_emb_uva = Some([
                UvaPinnedBuf::alloc(eng_elems)?,
                UvaPinnedBuf::alloc(eng_elems)?,
            ]);
        }
        Ok(())
    }

    /// Return the active `[M, 6144]` BF16 Engram embedding pointer for `eng_idx` (`0` or `1`).
    ///
    /// # Panics
    /// Panics if `use_gpu_dev` is false and `engram_emb_uva` was not allocated.
    #[inline]
    pub fn engram_emb_ptr(&self, eng_idx: usize, use_gpu_dev: bool) -> *const u16 {
        if use_gpu_dev
            && let Some(ref dev) = self.engram_emb_dev
        {
            return dev[eng_idx].as_ptr();
        }
        self.engram_emb_uva
            .as_ref()
            .expect("engram_emb_uva allocated when GPU Engram cache is inactive")[eng_idx]
            .as_ptr()
    }
}

/// Dedicated reusable large-chunk prefill scratch (`PREFILL_MAX_M = 4096`, `PREFILL_ATTN_STRIP_M = 512`).
/// Uses ~588 MiB `HBM3e` for activations (aliasing `moe_a_f16`+`moe_act_f16` inside dead `h_hc` during `MoE`
/// and `dspark_main_hidden` inside dead `cand_blocks` at layers 37..39) plus an adaptive multi-bank
/// Copy-Engine HBM staging ring (`2..=12` banks x `4` experts, dynamically sized from free HBM while
/// always leaving >= 384 MiB safety headroom) so cold Grace-C2C copies hide deeply behind HBM `MoE`!
#[derive(Debug)]
pub struct PrefillScratch {
    /// Largest `M` (prefill strip rows) the prefill scratch was sized for.
    pub max_m: usize,
    /// Strip row count (`M`) the current prefill runs.
    pub strip_m: usize,
    /// `[max_m, 4, 5120]` `BF16` (160 MiB at M=4096). Also aliases `moe_a_f16` `[0..max_m*5120)` and
    /// `moe_act_f16` `[max_m*5120..max_m*(5120+6*2304))` during routed `MoE` when `h_a` is dead!
    pub h_hc: DeviceBuf<u16>,
    /// `[4096, 4, 5120]` (160.0 MiB)
    pub h_hc_alt: DeviceBuf<u16>,
    /// `[4096, 5120]`    (40.0 MiB)
    pub h_norm: DeviceBuf<u16>,
    /// `[4096, 4]`
    pub pre_mix: DeviceBuf<f32>,
    /// `[4096, 4]`
    pub post_mix: DeviceBuf<f32>,
    /// `[4096, 16]`
    pub comb_mix: DeviceBuf<f32>,
    /// `[4096, 4]`
    pub next_pre_mix: DeviceBuf<f32>,
    /// `[4096, 4]`
    pub d_init_pre: DeviceBuf<f32>,
    // 512-token strip-sized attention/Engram/shared buffers (0 extra HBM vs M=512!):
    /// `[512, 1792]`     (1.75 MiB)
    pub qr: DeviceBuf<u16>,
    /// `[512, 1280]`     (1.25 MiB)
    pub qr_norm: DeviceBuf<u16>,
    /// `[512, 32768]`    (32.0 MiB: attn Q or Engram `kv_proj`)
    pub q_or_shared: DeviceBuf<u16>,
    /// `[512, 8192]`     (8.0 MiB)
    pub o_lora: DeviceBuf<u16>,
    /// `[512, 4608]`     (4.5 MiB)
    pub ffn_gate: DeviceBuf<u16>,
    /// `[512, 512]`
    pub comp_kv_f32: DeviceBuf<f32>,
    /// `[512, 512]`
    pub comp_sc_f32: DeviceBuf<f32>,
    /// `[512, 512]`
    pub comp_latent: DeviceBuf<u16>,
    /// `[512, 128]`
    pub idx_k_raw_f32: DeviceBuf<f32>,
    /// `[512, 4096]`     (4.0 MiB)
    pub idx_q_bf16: DeviceBuf<u16>,
    /// `[512, 32]`
    pub idx_w_f32: DeviceBuf<f32>,
    // Full-chunk M<=8192 MoE & cross-layer attention index buffers (sub_out & gate_logits stay strip-sized!):
    /// `[512, 5120]`     (5.0 MiB; shared expert streams into `sub_out_f32`!)
    pub sub_out: DeviceBuf<u16>,
    /// `[8192, 5120]`    (160.0 MiB)
    pub sub_out_f32: DeviceBuf<f32>,
    /// `[512, 384]`      (0.75 MiB; router runs in <=512 strips!)
    pub gate_logits: DeviceBuf<f32>,
    /// `[8192, 6]`
    pub moe_weights: DeviceBuf<f32>,
    /// `[8192, 6]`
    pub moe_indices: DeviceBuf<i32>,
    /// `[65536]`
    pub moe_group_ws: DeviceBuf<i32>,
    /// `[1024, 512]`     (1.0 MiB rolling ring!)
    pub prefill_win_kv: DeviceBuf<u16>,
    /// `[8192, 640]`   (20.0 MiB)
    pub d_active_topk_idxs: DeviceBuf<i32>,
    /// `[8192, 2048]` i32 (64.0 MiB, live L20..L36). Also aliases `dspark_main_hidden`
    /// (`[512, 3, 5120]` `BF16` = 15.0 MiB) at layers 37..39 after L36 finishes!
    pub cand_blocks: DeviceBuf<i32>,
    // Adaptive multi-bank HBM cold-expert Copy-Engine staging ring (`cold_stage_banks * cold_stage_per_bank * EXP_STRIDE`)
    /// Grace slab holding cold-expert weights DMA-ed ahead of the strip.
    pub cold_stage_slab: Option<DeviceBuf<u8>>,
    /// Number of `DMA` stage banks inside `cold_stage_slab`.
    pub cold_stage_banks: usize,
    /// Byties each `DMA` stage bank holds.
    pub cold_stage_per_bank: usize,
    /// Event signalled once the per-strip expert routes are avaiable on the devic.
    pub ev_routes_ready: CudaEvent,
    /// One event per stage bank, signalled when its `H2D` `DMA` completes.
    pub ev_stage_dma_done: Vec<CudaEvent>,
    /// One event per stage bank, signalled when its compute finished.
    pub ev_stage_comp_done: Vec<CudaEvent>,
    /// Monotonic cross-layer & cross-chunk cold-stage ring cursor + per-bank armed flags
    /// (verified by `specs/Gb300Engine.tla`: prevents L+1 `swap_stream` overwriting L's bank).
    pub stage_bank_cursor: AtomicUsize,
    /// Per-bank flags marking a stage bank as in use by an in-flight strip.
    pub stage_bank_used: Vec<AtomicBool>,
    // Grace UVA pinned staging (0 HBM! 2-bank ping-pong removes inter-chunk stream.sync stalls!)
    /// `[1 + 3 * 384]` ATS cold-expert tile metadata
    pub d_cold_meta_uva: UvaPinnedBuf<i32>,
    /// `[512]` (all zeros)
    pub d_zero_slots: UvaPinnedBuf<i32>,
    /// Double-buffered prefill token and position staging.
    pub input_banks: [PrefillInputBank; 2],
    /// Index of the input bank the next prefill writes.
    pub input_bank_idx: usize,
    /// Engram gathers prefetched ahead of the strip.
    pub prefetched_engram: Option<PrefetchedEngram>,
    /// `HBM3e` bytys the prefill scratch occupies.
    pub approx_hbm_bytes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Engram gathers prefetched for one input bank ahead of the prefill strip.
pub struct PrefetchedEngram {
    /// Index of the input bank the prefetch ran for.
    pub bank_idx: usize,
    /// Sequence slot the prefetched tokens belong to.
    pub seq_slot: i32,
    /// Promt position the prefetched token range starts at.
    pub start_pos: usize,
    /// Number of tokens in the prefetched range.
    pub len: usize,
    /// Engram history the prefetch was computed against.
    pub init_hist: [i64; 3],
    /// Hash of the prefetched token range, used to validate the reuse.
    pub tokens_hash: u64,
}

#[inline]
fn hash_prefill_tokens(tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &t in tokens {
        h ^= u64::from(t);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

impl PrefillScratch {
    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    /// Allocates the prefill scratch: strip activations, the double-buffered input staging, the
    /// cold-expert `DMA` stage banks and their event pairs.
    ///
    /// # Errors
    ///
    /// Fails when `max_m` leaves `1..=PREFILL_MAX_M`, and propagates the `HBM3e` allocator error of
    /// any buffer that cannot be sized.
    pub fn alloc(max_m: usize, need_cold_stage: bool, stream: &CudaStream) -> Result<Self> {
        ensure!(
            max_m > 0 && max_m <= PREFILL_MAX_M,
            "PrefillScratch::alloc max_m ({max_m}) must be in 1..={PREFILL_MAX_M}"
        );
        let strip_m = max_m.min(PREFILL_ATTN_STRIP_M);
        let d = ds41::HIDDEN_SIZE;
        let hc = ds41::HC_MULT;
        let inter = ds41::MOE_INTERMEDIATE_SIZE;
        let q_dim = ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM;
        let o_dim = ds41::O_GROUPS * ds41::O_LORA_RANK;
        let shared_elems = (strip_m * q_dim).max(strip_m * (hc + 1) * d);

        // Verify non-overlapping alias capacities at allocation time.
        let hc_elems = max_m * hc * d;
        let moe_alias_elems = max_m * d + max_m * ds41::NUM_EXPERTS_PER_TOK * inter;
        ensure!(
            moe_alias_elems <= hc_elems,
            "h_hc alias overflow: moe_alias_elems={moe_alias_elems} > hc_elems={hc_elems}"
        );
        let cand_bytes = max_m * ds41::CANDIDATE_TOPK_BLOCKS * std::mem::size_of::<i32>();
        let dspark_hidden_bytes = PREFILL_DSPARK_TAIL_M.min(max_m) * 3 * d * std::mem::size_of::<u16>();
        let cand_elems = cand_bytes.max(dspark_hidden_bytes).div_ceil(std::mem::size_of::<i32>());
        let group_ws_elems = 65_536usize;

        let est_act_bytes =
            (hc_elems * 2) * 2
            + max_m * d * 2       // h_norm
            + strip_m * d * 2     // sub_out (strip-sized!)
            + max_m * d * 4       // sub_out_f32
            + max_m * (4 + 4 + 16 + 4 + 4) * 4
            + strip_m * (ds41::Q_LORA_RANK + ds41::HEAD_DIM + ds41::Q_LORA_RANK) * 2
            + shared_elems * 2
            + strip_m * o_dim * 2
            + strip_m * inter * 2 * 2
            + strip_m * ds41::N_ROUTED_EXPERTS * 4 // gate_logits (strip-sized!)
            + max_m * ds41::NUM_EXPERTS_PER_TOK * 8
            + group_ws_elems * 4
            + PREFILL_WIN_RING * ds41::HEAD_DIM * 2
            + strip_m * (ds41::HEAD_DIM * 10 + ds41::INDEX_HEAD_DIM * 4 + ds41::INDEX_N_HEADS * ds41::INDEX_HEAD_DIM * 2 + ds41::INDEX_N_HEADS * 4)
            + max_m * (ds41::SLIDING_WINDOW + ds41::INDEX_TOPK) * 4
            + cand_elems * 4;

        // Pre-check free HBM before allocating large M (> 4096) so we strictly preserve
        // >= PREFILL_HBM_RESERVE_BYTES (384 MiB) + at least 2 full 4-expert Copy-Engine staging banks!
        if max_m > 4096 {
            let mut free_pre = 0usize;
            let mut total_pre = 0usize;
            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
            let _ = unsafe { ffi::ds_cuda_mem_info(&raw mut free_pre, &raw mut total_pre) };
            let min_stage = if need_cold_stage {
                2 * PREFILL_STAGE_MAX_PER_BANK * EXP_STRIDE
            } else {
                0
            };
            let need = est_act_bytes + min_stage + PREFILL_HBM_RESERVE_BYTES;
            ensure!(
                free_pre >= need,
                "PrefillScratch max_m={max_m} requires {:.1} MiB (act={:.1} + 2x4 stage={:.1} + reserve=384) > free {:.1} MiB",
                size_f64(need) / (1024.0 * 1024.0),
                size_f64(est_act_bytes) / (1024.0 * 1024.0),
                size_f64(min_stage) / (1024.0 * 1024.0),
                size_f64(free_pre) / (1024.0 * 1024.0),
            );
        }

        let mut d_init_pre = DeviceBuf::<f32>::alloc(max_m * hc)?;
        let mut init_pre = Vec::with_capacity(max_m * hc);
        for _ in 0..max_m {
            init_pre.extend_from_slice(&[1.0f32, 0.0, 0.0, 0.0]);
        }
        d_init_pre.copy_from_host(&init_pre, stream)?;

        let mut d_zero_slots = UvaPinnedBuf::<i32>::alloc(strip_m)?;
        d_zero_slots.as_mut_slice().fill(0);
        let mut d_cold_meta_uva = UvaPinnedBuf::<i32>::alloc(1 + 3 * ds41::N_ROUTED_EXPERTS)?;
        d_cold_meta_uva.as_mut_slice().fill(0);

        let h_hc = DeviceBuf::alloc(hc_elems)?;
        let h_hc_alt = DeviceBuf::alloc(hc_elems)?;
        let h_norm = DeviceBuf::alloc(max_m * d)?;
        let pre_mix = DeviceBuf::alloc(max_m * hc)?;
        let post_mix = DeviceBuf::alloc(max_m * hc)?;
        let comb_mix = DeviceBuf::alloc(max_m * hc * hc)?;
        let next_pre_mix = DeviceBuf::alloc(max_m * hc)?;
        let qr = DeviceBuf::alloc(strip_m * (ds41::Q_LORA_RANK + ds41::HEAD_DIM))?;
        let qr_norm = DeviceBuf::alloc(strip_m * ds41::Q_LORA_RANK)?;
        let q_or_shared = DeviceBuf::alloc(shared_elems)?;
        let o_lora = DeviceBuf::alloc(strip_m * o_dim)?;
        let ffn_gate = DeviceBuf::alloc(strip_m * inter * 2)?;
        let comp_kv_f32 = DeviceBuf::alloc(strip_m * ds41::HEAD_DIM)?;
        let comp_sc_f32 = DeviceBuf::alloc(strip_m * ds41::HEAD_DIM)?;
        let comp_latent = DeviceBuf::alloc(strip_m * ds41::HEAD_DIM)?;
        let idx_k_raw_f32 = DeviceBuf::alloc(strip_m * ds41::INDEX_HEAD_DIM)?;
        let idx_q_bf16 = DeviceBuf::alloc(strip_m * ds41::INDEX_N_HEADS * ds41::INDEX_HEAD_DIM)?;
        let idx_w_f32 = DeviceBuf::alloc(strip_m * ds41::INDEX_N_HEADS)?;
        let sub_out = DeviceBuf::alloc(strip_m * d)?;
        let sub_out_f32 = DeviceBuf::alloc(max_m * d)?;
        let gate_logits = DeviceBuf::alloc(strip_m * ds41::N_ROUTED_EXPERTS)?;
        let moe_weights = DeviceBuf::alloc(max_m * ds41::NUM_EXPERTS_PER_TOK)?;
        let moe_indices = DeviceBuf::alloc(max_m * ds41::NUM_EXPERTS_PER_TOK)?;
        let moe_group_ws = DeviceBuf::alloc(group_ws_elems)?;
        let prefill_win_kv = DeviceBuf::alloc(PREFILL_WIN_RING * ds41::HEAD_DIM)?;
        let d_active_topk_idxs = DeviceBuf::alloc(max_m * (ds41::SLIDING_WINDOW + ds41::INDEX_TOPK))?;
        let cand_blocks = DeviceBuf::alloc(cand_elems)?;

        // Adaptive multi-bank HBM cold-expert Copy-Engine staging ring:
        // Query live free HBM, strictly keep PREFILL_HBM_RESERVE_BYTES (384 MiB) free, and size
        // 2..=12 ring banks of 4 experts each so swap_stream stays saturated across the full HBM MoE phase!
        let mut free_b = 0usize;
        let mut total_b = 0usize;
        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
        let _ = unsafe { ffi::ds_cuda_mem_info(&raw mut free_b, &raw mut total_b) };
        let avail_stage = free_b.saturating_sub(PREFILL_HBM_RESERVE_BYTES);
        let mut cold_stage_slab = None;
        let mut cold_stage_banks = 0usize;
        let mut cold_stage_per_bank = 0usize;

        if need_cold_stage {
            let bank8_bytes = PREFILL_STAGE_MAX_PER_BANK * EXP_STRIDE;
            let target_banks8 = (avail_stage / bank8_bytes).min(PREFILL_STAGE_MAX_BANKS);
            if target_banks8 >= 2 {
                for nb in (2..=target_banks8).rev() {
                    if let Ok(buf) = DeviceBuf::<u8>::alloc(nb * bank8_bytes) {
                        cold_stage_slab = Some(buf);
                        cold_stage_banks = nb;
                        cold_stage_per_bank = PREFILL_STAGE_MAX_PER_BANK;
                        break;
                    }
                }
            }
            if cold_stage_slab.is_none() {
                for &per_bank in &[8usize, 4usize, 2usize, 1usize] {
                    let bytes = 2 * per_bank * EXP_STRIDE;
                    if bytes <= avail_stage
                        && let Ok(buf) = DeviceBuf::<u8>::alloc(bytes) {
                            cold_stage_slab = Some(buf);
                            cold_stage_banks = 2;
                            cold_stage_per_bank = per_bank;
                            break;
                        }
                }
            }
        }

        let mut ev_stage_dma_done = Vec::with_capacity(cold_stage_banks);
        let mut ev_stage_comp_done = Vec::with_capacity(cold_stage_banks);
        for _ in 0..cold_stage_banks {
            ev_stage_dma_done.push(CudaEvent::new()?);
            ev_stage_comp_done.push(CudaEvent::new()?);
        }

        let approx_hbm_bytes = est_act_bytes + cold_stage_banks * cold_stage_per_bank * EXP_STRIDE;

        Ok(Self {
            max_m,
            strip_m,
            h_hc,
            h_hc_alt,
            h_norm,
            pre_mix,
            post_mix,
            comb_mix,
            next_pre_mix,
            d_init_pre,
            qr,
            qr_norm,
            q_or_shared,
            o_lora,
            ffn_gate,
            comp_kv_f32,
            comp_sc_f32,
            comp_latent,
            idx_k_raw_f32,
            idx_q_bf16,
            idx_w_f32,
            sub_out,
            sub_out_f32,
            gate_logits,
            moe_weights,
            moe_indices,
            moe_group_ws,
            prefill_win_kv,
            d_active_topk_idxs,
            cand_blocks,
            cold_stage_slab,
            cold_stage_banks,
            cold_stage_per_bank,
            ev_routes_ready: CudaEvent::new()?,
            ev_stage_dma_done,
            ev_stage_comp_done,
            stage_bank_cursor: AtomicUsize::new(0),
            stage_bank_used: (0..cold_stage_banks)
                .map(|_| AtomicBool::new(false))
                .collect(),
            d_cold_meta_uva,
            d_zero_slots,
            input_banks: {
                let alloc_uva = engram_gpu::configured_engram_gpu_num_sets() == 0;
                [
                    PrefillInputBank::alloc(max_m, alloc_uva)?,
                    PrefillInputBank::alloc(max_m, alloc_uva)?,
                ]
            },
            input_bank_idx: 0,
            prefetched_engram: None,
            approx_hbm_bytes,
        })
    }

    #[inline]
    /// Borrows the `[M, 5120]` `f16` view of `h_hc` that the `MoE` up projection reads.
    pub fn moe_a_f16_ptr(&self) -> *mut u16 {
        self.h_hc.as_ptr().cast_mut()
    }

    #[inline]
    /// Borrows the `[M, 5120]` `f16` activation view that fits behind `h_hc` in the same slab.
    pub fn moe_act_f16_ptr(&self) -> *mut u16 {
        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
        unsafe { self.h_hc.as_ptr().cast_mut().add(self.max_m * ds41::HIDDEN_SIZE) }
    }

    #[inline]
    /// Borrows the `[512, 3, 5120]` BF16 `DSpark` main-hidden view that aliases `cand_blocks`.
    pub fn dspark_main_hidden_ptr(&self) -> *mut u16 {
        self.cand_blocks.as_ptr().cast::<u16>().cast_mut()
    }
}

/// Compute compact `(score_stride, cand_block_stride, batch_tokens)` so large-chunk prefill strips
/// pack up to full `sub_m` (512) tokens into the existing `idx_score_scratch` (64 MiB) and
/// `cand_block_scores` (8 MiB) with zero extra `HBM3e`, while scaling down cleanly to 16 at 1M context.
pub(crate) fn prefill_indexer_compact_plan(
    max_pos_in_strip: usize,
    sub_m: usize,
    compress_ratio: usize,
    max_comp_len: usize,
    cand_mode: i32,
    score_scratch_elems: usize,
    cand_block_scores_elems: usize,
) -> (usize, usize, usize) {
    let comp_needed = ((max_pos_in_strip + 1) / compress_ratio.max(1))
        .min(max_comp_len)
        .max(1);
    let cand_span = ds41::CANDIDATE_TOPK_BLOCKS * ds41::CANDIDATE_BLOCK_SIZE;
    // Up to 40k compressed len, keep score_stride = comp_needed even in cand_mode == 2 so
    // native Blackwell tcgen05 M=128xN=256 shared-K scoring (3.85x faster than scattered
    // per-token candidate reads!) runs across 8 tokens/CTA while Stage 2 filters exact
    // candidate blocks; above 40k (incl. 64k..1M), cap to cand_span for O(1) scaling.
    let raw_score_stride = if cand_mode == 2 && comp_needed > 40_960 {
        cand_span
    } else {
        comp_needed
    };
    let score_stride = raw_score_stride
        .next_multiple_of(16)
        .min(max_comp_len.max(16));
    let raw_cand_stride = comp_needed.div_ceil(ds41::CANDIDATE_BLOCK_SIZE).max(1);
    let max_cand_blocks = max_comp_len.div_ceil(ds41::CANDIDATE_BLOCK_SIZE).max(1);
    let cand_block_stride = raw_cand_stride
        .next_multiple_of(16)
        .min(max_cand_blocks.max(16));

    let cap_scores = (score_scratch_elems / score_stride).max(1);
    let cap_cands = if cand_mode == 1 {
        (cand_block_scores_elems / cand_block_stride).max(1)
    } else {
        usize::MAX
    };
    let raw_batch = sub_m.min(cap_scores).min(cap_cands).max(1);
    let batch = if raw_batch == sub_m || raw_batch < 16 {
        raw_batch
    } else {
        raw_batch & !15
    };
    (score_stride, cand_block_stride, batch)
}

/// Decompose a count `rem` into power-of-2 strips capped at `cap` (matching pre-warmed cuBLASLt sizes).
#[cfg(test)]
#[inline]
pub(crate) fn prefill_strip_pow2(rem: usize, cap: usize) -> usize {
    let c = rem.min(cap);
    if c == 0 {
        return 0;
    }
    1usize << (usize::BITS - 1 - c.leading_zeros())
}

/// Tiered sparse checkpoint predicate covering full `1,048,576` tokens (`8,192` 128-token blocks):
/// - `block_idx < 128` (`0..16,384` tokens): capture every block (stride 1 = `128` tokens; `128` blocks).
/// - `128 <= block_idx < 1024` (`16,384..131,072` tokens): capture when `(block_idx + 1).is_multiple_of(16)`
///   (every `2,048` tokens, aligned at `18K, 20K, ..., 131,072`; `56` blocks).
/// - `1024 <= block_idx < 8192` (`131,072..1,048,576` tokens): capture when `(block_idx + 1).is_multiple_of(32)`
///   (every `4,096` tokens, aligned at `135,168, ..., 1,048,576`; `224` blocks).
///
/// Total max blocks per 1M snapshot = `408` (`~2.1 GiB` vs `5.5 GiB` dense at 131K).
#[inline]
pub(crate) const fn should_capture_win_block(block_idx: usize) -> bool {
    if block_idx < 128 {
        true
    } else if block_idx < 1024 {
        (block_idx + 1).is_multiple_of(16)
    } else if block_idx < MAX_PREFIX_WIN_BLOCKS_PER_SNAP {
        (block_idx + 1).is_multiple_of(32)
    } else {
        false
    }
}

/// Compute which tiered sparse 128-token `WindowBlock` indices complete during a prefill chunk
/// `[start_pos .. start_pos + k)` strictly before `prompt_len` (matching
/// `capture_prefill_window_block` semantics).
///
/// `existing_next_block` is the exclusive lower bound (`max_block_idx + 1`, or `0` if empty)
/// of blocks already captured or queued for this slot.
pub(crate) fn prefill_completed_window_blocks(
    existing_next_block: usize,
    start_pos: usize,
    k: usize,
    prompt_len: usize,
    max_blocks: usize,
) -> Vec<usize> {
    let end_pos = start_pos.saturating_add(k);
    // Only blocks with `b_end > start_pos` complete during this chunk, which automatically
    // guarantees `b_start = b_idx * 128 >= start_pos.saturating_sub(SLIDING_WINDOW)` so all
    // 128 tokens live in `prefill_win_kv`.
    let min_chunk_block = start_pos / PREFIX_WIN_BLOCK;
    let mut b_idx = existing_next_block.max(min_chunk_block);
    let mut blocks = Vec::new();
    while b_idx < max_blocks {
        let b_end = (b_idx + 1) * PREFIX_WIN_BLOCK;
        if b_end > end_pos || b_end >= prompt_len {
            break;
        }
        if should_capture_win_block(b_idx) {
            if blocks.len() >= MAX_WIN_BOUNCE_SLOTS {
                break;
            }
            blocks.push(b_idx);
        }
        b_idx += 1;
    }
    blocks
}

/// Determine whether a large-chunk prefill step `[start_pos .. start_pos + k)` needs `DSpark` KV seeding.
/// Needed when capturing 128-token prefix blocks (`mtp_window_kv`), when approaching `prompt_len`
/// (within `WINDOW_RING_CAP = 256` tokens), when approaching a shared-prefix `target`, or on final chunk.
#[cfg(test)]
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "the two flags are consumed as one seed-reuse condition at the call site; an enum would add a conversion at every caller without removing the branch"
)]
pub(crate) fn prefill_needs_dspark_seed(    start_pos: usize,
    k: usize,
    prompt_len: usize,
    target: Option<usize>,
    is_final: bool,
    has_pending_blocks: bool,
) -> bool {
    if is_final || has_pending_blocks {
        return true;
    }
    let end_pos = start_pos.saturating_add(k);
    if end_pos.saturating_add(WINDOW_RING_CAP) >= prompt_len {
        return true;
    }
    if let Some(t) = target
        && end_pos.saturating_add(WINDOW_RING_CAP) >= t {
            return true;
        }
    false
}

/// One `DSpark`-5 MTP draft transformer layer (`mtp.{0,1,2}`: dense weights + top-80 hot `MXFP4` experts in `HBM3e`, 48 cold in Grace UVA).
#[derive(Debug)]
pub struct DsparkLayerWeights {
    /// PRe-norm `BF16` weight `[5120]` of the attention branch.
    pub attn_norm: DeviceBuf<u16>,
    /// PRe-norm `BF16` weight `[5120]` of the routed-FFN branch.
    pub ffn_norm: DeviceBuf<u16>,
    /// Hyper-conection mix funtion `F32` of the attention branch.
    pub hc_attn_fn: DeviceBuf<f32>,
    /// Hyper-conection mix scale `F32` of the attention branch.
    pub hc_attn_scale: DeviceBuf<f32>,
    /// Hyper-conection mix base `F32` of the attention branch.
    pub hc_attn_base: DeviceBuf<f32>,
    /// Hyper-conection mix funtion `F32` of the routed-FFN branch.
    pub hc_ffn_fn: DeviceBuf<f32>,
    /// Hyper-conection mix scale `F32` of the routed-FFN branch.
    pub hc_ffn_scale: DeviceBuf<f32>,
    /// Hyper-conection mix base `F32` of the routed-FFN branch.
    pub hc_ffn_base: DeviceBuf<f32>,
    /// Up projection of the QKV attention branch (`FP8`).
    pub wq_a_kv: Fp8Weight,
    /// Key/value projection of the attention branch (`FP8`).
    pub wkv: Fp8Weight,
    /// QKV `QK`-norm `BF16` weight `[5120]`.
    pub q_norm: DeviceBuf<u16>,
    /// Down projection of the QKV attention branch (`FP8`).
    pub wq_b: Fp8Weight,
    /// KV-norm `BF16` weight `[512]`.
    pub kv_norm: DeviceBuf<u16>,
    /// PRe-computed attention sink logits `F32` `[64]`.
    pub attn_sink: DeviceBuf<f32>,
    /// Up projection of the attention output branch (`FP8`).
    pub wo_a: Fp8Weight,
    /// Down projection of the attention output branch (`FP8`).
    pub wo_b: Fp8Weight,
    /// Routor gate `BF16` weight `[128, 5120]`.
    pub gate_weight: DeviceBuf<u16>,
    /// Routor gate `F32` bias `[128]`.
    pub gate_bias: DeviceBuf<f32>,
    /// Fused gate/up projection of the shared expert (`FP8`).
    pub shared_w13: Fp8Weight,
    /// Down projection of the shared expert (`FP8`).
    pub shared_w2: Fp8Weight,
    /// One contiguous `HBM3e` slab holding the hot routed MTP experts of this layer.
    pub hbm_expert_slab: Option<DeviceBuf<u8>>,
    /// One contiguous Grace-`UVa` slab holding the cold routed MTP experts of this layer.
    pub uva_expert_slab: Option<UvaPinnedBuf<u8>>,
    /// Expert pointer indirection patched per step by `ds_patch_expert_tables`.
    pub expert_ptr_table: DeviceBuf<ffi::DsMxfp4ExpertPtrs>,
}

/// Input descriptor for one sequence participating in batched multi-stream `DSpark` decode (`B = 2..=4`).
#[derive(Debug)]
pub struct DsparkBatchItem {
    /// Sequence slot the row decodes for.
    pub seq_slot: i32,
    /// Absolute prompt position of the row's current token.
    pub pos: usize,
    /// Current token of the row.
    pub tok_cur: u32,
    /// Engram history snapshot the row's draft runs against.
    pub init_hist: [i64; 3],
    /// Output tokens the row may still emit.
    pub max_emit: usize,
    /// Keeps the row decoding past the end-of-sequence token.
    pub ignore_eos: bool,
    /// Temperature of the row's exact rejection sampling.
    pub temperature: f32,
    /// Top-p cutoff of the row's exact rejection sampling.
    pub top_p: f32,
    /// Per-row random state of the draft sampling.
    pub rng_state: u64,
}

/// Complete DeepSeek-V4.1 `DSpark`-5 (3-layer MTP) native draft engine on GB300 SM103.
#[derive(Debug)]
pub struct DsparkState {
    /// `[5120, 15360]` `FP8`
    pub main_proj: Fp8Weight,
    /// `[5120]` `BF16`
    pub main_norm: DeviceBuf<u16>,
    /// `[5120]` `BF16`
    pub final_norm: DeviceBuf<u16>,
    /// `[129280, 256]` `BF16`
    pub markov_embed: DeviceBuf<u16>,
    /// `[VOCAB_SIZE / tp_world_size, 256]` `BF16` (vocab-sharded on TP>1; full `[129280, 256]` on TP=1).
    pub markov_head: DeviceBuf<u16>,
    /// `[VOCAB_SIZE / tp_world_size]` `F32` exact row L2-norm upper bounds (`||h_v||_2 * 1.001 + 1e-4`) for bit-exact Cauchy-Schwarz Markov pruning.
    pub markov_head_norm: DeviceBuf<f32>,
    /// `[max_draft_b]` `U32` base logit argmax indices (`v0`) per draft position for pruned Markov argmax.
    pub d_base_v0: DeviceBuf<u32>,
    /// 3 MTP layers
    pub layers: Vec<DsparkLayerWeights>,
    /// [`max_batch`, 3 * 5120] `BF16`
    pub main_hidden: DeviceBuf<u16>,
    /// [`max_batch`, 5120] `BF16`
    pub main_x_raw: DeviceBuf<u16>,
    /// [`max_batch`, 5120] `BF16`
    pub main_x: DeviceBuf<u16>,
    /// [`max_batch`, 512] `BF16`
    pub main_kv_raw: DeviceBuf<u16>,
    /// `[3, max_kv_slots, 256, 512]` `BF16`
    pub window_kv: DeviceBuf<u16>,
    /// `[max_draft_b, 512]` `BF16`
    pub self_kv: DeviceBuf<u16>,
    /// [`max_batch`]
    pub d_seed_pos: UvaPinnedBuf<i32>,
    /// [`max_batch`]
    pub d_seed_slots: UvaPinnedBuf<i32>,
    /// `[max_draft_b]`
    pub d_draft_tids: UvaPinnedBuf<u32>,
    /// `[max_draft_b]`
    pub d_draft_pos: UvaPinnedBuf<i32>,
    /// `[max_draft_b]`
    pub d_draft_slots: UvaPinnedBuf<i32>,
    /// `[max_draft_streams]`
    pub d_start_pos: UvaPinnedBuf<i32>,
    /// [`max_batch`] GDDR7 mirror of `d_seed_pos`
    pub d_seed_pos_dev: DeviceBuf<i32>,
    /// [`max_batch`] GDDR7 mirror of `d_seed_slots`
    pub d_seed_slots_dev: DeviceBuf<i32>,
    /// `[max_draft_b]` GDDR7 mirror of `d_draft_tids`
    pub d_draft_tids_dev: DeviceBuf<u32>,
    /// `[max_draft_b]` GDDR7 mirror of `d_draft_pos`
    pub d_draft_pos_dev: DeviceBuf<i32>,
    /// `[max_draft_b]` GDDR7 mirror of `d_draft_slots`
    pub d_draft_slots_dev: DeviceBuf<i32>,
    /// `[max_draft_streams]` GDDR7 mirror of `d_start_pos`
    pub d_start_pos_dev: DeviceBuf<i32>,
    /// `[max_draft_b, 128 + 5]`
    pub d_topk_idxs: DeviceBuf<i32>,
    /// `[6, max_draft_streams]`: row `0`=`first_tok`, rows `1..=5`=draft`[0..5]`
    pub d_out_ids: UvaPinnedBuf<u32>,
    /// Persistent Markov-augmented draft logits `[5, vocab]` (2.47 MiB HBM) for B=1 rejection sampling.
    pub draft_logits: DeviceBuf<f32>,
    /// Multi-stream batched draft logits `[DSPARK_BATCH_MAX_DRAFT_LOGITS, vocab]` (`48` rows =
    /// 23.7 MiB HBM) for `B=2..=16` up to `verify_max_batch = 64` (max `nb * k_drafts` = `16 * 3 = 48`).
    pub draft_logits_batch: DeviceBuf<f32>,
    /// `[DSPARK_BATCH_MAX_DRAFT_LOGITS]`
    pub d_batch_draft_ids: UvaPinnedBuf<u32>,
    /// `[max_draft_streams]`
    pub d_prob_temp: UvaPinnedBuf<f32>,
    /// `[max_draft_streams]`
    pub d_prob_top_p: UvaPinnedBuf<f32>,
    /// `[max_draft_b]`
    pub d_prob_rng_u: UvaPinnedBuf<f32>,
    /// `[16 * 8]`: per-stream temp, `top_p`, `u_acc[0..5]`, `u_tail`
    pub d_reject_params: UvaPinnedBuf<f32>,
    /// `[16 * 6]`
    pub d_reject_tokens: UvaPinnedBuf<u32>,
    /// `[16]`
    pub d_reject_count: UvaPinnedBuf<u32>,
    /// Greedy draft graph, lauched to propose the normal-path token.
    pub draft_graph: Option<CudaGraphExec>,
    /// Batched greedy draft graphs keyed by `(nb_streams, k_steps)` for `C=2..16` multi-stream drafting!
    pub draft_batch_graphs: HashMap<(usize, usize), CudaGraphExec>,
    /// Batched probabilistic draft graphs keyed by `(nb_streams, k_steps)` for `T>0` `C=2..16` drafting!
    pub draft_batch_prob_graphs: HashMap<(usize, usize), CudaGraphExec>,
    /// Maximum streams per single batched `DSpark` launch (`(max_batch / 2).clamp(1, DSPARK_BATCH_MAX_STREAMS)`).
    pub max_draft_streams: usize,
    /// Maximum total draft tokens (`nb * block`) per single batched `DSpark` launch
    /// (`max_batch.clamp(DSPARK_BLOCK_SIZE, DSPARK_BATCH_MAX_TOKENS)`).
    pub max_draft_b: usize,
    /// Exact non-greedy draft graph, lauched to propose one token (`k = 5`).
    pub draft_prob_graph: Option<CudaGraphExec>,
    /// Exact non-greedy draft graph for `k = 4` candidate tokens.
    pub draft_prob_graph_k4: Option<CudaGraphExec>,
    /// Exact non-greedy draft graph for `k = 3` candidated tokens.
    pub draft_prob_graph_k3: Option<CudaGraphExec>,
    /// Exact non-greedy draft graph for `k = 2` candidated tokens.
    pub draft_prob_graph_k2: Option<CudaGraphExec>,
    /// Exact non-greedy draft graph for `k = 1` candidated token.
    pub draft_prob_graph_k1: Option<CudaGraphExec>,
    /// Dedicated B=6 stochastic verify CUDA Graph: L0..L39 + `lm_head` + fused `ds_dspark_reject_sample_f32`
    /// overlapped with `aux_stream` `DSpark` KV seeding (skips dead `argmax` + eliminates 1 CPU sync + 9 ungraphed launches!).
    pub verify_prob_graph_b6: Option<CudaGraphExec>,
    /// Per-batch-size seed graph that resets the step state before each lauch.
    pub seed_graphs: HashMap<usize, CudaGraphExec>,
}

/// One 128-token block of sliding-window KV (40 backbone + 3 MTP layers) stored in plain Grace RAM.
/// `Arc`-shared across derived `PrefixSnapshot`s so multi-turn conversations never duplicate history,
/// and populated from a pre-allocated 2-bank pinned bounce pool (ZERO per-block `cudaHostAlloc`!).
const PREFIX_WIN_BLOCK: usize = 128; // matches SLIDING_WINDOW (half of WINDOW_RING_CAP = 256)
const MAX_PREFIX_WIN_BLOCKS_PER_SNAP: usize = 8192; // up to 1,048,576 tokens via tiered sparse checkpoints (<= 408 blocks / ~2.1 GiB)
const MAX_WIN_BOUNCE_SLOTS: usize = PREFILL_MAX_M / PREFIX_WIN_BLOCK; // 64 blocks per M<=8192 chunk
const MAX_MTP_BOUNCE_SLOTS: usize = PREFILL_DSPARK_TAIL_M / PREFIX_WIN_BLOCK; // 4 blocks in trailing 512

#[derive(Debug)]
struct WindowBlock {
    window_kv: Vec<u16>,             // [40, 128, 512] = 5.24 MiB plain Grace RAM (0 cudaHostAlloc!)
    mtp_window_kv: Option<Vec<u16>>, // [3, 128, 512] = 0.39 MiB plain Grace RAM
    approx_bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PendingWinBlock {
    seq_slot: usize,
    block_idx: usize,
    bounce_slot: usize,
    mtp_bounce_slot: Option<usize>,
}

/// One ping-pong bank of pre-allocated pinned Grace UVA bounce buffers for async D2H `WindowBlock` capture.
#[derive(Debug)]
struct WinBlockBounceBank {
    window_kv: UvaPinnedBuf<u16>,     // [MAX_WIN_BOUNCE_SLOTS, n_layers, 128, 512] (~168 MiB Grace RAM)
    mtp_window_kv: UvaPinnedBuf<u16>, // [MAX_MTP_BOUNCE_SLOTS, 3, 128, 512] (~1.6 MiB Grace RAM)
    ready_ev: CudaEvent,
    dma_in_flight: bool,
    pending: Vec<PendingWinBlock>,
}

/// Reusable 2-bank pinned bounce pool allocated ONCE at model load (0 HBM, ~339 MiB Grace RAM).
#[derive(Debug)]
struct WinBlockBouncePool {
    banks: [WinBlockBounceBank; 2],
    next_bank: usize,
    n_layers: usize,
    blk_elems: usize,
    /// Recycled already-faulted hugepage `window_kv` buffers (capped at 64 blocks ~320 MiB host RAM).
    free_win_bufs: Vec<Vec<u16>>,
}

const MAX_RECYCLED_WIN_BUFS: usize = 64;

impl WinBlockBouncePool {
    fn alloc(n_layers: usize) -> Result<Self> {
        let blk_elems = PREFIX_WIN_BLOCK * ds41::HEAD_DIM;
        let win_total = MAX_WIN_BOUNCE_SLOTS * n_layers * blk_elems;
        let mtp_total = MAX_MTP_BOUNCE_SLOTS * ds41::NUM_MTP_LAYERS * blk_elems;
        let make_bank = || -> Result<WinBlockBounceBank> {
            Ok(WinBlockBounceBank {
                window_kv: UvaPinnedBuf::alloc(win_total)?,
                mtp_window_kv: UvaPinnedBuf::alloc(mtp_total)?,
                ready_ev: CudaEvent::new()?,
                dma_in_flight: false,
                pending: Vec::with_capacity(MAX_WIN_BOUNCE_SLOTS),
            })
        };
        Ok(Self {
            banks: [make_bank()?, make_bank()?],
            next_bank: 0,
            n_layers,
            blk_elems,
            free_win_bufs: Vec::with_capacity(MAX_RECYCLED_WIN_BUFS),
        })
    }

    #[inline]
    fn recycle_blocks(&mut self, blocks: impl IntoIterator<Item = Arc<WindowBlock>>) {
        let want_elems = self.n_layers * self.blk_elems;
        for blk in blocks {
            if self.free_win_bufs.len() >= MAX_RECYCLED_WIN_BUFS {
                break;
            }
            if let Ok(wb) = Arc::try_unwrap(blk)
                && wb.window_kv.len() == want_elems
            {
                self.free_win_bufs.push(wb.window_kv);
            }
        }
    }

    fn drain_bank(
        &mut self,
        bank_idx: usize,
        slot_win_blocks: &mut [Vec<(usize, Arc<WindowBlock>)>],
    ) -> Result<()> {
        let bank = &mut self.banks[bank_idx];
        if bank.dma_in_flight {
            bank.ready_ev.sync()?;
            bank.dma_in_flight = false;
        }
        if bank.pending.is_empty() {
            return Ok(());
        }
        let win_blk_elems = self.n_layers * self.blk_elems;
        let mtp_blk_elems = ds41::NUM_MTP_LAYERS * self.blk_elems;

        // Track per-slot exclusive lower bound (`last_block_idx + 1`, or `0` if empty) so
        // drained sparse checkpoints stay strictly ascending and deduplicated, and allocate/pop
        // destination buffers sequentially on the calling thread (zero mmap_lock contention).
        let mut next_min_block = vec![0usize; slot_win_blocks.len()];
        for (i, v) in slot_win_blocks.iter().enumerate() {
            if let Some(&(last_idx, _)) = v.last() {
                next_min_block[i] = last_idx.saturating_add(1);
            }
        }
        let mut jobs: Vec<(PendingWinBlock, Vec<u16>, Option<Vec<u16>>)> =
            Vec::with_capacity(bank.pending.len());
        for p in bank.pending.drain(..) {
            if p.seq_slot >= slot_win_blocks.len() {
                continue;
            }
            if !should_capture_win_block(p.block_idx) || p.block_idx < next_min_block[p.seq_slot] {
                continue;
            }
            next_min_block[p.seq_slot] = p.block_idx.saturating_add(1);
            let window_kv = self
                .free_win_bufs
                .pop()
                .unwrap_or_else(|| alloc_u16_uninit_cap_thp(win_blk_elems));
            let mtp_window_kv = p
                .mtp_bounce_slot
                .map(|_| alloc_u16_uninit_cap_thp(mtp_blk_elems));
            jobs.push((p, window_kv, mtp_window_kv));
        }

        // Copy all pending WindowBlocks in parallel across all 72 Grace Neoverse-V2 cores!
        let win_sl = bank.window_kv.as_slice();
        let mtp_sl = bank.mtp_window_kv.as_slice();
        if jobs.len() >= 2 {
            jobs.par_iter_mut().for_each(|(p, window_kv, mtp_window_kv)| {
                let w_off = p.bounce_slot * win_blk_elems;
                fill_u16_vec(window_kv, &win_sl[w_off..w_off + win_blk_elems]);
                if let (Some(ms), Some(buf)) = (p.mtp_bounce_slot, mtp_window_kv.as_mut()) {
                    let m_off = ms * mtp_blk_elems;
                    fill_u16_vec(buf, &mtp_sl[m_off..m_off + mtp_blk_elems]);
                }
            });
        } else if let Some((p, window_kv, mtp_window_kv)) = jobs.first_mut() {
            let w_off = p.bounce_slot * win_blk_elems;
            fill_u16_vec(window_kv, &win_sl[w_off..w_off + win_blk_elems]);
            if let (Some(ms), Some(buf)) = (p.mtp_bounce_slot, mtp_window_kv.as_mut()) {
                let m_off = ms * mtp_blk_elems;
                fill_u16_vec(buf, &mtp_sl[m_off..m_off + mtp_blk_elems]);
            }
        }

        for (p, window_kv, mtp_window_kv) in jobs {
            let approx_bytes = win_blk_elems * 2
                + if mtp_window_kv.is_some() {
                    mtp_blk_elems * 2
                } else {
                    0
                };
            slot_win_blocks[p.seq_slot].push((
                p.block_idx,
                Arc::new(WindowBlock {
                    window_kv,
                    mtp_window_kv,
                    approx_bytes,
                }),
            ));
        }
        Ok(())
    }

    /// Drain both banks in strict chronological order (oldest `next_bank` first, newest `next_bank ^ 1` second).
    fn drain_all(&mut self, slot_win_blocks: &mut [Vec<(usize, Arc<WindowBlock>)>]) -> Result<()> {
        let oldest = self.next_bank;
        let newest = oldest ^ 1;
        self.drain_bank(oldest, slot_win_blocks)?;
        self.drain_bank(newest, slot_win_blocks)?;
        Ok(())
    }

    fn next_block_idx_for_slot(&self, seq_slot: usize) -> usize {
        self.banks
            .iter()
            .flat_map(|b| b.pending.iter())
            .filter(|p| p.seq_slot == seq_slot)
            .map(|p| p.block_idx.saturating_add(1))
            .max()
            .unwrap_or(0)
    }

    fn count_pending_for_slot(&self, seq_slot: usize) -> usize {
        self.banks
            .iter()
            .flat_map(|b| b.pending.iter())
            .filter(|p| p.seq_slot == seq_slot)
            .count()
    }

    fn discard_slot(&mut self, seq_slot: usize) {
        for bank in &mut self.banks {
            bank.pending.retain(|p| p.seq_slot != seq_slot);
        }
    }
}

/// Parses Linux `/sys/kernel/mm/transparent_hugepage/{enabled,defrag}` sysfs strings and returns
/// `true` only when `MADV_HUGEPAGE` cannot trigger synchronous direct-compaction stalls:
/// - `enabled` must not contain `` `[never]` `` (and must enable `` `[always]` `` or `` `[madvise]` ``), and
/// - `defrag` must contain `` `[defer]` `` or `` `[never]` `` (explicitly excluding `` `[always]` ``,
///   `` `[madvise]` ``, and `` `[defer+madvise]` ``).
#[cfg(any(target_os = "linux", test))]
pub(crate) fn thp_defrag_policy_allows_nonblocking_madvise(enabled: &str, defrag: &str) -> bool {
    let thp_enabled = !enabled.contains("[never]")
        && (enabled.contains("[always]") || enabled.contains("[madvise]"));
    let defrag_nonblocking = defrag.contains("[defer]") || defrag.contains("[never]");
    thp_enabled && defrag_nonblocking
}

/// Cached Linux sysfs check ensuring `MADV_HUGEPAGE` never triggers synchronous compaction stalls.
#[inline]
fn thp_madvise_is_nonblocking() -> bool {
    #[cfg(target_os = "linux")]
    {
        static ALLOW: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ALLOW.get_or_init(|| {
            let Ok(enabled) =
                std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/enabled")
            else {
                return false;
            };
            let Ok(defrag) = std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/defrag")
            else {
                return false;
            };
            thp_defrag_policy_allows_nonblocking_madvise(&enabled, &defrag)
        })
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

/// Allocates a `u16` buffer whose `len` slots are *uninitialised* capacity, optionally backed by
/// 2 MiB transparent hugepages (`MADV_HUGEPAGE`) for buffers >= 2 MiB when Linux THP `defrag` is
/// non-blocking (`[defer]` or `[never]`), eliminating single-threaded zero-fill and 4 KiB
/// page-fault churn before a full-buffer fill via [`fill_u16_vec`] or `extend_from_slice`.
///
/// The vector comes back with `len` of capacity and **no** initialised element (`len() == 0`).
#[inline]
pub(super) fn alloc_u16_uninit_cap_thp(len: usize) -> Vec<u16> {
    let v = Vec::with_capacity(len);
    let bytes = len * std::mem::size_of::<u16>();
    if bytes >= 2 * 1024 * 1024 && thp_madvise_is_nonblocking() {
        #[cfg(target_os = "linux")]
        {
            unsafe extern "C" {
                fn madvise(addr: *mut core::ffi::c_void, len: usize, advice: i32) -> i32;
            }
            const MADV_HUGEPAGE: i32 = 14;
            let ptr = ptr_usize(v.as_ptr());
            let page_aligned = ptr & !4095usize;
            let adj_len = bytes + (ptr - page_aligned);
            // SAFETY: the range handed to `madvise` starts page-aligned inside the buffer just
            // allocated and cannot alias other live host state.
            unsafe {
                let _ = madvise(
                    addr_ptr_mut::<core::ffi::c_void>(page_aligned),
                    adj_len,
                    MADV_HUGEPAGE,
                );
            }
        }
    }
    v
}

/// Allocates a `u8` buffer whose `len` bytes are *uninitialised* capacity, optionally backed by
/// 2 MiB transparent hugepages (`MADV_HUGEPAGE`) for buffers >= 2 MiB when Linux THP `defrag` is
/// non-blocking (`[defer]` or `[never]`), mirroring [`alloc_u16_uninit_cap_thp`] for native FP4
/// KV snapshots.
///
/// The vector comes back with `len` of capacity and **no** initialised element (`len() == 0`).
#[inline]
pub(super) fn alloc_u8_uninit_cap_thp(len: usize) -> Vec<u8> {
    let v = Vec::with_capacity(len);
    if len >= 2 * 1024 * 1024 && thp_madvise_is_nonblocking() {
        #[cfg(target_os = "linux")]
        {
            unsafe extern "C" {
                fn madvise(addr: *mut core::ffi::c_void, len: usize, advice: i32) -> i32;
            }
            const MADV_HUGEPAGE: i32 = 14;
            let ptr = ptr_usize(v.as_ptr());
            let page_aligned = ptr & !4095usize;
            let adj_len = len + (ptr - page_aligned);
            // SAFETY: the range handed to `madvise` starts page-aligned inside the buffer just
            // allocated and cannot alias other live host state.
            unsafe {
                let _ = madvise(
                    addr_ptr_mut::<core::ffi::c_void>(page_aligned),
                    adj_len,
                    MADV_HUGEPAGE,
                );
            }
        }
    }
    v
}

/// Initialises the whole capacity of `dst` from `src` — 72-core `par_chunks` for buffers >= 1 MiB
/// — and only then promotes the vector's length, so `set_len` never claims an uninitialised
/// element.
///
/// A `dst` that already holds `src.len()` elements (a recycled window block) is overwritten in
/// place instead of grown.
///
/// # Panics
///
/// Panics when an empty `dst` has less spare capacity than `src.len()` elements.
#[inline]
fn fill_u16_vec(dst: &mut Vec<u16>, src: &[u16]) {
    if dst.is_empty() {
        const PAR_THRESHOLD: usize = 512 * 1024; // 1 MiB
        const CHUNK: usize = 128 * 1024; // 256 KiB per rayon task
        let spare = &mut dst.spare_capacity_mut()[..src.len()];
        if src.len() < PAR_THRESHOLD {
            spare.write_copy_of_slice(src);
        } else {
            spare
                .par_chunks_mut(CHUNK)
                .zip(src.par_chunks(CHUNK))
                .for_each(|(d, s)| {
                    d.write_copy_of_slice(s);
                });
        }
        // SAFETY: the copy above initialised exactly `src.len()` elements of the former spare
        // capacity, so `set_len` promotes only initialised elements.
        unsafe {
            dst.set_len(src.len());
        }
    } else {
        debug_assert_eq!(dst.len(), src.len(), "the buffer lengths and strides must agree");
        par_copy_u16(dst.as_mut_slice(), src);
    }
}

/// Allocates a hugepage-backed `u16` snapshot buffer and fills it from `src` in one step.
#[inline]
fn u16_copy_alloc_thp(src: &[u16]) -> Vec<u16> {
    let mut v = alloc_u16_uninit_cap_thp(src.len());
    fill_u16_vec(&mut v, src);
    v
}

/// Complete, bit-exact KV + `DSpark` + Engram snapshot for a shared prompt prefix stored in Grace UVA (0 HBM!).
/// 72-core parallel Grace memcpy for large ATS KV buffers (`>= 1 MiB` -> ~400 GB/s, zero CUDA calls).
#[inline]
fn par_copy_u16(dst: &mut [u16], src: &[u16]) {
    const PAR_THRESHOLD: usize = 512 * 1024; // 1 MiB
    debug_assert_eq!(dst.len(), src.len(), "the buffer lengths and strides must agree");
    if dst.len() < PAR_THRESHOLD {        dst.copy_from_slice(src);
    } else {
        const CHUNK: usize = 128 * 1024; // 256 KiB per rayon task
        dst.par_chunks_mut(CHUNK)
            .zip(src.par_chunks(CHUNK))
            .for_each(|(d, s)| d.copy_from_slice(s));
    }
}

/// Zero-`cudaHostAlloc` Grace-RAM prefix snapshot!
/// `compress_kv` & `index_k` copy directly between plain Grace `Vec<u16>` and ATS `UvaAtsBuf<u16>`
/// via 72-core `par_copy_u16` (~0.4 ms at 50k tokens vs ~1,000 ms with per-turn `cudaHostAlloc`!).
/// `window_kv`, `mtp_window_kv`, and `comp_*_state` transfer through one pre-allocated pinned bounce buffer.
pub use prefill::PackedPrefillItem;

#[derive(Debug)]
enum CompressedKvSnap {
    Bf16 {
        compress_kv: Vec<Vec<u16>>, // 4 x [comp_len, 512]
        index_k: Vec<Vec<u16>>,     // 4 x [comp_len, 128]
    },
    Fp4 {
        compress_kv_fp4: Vec<Vec<u8>>, // 4 x [comp_len, 256]
        compress_kv_sf: Vec<Vec<u8>>,  // 4 x [comp_len, 32]
        index_k_fp4: Vec<Vec<u8>>,     // 4 x [comp_len, 64]
        index_k_sf: Vec<Vec<u8>>,      // 4 x [comp_len, 4]
    },
}

#[derive(Debug)]
struct PrefixSnapshot {
    /// Monotonic unique ID for live-slot GPU D2D reuse of immutable `compress_kv` / `index_k`.
    snap_id: u64,
    prefix_tokens: Vec<u32>,
    /// Sorted content-addressed image spans strictly contained in `[0 .. prefix_tokens.len())`.
    image_spans: Vec<crate::vision::ImageSpanKey>,
    engram_hist: [i64; 3],
    window_kv: Vec<u16>,             // [40, 256, 512] (exact tail ring at prefix_tokens.len())
    mtp_window_kv: Option<Vec<u16>>, // [3, 256, 512]
    /// Sorted tiered-sparse 128-token block checkpoints `(block_idx, Arc<WindowBlock>)` covering up
    /// to 1,048,576 tokens (`<= 408` blocks) for partial-prefix reuse!
    window_blocks: Vec<(usize, Arc<WindowBlock>)>,
    /// Earliest prompt position whose KV in `window_kv` (256-slot tail ring) is valid and contiguous
    /// through `prefix_tokens.len()`. Prevents partial-restore -> short-prefill -> save -> tail-restore
    /// from reading stale or future ring entries (C1).
    tail_valid_from: usize,
    /// Earliest prompt position whose KV in `mtp_window_kv` is valid and contiguous through
    /// `prefix_tokens.len()` (`usize::MAX` when `mtp_window_kv` is `None`).
    mtp_tail_valid_from: usize,
    compressed_kv: CompressedKvSnap,
    comp_kv_state: Vec<Vec<f32>>,    // 3 x [32, 512]
    comp_sc_state: Vec<Vec<f32>>,    // 3 x [32, 512]
    /// Private (non-shared) RAM bytes excluding `Arc<WindowBlock>`s, for exact deduped LRU accounting.
    non_block_bytes: usize,
    #[allow(dead_code)]
    approx_bytes: usize,
    #[allow(dead_code)]
    last_used: u64,
}

const MAX_PREFIX_SNAPSHOTS: usize = 128;
/// Default prefix cache host RAM cap: 8 GiB on <240 GiB hosts (keeps 110 GiB cgroup safe),
/// 16 GiB on >=240 GiB hosts; override via `DS_PREFIX_CACHE_MAX_MIB`.
pub(super) fn prefix_cache_max_bytes() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        if let Ok(raw) = std::env::var("DS_PREFIX_CACHE_MAX_MIB")
            && let Ok(mib) = raw.trim().parse::<usize>()
        {
            return mib.saturating_mul(1024 * 1024);
        }
        let small_ram = std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|txt| {
                txt.lines()
                    .find_map(|l| l.strip_prefix("MemTotal:"))
                    .and_then(|r| r.split_whitespace().next())
                    .and_then(|s| s.parse::<u64>().ok())
            })
            .is_some_and(|kb| kb < 240 * 1024 * 1024);
        if small_ram {
            8 * 1024 * 1024 * 1024
        } else {
            16 * 1024 * 1024 * 1024
        }
    })
}

/// Configure glibc `ptmalloc2` `M_MMAP_THRESHOLD = 128 KiB` so 5-32 MiB prefix/vision buffers
/// use `mmap`/`munmap` and return freed pages to the OS immediately instead of pinning heap arenas.
pub(super) fn tune_glibc_allocator_once() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            unsafe extern "C" {
                fn mallopt(param: i32, value: i32) -> i32;
            }
            const M_MMAP_THRESHOLD: i32 = -3;
            // SAFETY: `mallopt` is standard glibc configuration; disabling dynamic threshold growth
            // prevents 5-30 MiB WindowBlock/PrefixSnapshot churn from accumulating in heap arenas.
            unsafe {
                let _ = mallopt(M_MMAP_THRESHOLD, 128 * 1024);
            }
        });
    }
}

/// Ask glibc `ptmalloc2` to release free heap tail pages back to the OS.
#[inline]
pub(crate) fn trim_glibc_heap() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        unsafe extern "C" {
            fn malloc_trim(pad: usize) -> i32;
        }
        // SAFETY: `malloc_trim(0)` is safe to invoke on Linux glibc at any point.
        unsafe {
            let _ = malloc_trim(0);
        }
    }
}

/// Whether a prefill chunk `[cur .. cur + k)` must seed `DSpark`'s 128-token sliding-window KV cache.
///
/// `DSpark` attends only to the trailing `SLIDING_WINDOW` (128) tokens at decode time, while
/// tail-ring partial-prefix snapshots (`WINDOW_RING_CAP = 256`) can restore any strict prefix
/// within the trailing 256 tokens of `plen - 1`. Seeding chunks that overlap
/// `[plen - 257 .. plen)` (or `[target - 256 .. target)` for an explicit shared-prefix snapshot)
/// keeps decode and tail-ring partial-prefix snapshots 100% bit-exact while skipping >98% of
/// redundant `dspark_seed_kv` calls on long prompts.
pub(crate) fn prefill_chunk_needs_dspark_seed(
    cur: usize,
    k: usize,
    plen: usize,
    shared_target: Option<usize>,
) -> bool {
    let end = cur.saturating_add(k);
    if end > plen.saturating_sub(WINDOW_RING_CAP + 1) {
        return true;
    }
    if let Some(t) = shared_target
        && cur < t && end > t.saturating_sub(WINDOW_RING_CAP) {
            return true;
        }
    false
}

/// Whether the entire 128-token `WindowBlock` `[end_pos - 128 .. end_pos)` has valid `DSpark` KV
/// seeded in `dsp.window_kv` (so `capture_prefill_window_block` never copies unseeded state and
/// skips wasted `cudaHostAlloc` + D2H traffic on unseeded blocks).
#[cfg(test)]
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "the flags select the devic path (KV, `DSpark`, or graph variant) for the same stage and are consumed as branch conditions at the call site; an enum would add a conversion at every caller without removing the branch"
)]
pub(crate) fn prefill_block_has_dspark_seed(
    end_pos: usize,
    plen: usize,
    shared_target: Option<usize>,
    cached_tokens: usize,
    slot_dspark_synced: bool,
) -> bool {
    if end_pos < PREFIX_WIN_BLOCK {
        return false;
    }
    let blk_start = end_pos - PREFIX_WIN_BLOCK;
    if blk_start < cached_tokens && !slot_dspark_synced {
        return false;
    }
    if blk_start >= plen.saturating_sub(WINDOW_RING_CAP + 1) {
        return true;
    }
    if let Some(t) = shared_target
        && end_pos <= t && blk_start >= t.saturating_sub(WINDOW_RING_CAP) {
            return true;
        }
    false
}

#[derive(Debug, Clone, Copy)]
enum IdleWarmupTask {
    DsparkSeed(usize),
    DsparkBatchDraft(usize, usize),
    DecodeGraph(usize),
    PrefillSmallGraph(usize),
    PrefillLargeStrip(usize),
}

/// Multi-GPU Tensor-Parallel (and optional EP fallback) shard coordinates for `Gb300ModelRunner`.
///
/// Under `world_size == 1`, all weights are loaded unsharded on a single GPU.
/// Under `world_size == 4` (4× RTX PRO 6000 Blackwell `sm_120a`), attention (`wq_b`, `attn_sink`,
/// `wo_a`, `wo_b`) and `shared_w13`/`shared_w2` are TP=4 sharded, routed MXFP4 experts default to
/// TP=4 sharded (`384 × 576`/GPU backbone, `128 × 576`/GPU `DSpark` = 100% VRAM-resident, zero
/// straggler skew; `DS_MOE_EP_MODE=1` falls back to EP=4 `96 × 2304`/GPU), and two direct `PCIe` P2P
/// `AllReduces` per layer keep all 4 GPUs in bit-identical lockstep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TpConfig {
    /// Zero-based rank inside the TP/EP group (`0..world_size`).
    pub rank: usize,
    /// Total GPUs participating (`1` or `4`).
    pub world_size: usize,
    /// CUDA device ordinal bound by this worker.
    pub device_id: i32,
}

impl TpConfig {
    /// Single-GPU configuration (`rank=0, world_size=1`).
    #[must_use]
    pub const fn single(device_id: i32) -> Self {
        Self {
            rank: 0,
            world_size: 1,
            device_id,
        }
    }
}

/// Whether decision readout extraction should also copy Layer-39 normalized `h_norm` to host.
#[expect(
    clippy::exhaustive_enums,
    reason = "two-valued readout option (logits only vs logits + hidden state)"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadoutHiddenCapture {
    /// Extract candidate FP32 logits only.
    Skip,
    /// Extract candidate FP32 logits plus the `[5,120]` Layer-39 pre-`lm_head` hidden vector.
    Capture,
}

/// Which runner scratch buffer holds the final-position `h_norm` / logits for readout extraction.
#[expect(
    clippy::exhaustive_enums,
    reason = "closed set of the two prefill execution paths (`PrefillScratch` vs small-chunk `ScratchBuffers`)"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadoutBufferSource {
    /// `forward_real_prefill_large` / packed suffix prefill (`PrefillScratch`, row 0 or seq row).
    LargePrefill,
    /// Small-chunk `forward_real_step` (`ScratchBuffers`, row `k - 1`).
    SmallChunk,
}

/// Real DeepSeek-V4.1-Flash-1214 runner on NVIDIA SM120 Blackwell (single-GPU or TP=4 rank).
#[expect(
    clippy::struct_excessive_bools,
    reason = "top-level runner holds independent runtime mode/capture/warmup flags alongside GPU weight and scratch ownership"
)]
#[derive(Debug)]
pub struct Gb300ModelRunner {
    /// TP/EP shard coordinates (`world_size = 1` or `4`).
    pub tp: TpConfig,
    /// True when routed `MoE` uses TP-sharded experts (`384 x 576`/GPU on TP=4) instead of EP (`96 x 2304`/GPU).
    pub tp_sharded_moe: bool,
    /// True when `layers.{1,14}.engram.wkv` is TP=4 block-row-sharded (`[6400, 6144]`/GPU) with fused P2P gate.
    pub engram_wkv_sharded: bool,
    /// Per-GPU routed `MoE` intermediate dimension (`576` under TP=4 sharded `MoE`, `2304` under TP=1 / EP=4).
    pub moe_inter_local: usize,
    /// Bound SM120 device handle the runner owns.
    pub device: Gb300Device,
    /// Main `HBM3e`/`UVa` compute stream (High priority; also serves as `p2p_stream` during 2-way micro-batched prefill).
    pub stream: CudaStream,
    /// Normal-priority compute stream for 2-way micro-batched prefill so High-priority PCIe P2P
    /// `AllReduce` kernels on `self.stream` overlap with zero SM-queueing stall.
    pub prefill_compute_stream: CudaStream,
    /// Auxiliary stream for overlapped work (idle warmup, prefetch, `WindowBlock` D2H).
    pub aux_stream: CudaStream,
    /// Low-priority DMA Copy-Engine stream for zero-stall 2-phase async HBM<->UVA hot-swap promotion.
    pub swap_stream: CudaStream,
    /// Pending Phase-1 async H2D copies: (`layer_id`, `expert_id`, `dest_hbm_slot`, `swap_event_idx`).
    pub pending_swaps: VecDeque<(usize, usize, usize, usize)>,
    /// Per-swap completion events on `swap_stream` for zero-blocking immediate pre-verify commits.
    swap_events: Vec<CudaEvent>,
    swap_ev_cursor: usize,
    /// Pinned 2-bank commit + 1-bank evict patch staging for 1-launch Compute-Engine patching (0 H2D CE blocking!).
    commit_ptr_stage: [UvaPinnedBuf<ffi::DsExpertPtrPatch>; 2],
    commit_mask_stage: [UvaPinnedBuf<ffi::DsMaskPatch>; 2],
    commit_stage_bank: usize,
    /// Per-bank completion events recorded on `self.stream` after `commit_completed_hot_swaps`
    /// reads `commit_{ptr,mask}_stage[bank]`, synced before the bank is overwritten (`HIGH-4`).
    commit_stage_done_ev: [CudaEvent; 2],
    /// Tracks whether `commit_stage_done_ev[bank]` was recorded and must be synced before reuse.
    commit_stage_used: [bool; 2],
    evict_ptr_stage: UvaPinnedBuf<ffi::DsExpertPtrPatch>,
    evict_mask_stage: UvaPinnedBuf<ffi::DsMaskPatch>,
    /// Cross-stream fence recorded on `self.stream` after eviction patching and waited on by
    /// `self.swap_stream` before H2D DMA overwrites evicted HBM expert slots (`HIGH-4`).
    ev_evict_patch_done: CudaEvent,
    /// Tracks whether `ev_evict_patch_done` was recorded and must be synced before reusing `evict_*_stage`.
    evict_stage_used: bool,
    /// Round-robin starting layer for fair cross-layer hot-swap promotion.
    pub swap_layer_cursor: usize,
    /// Event that forks the attention branch off `stream`.
    pub ev_fork_attn: CudaEvent,
    /// Event signalled once the attention branch wrote its KV.
    pub ev_join_kv: CudaEvent,
    /// Event signalled once the attention branch re-joined `stream`.
    pub ev_join_attn: CudaEvent,
    /// Event that forks the routed-FFN branch off `stream`.
    pub ev_fork_ffn: CudaEvent,
    /// Event that forks the shared-expert path.
    pub ev_fork_shared: CudaEvent,
    /// Event signalled once the routed-FFN branch re-joined `stream`.
    pub ev_join_ffn: CudaEvent,
    /// Cross-stream event signalled when micro-batch half `[0=A, 1=B]` attention output is ready for P2P `AllReduce`.
    pub ev_mb_attn_ready: [CudaEvent; 2],
    /// Cross-stream event signalled when micro-batch half `[0=A, 1=B]` attention P2P `AllReduce` completes.
    pub ev_mb_attn_done: [CudaEvent; 2],
    /// Cross-stream event signalled when micro-batch half `[0=A, 1=B]` FFN output is ready for FP32 P2P `AllReduce`.
    pub ev_mb_ffn_ready: [CudaEvent; 2],
    /// Cross-stream event signalled when micro-batch half `[0=A, 1=B]` FFN FP32 P2P `AllReduce` completes.
    pub ev_mb_ffn_done: [CudaEvent; 2],
    /// Cross-stream event handoff from compute to P2P stream for DP Indexer `AllGather`.
    pub ev_mb_idx_ready: CudaEvent,
    /// Cross-stream event handoff from P2P stream back to compute after DP Indexer `AllGather`.
    pub ev_mb_idx_done: CudaEvent,
    /// Entry/exit fork-join event between `self.stream` and `prefill_compute_stream`.
    pub ev_mb_sync: CudaEvent,
    /// Per-step pinned Grace arena for metadata, KV tables and request formatting.
    pub step_arena: PinnedArena,
    /// Embedding table in portable pinned host memory (shared across TP ranks via `Arc`).
    pub embed_weight: Option<Arc<UvaPinnedBuf<u16>>>,
    /// Final RMS-norm `BF16` weight `[5120]`.
    pub final_norm: DeviceBuf<u16>,
    /// Output head `BF16` weight `[vocab, 5120]`.
    pub head_weight: Option<DeviceBuf<u16>>,
    /// Full 1M Compressed `YaRN` `RoPE` (`160k` theta, layers `2..39`)
    pub rope_cos_sin: UvaAtsBuf<f32>,
    /// Full 1M Sliding-window base `RoPE` (10k theta, layers 0..1 & `DSpark`)
    pub rope_cos_sin_sw: UvaAtsBuf<f32>,
    /// All 40 backbone layer weight sets.
    pub layers: Vec<LayerWeights>,
    /// Per-step activations, KV scratch and staging buffers.
    pub scratch: ScratchBuffers,
    /// Dedicated large-chunk (M<=512) reusable prefill scratch (~180 MiB `HBM3e`).
    pub prefill_scratch: Option<PrefillScratch>,
    /// Whole-step captured CUDA Graph per batch size (benchmark path).
    pub graphs: HashMap<usize, CudaGraphExec>,
    /// Whole-step captured CUDA Graph per batch size (full real-KV + Engram + Indexer path!).
    pub real_graphs: HashMap<usize, CudaGraphExec>,
    /// Whole-step captured CUDA Graph per batch size with fused Layer-39 P2P logits AllGather
    /// (skips dead argmax + extra `TpCmd::AllGatherLogits` round-trip on `T > 0` decode & batched DSpark verify!).
    pub real_allgather_graphs: HashMap<usize, CudaGraphExec>,
    /// Intermediate-prefill CUDA Graph per chunk size (skips dead Layer 39 post-KV + LM head + argmax).
    pub real_prefill_graphs: HashMap<usize, CudaGraphExec>,
    /// Counter for throttling hot-swap scans during intermediate prefill chunks.
    prefill_swap_tick: u32,
    /// Grace-CPU mmap store + Engram hasher (0 HBM for 189.1 GiB n-gram tables!).
    pub store: Option<Arc<SafetensorsStore>>,
    /// Grace-CPU Engram gather/dequant engine over the 189 GiB mmapped tables.
    pub engram_hasher: Option<Arc<EngramHasher>>,
    /// Cached raw mmap byte views for layers.{1,14}.engram.embed.{weight,scale} (kept alive by `store`).
    engram_table_ptrs: Option<[(usize, usize, usize, usize); 2]>,
    /// Open shard file descriptors & byte offsets for layers.{1,14}.engram.embed.weight (for zero-fault `pread`).
    engram_table_fds: Option<[(i32, usize); 2]>,
    engram_epoch: u32,
    /// True on TP follower ranks (`rank > 0`): rank 0 populates `engram_emb_uva`/`engram_emb_dev` and `d_engram_ready`.
    engram_external_feeder: bool,
    /// Per-GPU owned Sharded Hot-Engram Cache shard in GDDR7 (`None` when disabled).
    engram_gpu_shard: Option<engram_gpu::GpuEngramShard>,
    /// Rank-0 coordinator orchestrating all `world_size` GDDR7 Engram cache shards (dropped before `tp_followers`).
    engram_gpu_coordinator: Option<engram_gpu::GpuEngramCoordinator>,
    /// Shared atomic counters for the Sharded Hot-Engram Cache (exported to `/metrics`).
    pub engram_gpu_stats: Arc<engram_gpu::GpuEngramStats>,
    /// True when all ranks agreed to read `engram_emb_dev` in GDDR7 instead of `engram_emb_uva`.
    pub engram_gpu_active: bool,
    /// Persistent follower worker pool (`ranks 1..world_size`) when running multi-GPU TP=4 (sharded `MoE` or EP=4 fallback).
    tp_followers: Option<tp4::TpFollowers>,
    /// Native DeepSeek-V4.1 `DSpark`-5 (3-layer MTP) speculative draft state.
    pub dspark: Option<DsparkState>,
    /// `ViT` + Aligner encoder weights, absent for a text-only checkpoint.
    pub vision: Option<crate::vision::VisionState>,
    /// Bounded LRU shared-prefix KV cache (shared via `Arc` so TP=4 restores to all 4 GPUs in parallel).
    prefix_cache: Vec<(Arc<PrefixSnapshot>, u64)>,
    prefix_cache_clock: u64,
    next_snap_id: u64,
    /// Per-slot immutable `(snap_id, len)` already resident in GDDR7 `compress_kv`/`index_k` for
    /// zero-H2D staggered arrival D2D cloning (`None` whenever the slot is reset/discarded/prefilled from 0).
    slot_live_kv_prefix: Vec<Option<(u64, usize)>>,
    /// Per-slot sorted tiered-sparse 128-token window checkpoints `(block_idx, Arc<WindowBlock>)`
    /// captured during prefill for partial-prefix reuse up to 1M tokens.
    slot_win_blocks: Vec<Vec<(usize, Arc<WindowBlock>)>>,
    /// Per-slot earliest prompt position with valid contiguous KV in `scratch.window_kv`.
    slot_win_valid_from: Vec<usize>,
    /// Per-slot `(valid_from, valid_end)` contiguous seeded range in `dspark.window_kv` (`(usize::MAX, 0)` when invalid).
    slot_mtp_valid_range: Vec<(usize, usize)>,
    /// Per-slot maximum token position written into UVM `compress_kv`/`index_k` since last discard.
    /// Used on slot retirement to discard stale `[GPU_PREFAULT_TOKS .. high_water)` UVM pages via
    /// `cudaMemDiscardBatchAsync`, preventing idle slots from filling GDDR7 into PCIe UVM thrashing.
    slot_kv_high_water: Vec<usize>,
    /// Per-slot GDDR7 KV ceiling in raw tokens (`0` for verify-only slots bound to host RAM).
    slot_vram_max_toks: Vec<usize>,
    /// Monotonic activity timestamp per slot (bumped on every KV write/restore) for LRU hot-slot eviction.
    slot_last_active_tick: Vec<u64>,
    /// Global monotonic counter feeding `slot_last_active_tick`.
    slot_activity_clock: u64,
    /// Estimated GDDR7 bytes already handed to `cudaMemDiscardBatchAsync` that the NVIDIA driver
    /// has not yet reflected in `cudaMemGetInfo`'s `free_b` (prevents sticky watermark loop-eviction).
    pending_discarded_vram_bytes: usize,
    /// Timestamp when `pending_discarded_vram_bytes` was last credited, used to expire stale
    /// un-reclaimed estimates after `UVM_KV_PENDING_DISCARD_TTL`.
    pending_discarded_vram_at: Option<Instant>,
    /// Last `free_b` returned by `cudaMemGetInfo` on rank 0, used to reconcile driver page reclamation.
    last_observed_free_vram_bytes: Option<usize>,
    /// Disables further idle KV UVM discards if `cudaMemDiscardBatchAsync` or TP4 dispatch returns
    /// an unrecoverable error, preventing retry storms.
    kv_discard_disabled: bool,
    /// Rate-limits `cudaMemGetInfo` watermark checks in `clear_idle_slot_prefix_blocks` to once per
    /// 250 ms so active decode steps never incur driver RM ioctl overhead.
    last_vram_watermark_check: Option<Instant>,
    /// Pre-allocated 2-bank pinned bounce pool (`MAX_WIN_BOUNCE_SLOTS=64` -> ~335.5 MiB/bank, ~671 MiB total) for zero-cudaHostAlloc async `WindowBlock` capture (0 HBM).
    win_bounce: Option<WinBlockBouncePool>,
    /// Pre-allocated ~11.2 MiB pinned bounce buffer for zero-cudaHostAlloc `save/restore_prefix_snapshot`
    /// (`window_kv` 10 MiB + `mtp_window_kv` 0.75 MiB + `6 x comp_state` 0.38 MiB; 0 HBM).
    prefix_bounce_u16: Option<UvaPinnedBuf<u16>>,
    /// TRUE when an intermediate (`!is_final`) `forward_real_prefill_large` chunk is still executing
    /// asynchronously on `main_stream`/`swap_stream`; must be flushed before switching lanes to
    /// decode, hot-swap, or prefix snapshot (verified by `specs/Gb300Engine.tla`).
    prefill_async_in_flight: bool,
    /// Optional lock-free telemetry metrics handle for live flight-recorder & stall watchdog.
    metrics: Option<Arc<EngineMetrics>>,
    /// Loads and runs without touching the hot-expert traffic cache.
    pub is_probe_mode: bool,
    /// Marks the deferred idle graph warmup as in progress.
    pub in_warmup: bool,
    /// Monotonic step clock the hot-swap policy stamps evictions with.
    pub swap_step_clock: u32,
    /// Non-zero when at least one row in `scratch.d_logit_mask` is armed for the next decode step.
    logit_mask_rows: usize,
    /// When `true`, force Rank 0 to gather full-vocab FP32 logits in `forward_real_step` even on greedy `T == 0`.
    force_full_logits: bool,
    /// When `true`, copy Layer-39 `h_norm` (`[HIDDEN_SIZE]` BF16) to host before DSpark overwrites `prefill.h_norm`.
    capture_readout_hidden: bool,
    /// Captured Layer-39 pre-`lm_head` normalized hidden vector (`[HIDDEN_SIZE]` BF16) from the last large prefill.
    last_readout_hidden_bf16: Vec<u16>,
    /// Lazily allocated `[VOCAB_SIZE]` host staging buffer for zero-kernel FP32 decision readout extraction.
    readout_logits_host: Vec<f32>,
    /// Deferred post-boot CUDA Graph / cuBLASLt warmup queue drained incrementally on idle ticks.
    idle_warmup_queue: VecDeque<IdleWarmupTask>,
    /// Cumulative observed GPU expert hits `[num_layers][384]` persisted to
    /// `$HOME/.cache/deepseek-scratch/hot-experts-v1.bin` to seed warm-boot residency (Card AR6).
    cumulative_expert_hits: Vec<Vec<u64>>,
    /// Routed experts resident in `HBM3e` after the load-time tiering.
    pub loaded_hbm_experts: usize,
    /// Routed experts resident in Grace `UVa` after the load-time tiering.
    pub loaded_uva_experts: usize,
    /// Physical GDDR7 KV cache pool capacity expressed in `KV_BLOCK_TOKENS` (16-token) blocks.
    pub kv_vram_capacity_blocks: usize,
    /// Number of active KV slots admitted by the scheduler (`== scratch.max_kv_slots <= scratch.max_batch`).
    /// When `--max-num-seqs 16` is paired with 48/64-token `DSpark` verify scratch (`max_batch = 48/64`),
    /// only `max_active_slots` KV slots are allocated and prefaulted in GDDR7.
    pub max_active_slots: usize,
}

const HOT_EXPERT_CACHE_MAGIC: &[u8; 8] = b"DSHOTEX1";
/// Eagerly prefaulted hot KV window per slot (`8,192` tokens = 25 MiB/slot, ~1.56 GiB @ 64 slots).
/// Everything above `GPU_PREFAULT_TOKS` is demand-paged and discarded via `cudaMemDiscardBatchAsync`
/// when a slot retires.
const GPU_PREFAULT_TOKS: usize = 8_192;

/// Number of hot low-index slots kept warm in GDDR7 (`262K` KV ceiling) across turns while
/// free GDDR7 stays above `UVM_KV_DISCARD_FREE_VRAM_WATERMARK_BYTES`.
const HOT_KV_SLOTS: usize = 12;
/// Free-GDDR7 safety floor (`3.0 GiB` on rank 0, which also holds the 1.36 GiB ViT encoder):
/// keeps up to `4 x 256K` or `8 x 128K` hot slots mapped in GDDR7 across consecutive turns
/// (`~3.3 GiB` free on rank 0, zero `+1.2s` UVM page re-faults on `c4_256k`), while immediately
/// discarding idle UVM KV tails if sustained pressure ever pushes free GDDR7 below `3.0 GiB`.
const UVM_KV_DISCARD_FREE_VRAM_WATERMARK_BYTES: usize = 3 * 1024 * 1024 * 1024;
/// Maximum concurrent decode streams supported by batched `DSpark` (`B = 2..=16`).
pub const DSPARK_BATCH_MAX_STREAMS: usize = 16;
/// Maximum total stashed draft logit rows across one batched `DSpark` step (`48`, exact fit for
/// `C=16, k=3` inside the `[64..128)` stashed draft and `[128..192)` step-major staging windows
/// of `MB_MAX_ROWS = 192`).
pub const DSPARK_BATCH_MAX_DRAFT_LOGITS: usize = 48;
/// Maximum total draft tokens (`nb * block`) per single batched `DSpark` launch (`B <= 64` fused
/// router+Sinkhorn megakernel, fused TP=4 P2P `AllReduce`+HC, zero-atomic `MoE`, and 64-row active
/// `ws->meta[128..192]` window).
pub(super) const DSPARK_BATCH_MAX_TOKENS: usize = 64;

/// Compact `DSpark` draft block size for batched multi-stream drafting (`dspark_draft_batch_*`):
/// clamps `k_steps` to `1..=DSPARK_BLOCK_SIZE` and returns `(ks + 1).min(DSPARK_BLOCK_SIZE)`
/// (`k=1 -> 2`, `k=2 -> 3`, `k=3 -> 4`, `k=4..=5 -> 5`).
///
/// Single-stream `dspark_draft_5` and `dspark_draft_k_prob` remain at `block = DSPARK_BLOCK_SIZE` (`5`).
#[inline]
#[must_use]
pub(super) const fn dspark_batch_block_size(k_steps: usize) -> usize {
    let ks = if k_steps < 1 {
        1
    } else if k_steps > ds41::DSPARK_BLOCK_SIZE {
        ds41::DSPARK_BLOCK_SIZE
    } else {
        k_steps
    };
    let block = ks + 1;
    if block > ds41::DSPARK_BLOCK_SIZE {
        ds41::DSPARK_BLOCK_SIZE
    } else {
        block
    }
}

/// Compute `(max_draft_b, max_draft_streams)` for [`DsparkState`] given `max_batch`.
#[inline]
#[must_use]
pub(super) const fn dspark_draft_limits(max_batch: usize) -> (usize, usize) {
    let max_draft_b = if max_batch < ds41::DSPARK_BLOCK_SIZE {
        ds41::DSPARK_BLOCK_SIZE
    } else if max_batch > DSPARK_BATCH_MAX_TOKENS {
        DSPARK_BATCH_MAX_TOKENS
    } else {
        max_batch
    };
    let half = max_batch / 2;
    let max_draft_streams = if half < 1 {
        1
    } else if half > DSPARK_BATCH_MAX_STREAMS {
        DSPARK_BATCH_MAX_STREAMS
    } else {
        half
    };
    (max_draft_b, max_draft_streams)
}

/// Maximum concurrent streams per single batched `DSpark` launch for `k_steps` given
/// `(max_draft_b, max_draft_streams)` and [`dspark_batch_block_size`].
#[inline]
#[must_use]
pub(super) const fn dspark_max_draft_streams_for(
    max_draft_b: usize,
    max_draft_streams: usize,
    k_steps: usize,
) -> usize {
    let block = dspark_batch_block_size(k_steps);
    let by_tokens = max_draft_b / block;
    let cap = if by_tokens < max_draft_streams {
        by_tokens
    } else {
        max_draft_streams
    };
    if cap < 1 { 1 } else { cap }
}

/// Default runtime cap on batched `DSpark` streams (`B = 2..=16`). With the lifted `B <= 64`
/// megakernel, step-major `nb*ks` `DSpark` LM head compaction, batched Markov/rejection sampling,
/// and TP=4 sharded `DSpark` MTP layers, batched `DSpark` covers all of `C = 1..=16`!
pub const DEFAULT_DSPARK_BATCH_MAX_STREAMS: usize = 16;

/// Runtime cap on batched `DSpark` streams (`DS_DSPARK_BATCH_MAX_STREAMS`, default `16`,
/// clamped to `1..=DSPARK_BATCH_MAX_STREAMS`) for lossless A/B benchmarking.
#[inline]
#[must_use]
pub fn configured_dspark_batch_max_streams() -> usize {
    std::env::var("DS_DSPARK_BATCH_MAX_STREAMS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .map_or(DEFAULT_DSPARK_BATCH_MAX_STREAMS, |v| {
            v.clamp(1, DSPARK_BATCH_MAX_STREAMS)
        })
}

/// Optimal lossless draft depth `k_drafts` for batched `DSpark` across `nb` concurrent decode
/// streams given `max_batch`, empirically tuned on 3-trial `T=1.0, top_p=1.0` `effective_tok_per_ms`
/// across the `B <= 64` fused router+Sinkhorn megakernel and GDDR7-saturated `sm120_decode` `MoE` path:
/// - At `max_batch >= 64`: `2..=5 -> 5` (`B=12..30`), `6 -> 4` (`B=30`),
///   `7..=16 -> 3` (`B=28..64`, keeping `C=8` at optimal `B=32` while tripling `C=16` from `k=1` to `k=3`).
/// - At `48 <= max_batch < 64`: `2..=5 -> 5` (`B=12..30`), `6 -> 4` (`B=30`),
///   `7..=11 -> 3` (`B=28..44`), `12..=16 -> 2` (`B=36..48`).
/// - At `32 <= max_batch < 48`: `2..=5 -> 5` (`B=12..30`), `6 -> 4` (`B=30`),
///   `7..=8 -> 3` (`B=28..32`), `9..=10 -> 2` (`B=27..30`), `11..=16 -> 1` (`B=22..32`).
/// - At `16 <= max_batch < 32` (`total_toks <= 16`):
///   `2 -> 5`, `3 -> 4`, `4 -> 3`, `5 -> 2`, `6 -> 1`.
#[inline]
#[must_use]
pub const fn dspark_batch_k_drafts(nb: usize, max_batch: usize) -> Option<usize> {
    if nb < 2 {
        return None;
    }
    if max_batch >= 64 {
        match nb {
            2..=5 => Some(5),
            6 => Some(4),
            7..=DSPARK_BATCH_MAX_STREAMS => Some(3),
            _ => None,
        }
    } else if max_batch >= 48 {
        match nb {
            2..=5 => Some(5),
            6 => Some(4),
            7..=11 => Some(3),
            12..=DSPARK_BATCH_MAX_STREAMS => Some(2),
            _ => None,
        }
    } else if max_batch >= 32 {
        match nb {
            2..=5 => Some(5),
            6 => Some(4),
            7..=8 => Some(3),
            9..=10 => Some(2),
            11..=DSPARK_BATCH_MAX_STREAMS => Some(1),
            _ => None,
        }
    } else if max_batch >= 16 {
        match nb {
            2 => Some(5),
            3 => Some(4),
            4 => Some(3),
            5 => Some(2),
            6 => Some(1),
            _ => None,
        }
    } else {
        None
    }
}

/// Default per-slot base GDDR7 KV ceiling in BF16 mode (`262,144` tokens = 0.78 GiB/slot).
const DEFAULT_KV_VRAM_MAX_TOKS_BF16: usize = 262_144;
/// Default per-slot base GDDR7 KV ceiling in native FP4 mode (`1,048,576` tokens = 0.869 GiB/slot).
const DEFAULT_KV_VRAM_MAX_TOKS_FP4: usize = GB300_ACTUAL_MAX_CONTEXT_TOKENS;
/// Default Slot-0 GDDR7 KV ceiling in BF16 mode (`524,288` tokens = 1.56 GiB, fitting
/// `1×512K + 3×256K` inside Rank 0 headroom; overridable via `DS_KV_SLOT0_VRAM_MAX_TOKS`).
const DEFAULT_KV_SLOT0_VRAM_MAX_TOKS_BF16: usize = 524_288;
/// Default Slot-0 GDDR7 KV ceiling in native FP4 mode (`1,048,576` tokens = 0.869 GiB, so
/// full 1M single-stream stays 100% GDDR7-resident even when `DS_KV_VRAM_MAX_TOKS` is lower).
const DEFAULT_KV_SLOT0_VRAM_MAX_TOKS_FP4: usize = GB300_ACTUAL_MAX_CONTEXT_TOKENS;

/// Tiered per-slot GDDR7 KV ceiling matching min-index slot allocation:
/// - `KvDtype::Bf16` (`3,200 B/tok`):
///   - Slot `0`: `slot0_max_toks.max(base_max_toks)` (default `524,288` = 1.56 GiB)
///   - Slots `1..4`: `base_max_toks` (default `262,144`)
///   - Slots `4..8`: `base_max_toks.min(131_072)`
///   - Slots `8..32`: `base_max_toks.min(32_768)`
///   - Slots `32..`: `base_max_toks.min(16_384)`
/// - `KvDtype::Fp4` (`890 B/tok`, `3.60×` smaller):
///   - Slot `0`: `slot0_max_toks.max(base_max_toks)` (default `1,048,576` = 0.869 GiB)
///   - Slots `1..4`: `base_max_toks` (default `1,048,576` -> `4×1M = 3.48 GiB/GPU`)
///   - Slots `4..8`: `base_max_toks.min(524_288)`
///   - Slots `8..32`: `base_max_toks.min(131_072)`
///   - Slots `32..`: `base_max_toks.min(65_536)`
#[inline]
const fn slot_kv_vram_max_toks(
    slot: usize,
    base_max_toks: usize,
    slot0_max_toks: usize,
    kv_dtype: KvDtype,
) -> usize {
    let (tier_4_8, tier_8_32, tier_32_plus) = match kv_dtype {
        KvDtype::Bf16 => (131_072, 32_768, 16_384),
        KvDtype::Fp4 => (524_288, 131_072, 65_536),
    };
    let cap = if slot == 0 {
        if slot0_max_toks > base_max_toks {
            slot0_max_toks
        } else {
            base_max_toks
        }
    } else if slot < 4 {
        base_max_toks
    } else if slot < 8 {
        if base_max_toks < tier_4_8 { base_max_toks } else { tier_4_8 }
    } else if slot < 32 {
        if base_max_toks < tier_8_32 { base_max_toks } else { tier_8_32 }
    } else if base_max_toks < tier_32_plus {
        base_max_toks
    } else {
        tier_32_plus
    };
    if cap < GPU_PREFAULT_TOKS {
        GPU_PREFAULT_TOKS
    } else {
        cap
    }
}

/// Hard raw-VRAM safety floor (`1.5 GiB`): if raw `cudaMemGetInfo` drops below this floor,
/// expire any pending lazy-discard credit immediately and evict LRU idle hot slots.
const UVM_KV_EMERGENCY_VRAM_FLOOR_BYTES: usize = UVM_KV_DISCARD_FREE_VRAM_WATERMARK_BYTES / 2;
/// Maximum lifetime of un-reclaimed `pending_discarded_vram_bytes` credit (`5 s`) so concurrent
/// non-KV allocations or already-host-resident pages can never permanently inflate `effective_free`.
const UVM_KV_PENDING_DISCARD_TTL: std::time::Duration = std::time::Duration::from_secs(5);

/// Conservative 64 KiB inward-aligned GDDR7-eligible UVM KV tail bytes above `GPU_PREFAULT_TOKS`
/// for a slot with high-water `hw`, GDDR7 ceiling `slot_vram_max`, and storage dtype `kv_dtype`
/// (matches `aligned_discard_span`).
#[inline]
const fn slot_gddr7_aligned_discard_bytes(
    hw: usize,
    slot_vram_max: usize,
    kv_dtype: KvDtype,
) -> usize {
    const PAGE: usize = 65_536;
    let capped = if hw < slot_vram_max {
        hw
    } else {
        slot_vram_max
    };
    if capped <= GPU_PREFAULT_TOKS {
        return 0;
    }
    let mut total = 0usize;
    let mut src = 0usize;
    while src < 4 {
        let ratio = if src < 3 { 2 } else { 1 };
        let start_comp = GPU_PREFAULT_TOKS / ratio;
        let end_comp = capped.div_ceil(ratio);
        if end_comp > start_comp {
            let comp_count = end_comp - start_comp;
            // Subtract one 64 KiB page per span conservatively to match worst-case inward page alignment.
            match kv_dtype {
                KvDtype::Bf16 => {
                    let c_bytes = comp_count.saturating_mul(ds41::HEAD_DIM * 2);
                    let i_bytes = comp_count.saturating_mul(ds41::INDEX_HEAD_DIM * 2);
                    total = total
                        .saturating_add(c_bytes.saturating_sub(PAGE) & !(PAGE - 1))
                        .saturating_add(i_bytes.saturating_sub(PAGE) & !(PAGE - 1));
                }
                KvDtype::Fp4 => {
                    let comp_fp4 = comp_count.saturating_mul(COMP_KV_FP4_BYTES_PER_POS);
                    let comp_sf = comp_count.saturating_mul(COMP_KV_SF_BYTES_PER_POS);
                    let idx_fp4 = comp_count.saturating_mul(INDEX_K_FP4_BYTES_PER_POS);
                    let idx_sf = comp_count.saturating_mul(INDEX_K_SF_BYTES_PER_POS);
                    total = total
                        .saturating_add(comp_fp4.saturating_sub(PAGE) & !(PAGE - 1))
                        .saturating_add(comp_sf.saturating_sub(PAGE) & !(PAGE - 1))
                        .saturating_add(idx_fp4.saturating_sub(PAGE) & !(PAGE - 1))
                        .saturating_add(idx_sf.saturating_sub(PAGE) & !(PAGE - 1));
                }
            }
        }
        src += 1;
    }
    total
}

/// Exact GDDR7-eligible UVM KV tail bytes above `GPU_PREFAULT_TOKS` for a slot with high-water
/// `hw`, GDDR7 ceiling `slot_vram_max`, and storage dtype `kv_dtype`.
#[inline]
const fn slot_gddr7_kv_bytes(hw: usize, slot_vram_max: usize, kv_dtype: KvDtype) -> usize {
    let capped = if hw < slot_vram_max {
        hw
    } else {
        slot_vram_max
    };
    capped
        .saturating_sub(GPU_PREFAULT_TOKS)
        .saturating_mul(kv_dtype.bytes_per_raw_tok())
}

/// Reconcile `pending_discarded_vram_bytes` against `observed_free_b`, TTL expiry, and the hard
/// `emergency_floor`, then select the minimum oldest/LRU subset of idle `hot_kv_candidates` needed
/// to restore headroom to `watermark`.
#[expect(
    clippy::too_many_arguments,
    reason = "pure accounting helper separates watermark reconciliation and LRU victim selection from GPU driver state for deterministic unit testing"
)]
fn reconcile_and_select_hot_kv_discards(
    now: Instant,
    observed_free_b: usize,
    watermark: usize,
    emergency_floor: usize,
    pending_ttl: std::time::Duration,
    kv_dtype: KvDtype,
    burst_kv_to_discard: &[(usize, usize)],
    hot_kv_candidates: &[(usize, usize)],
    slot_vram_max_toks: &[usize],
    slot_last_active_tick: &[u64],
    pending_discarded_vram_bytes: &mut usize,
    pending_discarded_vram_at: &mut Option<Instant>,
    last_observed_free_vram_bytes: &mut Option<usize>,
) -> Vec<(usize, usize)> {
    if let Some(credited_at) = *pending_discarded_vram_at
        && now.saturating_duration_since(credited_at) >= pending_ttl
    {
        *pending_discarded_vram_bytes = 0;
        *pending_discarded_vram_at = None;
    }
    if let Some(prev) = *last_observed_free_vram_bytes
        && observed_free_b > prev
    {
        let driver_reclaimed = observed_free_b - prev;
        *pending_discarded_vram_bytes =
            pending_discarded_vram_bytes.saturating_sub(driver_reclaimed);
        if *pending_discarded_vram_bytes == 0 {
            *pending_discarded_vram_at = None;
        }
    }
    *last_observed_free_vram_bytes = Some(observed_free_b);

    // Hard raw-VRAM emergency bypass: never let stale lazy-discard estimates blind eviction when
    // real free GDDR7 drops below the emergency safety floor.
    if observed_free_b < emergency_floor {
        *pending_discarded_vram_bytes = 0;
        *pending_discarded_vram_at = None;
    }

    let effective_free = observed_free_b.saturating_add(*pending_discarded_vram_bytes);
    if effective_free >= watermark {
        return Vec::new();
    }
    let burst_bytes: usize = burst_kv_to_discard
        .iter()
        .map(|&(slot, hw)| {
            let vmax = slot_vram_max_toks.get(slot).copied().unwrap_or(0);
            slot_gddr7_aligned_discard_bytes(hw, vmax, kv_dtype)
        })
        .sum();
    let mut projected_free = effective_free.saturating_add(burst_bytes);
    if projected_free >= watermark {
        return Vec::new();
    }
    let mut sorted = hot_kv_candidates.to_vec();
    sorted.sort_by_key(|&(slot, _)| {
        (slot_last_active_tick.get(slot).copied().unwrap_or(0), slot)
    });
    let mut selected = Vec::new();
    for (slot, hw) in sorted {
        if projected_free >= watermark {
            break;
        }
        let vmax = slot_vram_max_toks.get(slot).copied().unwrap_or(0);
        let bytes = slot_gddr7_aligned_discard_bytes(hw, vmax, kv_dtype);
        if bytes == 0 {
            continue;
        }
        selected.push((slot, hw));
        projected_free = projected_free.saturating_add(bytes);
    }
    selected
}

fn hot_expert_cache_path() -> Option<std::path::PathBuf> {
    let home = std::env::var_os("HOME")?;
    Some(
        std::path::PathBuf::from(home)
            .join(".cache")
            .join("deepseek-scratch")
            .join("hot-experts-v1.bin"),
    )
}

fn load_hot_expert_cache(n_layers: usize, n_experts: usize) -> Option<Vec<Vec<u64>>> {
    let path = hot_expert_cache_path()?;
    let bytes = std::fs::read(&path).ok()?;
    let expected_len = 16 + n_layers * n_experts * 8;
    if bytes.len() != expected_len || &bytes[0..8] != HOT_EXPERT_CACHE_MAGIC {
        return None;
    }
    let layers = id_usize(u32::from_le_bytes(bytes[8..12].try_into().ok()?));
    let experts = id_usize(u32::from_le_bytes(bytes[12..16].try_into().ok()?));
    if layers != n_layers || experts != n_experts {
        return None;
    }
    let mut out = vec![vec![0u64; n_experts]; n_layers];
    let mut off = 16usize;
    for row in &mut out {
        for v in row.iter_mut() {
            *v = u64::from_le_bytes(bytes[off..off + 8].try_into().ok()?);
            off += 8;
        }
    }
    Some(out)
}

fn save_hot_expert_cache(counts: &[Vec<u64>]) {
    let Some(path) = hot_expert_cache_path() else {
        return;
    };
    if counts.is_empty() || counts[0].is_empty() {
        return;
    }
    let n_layers = counts.len();
    let n_experts = counts[0].len();
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let mut buf = Vec::with_capacity(16 + n_layers * n_experts * 8);
    buf.extend_from_slice(HOT_EXPERT_CACHE_MAGIC);
    buf.extend_from_slice(&token_u32(n_layers).to_le_bytes());
    buf.extend_from_slice(&token_u32(n_experts).to_le_bytes());
    for row in counts {
        for &v in row {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    let tmp = path.with_extension(format!("bin.tmp.{}", std::process::id()));
    if std::fs::write(&tmp, &buf).is_ok() {
        let _ = std::fs::rename(&tmp, &path);
    }
}

impl Drop for Gb300ModelRunner {
    fn drop(&mut self) {
        if !self.is_probe_mode
            && self
                .cumulative_expert_hits
                .iter()
                .any(|r| r.iter().any(|&v| v > 0))
        {
            save_hot_expert_cache(&self.cumulative_expert_hits);
        }
    }
}

fn load_u16_hbm(store: &SafetensorsStore, name: &str, stream: &CudaStream) -> Result<DeviceBuf<u16>> {
    let bytes = store.tensor_bytes(name)?;
    let slice: &[u16] = alined_slice(bytes).with_context(|| format!("BF16 tensor {name}"))?;
    DeviceBuf::from_slice(slice, stream)
}

fn load_u16_hbm_row_shard(
    store: &SafetensorsStore,
    name: &str,
    rank: usize,
    world_size: usize,
    stream: &CudaStream,
) -> Result<DeviceBuf<u16>> {
    let bytes = store.tensor_bytes(name)?;
    let slice: &[u16] = alined_slice(bytes).with_context(|| format!("BF16 tensor {name}"))?;
    if world_size <= 1 {
        return DeviceBuf::from_slice(slice, stream);
    }
    ensure!(
        rank < world_size && slice.len().is_multiple_of(world_size),
        "BF16 tensor {name} len {} not divisible by tp={world_size} or rank={rank} >= tp",
        slice.len()
    );
    let chunk = slice.len() / world_size;
    DeviceBuf::from_slice(&slice[rank * chunk..(rank + 1) * chunk], stream)
}

fn load_u16_uva(store: &SafetensorsStore, name: &str) -> Result<UvaPinnedBuf<u16>> {
    let bytes = store.tensor_bytes(name)?;
    let slice: &[u16] = alined_slice(bytes).with_context(|| format!("BF16 tensor {name}"))?;
    UvaPinnedBuf::from_slice(slice)
}

fn load_f32_hbm(store: &SafetensorsStore, name: &str, stream: &CudaStream) -> Result<DeviceBuf<f32>> {
    let bytes = store.tensor_bytes(name)?;
    let slice: &[f32] = alined_slice(bytes).with_context(|| format!("f32 tensor {name}"))?;
    DeviceBuf::from_slice(slice, stream)
}

fn load_f32_hbm_shard(
    store: &SafetensorsStore,
    name: &str,
    rank: usize,
    world_size: usize,
    stream: &CudaStream,
) -> Result<DeviceBuf<f32>> {
    let bytes = store.tensor_bytes(name)?;
    let slice: &[f32] = alined_slice(bytes).with_context(|| format!("f32 tensor {name}"))?;
    if world_size <= 1 {
        return DeviceBuf::from_slice(slice, stream);
    }
    ensure!(
        slice.len() % world_size == 0,
        "f32 tensor {name} len {} not divisible by tp={world_size}",
        slice.len()
    );
    let chunk = slice.len() / world_size;
    DeviceBuf::from_slice(&slice[rank * chunk..(rank + 1) * chunk], stream)
}

fn swizzle_fp8_weight(
    w_bytes: &[u8],
    s_bytes: &[u8],
    n: usize,
    k: usize,
    stream: &CudaStream,
) -> Result<Fp8Weight> {
    let weight = DeviceBuf::from_slice(w_bytes, stream)?;
    let scale = DeviceBuf::from_slice(s_bytes, stream)?;
    // SAFETY: pure size query for `(n, k)`.
    let sw_bytes = unsafe { ffi::ds_fp8_swizzled_scale_bytes(count_i32(n), count_i32(k)) };
    let mut scale_swizzled = DeviceBuf::<u8>::alloc(sw_bytes)?;
    check_cuda(
        // SAFETY: `scale` and `scale_swizzled` are live buffers sized for `(n, k)` on `stream`.
        unsafe {
            ffi::ds_swizzle_fp8_blk32_scales(
                scale.as_ptr(),
                scale_swizzled.as_mut_ptr(),
                count_i32(n),
                count_i32(k),
                stream.raw(),
            )
        },
        "swizzle_fp8_scales",
    )?;
    Ok(Fp8Weight {
        weight,
        scale,
        scale_swizzled,
        n,
        k,
    })
}

fn load_fp8_hbm(store: &SafetensorsStore, prefix: &str, stream: &CudaStream) -> Result<Fp8Weight> {
    let w_name = format!("{prefix}.weight");
    let s_name = format!("{prefix}.scale");
    let w_meta = store
        .get_meta(&w_name)
        .with_context(|| format!("missing {w_name}"))?;
    swizzle_fp8_weight(
        store.tensor_bytes(&w_name)?,
        store.tensor_bytes(&s_name)?,
        w_meta.shape[0],
        w_meta.shape[1],
        stream,
    )
}

fn load_fp8_hbm_row_shard(
    store: &SafetensorsStore,
    prefix: &str,
    rank: usize,
    world_size: usize,
    stream: &CudaStream,
) -> Result<Fp8Weight> {
    if world_size <= 1 {
        return load_fp8_hbm(store, prefix, stream);
    }
    let w_name = format!("{prefix}.weight");
    let s_name = format!("{prefix}.scale");
    let w_meta = store
        .get_meta(&w_name)
        .with_context(|| format!("missing {w_name}"))?;
    let n = w_meta.shape[0];
    let k = w_meta.shape[1];
    ensure!(n % world_size == 0, "{w_name} n={n} not divisible by tp={world_size}");
    let n_local = n / world_size;
    ensure!(n_local % 32 == 0, "{w_name} n_local={n_local} not multiple of 32");
    let w_all = store.tensor_bytes(&w_name)?;
    let s_all = store.tensor_bytes(&s_name)?;
    let w_off = rank * n_local * k;
    let s_cols = k / 32;
    let s_rows_local = n_local / 32;
    let s_off = rank * s_rows_local * s_cols;
    swizzle_fp8_weight(
        &w_all[w_off..w_off + n_local * k],
        &s_all[s_off..s_off + s_rows_local * s_cols],
        n_local,
        k,
        stream,
    )
}

/// Pure 5-block (`K0..K3, V`) row-sharding slice helper for FP8 block-32 `engram.wkv` weight + scale.
///
/// For each block `blk in 0..(hc_mult + 1)`, extracts weight rows
/// `[blk * dim + rank * dim_local .. blk * dim + (rank + 1) * dim_local]` and the matching
/// block-32 UE8M0 scale rows `[blk * (dim/32) + rank * (dim_local/32) .. + dim_local/32]`.
#[expect(
    clippy::too_many_arguments,
    reason = "pure slice-sharding helper takes tensor name, weight/scale slices, TP coords, and shape explicitly for unit testing"
)]
pub(crate) fn shard_engram_wkv_fp8_slices(
    name: &str,
    w_all: &[u8],
    s_all: &[u8],
    rank: usize,
    world_size: usize,
    hc_mult: usize,
    dim: usize,
    k: usize,
) -> Result<(Vec<u8>, Vec<u8>)> {
    ensure!(
        world_size > 0 && rank < world_size,
        "{name}: invalid TP rank {rank} for world_size {world_size}"
    );
    ensure!(
        dim > 0 && dim.is_multiple_of(world_size),
        "{name}: dim={dim} not divisible by world_size={world_size}"
    );
    let dim_local = dim / world_size;
    ensure!(
        dim_local.is_multiple_of(32),
        "{name}: dim_local={dim_local} not multiple of 32"
    );
    ensure!(
        k > 0 && k.is_multiple_of(32),
        "{name}: k={k} not multiple of 32"
    );
    let n_blocks = hc_mult + 1;
    let total_rows = n_blocks * dim;
    let expected_w = total_rows * k;
    ensure!(
        w_all.len() == expected_w,
        "{name}: weight len {} != expected {expected_w} ([{total_rows}, {k}])",
        w_all.len()
    );
    let s_dim = dim / 32;
    let s_dim_local = dim_local / 32;
    let s_cols = k / 32;
    let expected_s = (n_blocks * s_dim) * s_cols;
    ensure!(
        s_all.len() == expected_s,
        "{name}: scale len {} != expected {expected_s} ([{}, {s_cols}])",
        s_all.len(),
        n_blocks * s_dim
    );

    let mut w_sh = Vec::with_capacity(n_blocks * dim_local * k);
    let mut s_sh = Vec::with_capacity(n_blocks * s_dim_local * s_cols);
    for blk in 0..n_blocks {
        let w_row0 = blk * dim + rank * dim_local;
        let w_off = w_row0 * k;
        w_sh.extend_from_slice(&w_all[w_off..w_off + dim_local * k]);

        let s_row0 = blk * s_dim + rank * s_dim_local;
        let s_off = s_row0 * s_cols;
        s_sh.extend_from_slice(&s_all[s_off..s_off + s_dim_local * s_cols]);
    }
    Ok((w_sh, s_sh))
}

fn load_engram_wkv_fp8_hbm_block_row_shard(
    store: &SafetensorsStore,
    prefix: &str,
    rank: usize,
    world_size: usize,
    hc_mult: usize,
    dim: usize,
    stream: &CudaStream,
) -> Result<Fp8Weight> {
    let w_name = format!("{prefix}.weight");
    let s_name = format!("{prefix}.scale");
    let w_meta = store
        .get_meta(&w_name)
        .with_context(|| format!("missing {w_name}"))?;
    let expected_rows = (hc_mult + 1) * dim;
    ensure!(
        w_meta.shape.len() == 2 && w_meta.shape[0] == expected_rows,
        "{w_name} shape {:?} != [{expected_rows}, k]",
        w_meta.shape
    );
    let k = w_meta.shape[1];
    let w_all = store.tensor_bytes(&w_name)?;
    let s_all = store.tensor_bytes(&s_name)?;
    let (w_sh, s_sh) =
        shard_engram_wkv_fp8_slices(&w_name, w_all, s_all, rank, world_size, hc_mult, dim, k)?;
    let n_local = (hc_mult + 1) * (dim / world_size);
    swizzle_fp8_weight(&w_sh, &s_sh, n_local, k, stream)
}

fn load_fp8_hbm_col_shard(
    store: &SafetensorsStore,
    prefix: &str,
    rank: usize,
    world_size: usize,
    stream: &CudaStream,
) -> Result<Fp8Weight> {
    if world_size <= 1 {
        return load_fp8_hbm(store, prefix, stream);
    }
    let w_name = format!("{prefix}.weight");
    let s_name = format!("{prefix}.scale");
    let w_meta = store
        .get_meta(&w_name)
        .with_context(|| format!("missing {w_name}"))?;
    let n = w_meta.shape[0];
    let k = w_meta.shape[1];
    ensure!(k % world_size == 0, "{w_name} k={k} not divisible by tp={world_size}");
    let k_local = k / world_size;
    ensure!(k_local % 32 == 0, "{w_name} k_local={k_local} not multiple of 32");
    let w_all = store.tensor_bytes(&w_name)?;
    let s_all = store.tensor_bytes(&s_name)?;
    let col0 = rank * k_local;
    let mut w_sh = Vec::with_capacity(n * k_local);
    for r in 0..n {
        let base = r * k + col0;
        w_sh.extend_from_slice(&w_all[base..base + k_local]);
    }
    let s_rows = n / 32;
    let s_cols = k / 32;
    let s_cols_local = k_local / 32;
    let sc0 = rank * s_cols_local;
    let mut s_sh = Vec::with_capacity(s_rows * s_cols_local);
    for sr in 0..s_rows {
        let base = sr * s_cols + sc0;
        s_sh.extend_from_slice(&s_all[base..base + s_cols_local]);
    }
    swizzle_fp8_weight(&w_sh, &s_sh, n, k_local, stream)
}

fn load_stacked_fp8_w13_hbm_row_shard(
    store: &SafetensorsStore,
    p1: &str,
    p3: &str,
    rank: usize,
    world_size: usize,
    stream: &CudaStream,
) -> Result<Fp8Weight> {
    if world_size <= 1 {
        return load_stacked_fp8_w13_hbm(store, p1, p3, stream);
    }
    let w1_b = store.tensor_bytes(&format!("{p1}.weight"))?;
    let s1_b = store.tensor_bytes(&format!("{p1}.scale"))?;
    let w3_b = store.tensor_bytes(&format!("{p3}.weight"))?;
    let s3_b = store.tensor_bytes(&format!("{p3}.scale"))?;
    let m1 = store.get_meta(&format!("{p1}.weight")).context("stacked fp8 p1")?;
    let m3 = store.get_meta(&format!("{p3}.weight")).context("stacked fp8 p3")?;
    ensure!(
        m1.shape[0] == m3.shape[0] && m1.shape[0] % world_size == 0,
        "stacked fp8 row shard mismatch: {:?} vs {:?} tp={world_size}",
        m1.shape,
        m3.shape
    );
    let n1_local = m1.shape[0] / world_size;
    let k = m1.shape[1];
    ensure!(n1_local % 32 == 0, "stacked fp8 n1_local={n1_local} not multiple of 32");
    let w_off = rank * n1_local * k;
    let w_len = n1_local * k;
    let s_cols = k / 32;
    let s_rows_local = n1_local / 32;
    let s_off = rank * s_rows_local * s_cols;
    let s_len = s_rows_local * s_cols;
    let mut w_all = Vec::with_capacity(w_len * 2);
    w_all.extend_from_slice(&w1_b[w_off..w_off + w_len]);
    w_all.extend_from_slice(&w3_b[w_off..w_off + w_len]);
    let mut s_all = Vec::with_capacity(s_len * 2);
    s_all.extend_from_slice(&s1_b[s_off..s_off + s_len]);
    s_all.extend_from_slice(&s3_b[s_off..s_off + s_len]);
    swizzle_fp8_weight(&w_all, &s_all, n1_local * 2, k, stream)
}

fn pack_expert_into_slot(store: &SafetensorsStore, ep: &str, dst: &mut [u8]) -> Result<()> {
    let w1 = store.tensor_bytes(&format!("{ep}.w1.weight"))?;
    let s1 = store.tensor_bytes(&format!("{ep}.w1.scale"))?;
    let w2 = store.tensor_bytes(&format!("{ep}.w2.weight"))?;
    let s2 = store.tensor_bytes(&format!("{ep}.w2.scale"))?;
    let w3 = store.tensor_bytes(&format!("{ep}.w3.weight"))?;
    let s3 = store.tensor_bytes(&format!("{ep}.w3.scale"))?;
    dst[EXP_W1_OFF..EXP_W1_OFF + EXP_W1_BYTES].copy_from_slice(w1);
    dst[EXP_W1_SC_OFF..EXP_W1_SC_OFF + EXP_W1_SC_BYTES].copy_from_slice(s1);
    dst[EXP_W2_OFF..EXP_W2_OFF + EXP_W2_BYTES].copy_from_slice(w2);
    dst[EXP_W2_SC_OFF..EXP_W2_SC_OFF + EXP_W2_SC_BYTES].copy_from_slice(s2);
    dst[EXP_W3_OFF..EXP_W3_OFF + EXP_W3_BYTES].copy_from_slice(w3);
    dst[EXP_W3_SC_OFF..EXP_W3_SC_OFF + EXP_W3_SC_BYTES].copy_from_slice(s3);
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "packs all six MXFP4 expert weight/scale slices for a given TP rank into one contiguous slot"
)]
fn pack_expert_shard_slices(
    ep: &str,
    w1: &[u8],
    s1: &[u8],
    w2: &[u8],
    s2: &[u8],
    w3: &[u8],
    s3: &[u8],
    rank: usize,
    world_size: usize,
    dst: &mut [u8],
) -> Result<()> {
    ensure!(
        world_size > 0
            && rank < world_size
            && ds41::MOE_INTERMEDIATE_SIZE.is_multiple_of(world_size)
            && (ds41::MOE_INTERMEDIATE_SIZE / world_size).is_multiple_of(64),
        "{ep}: invalid TP-sharded MoE coordinates (rank={rank}, world_size={world_size}, inter={})",
        ds41::MOE_INTERMEDIATE_SIZE
    );
    let inter_local = ds41::MOE_INTERMEDIATE_SIZE / world_size;
    let layout = ExpertSlotLayout::for_inter(inter_local);
    ensure!(
        dst.len() == layout.stride,
        "{ep}: shard slot len {} != expected {}",
        dst.len(),
        layout.stride
    );
    ensure!(
        w1.len() == EXP_W1_BYTES,
        "{ep}.w1.weight len {} != expected {EXP_W1_BYTES}",
        w1.len()
    );
    ensure!(
        s1.len() == EXP_W1_SC_BYTES,
        "{ep}.w1.scale len {} != expected {EXP_W1_SC_BYTES}",
        s1.len()
    );
    ensure!(
        w2.len() == EXP_W2_BYTES,
        "{ep}.w2.weight len {} != expected {EXP_W2_BYTES}",
        w2.len()
    );
    ensure!(
        s2.len() == EXP_W2_SC_BYTES,
        "{ep}.w2.scale len {} != expected {EXP_W2_SC_BYTES}",
        s2.len()
    );
    ensure!(
        w3.len() == EXP_W3_BYTES,
        "{ep}.w3.weight len {} != expected {EXP_W3_BYTES}",
        w3.len()
    );
    ensure!(
        s3.len() == EXP_W3_SC_BYTES,
        "{ep}.w3.scale len {} != expected {EXP_W3_SC_BYTES}",
        s3.len()
    );

    // w1, w1.scale, w3, w3.scale: contiguous row shard `[rank * inter_local .. (rank + 1) * inter_local]`
    let w1_start = rank * layout.w1_bytes;
    let s1_start = rank * layout.w1_sc_bytes;
    dst[layout.w1_off..layout.w1_off + layout.w1_bytes]
        .copy_from_slice(&w1[w1_start..w1_start + layout.w1_bytes]);
    dst[layout.w1_sc_off..layout.w1_sc_off + layout.w1_sc_bytes]
        .copy_from_slice(&s1[s1_start..s1_start + layout.w1_sc_bytes]);
    dst[layout.w3_off..layout.w3_off + layout.w3_bytes]
        .copy_from_slice(&w3[w1_start..w1_start + layout.w3_bytes]);
    dst[layout.w3_sc_off..layout.w3_sc_off + layout.w3_sc_bytes]
        .copy_from_slice(&s3[s1_start..s1_start + layout.w3_sc_bytes]);

    // w2, w2.scale: column shard across all `HIDDEN_SIZE` (5120) rows
    let w2_full_row = ds41::MOE_INTERMEDIATE_SIZE / 2; // 1152 B
    let w2_local_row = inter_local / 2; // 288 B for TP=4
    let w2_col_off = rank * w2_local_row;
    let dst_weight2 = &mut dst[layout.w2_off..layout.w2_off + layout.w2_bytes];
    for r in 0..ds41::HIDDEN_SIZE {
        let src_off = r * w2_full_row + w2_col_off;
        let dst_off = r * w2_local_row;
        dst_weight2[dst_off..dst_off + w2_local_row]
            .copy_from_slice(&w2[src_off..src_off + w2_local_row]);
    }

    let s2_full_row = ds41::MOE_INTERMEDIATE_SIZE / 32; // 72 B
    let s2_local_row = inter_local / 32; // 18 B for TP=4
    let s2_col_off = rank * s2_local_row;
    let dst_scale2 = &mut dst[layout.w2_sc_off..layout.w2_sc_off + layout.w2_sc_bytes];
    for r in 0..ds41::HIDDEN_SIZE {
        let src_off = r * s2_full_row + s2_col_off;
        let dst_off = r * s2_local_row;
        dst_scale2[dst_off..dst_off + s2_local_row]
            .copy_from_slice(&s2[src_off..src_off + s2_local_row]);
    }
    Ok(())
}

fn pack_expert_shard_into_slot(
    store: &SafetensorsStore,
    ep: &str,
    rank: usize,
    world_size: usize,
    dst: &mut [u8],
) -> Result<()> {
    let w1 = store.tensor_bytes(&format!("{ep}.w1.weight"))?;
    let s1 = store.tensor_bytes(&format!("{ep}.w1.scale"))?;
    let w2 = store.tensor_bytes(&format!("{ep}.w2.weight"))?;
    let s2 = store.tensor_bytes(&format!("{ep}.w2.scale"))?;
    let w3 = store.tensor_bytes(&format!("{ep}.w3.weight"))?;
    let s3 = store.tensor_bytes(&format!("{ep}.w3.scale"))?;
    pack_expert_shard_slices(ep, w1, s1, w2, s2, w3, s3, rank, world_size, dst)
}

fn load_stacked_fp8_w13_hbm(
    store: &SafetensorsStore,
    p1: &str,
    p3: &str,
    stream: &CudaStream,
) -> Result<Fp8Weight> {
    let w1_b = store.tensor_bytes(&format!("{p1}.weight"))?;
    let s1_b = store.tensor_bytes(&format!("{p1}.scale"))?;
    let w3_b = store.tensor_bytes(&format!("{p3}.weight"))?;
    let s3_b = store.tensor_bytes(&format!("{p3}.scale"))?;
    let m1 = store.get_meta(&format!("{p1}.weight")).context("stacked fp8 p1")?;
    let m3 = store.get_meta(&format!("{p3}.weight")).context("stacked fp8 p2")?;
    let n = m1.shape[0] + m3.shape[0];
    let k = m1.shape[1];
    let mut w_all = Vec::with_capacity(w1_b.len() + w3_b.len());
    w_all.extend_from_slice(w1_b);
    w_all.extend_from_slice(w3_b);
    let mut s_all = Vec::with_capacity(s1_b.len() + s3_b.len());
    s_all.extend_from_slice(s1_b);
    s_all.extend_from_slice(s3_b);

    let weight = DeviceBuf::from_slice(&w_all, stream)?;
    let scale = DeviceBuf::from_slice(&s_all, stream)?;
    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
    let sw_bytes = unsafe { ffi::ds_fp8_swizzled_scale_bytes(count_i32(n), count_i32(k)) };
    let mut scale_swizzled = DeviceBuf::<u8>::alloc(sw_bytes)?;
    check_cuda(
        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
        unsafe {
            ffi::ds_swizzle_fp8_blk32_scales(
                scale.as_ptr(),
                scale_swizzled.as_mut_ptr(),
                count_i32(n),
                count_i32(k),
                stream.raw(),
            )
        },
        "swizzle_shared_w13",
    )?;
    Ok(Fp8Weight {
        weight,
        scale,
        scale_swizzled,
        n,
        k,
    })
}

#[expect(
    clippy::too_many_lines,
    reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the slab packer needs the layer id, the HBM/UVA expert split, the stager, the stream and the phase callback in one call site"
)]
fn load_layer_slabs(
    store: &SafetensorsStore,
    layer_id: usize,
    max_experts: usize,
    hot_hbm_experts: usize,
    seed_hits: Option<&[u64]>,
    tp: TpConfig,
    moe_shard_mode: MoeShardMode,
    engram_wkv_shard_mode: EngramWkvShardMode,
    staging: &mut UvaPinnedBuf<u8>,
    stream: &CudaStream,
    on_phase: &mut dyn FnMut(&str),
) -> Result<(LayerWeights, usize, usize)> {
    let p = format!("layers.{layer_id}");
    let tp_sharded = moe_shard_mode.is_tp_sharded();
    let inter_local = if tp_sharded {
        ds41::MOE_INTERMEDIATE_SIZE / tp.world_size
    } else {
        ds41::MOE_INTERMEDIATE_SIZE
    };
    let layout = ExpertSlotLayout::for_inter(inter_local);
    // Under TP-sharded MoE (`tp.world_size > 1`, default), every rank holds ALL `0..max_experts`
    // sharded to `inter_local = 2304 / world_size` (0 cold UVA experts, 0 B extra VRAM vs EP!).
    // Under EP fallback (`DS_MOE_EP_MODE=1`), rank `r` owns full experts `e % world_size == r`.
    let (hbm_ids_vec, uva_ids_vec): (Vec<usize>, Vec<usize>) = if tp_sharded {
        ((0..max_experts).collect(), Vec::new())
    } else if tp.world_size > 1 {
        let owned: Vec<usize> = (0..max_experts)
            .filter(|&e| e % tp.world_size == tp.rank)
            .collect();
        (owned, Vec::new())
    } else {
        let hbm_exp = hot_hbm_experts.min(max_experts);
        on_phase("Ranking experts for HBM / Grace placement");
        let mut ranked_ids: Vec<usize> = (0..max_experts).collect();
        if max_experts == ds41::N_ROUTED_EXPERTS
            && let (Ok(bias_bytes), Ok(w_bytes)) = (
                store.tensor_bytes(&format!("{p}.ffn.gate.bias")),
                store.tensor_bytes(&format!("{p}.ffn.gate.weight")),
            ) {
                let biases: &[f32] = alined_slice(bias_bytes)
                    .with_context(|| format!("{p}.ffn.gate.bias"))?;
                let w_u16: &[u16] = alined_slice(w_bytes)
                    .with_context(|| format!("{p}.ffn.gate.weight"))?;
                let d = ds41::HIDDEN_SIZE;
                let scores: Vec<f32> = (0..max_experts)
                    .into_par_iter()
                    .map(|e| {
                        let row = &w_u16[e * d..(e + 1) * d];
                        let mut s2 = 0.0f32;
                        for &bits in row {
                            let v = f32::from_bits(u32::from(bits) << 16);
                            s2 += v * v;
                        }
                        let z = 2.15f32 * s2.sqrt();
                        let sp = if z > 20.0 { z } else { z.exp().ln_1p() };
                        sp.sqrt() + biases[e]
                    })
                    .collect();
                if let Some(hits) = seed_hits {
                    ranked_ids.sort_by(|&a, &b| {
                        hits[b]
                            .cmp(&hits[a])
                            .then_with(|| {
                                scores[b]
                                    .partial_cmp(&scores[a])
                                    .unwrap_or(std::cmp::Ordering::Equal)
                            })
                    });
                } else {
                    ranked_ids.sort_by(|&a, &b| {
                        scores[b]
                            .partial_cmp(&scores[a])
                            .unwrap_or(std::cmp::Ordering::Equal)
                    });
                }
            }
        (ranked_ids[..hbm_exp].to_vec(), ranked_ids[hbm_exp..max_experts].to_vec())
    };
    let hbm_ids = hbm_ids_vec.as_slice();
    let uva_ids = uva_ids_vec.as_slice();
    let hbm_exp = hbm_ids.len();
    let uva_exp = uva_ids.len();

    // 1. Pack hot HBM experts in sequential NVMe disk order `(shard_idx, file_offset)` across 72 Grace cores
    //    into their target `slot_idx` inside pinned staging, then ONE NVLink-C2C H2D copy!
    let hbm_expert_slab = if hbm_exp > 0 {
        let hbm_bytes = hbm_exp * layout.stride;
        ensure!(
            staging.len() >= hbm_bytes,
            "layer {layer_id}: staging buffer len {} < required hbm_bytes {hbm_bytes} (hbm_exp={hbm_exp}, stride={})",
            staging.len(),
            layout.stride
        );
        on_phase("Reading / packing hot checkpoint weights (Grace staging)");
        let mut hbm_work: Vec<(usize, usize, (usize, usize))> = hbm_ids
            .iter()
            .enumerate()
            .map(|(slot_idx, &orig_e)| {
                let ord = store.tensor_disk_order(&format!("{p}.ffn.experts.{orig_e}.w1.weight"));
                (slot_idx, orig_e, ord)
            })
            .collect();
        hbm_work.sort_unstable_by_key(|&(_, _, ord)| ord);
        let stage_base = ptr_usize_mut(staging.as_mut_ptr());
        hbm_work.into_par_iter().try_for_each(|(slot_idx, orig_e, _)| {
            let ep = format!("{p}.ffn.experts.{orig_e}");
            #[expect(
                clippy::multiple_unsafe_ops_per_block,
                reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
            )]
            // SAFETY: `staging.len() >= hbm_exp * layout.stride` was verified above, and each
            // parallel task writes to its own disjoint `[slot_idx * layout.stride .. +layout.stride)` range.
            let slot = unsafe {
                std::slice::from_raw_parts_mut(
                    addr_ptr_mut::<u8>(stage_base).add(slot_idx * layout.stride),
                    layout.stride,
                )
            };
            if tp_sharded {
                pack_expert_shard_into_slot(store, &ep, tp.rank, tp.world_size, slot)
            } else {
                pack_expert_into_slot(store, &ep, slot)
            }
        })?;
        // This measures allocation/enqueue on the host, not isolated GPU copy latency:
        // the H2D transfer still overlaps cold packing, and we keep the existing sync below.
        on_phase("Allocating HBM / enqueueing hot-weight transfers");
        let mut dev_slab = DeviceBuf::<u8>::alloc(hbm_bytes)?;
        check_cuda(
            // SAFETY: the copy runs between two ranges that are live for the whole call, each side owning the bytys it moves, and it is queued on their own stream.
            unsafe {
                ffi::ds_cuda_memcpy_h2d(
                    dev_slab.as_mut_ptr().cast(),
                    staging.as_ptr().cast(),
                    hbm_bytes,
                    stream.raw(),
                )
            },
            "hbm_expert_slab_h2d",
        )?;
        Some(dev_slab)
    } else {
        None
    };

    // 2. Pack ONLY the 54 cold Grace-C2C UVA experts in sequential disk order, plus reserve 16 lazy
    //    spare slots/layer for on-demand evicted hot experts (saves ~60 GiB cudaHostAlloc + ~72 GiB
    //    boot memcpy while keeping full LFU hot-swap headroom across the bottom 96 HBM experts!).
    let shadow_floor_span = if max_experts == ds41::N_ROUTED_EXPERTS && uva_exp > 0 {
        96usize.min(hbm_exp)
    } else {
        0
    };
    let spare_uva_cnt = if max_experts == ds41::N_ROUTED_EXPERTS && uva_exp > 0 {
        16usize
    } else {
        0
    };
    let swap_floor_slot = hbm_exp.saturating_sub(shadow_floor_span);
    let mut uva_backing_slot = vec![-1i16; max_experts];
    let mut hbm_slot_of = vec![-1i16; max_experts];
    for (slot_idx, &orig_e) in hbm_ids.iter().enumerate() {
        hbm_slot_of[orig_e] = dim_i16(slot_idx);
    }
    let uva_total_slots = if uva_exp > 0 { uva_exp + spare_uva_cnt } else { 0 };
    let uva_next_spare_slot = uva_exp;
    let uva_expert_slab = if uva_exp > 0 {
        on_phase("Allocating Grace cold weight slabs");
        let mut uva_slab = UvaPinnedBuf::<u8>::alloc(uva_total_slots * EXP_STRIDE)?;
        on_phase("Reading / packing cold checkpoint weights (Grace UVA)");
        let mut uva_work: Vec<(usize, usize, (usize, usize))> = uva_ids
            .iter()
            .enumerate()
            .map(|(slot_idx, &orig_e)| {
                let ord = store.tensor_disk_order(&format!("{p}.ffn.experts.{orig_e}.w1.weight"));
                (slot_idx, orig_e, ord)
            })
            .collect();
        uva_work.sort_unstable_by_key(|&(_, _, ord)| ord);
        let uva_base = ptr_usize_mut(uva_slab.as_mut_ptr());
        uva_work.into_par_iter().try_for_each(|(slot_idx, orig_e, _)| {
            let ep = format!("{p}.ffn.experts.{orig_e}");
            #[expect(
                clippy::multiple_unsafe_ops_per_block,
                reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
            )]
            // SAFETY: the view was derived from a live `UVa`/mmap slab of exactly this length, so it covers initialised bytys the slab owns.
            let slot = unsafe {
                std::slice::from_raw_parts_mut(
                    addr_ptr_mut::<u8>(uva_base).add(slot_idx * EXP_STRIDE),
                    EXP_STRIDE,
                )
            };
            pack_expert_into_slot(store, &ep, slot)
        })?;
        for (slot_idx, &orig_e) in uva_ids.iter().enumerate() {
            uva_backing_slot[orig_e] = dim_i16(slot_idx);
        }
        Some(uva_slab)
    } else {
        None
    };

    on_phase("Building HBM / Grace expert pointer tables");
    // 3. Build device expert pointer table indexed by ORIGINAL expert id `orig_e`!
    let mut ptrs = vec![
        ffi::DsMxfp4ExpertPtrs {
            w1: std::ptr::null(),
            w1_scale: std::ptr::null(),
            w2: std::ptr::null(),
            w2_scale: std::ptr::null(),
            w3: std::ptr::null(),
            w3_scale: std::ptr::null(),
            is_hbm: 0,
        };
        max_experts
    ];
    if let Some(ref hbm_slab) = hbm_expert_slab {
        let base = hbm_slab.as_ptr();
        for (slot_idx, &orig_e) in hbm_ids.iter().enumerate() {
            // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
            let base_ptr = unsafe { base.add(slot_idx * layout.stride) };
            ptrs[orig_e] = ffi::DsMxfp4ExpertPtrs {
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                w1: unsafe { base_ptr.add(layout.w1_off) },
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                w1_scale: unsafe { base_ptr.add(layout.w1_sc_off) },
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                w2: unsafe { base_ptr.add(layout.w2_off) },
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                w2_scale: unsafe { base_ptr.add(layout.w2_sc_off) },
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                w3: unsafe { base_ptr.add(layout.w3_off) },
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                w3_scale: unsafe { base_ptr.add(layout.w3_sc_off) },
                is_hbm: 1,
            };
        }
    }
    if let Some(ref uva_slab) = uva_expert_slab {
        let base = uva_slab.as_ptr();
        for (slot_idx, &orig_e) in uva_ids.iter().enumerate() {
            // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
            let base_ptr = unsafe { base.add(slot_idx * EXP_STRIDE) };
            ptrs[orig_e] = ffi::DsMxfp4ExpertPtrs {
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                w1: unsafe { base_ptr.add(EXP_W1_OFF) },
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                w1_scale: unsafe { base_ptr.add(EXP_W1_SC_OFF) },
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                w2: unsafe { base_ptr.add(EXP_W2_OFF) },
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                w2_scale: unsafe { base_ptr.add(EXP_W2_SC_OFF) },
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                w3: unsafe { base_ptr.add(EXP_W3_OFF) },
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                w3_scale: unsafe { base_ptr.add(EXP_W3_SC_OFF) },
                is_hbm: 0,
            };
        }
    }
    let expert_ptr_table = DeviceBuf::from_slice(&ptrs, stream)?;
    let mut hbm_mask_host = [0u64; 6];
    for (e, p) in ptrs.iter().enumerate() {
        if p.is_hbm != 0 && e < 384 {
            hbm_mask_host[e >> 6] |= 1u64 << (e & 63);
        }
    }
    let expert_hbm_mask = DeviceBuf::from_slice(&hbm_mask_host, stream)?;

    let compress_ratio = if layer_id < 2 {
        0
    } else if layer_id < 20 {
        2
    } else {
        1
    };
    let kv_src_idx = if layer_id < 2 {
        None
    } else if layer_id < 8 {
        Some(0)
    } else if layer_id < 14 {
        Some(1)
    } else if layer_id < 20 {
        Some(2)
    } else {
        Some(3)
    };

    on_phase("Loading dense checkpoint weights & FP8 scale layouts");
    let engram = if max_experts == ds41::N_ROUTED_EXPERTS
        && (layer_id == 1 || layer_id == 14)
    {
        let wkv = if engram_wkv_shard_mode.is_tp_sharded() {
            load_engram_wkv_fp8_hbm_block_row_shard(
                store,
                &format!("{p}.engram.wkv"),
                tp.rank,
                tp.world_size,
                ds41::HC_MULT,
                ds41::HIDDEN_SIZE,
                stream,
            )?
        } else {
            load_fp8_hbm(store, &format!("{p}.engram.wkv"), stream)?
        };
        Some(EngramLayerWeights {
            layer_hash_idx: usize::from(layer_id != 1),
            wkv,
            q_weight: load_u16_hbm(store, &format!("{p}.engram.q_weight"), stream)?,
            k_weight: load_u16_hbm(store, &format!("{p}.engram.k_weight"), stream)?,
        })
    } else {
        None
    };

    let compressor = if max_experts == ds41::N_ROUTED_EXPERTS
        && matches!(layer_id, 2 | 8 | 14 | 20)
    {
        let src_i = kv_src_idx.expect("compressor layers carry a KV source index");        Some(CompressorWeights {
            ratio: compress_ratio,
            kv_src_idx: src_i,
            wkv: load_u16_hbm(store, &format!("{p}.attn.compressor.wkv.weight"), stream)?,
            wgate: if compress_ratio > 1 {
                Some(load_u16_hbm(
                    store,
                    &format!("{p}.attn.compressor.wgate.weight"),
                    stream,
                )?)
            } else {
                None
            },
            norm: load_u16_hbm(store, &format!("{p}.attn.compressor.norm.weight"), stream)?,
        })
    } else {
        None
    };

    let indexer = if max_experts == ds41::N_ROUTED_EXPERTS
        && matches!(layer_id, 2 | 8 | 14 | 20 | 24 | 28 | 32 | 36)
    {
        let owns_k = matches!(layer_id, 2 | 8 | 14 | 20);
        Some(IndexerWeights {
            wq_b: load_fp8_hbm(store, &format!("{p}.attn.indexer.wq_b"), stream)?,
            weights_proj: load_u16_hbm(
                store,
                &format!("{p}.attn.indexer.weights_proj.weight"),
                stream,
            )?,
            wk: if owns_k {
                Some(load_u16_hbm(
                    store,
                    &format!("{p}.attn.indexer.wk.weight"),
                    stream,
                )?)
            } else {
                None
            },
            k_norm: if owns_k {
                Some(load_u16_hbm(
                    store,
                    &format!("{p}.attn.indexer.k_norm.weight"),
                    stream,
                )?)
            } else {
                None
            },
            kv_src_idx: kv_src_idx.expect("compressor layers carry a KV source index"),            ratio: compress_ratio,
        })
    } else {
        None
    };

    let lw = LayerWeights {
        layer_id,
        compress_ratio,
        kv_src_idx,
        engram,
        compressor,
        indexer,
        attn_norm: load_u16_hbm(store, &format!("{p}.attn_norm.weight"), stream)?,
        ffn_norm: load_u16_hbm(store, &format!("{p}.ffn_norm.weight"), stream)?,
        hc_attn_fn: load_f32_hbm(store, &format!("{p}.hc_attn_fn"), stream)?,
        hc_attn_scale: load_f32_hbm(store, &format!("{p}.hc_attn_scale"), stream)?,
        hc_attn_base: load_f32_hbm(store, &format!("{p}.hc_attn_base"), stream)?,
        hc_ffn_fn: load_f32_hbm(store, &format!("{p}.hc_ffn_fn"), stream)?,
        hc_ffn_scale: load_f32_hbm(store, &format!("{p}.hc_ffn_scale"), stream)?,
        hc_ffn_base: load_f32_hbm(store, &format!("{p}.hc_ffn_base"), stream)?,
        wq_a_kv: load_stacked_fp8_w13_hbm(
            store,
            &format!("{p}.attn.wq_a"),
            &format!("{p}.attn.wkv"),
            stream,
        )?,
        q_norm: load_u16_hbm(store, &format!("{p}.attn.q_norm.weight"), stream)?,
        wq_b: load_fp8_hbm_row_shard(store, &format!("{p}.attn.wq_b"), tp.rank, tp.world_size, stream)?,
        kv_norm: load_u16_hbm(store, &format!("{p}.attn.kv_norm.weight"), stream)?,
        attn_sink: load_f32_hbm_shard(store, &format!("{p}.attn.attn_sink"), tp.rank, tp.world_size, stream)?,
        wo_a: load_fp8_hbm_row_shard(store, &format!("{p}.attn.wo_a"), tp.rank, tp.world_size, stream)?,
        wo_b: load_fp8_hbm_col_shard(store, &format!("{p}.attn.wo_b"), tp.rank, tp.world_size, stream)?,
        gate_weight: load_u16_hbm(store, &format!("{p}.ffn.gate.weight"), stream)?,
        gate_bias: load_f32_hbm(store, &format!("{p}.ffn.gate.bias"), stream)?,
        gate_bias_vl: {
            let bvl_name = format!("{p}.ffn.gate.bias_vl");
            if store.get_meta(&bvl_name).is_some() {
                Some(load_f32_hbm(store, &bvl_name, stream)?)
            } else {
                None
            }
        },
        shared_w2: load_fp8_hbm_col_shard(store, &format!("{p}.ffn.shared_experts.w2"), tp.rank, tp.world_size, stream)?,
        shared_w13: load_stacked_fp8_w13_hbm_row_shard(
            store,
            &format!("{p}.ffn.shared_experts.w1"),
            &format!("{p}.ffn.shared_experts.w3"),
            tp.rank,
            tp.world_size,
            stream,
        )?,
        hbm_expert_slab,
        uva_expert_slab,
        n_routed_experts: max_experts,
        expert_ptr_table,
        expert_hbm_mask,
        hbm_ids: hbm_ids.to_vec(),
        hbm_slot_of,
        uva_backing_slot,
        uva_next_spare_slot,
        uva_total_slots,
        hbm_mask_host,
        uva_miss_hits: vec![0u16; max_experts],
        expert_activity: vec![0u16; max_experts],
        expert_last_seen: vec![0u32; max_experts],
        swap_floor_slot,
        evict_cursor: hbm_exp.saturating_sub(1),
    };
    on_phase("Finishing layer transfers & layout kernels (GPU wait)");
    stream.sync()?;

    Ok((lw, hbm_exp, uva_exp))
}

impl DsparkState {
    /// Maximum concurrent streams per single batched `DSpark` launch for `k_steps` using the
    /// compact block size [`dspark_batch_block_size`].
    #[inline]
    #[must_use]
    pub const fn max_draft_streams_for(&self, k_steps: usize) -> usize {
        dspark_max_draft_streams_for(self.max_draft_b, self.max_draft_streams, k_steps)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    fn load(
        store: &SafetensorsStore,
        max_batch: usize,
        max_kv_slots: usize,
        tp: TpConfig,
        moe_shard_mode: MoeShardMode,
        stream: &CudaStream,
    ) -> Result<Self> {
        ensure!(
            max_kv_slots > 0 && max_kv_slots <= max_batch,
            "DsparkState::load max_kv_slots ({max_kv_slots}) must be in 1..={max_batch}"
        );
        let main_proj = load_fp8_hbm(store, "mtp.0.main_proj", stream)?;
        let main_norm = load_u16_hbm(store, "mtp.0.main_norm.weight", stream)?;
        let final_norm = load_u16_hbm(store, "mtp.2.norm.weight", stream)?;
        let markov_embed = load_u16_hbm(store, "mtp.2.markov_head.embed.weight", stream)?;
        let markov_head = load_u16_hbm_row_shard(
            store,
            "mtp.2.markov_head.head.weight",
            tp.rank,
            tp.world_size,
            stream,
        )?;
        let markov_head_norm = {
            let raw = store.tensor_bytes("mtp.2.markov_head.head.weight")?;
            let w_u16: &[u16] = alined_slice(raw).context("mtp.2.markov_head.head.weight")?;
            let m_rank = ds41::DSPARK_MARKOV_RANK;
            let shard_u16 = if tp.world_size > 1 {
                ensure!(
                    tp.rank < tp.world_size && w_u16.len().is_multiple_of(m_rank * tp.world_size),
                    "mtp.2.markov_head.head.weight len {} not divisible by m_rank*tp ({}*{}) or rank={} >= tp",
                    w_u16.len(),
                    m_rank,
                    tp.world_size,
                    tp.rank
                );
                let chunk = w_u16.len() / tp.world_size;
                &w_u16[tp.rank * chunk..(tp.rank + 1) * chunk]
            } else {
                w_u16
            };
            let norms: Vec<f32> = shard_u16
                .par_chunks_exact(m_rank)
                .map(|row| {
                    let mut s2 = 0.0f32;
                    for &bits in row {
                        let v = f32::from_bits(u32::from(bits) << 16);
                        s2 += v * v;
                    }
                    s2.sqrt() * 1.001 + 1e-4
                })
                .collect();
            DeviceBuf::from_slice(&norms, stream)?
        };
        let (max_draft_b, max_draft_streams) = dspark_draft_limits(max_batch);
        let d_base_v0 = DeviceBuf::<u32>::alloc(max_draft_b)?;

        let n_exp = ds41::DSPARK_N_ROUTED_EXPERTS; // 128
        let tp_sharded = moe_shard_mode.is_tp_sharded();
        let inter_local = if tp_sharded {
            ds41::MOE_INTERMEDIATE_SIZE / tp.world_size
        } else {
            ds41::MOE_INTERMEDIATE_SIZE
        };
        let layout = ExpertSlotLayout::for_inter(inter_local);
        let mut free_b = 0usize;
        let mut total_b = 0usize;
        // SAFETY: queries CUDA free/total memory on the currently bound device.
        let _ = unsafe { ffi::ds_cuda_mem_info(&raw mut free_b, &raw mut total_b) };
        let reserve_b: usize = 5_046_586_572; // 4.7 GiB
        let avail_for_exp = free_b.saturating_sub(reserve_b);
        let max_local_exp = if tp_sharded {
            n_exp
        } else if tp.world_size > 1 {
            n_exp.div_ceil(tp.world_size)
        } else {
            n_exp
        };
        let required_multi_gpu_bytes = ds41::NUM_MTP_LAYERS * max_local_exp * layout.stride;
        if tp.world_size > 1 && avail_for_exp < required_multi_gpu_bytes {
            tracing::warn!(
                rank = tp.rank,
                world_size = tp.world_size,
                tp_sharded_moe = tp_sharded,
                required_gib = size_f64(required_multi_gpu_bytes) / (1024.0 * 1024.0 * 1024.0),
                avail_gib = size_f64(avail_for_exp) / (1024.0 * 1024.0 * 1024.0),
                free_gib = size_f64(free_b) / (1024.0 * 1024.0 * 1024.0),
                "DSpark multi-GPU expert footprint exceeds post-reserve VRAM budget; proceeding with full local HBM residency"
            );
        }
        let hbm_exp = if tp.world_size > 1 {
            max_local_exp
        } else {
            (avail_for_exp / (ds41::NUM_MTP_LAYERS * layout.stride)).min(max_local_exp)
        };
        let uva_exp = if tp.world_size > 1 { 0 } else { n_exp - hbm_exp };
        info!(
            rank = tp.rank,
            world_size = tp.world_size,
            tp_sharded_moe = tp_sharded,
            moe_inter_local = inter_local,
            free_gib = size_f64(free_b) / (1024.0 * 1024.0 * 1024.0),
            hbm_exp,
            n_exp,
            uva_exp,
            "DSPARK_EXPERT_PLAN"
        );
        let stage_slots = hbm_exp.max(1);
        let mut hbm_staging = UvaPinnedBuf::<u8>::alloc(stage_slots * layout.stride)?;
        let mut layers = Vec::with_capacity(ds41::NUM_MTP_LAYERS);
        for m_lid in 0..ds41::NUM_MTP_LAYERS {
            let p = format!("mtp.{m_lid}");
            let (hbm_ids_vec, uva_ids_vec): (Vec<usize>, Vec<usize>) = if tp_sharded {
                ((0..n_exp).collect(), Vec::new())
            } else if tp.world_size > 1 {
                let owned: Vec<usize> = (0..n_exp)
                    .filter(|&e| e % tp.world_size == tp.rank)
                    .collect();
                (owned, Vec::new())
            } else {
                let mut ranked_ids: Vec<usize> = (0..n_exp).collect();
                if let (Ok(bias_bytes), Ok(w_bytes)) = (
                    store.tensor_bytes(&format!("{p}.ffn.gate.bias")),
                    store.tensor_bytes(&format!("{p}.ffn.gate.weight")),
                ) {
                    let biases: &[f32] = alined_slice(bias_bytes)
                        .with_context(|| format!("{p}.ffn.gate.bias"))?;
                    let w_u16: &[u16] = alined_slice(w_bytes)
                        .with_context(|| format!("{p}.ffn.gate.weight"))?;
                    let d = ds41::HIDDEN_SIZE;
                    let scores: Vec<f32> = (0..n_exp)
                        .into_par_iter()
                        .map(|e| {
                            let row = &w_u16[e * d..(e + 1) * d];
                            let mut s2 = 0.0f32;
                            for &bits in row {
                                let v = f32::from_bits(u32::from(bits) << 16);
                                s2 += v * v;
                            }
                            let z = 2.15f32 * s2.sqrt();
                            let sp = if z > 20.0 { z } else { z.exp().ln_1p() };
                            sp.sqrt() + biases[e]
                        })
                        .collect();
                    ranked_ids.sort_by(|&a, &b| {
                        scores[b]
                            .partial_cmp(&scores[a])
                            .unwrap_or(std::cmp::Ordering::Equal)
                    });
                }
                (ranked_ids[..hbm_exp].to_vec(), ranked_ids[hbm_exp..].to_vec())
            };
            let hbm_ids = hbm_ids_vec.as_slice();
            let uva_ids = uva_ids_vec.as_slice();
            let hbm_exp = hbm_ids.len();
            let uva_exp = uva_ids.len();

            let hbm_slab = if hbm_exp > 0 {
                let hbm_bytes = hbm_exp * layout.stride;
                ensure!(
                    hbm_staging.len() >= hbm_bytes,
                    "dspark layer {m_lid}: hbm_staging len {} < required hbm_bytes {hbm_bytes} (hbm_exp={hbm_exp}, stride={})",
                    hbm_staging.len(),
                    layout.stride
                );
                hbm_staging.as_mut_slice()[..hbm_bytes]
                    .par_chunks_exact_mut(layout.stride)
                    .enumerate()
                    .try_for_each(|(slot_idx, slot)| {
                        let orig_e = hbm_ids[slot_idx];
                        let ep = format!("{p}.ffn.experts.{orig_e}");
                        if tp_sharded {
                            pack_expert_shard_into_slot(store, &ep, tp.rank, tp.world_size, slot)
                        } else {
                            pack_expert_into_slot(store, &ep, slot)
                        }
                    })?;
                let mut dev = DeviceBuf::<u8>::alloc(hbm_bytes)?;
                check_cuda(
                    // SAFETY: the copy runs between two ranges that are live for the whole call, each side owning the bytys it moves, and it is queued on their own stream.
                    unsafe {
                        ffi::ds_cuda_memcpy_h2d(
                            dev.as_mut_ptr().cast(),
                            hbm_staging.as_ptr().cast(),
                            hbm_bytes,
                            stream.raw(),
                        )
                    },
                    "dspark_hbm_expert_slab_h2d",
                )?;
                stream.sync()?;
                Some(dev)
            } else {
                None
            };

            let uva_slab = if uva_exp > 0 {
                let mut slab = UvaPinnedBuf::<u8>::alloc(uva_exp * EXP_STRIDE)?;
                slab.as_mut_slice()
                    .par_chunks_exact_mut(EXP_STRIDE)
                    .enumerate()
                    .try_for_each(|(slot_idx, slot)| {
                        let orig_e = uva_ids[slot_idx];
                        let ep = format!("{p}.ffn.experts.{orig_e}");
                        pack_expert_into_slot(store, &ep, slot)
                    })?;
                Some(slab)
            } else {
                None
            };

            let mut ptrs = vec![
                ffi::DsMxfp4ExpertPtrs {
                    w1: std::ptr::null(),
                    w1_scale: std::ptr::null(),
                    w2: std::ptr::null(),
                    w2_scale: std::ptr::null(),
                    w3: std::ptr::null(),
                    w3_scale: std::ptr::null(),
                    is_hbm: 0,
                };
                n_exp
            ];
            if let Some(ref dev) = hbm_slab {
                let base = dev.as_ptr();
                for (slot_idx, &orig_e) in hbm_ids.iter().enumerate() {
                    // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                    let bp = unsafe { base.add(slot_idx * layout.stride) };
                    ptrs[orig_e] = ffi::DsMxfp4ExpertPtrs {
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w1: unsafe { bp.add(layout.w1_off) },
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w1_scale: unsafe { bp.add(layout.w1_sc_off) },
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w2: unsafe { bp.add(layout.w2_off) },
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w2_scale: unsafe { bp.add(layout.w2_sc_off) },
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w3: unsafe { bp.add(layout.w3_off) },
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w3_scale: unsafe { bp.add(layout.w3_sc_off) },
                        is_hbm: 1,
                    };
                }
            }
            if let Some(ref slab) = uva_slab {
                let base = slab.as_ptr();
                for (slot_idx, &orig_e) in uva_ids.iter().enumerate() {
                    // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                    let bp = unsafe { base.add(slot_idx * EXP_STRIDE) };
                    ptrs[orig_e] = ffi::DsMxfp4ExpertPtrs {
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w1: unsafe { bp.add(EXP_W1_OFF) },
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w1_scale: unsafe { bp.add(EXP_W1_SC_OFF) },
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w2: unsafe { bp.add(EXP_W2_OFF) },
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w2_scale: unsafe { bp.add(EXP_W2_SC_OFF) },
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w3: unsafe { bp.add(EXP_W3_OFF) },
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w3_scale: unsafe { bp.add(EXP_W3_SC_OFF) },
                        is_hbm: 0,
                    };
                }
            }
            let expert_ptr_table = DeviceBuf::from_slice(&ptrs, stream)?;

            layers.push(DsparkLayerWeights {
                attn_norm: load_u16_hbm(store, &format!("{p}.attn_norm.weight"), stream)?,
                ffn_norm: load_u16_hbm(store, &format!("{p}.ffn_norm.weight"), stream)?,
                hc_attn_fn: load_f32_hbm(store, &format!("{p}.hc_attn_fn"), stream)?,
                hc_attn_scale: load_f32_hbm(store, &format!("{p}.hc_attn_scale"), stream)?,
                hc_attn_base: load_f32_hbm(store, &format!("{p}.hc_attn_base"), stream)?,
                hc_ffn_fn: load_f32_hbm(store, &format!("{p}.hc_ffn_fn"), stream)?,
                hc_ffn_scale: load_f32_hbm(store, &format!("{p}.hc_ffn_scale"), stream)?,
                hc_ffn_base: load_f32_hbm(store, &format!("{p}.hc_ffn_base"), stream)?,
                wq_a_kv: load_stacked_fp8_w13_hbm(
                    store,
                    &format!("{p}.attn.wq_a"),
                    &format!("{p}.attn.wkv"),
                    stream,
                )?,
                wkv: load_fp8_hbm(store, &format!("{p}.attn.wkv"), stream)?,
                q_norm: load_u16_hbm(store, &format!("{p}.attn.q_norm.weight"), stream)?,
                wq_b: load_fp8_hbm_row_shard(store, &format!("{p}.attn.wq_b"), tp.rank, tp.world_size, stream)?,
                kv_norm: load_u16_hbm(store, &format!("{p}.attn.kv_norm.weight"), stream)?,
                attn_sink: load_f32_hbm_shard(store, &format!("{p}.attn.attn_sink"), tp.rank, tp.world_size, stream)?,
                wo_a: load_fp8_hbm_row_shard(store, &format!("{p}.attn.wo_a"), tp.rank, tp.world_size, stream)?,
                wo_b: load_fp8_hbm_col_shard(store, &format!("{p}.attn.wo_b"), tp.rank, tp.world_size, stream)?,
                gate_weight: load_u16_hbm(store, &format!("{p}.ffn.gate.weight"), stream)?,
                gate_bias: load_f32_hbm(store, &format!("{p}.ffn.gate.bias"), stream)?,
                shared_w13: load_stacked_fp8_w13_hbm_row_shard(
                    store,
                    &format!("{p}.ffn.shared_experts.w1"),
                    &format!("{p}.ffn.shared_experts.w3"),
                    tp.rank,
                    tp.world_size,
                    stream,
                )?,
                shared_w2: load_fp8_hbm_col_shard(store, &format!("{p}.ffn.shared_experts.w2"), tp.rank, tp.world_size, stream)?,
                hbm_expert_slab: hbm_slab,
                uva_expert_slab: uva_slab,
                expert_ptr_table,
            });
        }

        let mut window_kv = DeviceBuf::alloc(
            ds41::NUM_MTP_LAYERS * max_kv_slots * WINDOW_RING_CAP * ds41::HEAD_DIM,
        )?;
        window_kv.zero_async(stream)?;

        Ok(Self {
            main_proj,
            main_norm,
            final_norm,
            markov_embed,
            markov_head,
            markov_head_norm,
            d_base_v0,
            layers,
            main_hidden: DeviceBuf::alloc(max_batch * 3 * ds41::HIDDEN_SIZE)?,
            main_x_raw: DeviceBuf::alloc(max_batch * ds41::HIDDEN_SIZE)?,
            main_x: DeviceBuf::alloc(max_batch * ds41::HIDDEN_SIZE)?,
            main_kv_raw: DeviceBuf::alloc(max_batch * ds41::HEAD_DIM)?,
            window_kv,
            self_kv: DeviceBuf::alloc(max_draft_b * ds41::HEAD_DIM)?,
            d_seed_pos: UvaPinnedBuf::alloc(max_batch)?,
            d_seed_slots: UvaPinnedBuf::alloc(max_batch)?,
            d_draft_tids: UvaPinnedBuf::alloc(max_draft_b)?,
            d_draft_pos: UvaPinnedBuf::alloc(max_draft_b)?,
            d_draft_slots: UvaPinnedBuf::alloc(max_draft_b)?,
            d_start_pos: UvaPinnedBuf::alloc(max_draft_streams)?,
            d_seed_pos_dev: DeviceBuf::alloc(max_batch)?,
            d_seed_slots_dev: DeviceBuf::alloc(max_batch)?,
            d_draft_tids_dev: DeviceBuf::alloc(max_draft_b)?,
            d_draft_pos_dev: DeviceBuf::alloc(max_draft_b)?,
            d_draft_slots_dev: DeviceBuf::alloc(max_draft_b)?,
            d_start_pos_dev: DeviceBuf::alloc(max_draft_streams)?,
            d_topk_idxs: DeviceBuf::alloc(
                max_draft_b * (ds41::SLIDING_WINDOW + ds41::DSPARK_BLOCK_SIZE),
            )?,
            d_out_ids: UvaPinnedBuf::alloc((ds41::DSPARK_BLOCK_SIZE + 1) * max_draft_streams)?,
            draft_logits: DeviceBuf::alloc(ds41::DSPARK_BLOCK_SIZE * ds41::VOCAB_SIZE)?,
            draft_logits_batch: DeviceBuf::alloc(
                DSPARK_BATCH_MAX_DRAFT_LOGITS * ds41::VOCAB_SIZE,
            )?,
            d_batch_draft_ids: UvaPinnedBuf::alloc(DSPARK_BATCH_MAX_DRAFT_LOGITS)?,
            d_prob_temp: UvaPinnedBuf::alloc(max_draft_streams)?,
            d_prob_top_p: UvaPinnedBuf::alloc(max_draft_streams)?,
            d_prob_rng_u: UvaPinnedBuf::alloc(max_draft_b)?,
            d_reject_params: UvaPinnedBuf::alloc(DSPARK_BATCH_MAX_STREAMS * 8)?,
            d_reject_tokens: UvaPinnedBuf::alloc(
                DSPARK_BATCH_MAX_STREAMS * (ds41::DSPARK_BLOCK_SIZE + 1),
            )?,
            d_reject_count: UvaPinnedBuf::alloc(DSPARK_BATCH_MAX_STREAMS)?,
            draft_graph: None,
            draft_batch_graphs: HashMap::new(),
            draft_batch_prob_graphs: HashMap::new(),
            max_draft_streams,
            max_draft_b,
            draft_prob_graph: None,
            draft_prob_graph_k4: None,
            draft_prob_graph_k3: None,
            draft_prob_graph_k2: None,
            draft_prob_graph_k1: None,
            verify_prob_graph_b6: None,
            seed_graphs: HashMap::new(),
        })
    }
}

impl Gb300ModelRunner {
    /// Load a single real DeepSeek-V4.1-Flash-1017 layer (Layer 0, full attention + shared expert +
    /// 16 real `MXFP4` experts: 12 in `HBM3e` + 4 in Grace `LPDDR5x` C2C UVA = 75%/25%) using <1.5 GiB HBM!
    /// That 12/4 split is a fixed probe fixture, not a mirror of production residency: production is
    /// `hw::DEFAULT_HOT_EXPERTS_PER_LAYER` = 330/384 (85.9%) and is dynamic at runtime.
    /// Safe to run alongside live `vllm-current.service` (~5.8 GiB free HBM).
    /// # Errors
    ///
    /// Propagates the devic, allocator, or shape error of the operation described above.
    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    pub fn load_single_layer_probe(store: &SafetensorsStore, max_batch: usize) -> Result<Self> {
        let device = Gb300Device::init()?;
        let tp = TpConfig::single(device.device_id);
        Self::load_single_layer_probe_with_tp(store, max_batch, 16, 12, tp, device)
    }

    /// Load a single real DeepSeek-V4.1-Flash-1214 Layer-0 shard onto `tp.device_id` with explicit
    /// expert counts and TP/EP configuration (used for 4-GPU TP=4 vs 1-GPU TP=1 parity & benchmarks).
    ///
    /// # Errors
    ///
    /// Propagates any CUDA, safetensors, or allocator error.
    #[expect(
        clippy::too_many_lines,
        reason = "linear setup sequence mirroring load_single_layer_probe"
    )]
    pub fn load_single_layer_probe_tp(
        store: &SafetensorsStore,
        max_batch: usize,
        max_experts: usize,
        hot_hbm_experts: usize,
        tp: TpConfig,
    ) -> Result<Self> {
        let device = Gb300Device::init_device(tp.device_id)?;
        Self::load_single_layer_probe_with_tp(store, max_batch, max_experts, hot_hbm_experts, tp, device)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "linear setup sequence mirroring load_single_layer_probe"
    )]
    fn load_single_layer_probe_with_tp(
        store: &SafetensorsStore,
        max_batch: usize,
        max_experts: usize,
        hot_hbm_experts: usize,
        tp: TpConfig,
        device: Gb300Device,
    ) -> Result<Self> {
        let t0 = Instant::now();
        // SAFETY: initializes per-device cuBLASLt context on the device just bound above.
        check_cuda(unsafe { ffi::ds_cublaslt_init() }, "cublaslt_init")?;
        let stream = device.create_stream_with_priority(StreamPriority::High)?;
        let prefill_compute_stream = device.create_stream_with_priority(StreamPriority::Normal)?;
        let aux_stream = device.create_stream_with_priority(StreamPriority::Normal)?;
        let swap_stream = device.create_stream_with_priority(StreamPriority::Normal)?;
        let step_arena = PinnedArena::new(16 * 1024 * 1024)?;

        let moe_shard_mode = resolve_moe_shard_mode(tp.world_size);
        let engram_wkv_shard_mode = resolve_engram_wkv_shard_mode(tp.world_size);
        let tp_sharded_moe = moe_shard_mode.is_tp_sharded();
        let engram_wkv_sharded = engram_wkv_shard_mode.is_tp_sharded();
        let moe_inter_local = if tp_sharded_moe {
            ds41::MOE_INTERMEDIATE_SIZE / tp.world_size
        } else {
            ds41::MOE_INTERMEDIATE_SIZE
        };
        let slot_stride = ExpertSlotLayout::for_inter(moe_inter_local).stride;
        let stage_slots = if tp_sharded_moe {
            max_experts
        } else if tp.world_size > 1 {
            max_experts.div_ceil(tp.world_size)
        } else {
            hot_hbm_experts.min(max_experts)
        }
        .max(1);
        let mut staging = UvaPinnedBuf::<u8>::alloc(stage_slots * slot_stride)?;
        let (l0, hbm_exp, uva_exp) = load_layer_slabs(
            store,
            0,
            max_experts,
            hot_hbm_experts,
            None,
            tp,
            moe_shard_mode,
            engram_wkv_shard_mode,
            &mut staging,
            &stream,
            &mut |_| {},
        )?;
        let final_norm = load_u16_hbm(store, "norm.weight", &stream)?;
        let rope_cos_sin = precompute_yarn_cos_sin_ats_hbm_hot(
            ds41::QK_ROPE_HEAD_DIM,
            GB300_ACTUAL_MAX_CONTEXT_TOKENS,
            0,
            10_000.0,
            16.0,
            32.0,
            1.0,
            &stream,
        )?;
        let rope_cos_sin_sw = precompute_yarn_cos_sin_ats_hbm_hot(
            ds41::QK_ROPE_HEAD_DIM,
            GB300_ACTUAL_MAX_CONTEXT_TOKENS,
            0,
            10_000.0,
            16.0,
            32.0,
            1.0,
            &stream,
        )?;
        let kv_dtype = configured_kv_dtype();
        let mut scratch = ScratchBuffers::alloc(1, max_batch, max_batch, 1024, kv_dtype)?;
        // Pre-seed h_hc & identity pre_mix & window indices once on GPU (CUDA Graph friendly!)
        let seed_h: Vec<u16> = (0..max_batch * ds41::HC_MULT * ds41::HIDDEN_SIZE)
            .map(|i| bf16::from_f32((size_f32(i % 31) - 15.0) * 0.05).to_bits())
            .collect();
        scratch.h_hc.copy_from_host(&seed_h, &stream)?;
        let mut init_pre = Vec::with_capacity(max_batch * ds41::HC_MULT);
        let mut win_idxs = Vec::with_capacity(max_batch * 8);
        for _ in 0..max_batch {
            init_pre.extend_from_slice(&[1.0f32, 0.0, 0.0, 0.0]);
            for t in 0..8i32 {
                win_idxs.push(t);
            }
        }
        scratch.d_init_pre.copy_from_host(&init_pre, &stream)?;
        scratch.d_win_idxs.copy_from_host(&win_idxs, &stream)?;
        scratch.window_kv.zero_async(&stream)?;
        scratch.sub_out_f32.zero_async(&stream)?;
        stream.sync()?;

        info!(
            elapsed_ms = t0.elapsed().as_millis(),
            hbm_experts = hbm_exp,
            uva_experts = uva_exp,
            "Loaded real DeepSeek-V4.1 Layer-0 probe on GB300 SM103"
        );

        Ok(Self {
            tp,
            tp_sharded_moe,
            engram_wkv_sharded,
            moe_inter_local,
            device,
            aux_stream,
            swap_stream,
            pending_swaps: VecDeque::new(),
            swap_events: Vec::new(),
            swap_ev_cursor: 0,
            commit_ptr_stage: [UvaPinnedBuf::alloc(1)?, UvaPinnedBuf::alloc(1)?],
            commit_mask_stage: [UvaPinnedBuf::alloc(1)?, UvaPinnedBuf::alloc(1)?],
            commit_stage_bank: 0,
            commit_stage_done_ev: [CudaEvent::new()?, CudaEvent::new()?],
            commit_stage_used: [false; 2],
            evict_ptr_stage: UvaPinnedBuf::alloc(1)?,
            evict_mask_stage: UvaPinnedBuf::alloc(1)?,
            ev_evict_patch_done: CudaEvent::new()?,
            evict_stage_used: false,
            swap_layer_cursor: 0,
            ev_fork_attn: CudaEvent::new()?,
            ev_join_kv: CudaEvent::new()?,
            ev_join_attn: CudaEvent::new()?,
            ev_fork_ffn: CudaEvent::new()?,
            ev_fork_shared: CudaEvent::new()?,
            ev_join_ffn: CudaEvent::new()?,
            ev_mb_attn_ready: [CudaEvent::new()?, CudaEvent::new()?],
            ev_mb_attn_done: [CudaEvent::new()?, CudaEvent::new()?],
            ev_mb_ffn_ready: [CudaEvent::new()?, CudaEvent::new()?],
            ev_mb_ffn_done: [CudaEvent::new()?, CudaEvent::new()?],
            ev_mb_idx_ready: CudaEvent::new()?,
            ev_mb_idx_done: CudaEvent::new()?,
            ev_mb_sync: CudaEvent::new()?,
            stream,
            prefill_compute_stream,
            step_arena,
            embed_weight: None,
            final_norm,
            head_weight: None,
            rope_cos_sin,
            rope_cos_sin_sw,
            layers: vec![l0],
            scratch,
            prefill_scratch: None,
            graphs: HashMap::new(),
            real_graphs: HashMap::new(),
            real_allgather_graphs: HashMap::new(),
            real_prefill_graphs: HashMap::new(),
            prefill_swap_tick: 0,
            store: None,
            engram_hasher: None,
            engram_table_ptrs: None,
            engram_table_fds: None,
            engram_epoch: 0,
            engram_external_feeder: false,
            engram_gpu_shard: None,
            engram_gpu_coordinator: None,
            engram_gpu_stats: Arc::new(engram_gpu::GpuEngramStats::default()),
            engram_gpu_active: false,
            tp_followers: None,
            dspark: None,
            vision: None,
            prefix_cache: Vec::new(),
            prefix_cache_clock: 0,
            next_snap_id: 0,
            slot_live_kv_prefix: vec![None; max_batch],
            slot_win_blocks: vec![Vec::new(); max_batch],
            slot_win_valid_from: vec![0; max_batch],
            slot_mtp_valid_range: vec![(usize::MAX, 0); max_batch],
            slot_kv_high_water: vec![0; max_batch],
            slot_vram_max_toks: (0..max_batch)
                .map(|s| {
                    let (base, s0) = match kv_dtype {
                        KvDtype::Bf16 => (
                            DEFAULT_KV_VRAM_MAX_TOKS_BF16,
                            DEFAULT_KV_SLOT0_VRAM_MAX_TOKS_BF16,
                        ),
                        KvDtype::Fp4 => (
                            DEFAULT_KV_VRAM_MAX_TOKS_FP4,
                            DEFAULT_KV_SLOT0_VRAM_MAX_TOKS_FP4,
                        ),
                    };
                    slot_kv_vram_max_toks(s, base, s0, kv_dtype)
                })
                .collect(),
            slot_last_active_tick: vec![0; max_batch],
            slot_activity_clock: 0,
            pending_discarded_vram_bytes: 0,
            pending_discarded_vram_at: None,
            last_observed_free_vram_bytes: None,
            kv_discard_disabled: false,
            last_vram_watermark_check: None,
            win_bounce: None,
            prefix_bounce_u16: None,
            prefill_async_in_flight: false,
            metrics: None,
            is_probe_mode: true,
            in_warmup: false,
            swap_step_clock: 0,
            logit_mask_rows: 0,
            force_full_logits: false,
            capture_readout_hidden: false,
            last_readout_hidden_bf16: Vec::new(),
            readout_logits_host: Vec::new(),
            idle_warmup_queue: VecDeque::new(),
            cumulative_expert_hits: Vec::new(),
            loaded_hbm_experts: hbm_exp,
            loaded_uva_experts: uva_exp,
            kv_vram_capacity_blocks: max_batch.max(1)
                * (GB300_ACTUAL_MAX_CONTEXT_TOKENS / crate::kv_cache::KV_BLOCK_TOKENS),
            max_active_slots: max_batch.max(1),
        })
    }

    /// Load the full 40-layer DeepSeek-V4.1-Flash-1017 checkpoint onto GB300 `HBM3e` + Grace C2C UVA.
    /// Requires >= 220 GiB free `HBM3e` (stop `vllm-current.service` first).
    /// # Errors
    ///
    /// Propagates the devic, allocator, or shape error of the operation described above.
    pub fn load_full(store: &SafetensorsStore, max_batch: usize) -> Result<Self> {
        Self::load_full_inner(store, None, None, max_batch, max_batch, &mut |_| {})
    }

    /// Load the full 40-layer model WITH Engram Grace-CPU tables + live startup phase callbacks.
    ///
    /// `max_batch` sizes the decode/verify scratch token budget (e.g. `32` for batched DSpark),
    /// while `max_active_slots` (`1..=max_batch`) bounds the concurrent KV slots prefaulted in GDDR7.
    /// # Errors
    ///
    /// Propagates the devic, allocator, or shape error of the operation described above.
    pub fn load_full_with_engram<F: FnMut(&str)>(
        store: &Arc<SafetensorsStore>,
        engram_hasher: Option<Arc<EngramHasher>>,
        max_batch: usize,
        max_active_slots: usize,
        mut on_phase: F,
    ) -> Result<Self> {
        let store_ref: &SafetensorsStore = store;
        Self::load_full_inner(
            store_ref,
            Some(Arc::clone(store)),
            engram_hasher,
            max_batch,
            max_active_slots,
            &mut on_phase,
        )
    }

    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    fn load_full_inner(
        store: &SafetensorsStore,
        owned_store: Option<Arc<SafetensorsStore>>,
        engram_hasher: Option<Arc<EngramHasher>>,
        max_batch: usize,
        max_active_slots: usize,
        on_phase: &mut dyn FnMut(&str),
    ) -> Result<Self> {
        let active_slots = max_active_slots.clamp(1, max_batch.max(1));
        tune_glibc_allocator_once();
        let mut dev_count = 0i32;
        // SAFETY: stack out-pointer written by `cudaGetDeviceCount`.
        let count_ok = unsafe { ffi::ds_cuda_get_device_count(&raw mut dev_count) } == 0;
        let requested_tp = std::env::var("DS_TP_SIZE")
            .ok()
            .and_then(|v| v.parse::<usize>().ok());
        let world_size = match requested_tp {
            Some(ws) if ws == 1 || ws == 4 => ws,
            _ if count_ok && dev_count >= 4 => 4,
            _ => 1,
        };

        let moe_shard_mode = resolve_moe_shard_mode(world_size);
        let engram_wkv_shard_mode = resolve_engram_wkv_shard_mode(world_size);

        if world_size > 1 {
            on_phase(if moe_shard_mode.is_tp_sharded() {
                "Initializing 4-GPU SM120 PCIe Gen5 P2P world (TP=4 Sharded MoE 384x576)"
            } else {
                "Initializing 4-GPU SM120 PCIe Gen5 P2P world (TP=4 + EP=4)"
            });
            tp4::init_p2p_world(world_size)?;
            let store_arc = match owned_store {
                Some(s) => s,
                None => Arc::new(SafetensorsStore::open(
                    store.model_dir(),
                    ds_config::hw::DEFAULT_HOT_EXPERTS_PER_LAYER,
                )?),
            };
            on_phase("Loading shared embedding table into portable pinned host memory");
            let shared_embed = Arc::new(load_u16_uva(&store_arc, "embed.weight")?);
            let pending_followers = tp4::TpFollowers::spawn_async(
                world_size,
                moe_shard_mode,
                engram_wkv_shard_mode,
                Arc::clone(&store_arc),
                Arc::clone(&shared_embed),
                max_batch,
                active_slots,
            )?;
            let mut rank0 = Self::load_full_rank_shard(
                &store_arc,
                Some(Arc::clone(&store_arc)),
                engram_hasher,
                Some(shared_embed),
                max_batch,
                active_slots,
                TpConfig {
                    rank: 0,
                    world_size,
                    device_id: 0,
                },
                moe_shard_mode,
                engram_wkv_shard_mode,
                false,
                on_phase,
            )?;
            on_phase("Waiting for TP follower ranks 1..3 to finish loading");
            let followers = pending_followers.finish()?;
            // Drop non-Engram GPU-loaded model + vision shard pages AFTER all followers finish reading! (MEDIUM-1)
            store_arc.drop_non_engram_page_cache();
            rank0.tp_followers = Some(followers);
            rank0.finalize_engram_gpu_world()?;
            return Ok(rank0);
        }

        let mut single = Self::load_full_rank_shard(
            store,
            owned_store,
            engram_hasher,
            None,
            max_batch,
            active_slots,
            TpConfig::single(0),
            moe_shard_mode,
            engram_wkv_shard_mode,
            false,
            on_phase,
        )?;
        store.drop_non_engram_page_cache();
        single.finalize_engram_gpu_world()?;
        Ok(single)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "rank-shard loader receives shared store/embed/engram handles plus TP coordinates"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "pre-existing internal rank-shard loader flag; preserved for caller parity"
    )]
    pub(super) fn load_full_rank_shard(
        store: &SafetensorsStore,
        owned_store: Option<Arc<SafetensorsStore>>,
        engram_hasher: Option<Arc<EngramHasher>>,
        shared_embed: Option<Arc<UvaPinnedBuf<u16>>>,
        max_batch: usize,
        max_active_slots: usize,
        tp: TpConfig,
        moe_shard_mode: MoeShardMode,
        engram_wkv_shard_mode: EngramWkvShardMode,
        engram_external_feeder: bool,
        on_phase: &mut dyn FnMut(&str),
    ) -> Result<Self> {
        let active_slots = max_active_slots.clamp(1, max_batch.max(1));
        let t0 = Instant::now();
        on_phase("Initializing SM120 Blackwell GPU");
        let device = Gb300Device::init_device(tp.device_id)?;
        let (free_b, total_b) = device.mem_info()?;
        let free_gib = size_f64(free_b) / (1024.0 * 1024.0 * 1024.0);
        let min_free_gib = if tp.world_size > 1 { 80.0 } else { 215.0 };
        if free_gib < min_free_gib {
            bail!(
                "Full DeepSeek-V4.1-Flash-1214 (TP={}, rank={}) requires >={min_free_gib:.0} GiB free VRAM on GPU {}, but only {:.2}/{:.2} GiB is free (another process such as vllm-slot-0 is holding VRAM). Stop it or use `--engine probe`.",
                tp.world_size,
                tp.rank,
                tp.device_id,
                free_gib,
                size_f64(total_b) / (1024.0 * 1024.0 * 1024.0)
            );
        }

        // SAFETY: `ds_cublaslt_init` initializes per-device cuBLASLt handle/workspace for `tp.device_id`.
        check_cuda(unsafe { ffi::ds_cublaslt_init() }, "cublaslt_init")?;
        let stream = device.create_stream_with_priority(StreamPriority::High)?;
        let prefill_compute_stream = device.create_stream_with_priority(StreamPriority::Normal)?;
        let aux_stream = device.create_stream_with_priority(StreamPriority::Normal)?;
        let swap_stream = device.create_stream_with_priority(StreamPriority::Normal)?;
        let step_arena = PinnedArena::new(64 * 1024 * 1024)?;

        on_phase("Loading embeddings & LM head weights");
        let embed_weight = Some(match shared_embed {
            Some(emb) => emb,
            None => Arc::new(load_u16_uva(store, "embed.weight")?),
        });
        let final_norm = load_u16_hbm(store, "norm.weight", &stream)?;
        let head_weight = Some(load_u16_hbm_row_shard(
            store,
            "head.weight",
            tp.rank,
            tp.world_size,
            &stream,
        )?);

        on_phase("Preparing 40-layer weight staging");
        if tp.rank == 0 {
            store.advise_engram_random();
        }
        let total_hbm_budget: usize = ds41::NUM_HIDDEN_LAYERS
            * ds_config::hw::DEFAULT_HOT_EXPERTS_PER_LAYER.saturating_sub(12);
        let seed_cache = if tp.world_size > 1 {
            None
        } else {
            load_hot_expert_cache(ds41::NUM_HIDDEN_LAYERS, ds41::N_ROUTED_EXPERTS)
        };
        let mut per_layer_hot = [ds_config::hw::DEFAULT_HOT_EXPERTS_PER_LAYER.saturating_sub(8);
            ds41::NUM_HIDDEN_LAYERS];
        if let Some(ref counts) = seed_cache {
            const MIN_HOT: usize = 256;
            per_layer_hot = [MIN_HOT; ds41::NUM_HIDDEN_LAYERS];
            let mut extra: Vec<(u64, usize)> = Vec::with_capacity(
                ds41::NUM_HIDDEN_LAYERS * (ds41::N_ROUTED_EXPERTS - MIN_HOT),
            );
            for (lid, row) in counts.iter().enumerate() {
                let mut sorted = row.clone();
                sorted.sort_unstable_by(|a, b| b.cmp(a));
                for &hits in &sorted[MIN_HOT..ds41::N_ROUTED_EXPERTS] {
                    extra.push((hits, lid));
                }
            }
            #[expect(
                clippy::unnecessary_sort_by,
                reason = "the comparator sorts the hottest layer first, and an ascending key sort cannot express that order"
            )]
            extra.sort_unstable_by(|a, b| b.0.cmp(&a.0));
            let rem_budget = total_hbm_budget.saturating_sub(ds41::NUM_HIDDEN_LAYERS * MIN_HOT);
            for &(_, lid) in extra.iter().take(rem_budget) {
                per_layer_hot[lid] += 1;
            }
            let full_cnt = per_layer_hot
                .iter()
                .filter(|&&h| h == ds41::N_ROUTED_EXPERTS)
                .count();
            info!(
                total_hbm_budget,
                full_384_layers = full_cnt,
                min_layer_hot = per_layer_hot.iter().copied().min().unwrap_or(0),
                "Seeding global-optimal water-filling HBM hot-expert placement from hot-experts-v1.bin"
            );
        }
        let tp_sharded_moe = moe_shard_mode.is_tp_sharded();
        let engram_wkv_sharded = engram_wkv_shard_mode.is_tp_sharded();
        let moe_inter_local = if tp_sharded_moe {
            ds41::MOE_INTERMEDIATE_SIZE / tp.world_size
        } else {
            ds41::MOE_INTERMEDIATE_SIZE
        };
        let slot_stride = ExpertSlotLayout::for_inter(moe_inter_local).stride;
        let stage_experts = if tp_sharded_moe {
            ds41::N_ROUTED_EXPERTS
        } else if tp.world_size > 1 {
            ds41::N_ROUTED_EXPERTS.div_ceil(tp.world_size)
        } else {
            ds41::N_ROUTED_EXPERTS
        };
        let mut staging = UvaPinnedBuf::<u8>::alloc(stage_experts * slot_stride)?;
        let mut layers = Vec::with_capacity(ds41::NUM_HIDDEN_LAYERS);
        let mut hbm_total = 0usize;
        let mut uva_total = 0usize;
        for lid in 0..ds41::NUM_HIDDEN_LAYERS {
            if tp.rank == 0 && lid + 2 < ds41::NUM_HIDDEN_LAYERS {
                store.prefetch_layer(lid + 2);
            }
            let layer_hot = per_layer_hot[lid];
            let (lw, h, u) = load_layer_slabs(
                store,
                lid,
                ds41::N_ROUTED_EXPERTS,
                layer_hot,
                seed_cache.as_ref().map(|c| c[lid].as_slice()),
                tp,
                moe_shard_mode,
                engram_wkv_shard_mode,
                &mut staging,
                &stream,
                on_phase,
            )?;
            hbm_total += h;
            uva_total += u;
            layers.push(lw);
            if tp.rank == 0 && (lid + 1) % 4 == 0 {
                store.drop_non_engram_page_cache();
            }
            if lid % 10 == 0 || lid == ds41::NUM_HIDDEN_LAYERS - 1 {
                info!(
                    rank = tp.rank,
                    layer = lid,
                    hbm_experts = hbm_total,
                    uva_experts = uva_total,
                    "loaded layer"
                );
            }
        }
        drop(staging);

        let max_batch = max_batch.max(16);
        on_phase(if tp_sharded_moe {
            "Loading DSpark-5 MTP draft head (3 layers + TP=4 sharded 128x576 experts)"
        } else {
            "Loading DSpark-5 MTP draft head (3 layers + EP=4 experts)"
        });
        let dspark = match DsparkState::load(
            store,
            max_batch,
            active_slots,
            tp,
            moe_shard_mode,
            &stream,
        ) {
            Ok(ds) => {
                info!(rank = tp.rank, "Loaded native DSpark-5 (3-layer MTP) draft engine");
                Some(ds)
            }
            Err(e) => {
                tracing::warn!(rank = tp.rank, error = %e, "DSPARK_LOAD_FAILED; continuing with AR=1");
                None
            }
        };
        if tp.rank == 0 {
            store.drop_non_engram_page_cache();
            store.warm_engram_page_cache_bg();
        }
        stream.sync()?;

        // === All weights are now resident in HBM3e + Grace UVA. Now set up runtime memory! ===
        on_phase("Building dual YaRN RoPE tables in memory");
        // Layers 2..39: full 1,048,576-position compressed YaRN RoPE (theta=160000, orig=65536, factor=16)
        let rope_cos_sin = precompute_yarn_cos_sin_ats_hbm_hot(
            ds41::QK_ROPE_HEAD_DIM,
            GB300_ACTUAL_MAX_CONTEXT_TOKENS,
            65_536,
            160_000.0,
            16.0,
            32.0,
            1.0,
            &stream,
        )?;
        // Layers 0..1 & DSpark: full 1,048,576-position sliding-window base RoPE (theta=10000, no YaRN)
        let rope_cos_sin_sw = precompute_yarn_cos_sin_ats_hbm_hot(
            ds41::QK_ROPE_HEAD_DIM,
            GB300_ACTUAL_MAX_CONTEXT_TOKENS,
            0,
            10_000.0,
            16.0,
            32.0,
            1.0,
            &stream,
        )?;

        on_phase("Allocating MLA KV caches & SM103 scratch buffers");
        let kv_dtype = configured_kv_dtype();
        let mut scratch = ScratchBuffers::alloc(
            ds41::NUM_HIDDEN_LAYERS,
            max_batch,
            active_slots,
            ds41::VOCAB_SIZE,
            kv_dtype,
        )?;
        let mut init_pre = Vec::with_capacity(max_batch * ds41::HC_MULT);
        let mut win_idxs = Vec::with_capacity(max_batch * 8);
        for _ in 0..max_batch {
            init_pre.extend_from_slice(&[1.0f32, 0.0, 0.0, 0.0]);
            for t in 0..8i32 {
                win_idxs.push(t);
            }
        }
        scratch.d_init_pre.copy_from_host(&init_pre, &stream)?;
        scratch.d_win_idxs.copy_from_host(&win_idxs, &stream)?;
        scratch.window_kv.zero_async(&stream)?;
        scratch.sub_out_f32.zero_async(&stream)?;
        on_phase("Placing hot KV pages in VRAM / binding overflow tail to host RAM");
        // Eagerly prefault the first 8,192 tokens/slot so GDDR7 stays free per GPU for demand-paged
        // long-context KV (`compress_kv`/`index_k` = 890 B/tok in native FP4 -> 0.869 GiB/1M stream,
        // or 3,200 B/tok in BF16 -> 3.125 GiB/1M stream). Only advise host RAM overflow past each
        // slot's GDDR7 ceiling (`DS_KV_VRAM_MAX_TOKS` / `DS_KV_SLOT0_VRAM_MAX_TOKS`).
        let gpu_prefault_toks: usize = GPU_PREFAULT_TOKS;
        let (default_vram_max_toks, default_slot0_vram_max_toks) = match kv_dtype {
            KvDtype::Bf16 => (
                DEFAULT_KV_VRAM_MAX_TOKS_BF16,
                DEFAULT_KV_SLOT0_VRAM_MAX_TOKS_BF16,
            ),
            KvDtype::Fp4 => (
                DEFAULT_KV_VRAM_MAX_TOKS_FP4,
                DEFAULT_KV_SLOT0_VRAM_MAX_TOKS_FP4,
            ),
        };
        let kv_vram_max_toks: usize = std::env::var("DS_KV_VRAM_MAX_TOKS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(default_vram_max_toks);
        let kv_slot0_vram_max_toks: usize = std::env::var("DS_KV_SLOT0_VRAM_MAX_TOKS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(default_slot0_vram_max_toks);
        let slot_vram_max_toks: Vec<usize> = (0..active_slots)
            .map(|slot| {
                slot_kv_vram_max_toks(slot, kv_vram_max_toks, kv_slot0_vram_max_toks, kv_dtype)
            })
            .collect();
        for src in 0..4 {
            let ratio = if src < 3 { 2 } else { 1 };
            let clen = scratch.compress_max_lens[src];
            let pf_comp = (gpu_prefault_toks / ratio).min(clen);
            match kv_dtype {
                KvDtype::Bf16 => {
                    check_cuda(
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_zero_u16_strided(
                                scratch.compress_kv[src].as_mut_ptr(),
                                clen * ds41::HEAD_DIM,
                                pf_comp * ds41::HEAD_DIM,
                                count_i32(active_slots),
                                stream.raw(),
                            )
                        },
                        "gpu_prefault_compress_kv",
                    )?;
                    check_cuda(
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_zero_u16_strided(
                                scratch.index_k[src].as_mut_ptr(),
                                clen * ds41::INDEX_HEAD_DIM,
                                pf_comp * ds41::INDEX_HEAD_DIM,
                                count_i32(active_slots),
                                stream.raw(),
                            )
                        },
                        "gpu_prefault_index_k",
                    )?;
                }
                KvDtype::Fp4 => {
                    let fp4_targets: [(*mut u8, usize, &str); 4] = [
                        (
                            scratch.compress_kv_fp4[src].as_mut_ptr(),
                            COMP_KV_FP4_BYTES_PER_POS,
                            "gpu_prefault_compress_kv_fp4",
                        ),
                        (
                            scratch.compress_kv_sf[src].as_mut_ptr(),
                            COMP_KV_SF_BYTES_PER_POS,
                            "gpu_prefault_compress_kv_sf",
                        ),
                        (
                            scratch.index_k_fp4[src].as_mut_ptr(),
                            INDEX_K_FP4_BYTES_PER_POS,
                            "gpu_prefault_index_k_fp4",
                        ),
                        (
                            scratch.index_k_sf[src].as_mut_ptr(),
                            INDEX_K_SF_BYTES_PER_POS,
                            "gpu_prefault_index_k_sf",
                        ),
                    ];
                    for (ptr, bpp, tag) in fp4_targets {
                        check_cuda(
                            // SAFETY: `ptr` points into a live `UvaAtsBuf<u8>` sized for
                            // `max_kv_slots * clen * bpp` bytes (`active_slots == max_kv_slots`,
                            // `pf_comp <= clen`), queued on `stream`.
                            unsafe {
                                ffi::ds_zero_u8_strided(
                                    ptr,
                                    clen * bpp,
                                    pf_comp * bpp,
                                    count_i32(active_slots),
                                    stream.raw(),
                                )
                            },
                            tag,
                        )?;
                    }
                }
            }
        }
        // Bind overflow KV tail `[slot_vram_max .. max_seq_len)` of every active KV slot (`0..active_slots`)
        // to host RAM. Combined with LRU watermark-gated `cudaMemDiscardBatchAsync` on slot retirement, this keeps
        // hot long-context turns resident without UVM page re-faults while bounding GDDR7 pressure.
        let mut bound_overflow_bytes = 0usize;
        for src in 0..4 {
            let ratio = if src < 3 { 2 } else { 1 };
            let clen = scratch.compress_max_lens[src];
            for (slot, &slot_max) in slot_vram_max_toks.iter().enumerate() {
                let ov_comp = (slot_max / ratio).min(clen);
                if ov_comp < clen {
                    let tail = clen - ov_comp;
                    let pos_base = slot * clen + ov_comp;
                    match kv_dtype {
                        KvDtype::Bf16 => {
                            match scratch.compress_kv[src]
                                .bind_range_node0(pos_base * ds41::HEAD_DIM, tail * ds41::HEAD_DIM)
                            {
                                Ok(b) => bound_overflow_bytes += b,
                                Err(e) => tracing::warn!(src, slot, error = %e, "mbind(node0) compress_kv overflow failed"),
                            }
                            match scratch.index_k[src].bind_range_node0(
                                pos_base * ds41::INDEX_HEAD_DIM,
                                tail * ds41::INDEX_HEAD_DIM,
                            ) {
                                Ok(b) => bound_overflow_bytes += b,
                                Err(e) => tracing::warn!(src, slot, error = %e, "mbind(node0) index_k overflow failed"),
                            }
                        }
                        KvDtype::Fp4 => {
                            let fp4_bufs: [(&UvaAtsBuf<u8>, usize, &str); 4] = [
                                (
                                    &scratch.compress_kv_fp4[src],
                                    COMP_KV_FP4_BYTES_PER_POS,
                                    "compress_kv_fp4",
                                ),
                                (
                                    &scratch.compress_kv_sf[src],
                                    COMP_KV_SF_BYTES_PER_POS,
                                    "compress_kv_sf",
                                ),
                                (
                                    &scratch.index_k_fp4[src],
                                    INDEX_K_FP4_BYTES_PER_POS,
                                    "index_k_fp4",
                                ),
                                (
                                    &scratch.index_k_sf[src],
                                    INDEX_K_SF_BYTES_PER_POS,
                                    "index_k_sf",
                                ),
                            ];
                            for (buf, bpp, name) in fp4_bufs {
                                match buf.bind_range_node0(pos_base * bpp, tail * bpp) {
                                    Ok(b) => bound_overflow_bytes += b,
                                    Err(e) => tracing::warn!(
                                        src,
                                        slot,
                                        buf = name,
                                        error = %e,
                                        "mbind(node0) fp4 kv overflow failed"
                                    ),
                                }
                            }
                        }
                    }
                }
            }
        }
        info!(
            kv_dtype = ?kv_dtype,
            bytes_per_raw_tok = kv_dtype.bytes_per_raw_tok(),
            bound_overflow_gib = format_args!("{:.2}", size_f64(bound_overflow_bytes) / (1024.0 * 1024.0 * 1024.0)),
            gpu_prefault_toks,
            active_slots,
            verify_max_batch = max_batch,
            kv_vram_max_toks,
            kv_slot0_vram_max_toks = slot_vram_max_toks.first().copied().unwrap_or(0),
            "KV cache configured for GDDR7 residency up to kv_vram_max_toks with host overflow tail"
        );
        for buf in &mut scratch.comp_kv_state { buf.zero_async(&stream)?; }
        for buf in &mut scratch.comp_sc_state { buf.zero_async(&stream)?; }
        stream.sync()?;

        on_phase("Allocating reusable M=8192 large-chunk prefill scratch");
        let prefill_scratch = {
            let mut chosen = None;
            let need_cold_stage = uva_total > 0;
            for &try_m in &[PREFILL_MAX_M, 4096usize, 2048usize, 512usize] {
                match PrefillScratch::alloc(try_m, need_cold_stage, &stream) {
                    Ok(ps) => {
                        info!(
                            max_m = ps.max_m,
                            strip_m = ps.strip_m,
                            cold_stage_banks = ps.cold_stage_banks,
                            cold_stage_per_bank = ps.cold_stage_per_bank,
                            approx_mib = size_f64(ps.approx_hbm_bytes) / (1024.0 * 1024.0),
                            "Allocated dedicated large-chunk prefill scratch in HBM3e"
                        );
                        chosen = Some(ps);
                        break;
                    }
                    Err(e) => {
                        tracing::warn!(
                            try_m,
                            error = %e,
                            "PREFILL_SCRATCH_ALLOC_FAILED; trying smaller M"
                        );
                    }
                }
            }
            chosen
        };
        let win_bounce = if tp.rank == 0 {
            Some(WinBlockBouncePool::alloc(layers.len())?)
        } else {
            None
        };
        // Pre-allocate ~11.2 MiB pinned bounce buffer ONCE for zero-cudaHostAlloc prefix save/restore!
        let prefix_bounce_elems = (layers.len() + ds41::NUM_MTP_LAYERS)
            * WINDOW_RING_CAP
            * ds41::HEAD_DIM
            + 6 * COMP_STATE_RING * ds41::HEAD_DIM * 2;
        let prefix_bounce_u16 = Some(UvaPinnedBuf::<u16>::alloc(prefix_bounce_elems)?);
        stream.sync()?;

        if let Ok((free_b, total_b)) = device.mem_info() {
            info!(
                free_gib = size_f64(free_b) / (1024.0 * 1024.0 * 1024.0),
                total_gib = size_f64(total_b) / (1024.0 * 1024.0 * 1024.0),
                hbm_experts = hbm_total,
                uva_experts = uva_total,
                tp_sharded_moe,
                engram_wkv_sharded,
                moe_inter_local,
                dspark = dspark.is_some(),
                prefill_max_m = prefill_scratch.as_ref().map_or(16, |p| p.max_m),
                "HBM_AFTER_LOAD"
            );
        }
        info!(
            elapsed_s = t0.elapsed().as_secs_f32(),
            hbm_experts = hbm_total,
            uva_experts = uva_total,
            dspark_enabled = dspark.is_some(),
            "Loaded full 40-layer DeepSeek-V4.1-Flash-1017 on GB300 SM103"
        );

        let (engram_table_ptrs, engram_table_fds) = if let Some(ref st) = owned_store {
            let w0 = st.tensor_bytes("layers.1.engram.embed.weight")?;
            let s0 = st.tensor_bytes("layers.1.engram.embed.scale")?;
            let w1 = st.tensor_bytes("layers.14.engram.embed.weight")?;
            let s1 = st.tensor_bytes("layers.14.engram.embed.scale")?;
            let fds = st
                .tensor_file_fd_offset("layers.1.engram.embed.weight")
                .ok()
                .zip(st.tensor_file_fd_offset("layers.14.engram.embed.weight").ok())
                .map(|(f0, f1)| [f0, f1]);
            (
                Some([
                    (ptr_usize(w0.as_ptr()), w0.len(), ptr_usize(s0.as_ptr()), s0.len()),
                    (ptr_usize(w1.as_ptr()), w1.len(), ptr_usize(s1.as_ptr()), s1.len()),
                ]),
                fds,
            )
        } else {
            (None, None)
        };

        let mut swap_events = Vec::with_capacity(32);
        for _ in 0..32 {
            swap_events.push(CudaEvent::new()?);
        }

        let vision = if tp.rank == 0 {
            match crate::vision::VisionState::load(store, &stream) {
                Ok(Some(v)) => {
                    info!("Loaded native DeepSeek-V4.1 ViT + 3x3 Aligner vision encoder (GPU 0 GDDR7 VRAM, ~1.36 GiB)");
                    Some(v)
                }
                Ok(None) => None,
                Err(e) => {
                    tracing::warn!(error = %e, "Vision encoder load skipped; running text-only");
                    None
                }
            }
        } else {
            None
        };

        // Allocate this rank's Sharded Hot-Engram Cache slice in GDDR7 (`DS_ENGRAM_GPU_CACHE_GIB_PER_GPU`,
        // default 8 GiB/GPU = 32 GiB across TP=4) + local GDDR7 `engram_emb_dev` targets.
        let mut scratch = scratch;
        let mut prefill_scratch = prefill_scratch;
        let engram_gpu_num_sets = engram_gpu::configured_engram_gpu_num_sets();
        let prefill_max_m = prefill_scratch
            .as_ref()
            .map_or(max_batch, |p| p.max_m.max(max_batch));
        let free_before_engram = device.mem_info().map_or(0, |(free_b, _)| free_b);
        let engram_gpu_shard = if engram_table_ptrs.is_some()
            && (engram_hasher.is_some() || engram_external_feeder)
            && engram_gpu_num_sets > 0
        {
            let dev_buf_reserve = (max_batch + 2 * prefill_max_m)
                * ds41::ENGRAM_HASH_COLS
                * ds41::ENGRAM_HEAD_DIM
                * 2
                * 2;
            let shard_opt = engram_gpu::GpuEngramShard::alloc(
                tp.device_id,
                engram_gpu_num_sets,
                prefill_max_m,
                tp.world_size,
                free_before_engram.saturating_sub(dev_buf_reserve),
            )?;
            if shard_opt.is_some() {
                let dec_elems = max_batch * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM;
                scratch.engram_emb_dev = Some([
                    DeviceBuf::alloc(dec_elems)?,
                    DeviceBuf::alloc(dec_elems)?,
                ]);
                if let Some(ref mut ps) = prefill_scratch {
                    let pf_elems = ps.max_m * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM;
                    for bank in &mut ps.input_banks {
                        bank.engram_emb_dev = Some([
                            DeviceBuf::alloc(pf_elems)?,
                            DeviceBuf::alloc(pf_elems)?,
                        ]);
                    }
                }
                info!(
                    rank = tp.rank,
                    num_sets = engram_gpu_num_sets,
                    rows_per_layer = engram_gpu_num_sets * 4,
                    gib = format_args!(
                        "{:.2}",
                        size_f64(engram_gpu::engram_gpu_bytes_for_sets(engram_gpu_num_sets))
                            / (1024.0 * 1024.0 * 1024.0)
                    ),
                    "Allocated Sharded Hot-Engram Cache in GDDR7"
                );
            } else if let Some(ref mut ps) = prefill_scratch {
                for bank in &mut ps.input_banks {
                    bank.ensure_engram_uva(ps.max_m)?;
                }
            }
            shard_opt
        } else {
            if let Some(ref mut ps) = prefill_scratch {
                for bank in &mut ps.input_banks {
                    bank.ensure_engram_uva(ps.max_m)?;
                }
            }
            None
        };
        let engram_gpu_active = engram_gpu_shard.is_some();

        // Compute physical GDDR7 KV pool capacity (890 B/tok in native FP4, 3,200 B/tok in BF16)
        // from post-load free GDDR7 + prefaulted KV pages, reserving 2 GiB for CUDA graphs/workspaces (M1).
        let kv_bytes_per_tok: usize = kv_dtype.bytes_per_raw_tok();
        let prefaulted_kv_bytes = active_slots
            .saturating_mul(gpu_prefault_toks)
            .saturating_mul(kv_bytes_per_tok);
        let free_after_vision = device.mem_info().map_or(0, |(free_b, _)| free_b);
        let usable_kv_bytes = prefaulted_kv_bytes
            .saturating_add(free_after_vision.saturating_sub(2 * 1024 * 1024 * 1024));
        let kv_vram_capacity_blocks =
            (usable_kv_bytes / (kv_bytes_per_tok * crate::kv_cache::KV_BLOCK_TOKENS)).max(1);

        Ok(Self {
            tp,
            tp_sharded_moe,
            engram_wkv_sharded,
            moe_inter_local,
            device,
            aux_stream,
            swap_stream,
            pending_swaps: VecDeque::with_capacity(32),
            swap_events,
            swap_ev_cursor: 0,
            commit_ptr_stage: [UvaPinnedBuf::alloc(32)?, UvaPinnedBuf::alloc(32)?],
            commit_mask_stage: [
                UvaPinnedBuf::alloc(ds41::NUM_HIDDEN_LAYERS)?,
                UvaPinnedBuf::alloc(ds41::NUM_HIDDEN_LAYERS)?,
            ],
            commit_stage_bank: 0,
            commit_stage_done_ev: [CudaEvent::new()?, CudaEvent::new()?],
            commit_stage_used: [false; 2],
            evict_ptr_stage: UvaPinnedBuf::alloc(32)?,
            evict_mask_stage: UvaPinnedBuf::alloc(ds41::NUM_HIDDEN_LAYERS)?,
            ev_evict_patch_done: CudaEvent::new()?,
            evict_stage_used: false,
            swap_layer_cursor: 0,
            ev_fork_attn: CudaEvent::new()?,
            ev_join_kv: CudaEvent::new()?,
            ev_join_attn: CudaEvent::new()?,
            ev_fork_ffn: CudaEvent::new()?,
            ev_fork_shared: CudaEvent::new()?,
            ev_join_ffn: CudaEvent::new()?,
            ev_mb_attn_ready: [CudaEvent::new()?, CudaEvent::new()?],
            ev_mb_attn_done: [CudaEvent::new()?, CudaEvent::new()?],
            ev_mb_ffn_ready: [CudaEvent::new()?, CudaEvent::new()?],
            ev_mb_ffn_done: [CudaEvent::new()?, CudaEvent::new()?],
            ev_mb_idx_ready: CudaEvent::new()?,
            ev_mb_idx_done: CudaEvent::new()?,
            ev_mb_sync: CudaEvent::new()?,
            stream,
            prefill_compute_stream,
            step_arena,
            embed_weight,
            final_norm,
            head_weight,
            rope_cos_sin,
            rope_cos_sin_sw,
            layers,
            scratch,
            prefill_scratch,
            graphs: HashMap::new(),
            real_graphs: HashMap::new(),
            real_allgather_graphs: HashMap::new(),
            real_prefill_graphs: HashMap::new(),
            prefill_swap_tick: 0,
            store: owned_store,
            engram_hasher,
            engram_table_ptrs,
            engram_table_fds,
            engram_epoch: 0,
            engram_external_feeder,
            engram_gpu_shard,
            engram_gpu_coordinator: None,
            engram_gpu_stats: Arc::new(engram_gpu::GpuEngramStats::default()),
            engram_gpu_active,
            tp_followers: None,
            dspark,
            vision,
            prefix_cache: Vec::new(),
            prefix_cache_clock: 0,
            next_snap_id: 0,
            slot_live_kv_prefix: vec![None; active_slots],
            slot_win_blocks: vec![Vec::new(); active_slots],
            slot_win_valid_from: vec![0; active_slots],
            slot_mtp_valid_range: vec![(usize::MAX, 0); active_slots],
            slot_kv_high_water: vec![0; active_slots],
            slot_vram_max_toks,
            slot_last_active_tick: vec![0; active_slots],
            slot_activity_clock: 0,
            pending_discarded_vram_bytes: 0,
            pending_discarded_vram_at: None,
            last_observed_free_vram_bytes: None,
            kv_discard_disabled: false,
            last_vram_watermark_check: None,
            win_bounce,
            prefix_bounce_u16,
            prefill_async_in_flight: false,
            metrics: None,
            is_probe_mode: false,
            in_warmup: false,
            swap_step_clock: 0,
            logit_mask_rows: 0,
            force_full_logits: false,
            capture_readout_hidden: false,
            last_readout_hidden_bf16: Vec::new(),
            readout_logits_host: Vec::new(),
            idle_warmup_queue: VecDeque::new(),
            cumulative_expert_hits: seed_cache
                .unwrap_or_else(|| vec![vec![0u64; ds41::N_ROUTED_EXPERTS]; ds41::NUM_HIDDEN_LAYERS]),
            loaded_hbm_experts: hbm_total,
            loaded_uva_experts: uva_total,
            kv_vram_capacity_blocks,
            max_active_slots: active_slots,
        })
    }

    /// Attach shared lock-free `EngineMetrics` for live flight-recorder & stall watchdog telemetry.
    pub fn set_metrics(&mut self, metrics: Arc<EngineMetrics>) {
        self.metrics = Some(metrics);
    }

    /// Arm single-pass decision readout capture for the upcoming final prefill chunk.
    ///
    /// Guarantees full-vocab FP32 logits are gathered into `scratch.logits` on Rank 0 even when
    /// running greedy (`temperature == 0`) on the `k < 64` CUDA-Graph path, and optionally
    /// snapshots Layer-39 `h_norm` before `DSpark` KV seeding reuses `prefill.h_norm`.
    pub fn arm_readout_capture(&mut self, hidden: ReadoutHiddenCapture) {
        self.force_full_logits = true;
        self.capture_readout_hidden = matches!(hidden, ReadoutHiddenCapture::Capture);
        self.last_readout_hidden_bf16.clear();
    }

    /// Clear any armed readout flags (called after an error or non-final chunk).
    pub fn clear_readout_capture(&mut self) {
        self.force_full_logits = false;
        self.capture_readout_hidden = false;
        self.last_readout_hidden_bf16.clear();
    }

    /// Reports which prefill buffer `forward_real_prefill_chunk` populates for `(start_pos, k)`
    /// and `encoded_images`.
    #[inline]
    pub fn prefill_readout_source(
        &self,
        start_pos: usize,
        k: usize,
        encoded_images: Option<&[crate::vision::EncodedImage]>,
    ) -> ReadoutBufferSource {
        let chunk_end = start_pos.saturating_add(k);
        let has_img = encoded_images.is_some_and(|imgs| {
            imgs.iter()
                .any(|im| im.start < chunk_end && im.start.saturating_add(im.data.span_len) > start_pos)
        });
        if (k >= 64 || has_img) && self.prefill_scratch.is_some() {
            ReadoutBufferSource::LargePrefill
        } else {
            ReadoutBufferSource::SmallChunk
        }
    }

    /// Extract exact FP32 logits for `token_ids` (and optional `[HIDDEN_SIZE]` normalized hidden
    /// state) from `row_idx` of the most recently completed final prefill step on Rank 0.
    ///
    /// # Errors
    ///
    /// Fails if invoked on a follower rank, without an LM head, with an out-of-range row/token ID,
    /// or if CUDA D2H copy fails.
    pub fn extract_readout(
        &mut self,
        row_idx: usize,
        source: ReadoutBufferSource,
        token_ids: &[u32],
        hidden: ReadoutHiddenCapture,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        let res = (|| -> Result<(Vec<f32>, Option<Vec<f32>>)> {
            ensure!(
                self.tp.rank == 0 && self.head_weight.is_some(),
                "decision readout requires Rank 0 with loaded LM head"
            );
            let vocab = ds41::VOCAB_SIZE;
            let row_off = row_idx
                .checked_mul(vocab)
                .ok_or_else(|| anyhow::anyhow!("readout row offset overflow for row {row_idx}"))?;
            ensure!(
                row_off.saturating_add(vocab) <= self.scratch.logits.len(),
                "readout row {row_idx} exceeds scratch.logits capacity"
            );
            if self.readout_logits_host.len() != vocab {
                self.readout_logits_host.resize(vocab, 0.0);
            }
            let logits_bytes = std::mem::size_of_val(self.readout_logits_host.as_slice());
            // SAFETY: `row_off + vocab <= scratch.logits.len()` is checked above; `readout_logits_host`
            // is a disjoint `[vocab]` host buffer synced on `self.stream` before being read below.
            let src_ptr = unsafe { self.scratch.logits.as_ptr().add(row_off) };
            check_cuda(
                // SAFETY: valid device and host pointers for `logits_bytes` on `self.stream`.
                unsafe {
                    ffi::ds_cuda_memcpy_d2h(
                        self.readout_logits_host.as_mut_ptr().cast(),
                        src_ptr.cast(),
                        logits_bytes,
                        self.stream.raw(),
                    )
                },
                "extract_readout_logits_d2h",
            )?;
            self.stream.sync()?;

            let mut out_logits = Vec::with_capacity(token_ids.len());
            for &tid in token_ids {
                let idx = id_usize(tid);
                ensure!(
                    idx < vocab,
                    "readout token_id {tid} exceeds vocab size {vocab}"
                );
                out_logits.push(self.readout_logits_host[idx]);
            }

            let hidden_state = match hidden {
                ReadoutHiddenCapture::Skip => None,
                ReadoutHiddenCapture::Capture => {
                    let d = ds41::HIDDEN_SIZE;
                    let bf16_vec: Vec<u16> = match source {
                        ReadoutBufferSource::LargePrefill => {
                            ensure!(
                                self.last_readout_hidden_bf16.len() >= d,
                                "captured prefill hidden state missing (got {} elements, expected {d})",
                                self.last_readout_hidden_bf16.len()
                            );
                            self.last_readout_hidden_bf16[..d].to_vec()
                        }
                        ReadoutBufferSource::SmallChunk => {
                            let h_off = row_idx
                                .checked_mul(d)
                                .ok_or_else(|| anyhow::anyhow!("readout hidden row offset overflow"))?;
                            ensure!(
                                h_off.saturating_add(d) <= self.scratch.h_norm.len(),
                                "readout hidden row {row_idx} exceeds scratch.h_norm capacity"
                            );
                            let mut h_bf16 = vec![0u16; d];
                            let h_bytes = std::mem::size_of_val(h_bf16.as_slice());
                            // SAFETY: `h_off + d <= scratch.h_norm.len()` is checked above.
                            let h_src = unsafe { self.scratch.h_norm.as_ptr().add(h_off) };
                            check_cuda(
                                // SAFETY: valid device and host pointers for `h_bytes` on `self.stream`.
                                unsafe {
                                    ffi::ds_cuda_memcpy_d2h(
                                        h_bf16.as_mut_ptr().cast(),
                                        h_src.cast(),
                                        h_bytes,
                                        self.stream.raw(),
                                    )
                                },
                                "extract_readout_hidden_d2h",
                            )?;
                            self.stream.sync()?;
                            h_bf16
                        }
                    };
                    let h_f32: Vec<f32> = bf16_vec
                        .into_iter()
                        .map(|bits| half::bf16::from_bits(bits).to_f32())
                        .collect();
                    Some(h_f32)
                }
            };

            Ok((out_logits, hidden_state))
        })();
        self.clear_readout_capture();
        res
    }

    /// Synchronize any in-flight asynchronous intermediate prefill chunk (`!is_final`) before
    /// switching lanes to batched decode, `DSpark`-5, async hot-swap, or prefix snapshot operations.
    /// No-op when consecutive large prefill chunks pipeline back-to-back or when already synced.
    /// # Errors
    ///
    /// Propagates the devic, allocator, or shape error of the operation described above.
    pub fn flush_async_prefill(&mut self) -> Result<()> {
        if !self.prefill_async_in_flight {
            return Ok(());
        }
        if let Some(ref followers) = self.tp_followers {
            followers.send_all(|| tp4::TpCmd::FlushAsyncPrefill)?;
        }
        let local_res = (|| -> Result<()> {
            let fg = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::FlushAsyncPrefill, 0);
            fg.set_subop(FlightSubop::StreamSync);
            self.stream.sync()?;
            if let Some(ref mut ps) = self.prefill_scratch {
                for bank in &mut ps.input_banks {
                    bank.in_flight = false;
                    bank.in_flight_images.clear();
                }
            }
            fg.set_subop(FlightSubop::WinBounceDrain);
            self.flush_pending_win_blocks()?;
            self.prefill_async_in_flight = false;
            Ok(())
        })();
        let f_res = if let Some(ref followers) = self.tp_followers {
            followers.wait_all()
        } else {
            Ok(())
        };
        local_res.and(f_res)
    }

    /// Resident host RAM bytes currently held by `VisionLruCache`.
    pub fn vision_cache_resident_bytes(&self) -> usize {
        self.vision
            .as_ref()
            .map_or(0, crate::vision::VisionState::cache_resident_bytes)
    }

    /// Evict oldest cached image embeddings under cgroup memory pressure until at or below `target_bytes`.
    pub fn evict_vision_cache_under_pressure(&mut self, target_bytes: usize) -> usize {
        self.vision
            .as_ref()
            .map_or(0, |v| v.evict_cache_to_bytes(target_bytes))
    }

    /// Collect this rank's non-owning GDDR7 Engram target addresses (`decode_dev`, `prefill_dev`,
    /// and `prefill_done_ev`) for `GpuEngramCoordinator`.
    pub(super) fn local_engram_dev_targets(&self) -> engram_gpu::RankEngramDevTargets {
        let decode_dev = self
            .scratch
            .engram_emb_dev
            .as_ref()
            .map_or([0, 0], |d| [ptr_usize(d[0].as_ptr()), ptr_usize(d[1].as_ptr())]);
        let mut prefill_dev = [[0usize; 2]; 2];
        let mut prefill_done_ev = [0usize; 2];
        if let Some(ref ps) = self.prefill_scratch {
            for (bi, bank) in ps.input_banks.iter().enumerate() {
                prefill_done_ev[bi] = ptr_usize(bank.engram_done_ev.raw());
                if let Some(ref dev) = bank.engram_emb_dev {
                    prefill_dev[bi] = [ptr_usize(dev[0].as_ptr()), ptr_usize(dev[1].as_ptr())];
                }
            }
        }
        engram_gpu::RankEngramDevTargets {
            decode_dev,
            prefill_dev,
            prefill_done_ev,
        }
    }

    /// Recompute physical GDDR7 KV pool capacity from current free VRAM + prefaulted KV pages.
    pub(super) fn recompute_kv_vram_capacity_blocks(&mut self) {
        let kv_bytes_per_tok: usize = self.scratch.kv_dtype.bytes_per_raw_tok();
        let gpu_prefault_toks: usize = GPU_PREFAULT_TOKS;
        let prefaulted_kv_bytes = self
            .max_active_slots
            .saturating_mul(gpu_prefault_toks)
            .saturating_mul(kv_bytes_per_tok);
        let free_now = self.device.mem_info().map_or(0, |(free_b, _)| free_b);
        let usable_kv_bytes = prefaulted_kv_bytes
            .saturating_add(free_now.saturating_sub(2 * 1024 * 1024 * 1024));
        self.kv_vram_capacity_blocks =
            (usable_kv_bytes / (kv_bytes_per_tok * crate::kv_cache::KV_BLOCK_TOKENS)).max(1);
    }

    /// Enable or disable local GDDR7 `engram_emb_dev` mode on this rank. When disabling, drains
    /// all compute and Engram streams, clears every captured CUDA graph that may bake in
    /// `engram_emb_dev`, clears prefetched prefill Engram metadata, ensures the pinned UVA
    /// fallback buffers exist, releases unused GDDR7 cache slabs, and refreshes
    /// `kv_vram_capacity_blocks` (HIGH-1, C2).
    pub(super) fn set_engram_gpu_active_local(&mut self, active: bool) -> Result<()> {
        self.engram_gpu_active = active;
        if !active {
            // Drain all compute and Engram streams before tearing down captured CUDA graphs or
            // freeing `engram_emb_dev` / `engram_gpu_shard`, so no in-flight kernel or P2P
            // gather reads or writes freed GDDR7 pointers (C2).
            let mut first_err: Option<anyhow::Error> = None;
            let mut record_err = |res: Result<()>| {
                if let Err(e) = res
                    && first_err.is_none()
                {
                    first_err = Some(e);
                }
            };
            record_err(self.stream.sync());
            record_err(self.prefill_compute_stream.sync());
            record_err(self.aux_stream.sync());
            if let Some(ref shard) = self.engram_gpu_shard {
                record_err(shard.sync_streams());
            }

            // Clear every captured CUDA graph that can bake in `engram_emb_dev` pointers so
            // subsequent steps cleanly re-capture against `engram_emb_uva`.
            self.real_graphs.clear();
            self.real_allgather_graphs.clear();
            self.real_prefill_graphs.clear();
            if let Some(ref mut dsp) = self.dspark {
                dsp.verify_prob_graph_b6 = None;
            }

            self.engram_gpu_shard = None;
            self.scratch.engram_emb_dev = None;
            if let Some(ref mut ps) = self.prefill_scratch {
                ps.prefetched_engram = None;
                let max_m = ps.max_m;
                for bank in &mut ps.input_banks {
                    bank.engram_emb_dev = None;
                    record_err(bank.ensure_engram_uva(max_m));
                }
            }
            self.recompute_kv_vram_capacity_blocks();
            if let Some(e) = first_err {
                return Err(e);
            }
        }
        Ok(())
    }

    /// Disable GDDR7 GPU Engram across rank 0 and all TP followers, falling back to pinned UVA.
    pub(super) fn disable_engram_gpu_world(&mut self) -> Result<()> {
        // Ensure any in-flight async prefill chunk finishes reading `engram_emb_dev` before
        // tearing down GDDR7 Engram slabs across ranks.
        let flush_res = self.flush_async_prefill();
        self.engram_gpu_coordinator = None;

        // Drain every rank's Engram streams BEFORE any rank frees its `engram_emb_dev` or
        // `engram_gpu_shard`, preventing cross-GPU P2P stores from landing in freed GDDR7 (C2).
        let mut pre_sync_res: Result<()> = Ok(());
        if let Some(ref shard) = self.engram_gpu_shard
            && let Err(e) = shard.sync_streams()
        {
            pre_sync_res = Err(e);
        }
        if let Some(ref followers) = self.tp_followers {
            for sink in followers.engram_sinks() {
                let Some(sh) = sink.gpu_shard else {
                    continue;
                };
                // SAFETY: followers have not received `SetEngramGpuActive(false)` yet, so
                // each `Some(sh)` still points to a live `GpuEngramShard` on that rank.
                let sync_res = unsafe { sh.sync_streams() };
                if let Err(e) = sync_res
                    && pre_sync_res.is_ok()
                {
                    pre_sync_res = Err(e);
                }
            }
        }

        let local_res = self.set_engram_gpu_active_local(false);
        // Always notify TP followers even if local UVA fallback failed so no rank stays on stale
        // `engram_emb_dev` or captured CUDA graphs referencing freed GDDR7 pointers.
        let follower_res = if let Some(ref mut followers) = self.tp_followers {
            let res = followers
                .send_all(|| tp4::TpCmd::SetEngramGpuActive(false))
                .and_then(|()| followers.wait_all());
            // Invalidate stored non-owning follower shard/target handles once followers drop them.
            followers.clear_engram_gpu_shards();
            res
        } else {
            Ok(())
        };
        flush_res
            .and(pre_sync_res)
            .and(local_res)
            .and(follower_res)
    }

    /// Finalize the 1-GPU or 4-GPU `GpuEngramCoordinator` after all ranks finish loading.
    /// Validates cross-rank `num_sets`, `max_ops`, and `decode_dev`/`prefill_dev` parity (HIGH-3);
    /// if any rank disagrees or failed allocation, cleanly falls back to pinned UVA across all ranks.
    fn finalize_engram_gpu_world(&mut self) -> Result<()> {
        let mut all_ok = self.engram_gpu_shard.is_some();
        let rank0_targets = self.local_engram_dev_targets();
        let rank0_has_prefill = rank0_targets.prefill_dev[0][0] != 0
            && rank0_targets.prefill_dev[0][1] != 0
            && rank0_targets.prefill_dev[1][0] != 0
            && rank0_targets.prefill_dev[1][1] != 0;
        if all_ok {
            let r0_sh = self
                .engram_gpu_shard
                .as_ref()
                .expect("checked Some above")
                .handle();
            if rank0_targets.decode_dev[0] == 0 || rank0_targets.decode_dev[1] == 0 {
                all_ok = false;
            }
            if all_ok
                && let Some(ref followers) = self.tp_followers
            {
                for sink in followers.engram_sinks() {
                    let Some(sh) = sink.gpu_shard else {
                        all_ok = false;
                        break;
                    };
                    let has_dec =
                        sink.dev_targets.decode_dev[0] != 0 && sink.dev_targets.decode_dev[1] != 0;
                    let has_pf = sink.dev_targets.prefill_dev[0][0] != 0
                        && sink.dev_targets.prefill_dev[0][1] != 0
                        && sink.dev_targets.prefill_dev[1][0] != 0
                        && sink.dev_targets.prefill_dev[1][1] != 0;
                    if sh.num_sets != r0_sh.num_sets
                        || sh.max_ops != r0_sh.max_ops
                        || !has_dec
                        || has_pf != rank0_has_prefill
                    {
                        tracing::warn!(
                            r0_sets = r0_sh.num_sets,
                            f_sets = sh.num_sets,
                            r0_max_ops = r0_sh.max_ops,
                            f_max_ops = sh.max_ops,
                            has_dec,
                            has_pf,
                            rank0_has_prefill,
                            "TP rank GPU Engram shard mismatch; falling back to UVA across all ranks"
                        );
                        all_ok = false;
                        break;
                    }
                }
            }
        }
        if !all_ok {
            self.disable_engram_gpu_world()?;
            return Ok(());
        }

        let mut shards = Vec::with_capacity(self.tp.world_size);
        let mut targets = Vec::with_capacity(self.tp.world_size);
        shards.push(
            self.engram_gpu_shard
                .as_ref()
                .expect("checked Some above")
                .handle(),
        );
        targets.push(rank0_targets);
        if let Some(ref followers) = self.tp_followers {
            for sink in followers.engram_sinks() {
                shards.push(sink.gpu_shard.expect("checked Some above"));
                targets.push(sink.dev_targets);
            }
        }
        let coord = engram_gpu::GpuEngramCoordinator::new(
            self.tp.device_id,
            shards,
            targets,
            Arc::clone(&self.engram_gpu_stats),
        )?;
        let cap_bytes = self
            .engram_gpu_stats
            .capacity_bytes
            .load(std::sync::atomic::Ordering::Relaxed);
        let total_gib = crate::nums::wide_f64(cap_bytes) / (1024.0 * 1024.0 * 1024.0);
        info!(
            world_size = self.tp.world_size,
            total_gib = format_args!("{total_gib:.2}"),
            "Sharded Hot-Engram Cache in GDDR7 active across all TP ranks"
        );
        self.engram_gpu_coordinator = Some(coord);
        self.engram_gpu_active = true;
        if let Some(ref followers) = self.tp_followers {
            followers.send_all(|| tp4::TpCmd::SetEngramGpuActive(true))?;
            followers.wait_all()?;
        }
        Ok(())
    }

    /// Populate Engram embeddings for one decode/verify/small-prefill layer (`eng_idx` in `0..2`),
    /// using the Sharded GDDR7 Hot-Engram Cache when active or falling back to CPU mmap + UVA.
    /// When `signal_ready` is true, release-stores `epoch` into `d_engram_ready[eng_idx]` on rank 0
    /// and all followers after the embeddings are visible.
    pub(super) fn populate_decode_engram_layer(
        &mut self,
        eng_idx: usize,
        token_ids: &[u32],
        engram_histories: &[[i64; 3]],
        epoch: u32,
        signal_ready: bool,
    ) -> Result<()> {
        let (Some(ptrs), Some(hasher)) = (self.engram_table_ptrs, self.engram_hasher.as_deref())
        else {
            if signal_ready && !self.engram_external_feeder {
                let flag_ptr = self.scratch.d_engram_ready.as_mut_ptr().wrapping_add(eng_idx);
                // SAFETY: `d_engram_ready` is a live 2-element pinned host flag array and `eng_idx < 2`.
                unsafe {
                    uva_store_release(flag_ptr, epoch);
                }
                if let Some(ref followers) = self.tp_followers {
                    followers.signal_engram_ready(eng_idx, epoch);
                }
            }
            return Ok(());
        };
        let (w_addr, w_len, s_addr, s_len) = ptrs[eng_idx];
        #[expect(
            clippy::multiple_unsafe_ops_per_block,
            reason = "forming immutable weight and scale byte views over the store-owned mmap for one layer"
        )]
        // SAFETY: `self.store` owns the immutable mmap backing these views for the runner lifetime.
        let (w_bytes, s_bytes) = unsafe {
            (
                std::slice::from_raw_parts(crate::nums::addr_ptr::<u8>(w_addr), w_len),
                std::slice::from_raw_parts(crate::nums::addr_ptr::<u8>(s_addr), s_len),
            )
        };

        if self.engram_gpu_active
            && let Some(ref mut coord) = self.engram_gpu_coordinator
        {
            let w_pread = self.engram_table_fds.map(|f| f[eng_idx]);
            coord.populate_decode_layer(
                eng_idx,
                token_ids,
                engram_histories,
                hasher,
                w_bytes,
                s_bytes,
                w_pread,
            )?;
            if signal_ready {
                let flag_ptr = self.scratch.d_engram_ready.as_mut_ptr().wrapping_add(eng_idx);
                // SAFETY: all GPUs' `engram_stream` events have synchronized above, so all local
                // and P2P writes to `engram_emb_dev[eng_idx]` are globally visible.
                unsafe {
                    uva_store_release(flag_ptr, epoch);
                }
                if let Some(ref followers) = self.tp_followers {
                    followers.signal_engram_ready(eng_idx, epoch);
                }
            }
            return Ok(());
        }

        // Fallback: CPU mmap gather + pinned UVA copy to followers.
        let engram_elems = token_ids.len() * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM;
        let out_u16 = &mut self.scratch.engram_emb_uva[eng_idx].as_mut_slice()[..engram_elems];
        // SAFETY: `u16` and `bf16` have identical size and alignment.
        let out_bf16: &mut [bf16] = unsafe {
            std::slice::from_raw_parts_mut(out_u16.as_mut_ptr().cast::<bf16>(), engram_elems)
        };
        hasher.hash_and_gather_dequant_bf16(
            eng_idx,
            token_ids,
            engram_histories,
            w_bytes,
            s_bytes,
            out_bf16,
        )?;
        if signal_ready {
            let flag_ptr = self.scratch.d_engram_ready.as_mut_ptr().wrapping_add(eng_idx);
            // SAFETY: `d_engram_ready` is a live 2-element pinned host flag array and `eng_idx < 2`.
            unsafe {
                uva_store_release(flag_ptr, epoch);
            }
        }
        if let Some(ref followers) = self.tp_followers {
            followers.publish_engram(
                eng_idx,
                &self.scratch.engram_emb_uva[eng_idx].as_slice()[..engram_elems],
                epoch,
            );
        }
        Ok(())
    }

    /// Unique host RAM bytes currently held by `prefix_cache` snapshots (deduplicating shared `WindowBlock`s).
    pub fn prefix_cache_resident_bytes(&self) -> usize {
        prefix_cache::prefix_cache_unique_bytes(&self.prefix_cache, 0, &[])
    }

    /// Unique host RAM bytes currently held by active/unreclaimed `slot_win_blocks` across all slots.
    pub fn slot_win_blocks_resident_bytes(&self) -> usize {
        let mut seen = std::collections::HashSet::with_capacity(128);
        let mut total = 0usize;
        for slot_blocks in &self.slot_win_blocks {
            for (_, blk) in slot_blocks {
                if seen.insert(ptr_usize(Arc::as_ptr(blk))) {
                    total = total.saturating_add(blk.approx_bytes);
                }
            }
        }
        total
    }

    /// Under cgroup memory pressure, evict oldest prefix cache snapshots (and recycled window buffers)
    /// to reclaim host anonymous RAM before the cgroup limit can be reached.
    pub fn evict_prefix_cache_under_pressure(&mut self, target_bytes: usize) -> usize {
        let mut evicted = 0usize;
        while !self.prefix_cache.is_empty()
            && self.prefix_cache_resident_bytes() > target_bytes
        {
            if let Some((idx, _)) = self
                .prefix_cache
                .iter()
                .enumerate()
                .min_by_key(|(_, (_, ts))| *ts)
            {
                let (old, _) = self.prefix_cache.remove(idx);
                drop(old);
                evicted += 1;
            } else {
                break;
            }
        }
        if let Some(ref mut pool) = self.win_bounce {
            pool.free_win_bufs.clear();
        }
        if evicted > 0 {
            trim_glibc_heap();
        }
        evicted
    }

    /// Record the highest raw token position written into `compress_kv`/`index_k` for `seq_slot`,
    /// bump its LRU activity timestamp, and debit any newly faulted GDDR7-eligible bytes from
    /// `pending_discarded_vram_bytes`.
    #[inline]
    pub(super) fn record_slot_kv_high_water(&mut self, seq_slot: usize, end_pos: usize) {
        if let Some(tick) = self.slot_last_active_tick.get_mut(seq_slot) {
            self.slot_activity_clock = self.slot_activity_clock.wrapping_add(1);
            *tick = self.slot_activity_clock;
        }
        if let Some(hw) = self.slot_kv_high_water.get_mut(seq_slot)
            && end_pos > *hw
        {
            let vmax = self.slot_vram_max_toks.get(seq_slot).copied().unwrap_or(0);
            let kv_dtype = self.scratch.kv_dtype;
            let old_bytes = slot_gddr7_kv_bytes(*hw, vmax, kv_dtype);
            let new_bytes = slot_gddr7_kv_bytes(end_pos, vmax, kv_dtype);
            let newly_faulted = new_bytes.saturating_sub(old_bytes);
            self.pending_discarded_vram_bytes =
                self.pending_discarded_vram_bytes.saturating_sub(newly_faulted);
            *hw = end_pos;
        }
    }

    /// Discard UVM backing pages above the 8K hot prefault window `[GPU_PREFAULT_TOKS .. hw)`
    /// for a list of retired `(seq_slot, high_water_tok)` pairs on this rank's `self.stream`.
    pub(super) fn discard_slots_kv_tail_local(&mut self, slots: &[(usize, usize)]) -> Result<()> {
        if slots.is_empty() || self.is_probe_mode {
            return Ok(());
        }
        let kv_dtype = self.scratch.kv_dtype;
        let spans_per_slot = match kv_dtype {
            KvDtype::Bf16 => 8,
            KvDtype::Fp4 => 16,
        };
        let mut spans: Vec<(*mut std::ffi::c_void, usize)> =
            Vec::with_capacity(slots.len() * spans_per_slot);
        for &(seq_slot, high_water) in slots {
            if seq_slot >= self.scratch.max_kv_slots || high_water <= GPU_PREFAULT_TOKS {
                continue;
            }
            for src in 0..4 {
                let ratio = if src < 3 { 2 } else { 1 };
                let clen = self.scratch.compress_max_lens[src];
                let start_comp = (GPU_PREFAULT_TOKS / ratio).min(clen);
                let end_comp = high_water.div_ceil(ratio).min(clen);
                if end_comp <= start_comp {
                    continue;
                }
                let comp_count = end_comp - start_comp;
                match kv_dtype {
                    KvDtype::Bf16 => {
                        let slot_comp_base = seq_slot * clen * ds41::HEAD_DIM;
                        let slot_comp_end = (seq_slot + 1) * clen * ds41::HEAD_DIM;
                        if let Some(sp) = self.scratch.compress_kv[src].aligned_discard_span(
                            slot_comp_base + start_comp * ds41::HEAD_DIM,
                            comp_count * ds41::HEAD_DIM,
                            slot_comp_end,
                        ) {
                            spans.push(sp);
                        }
                        let slot_idx_base = seq_slot * clen * ds41::INDEX_HEAD_DIM;
                        let slot_idx_end = (seq_slot + 1) * clen * ds41::INDEX_HEAD_DIM;
                        if let Some(sp) = self.scratch.index_k[src].aligned_discard_span(
                            slot_idx_base + start_comp * ds41::INDEX_HEAD_DIM,
                            comp_count * ds41::INDEX_HEAD_DIM,
                            slot_idx_end,
                        ) {
                            spans.push(sp);
                        }
                    }
                    KvDtype::Fp4 => {
                        let fp4_bufs: [(&UvaAtsBuf<u8>, usize); 4] = [
                            (&self.scratch.compress_kv_fp4[src], COMP_KV_FP4_BYTES_PER_POS),
                            (&self.scratch.compress_kv_sf[src], COMP_KV_SF_BYTES_PER_POS),
                            (&self.scratch.index_k_fp4[src], INDEX_K_FP4_BYTES_PER_POS),
                            (&self.scratch.index_k_sf[src], INDEX_K_SF_BYTES_PER_POS),
                        ];
                        for (buf, bpp) in fp4_bufs {
                            let slot_base = seq_slot * clen * bpp;
                            let slot_end = (seq_slot + 1) * clen * bpp;
                            if let Some(sp) = buf.aligned_discard_span(
                                slot_base + start_comp * bpp,
                                comp_count * bpp,
                                slot_end,
                            ) {
                                spans.push(sp);
                            }
                        }
                    }
                }
            }
        }
        if !spans.is_empty() {
            match kv_dtype {
                KvDtype::Bf16 => {
                    // SAFETY: all `seq_slot`s are retired (in `free_slots`), `prefill_async_in_flight` is
                    // false on rank 0, and `self.stream` is the sole stream accessing `compress_kv` and
                    // `index_k`, so the discard executes strictly in stream order after prior accesses.
                    let _ = unsafe { UvaAtsBuf::<u16>::discard_batch_async(&spans, &self.stream) }?;
                }
                KvDtype::Fp4 => {
                    // SAFETY: all `seq_slot`s are retired (in `free_slots`), `prefill_async_in_flight` is
                    // false on rank 0, and `self.stream` is the sole stream accessing `compress_kv_{fp4,sf}`
                    // and `index_k_{fp4,sf}`, so the discard executes strictly in stream order after prior accesses.
                    let _ = unsafe { UvaAtsBuf::<u8>::discard_batch_async(&spans, &self.stream) }?;
                }
            }
        }
        Ok(())
    }

    /// Dispatch TP4 + local `cudaMemDiscardBatchAsync` for `kv_to_discard`, crediting conservative
    /// inward-aligned GDDR7 bytes to `pending_discarded_vram_bytes` ONLY when `credit_pending`
    /// carries the timestamp of a fresh `mem_info()` sample taken in the same cycle.
    fn discard_idle_slots_kv(
        &mut self,
        kv_to_discard: &[(usize, usize)],
        credit_pending: Option<Instant>,
    ) -> bool {
        let follower_ok = if let Some(ref followers) = self.tp_followers {
            followers.send_all(|| tp4::TpCmd::DiscardIdleSlotsKv {
                slots: kv_to_discard.to_vec(),
            })
        } else {
            Ok(())
        };
        let local_res = self.discard_slots_kv_tail_local(kv_to_discard);
        let wait_res = if let Some(ref followers) = self.tp_followers
            && follower_ok.is_ok()
        {
            followers.wait_all()
        } else {
            Ok(())
        };
        let ok = match (follower_ok, local_res, wait_res) {
            (Ok(()), Ok(()), Ok(())) => {
                if let Some(sampled_at) = credit_pending {
                    let kv_dtype = self.scratch.kv_dtype;
                    let discarded_bytes: usize = kv_to_discard
                        .iter()
                        .map(|&(slot, hw)| {
                            let vmax = self.slot_vram_max_toks.get(slot).copied().unwrap_or(0);
                            slot_gddr7_aligned_discard_bytes(hw, vmax, kv_dtype)
                        })
                        .sum();
                    if discarded_bytes > 0 {
                        self.pending_discarded_vram_bytes = self
                            .pending_discarded_vram_bytes
                            .saturating_add(discarded_bytes);
                        let _ = self.pending_discarded_vram_at.get_or_insert(sampled_at);
                    }
                }
                true
            }
            (f_err, l_err, w_err) => {
                tracing::warn!(
                    ?f_err,
                    ?l_err,
                    ?w_err,
                    "discard_slots_kv_tail_local failed; disabling further idle UVM KV discards"
                );
                self.kv_discard_disabled = true;
                false
            }
        };
        for &(slot, _) in kv_to_discard {
            if let Some(hw) = self.slot_kv_high_water.get_mut(slot) {
                *hw = GPU_PREFAULT_TOKS;
            }
            if let Some(live) = self.slot_live_kv_prefix.get_mut(slot) {
                *live = None;
            }
        }
        ok
    }

    /// Reclaim `slot_win_blocks` and stale UVM KV tails (`[8K .. high_water)`) for every idle slot
    /// currently in `free_slots` so retired, cancelled, or failed sequences can neither pin
    /// orphaned 5 MiB host `WindowBlock`s nor hoard zombie GDDR7 KV pages across long uptimes.
    /// Returns `true` if any slot resources were reclaimed.
    pub fn clear_idle_slot_prefix_blocks(
        &mut self,
        free_slots: &std::collections::BTreeSet<usize>,
    ) -> bool {
        let mut reclaimed = false;
        let mut burst_kv_to_discard: Vec<(usize, usize)> = Vec::new();
        let mut hot_kv_candidates: Vec<(usize, usize)> = Vec::new();
        for &slot in free_slots {
            let has_blocks = self.slot_win_blocks.get(slot).is_some_and(|v| !v.is_empty());
            let has_pending = self
                .win_bounce
                .as_ref()
                .is_some_and(|p| p.count_pending_for_slot(slot) > 0);
            if has_blocks || has_pending {
                // Reclaim host WindowBlocks without invalidating live GDDR7 `compress_kv`/`index_k`
                // tags (which remain valid unless explicitly discarded in `kv_to_discard` below).
                self.reset_slot_prefix_blocks_keep_live_kv(slot);
                reclaimed = true;
            }
            if !self.kv_discard_disabled
                && let Some(&hw) = self.slot_kv_high_water.get(slot)
                && hw > GPU_PREFAULT_TOKS
            {
                if slot >= HOT_KV_SLOTS {
                    burst_kv_to_discard.push((slot, hw));
                } else {
                    hot_kv_candidates.push((slot, hw));
                }
            }
        }
        // Keep hot slots `0..HOT_KV_SLOTS` mapped in GDDR7 across consecutive long-context turns
        // (avoiding +1.1s UVM re-fault overhead on 128K/256K/512K restores) as long as effective
        // free GDDR7 (`free_b + pending_discarded_vram_bytes`) stays >= 3.0 GiB; under pressure,
        // discard only the oldest/LRU idle hot slots needed to restore watermark headroom.
        // Rate-limit `cudaMemGetInfo` to once per 250 ms (or immediately when a slot just freed
        // prefix blocks) so active decode steps never incur driver RM ioctl overhead.
        let mut kv_to_discard = burst_kv_to_discard;
        let mut mem_info_sampled_at: Option<Instant> = None;
        if !hot_kv_candidates.is_empty() && !self.is_probe_mode && !self.prefill_async_in_flight {
            let now = Instant::now();
            let should_check = reclaimed
                || self.last_vram_watermark_check.is_none_or(|t| {
                    now.saturating_duration_since(t) >= std::time::Duration::from_millis(250)
                });
            if should_check {
                self.last_vram_watermark_check = Some(now);
                if let Ok((free_b, _)) = self.device.mem_info() {
                    mem_info_sampled_at = Some(now);
                    let chosen_hot = reconcile_and_select_hot_kv_discards(
                        now,
                        free_b,
                        UVM_KV_DISCARD_FREE_VRAM_WATERMARK_BYTES,
                        UVM_KV_EMERGENCY_VRAM_FLOOR_BYTES,
                        UVM_KV_PENDING_DISCARD_TTL,
                        self.scratch.kv_dtype,
                        &kv_to_discard,
                        &hot_kv_candidates,
                        &self.slot_vram_max_toks,
                        &self.slot_last_active_tick,
                        &mut self.pending_discarded_vram_bytes,
                        &mut self.pending_discarded_vram_at,
                        &mut self.last_observed_free_vram_bytes,
                    );
                    kv_to_discard.extend(chosen_hot);
                }
            }
        }
        // Defer UVM KV tail discard while another active slot has an async prefill chunk in flight
        // so we never stall pipelined 8K prefill chunks with a 4-GPU sync barrier.
        if !kv_to_discard.is_empty()
            && !self.is_probe_mode
            && !self.prefill_async_in_flight
            && self.discard_idle_slots_kv(&kv_to_discard, mem_info_sampled_at)
        {
            reclaimed = true;
        }
        if reclaimed {
            trim_glibc_heap();
        }
        reclaimed
    }

}


#[cfg(test)]
fn sample_top_p(logits: &[f32], temperature: f32, top_p: f32, rng_state: &mut u64) -> Result<u32> {
    use crate::nums::wide_f64;

    let top_p = if top_p.is_finite() {
        top_p.clamp(0.0, 1.0)
    } else {
        1.0
    };
    if top_p <= 0.0 {
        return argmax_logits(logits);
    }

    let inv_t = 1.0 / temperature.max(1e-5);
    let mut max_l = f32::NEG_INFINITY;
    for &v in logits {
        if v.is_finite() && v > max_l {
            max_l = v;
        }
    }
    if !max_l.is_finite() {
        let nan = logits.iter().filter(|v| v.is_nan()).count();
        let inf = logits.iter().filter(|v| v.is_infinite()).count();
        bail!(
            "no finite logits for top_p sampling (vocab={}, nan={nan}, inf={inf})",
            logits.len()
        );
    }

    let mut sum = 0.0f64;
    let mut probs: Vec<(f32, u32)> = Vec::new();
    for (idx, &v) in logits.iter().enumerate() {
        if v.is_finite() {
            let p = ((v - max_l) * inv_t).exp();
            if p > 0.0 {
                sum += f64::from(p);
                probs.push((p, token_u32(idx)));
            }
        }
    }
    if probs.is_empty() || sum <= 0.0 {
        return argmax_logits(logits);
    }

    let (keep, norm_sum) = if top_p >= 1.0 {
        (probs.len(), sum)
    } else {
        probs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let p_lim = f64::from(top_p) * sum;
        let mut cum = 0.0f64;
        let mut keep = 0usize;
        for &(p, _) in &probs {
            cum += f64::from(p);
            keep += 1;
            if cum >= p_lim {
                break;
            }
        }
        (keep.max(1), cum)
    };

    // SplitMix64 PRNG
    *rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *rng_state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let u = (wide_f64(z >> 40) / f64::from(1u32 << 24)) * norm_sum;
    let mut acc = 0.0f64;
    for &(p, idx) in &probs[..keep] {
        acc += f64::from(p);
        if acc >= u {
            return Ok(idx);
        }
    }
    Ok(probs[keep - 1].1)
}

/// Initialize an independent per-sequence `SplitMix64` RNG state from an optional explicit `seed`
/// (deterministic across runs and batch orders) or advance `fallback_rng` when unseeded.
#[inline]
pub fn init_rng_state(seed: Option<u64>, fallback_rng: &mut u64) -> u64 {
    let raw = if let Some(s) = seed { s.wrapping_add(0x9E37_79B9_7F4A_7C15) } else {
        *fallback_rng = fallback_rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        *fallback_rng
    };
    let mut z = raw;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn next_uniform_f32(rng_state: &mut u64) -> f32 {
    *rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *rng_state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    wide_f32(z >> 40) / id_f32(1u32 << 24)}

#[cfg(test)]
fn argmax_logits(logits: &[f32]) -> Result<u32> {
    let mut best_idx: Option<u32> = None;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_finite() && (best_idx.is_none() || v > best_val) {
            best_val = v;
            best_idx = Some(token_u32(i));
        }
    }
    if let Some(idx) = best_idx { Ok(idx) } else {
        let nan = logits.iter().filter(|v| v.is_nan()).count();
        let inf = logits.iter().filter(|v| v.is_infinite()).count();
        bail!(
            "no finite logits for argmax (vocab={}, nan={nan}, inf={inf})",
            logits.len()
        )
    }
}

#[cfg(test)]
pub(crate) fn sample_batch_logits(
    logits: &[f32],
    vocab: usize,
    temperatures: &[f32],
    top_ps: &[f32],
    rng_state: &mut u64,
) -> Result<Vec<u32>> {

    let b = temperatures.len();
    ensure!(top_ps.len() == b, "top_ps must cover every packed row");
    ensure!(logits.len() == b * vocab, "logits must cover every packed row");
    let mut out = Vec::with_capacity(b);
    for i in 0..b {
        let row = &logits[i * vocab..(i + 1) * vocab];
        let tok = if temperatures[i] <= 1e-4 {
            argmax_logits(row).with_context(|| format!("sample_batch_logits row={i}"))?
        } else {
            sample_top_p(row, temperatures[i], top_ps[i], rng_state)
                .with_context(|| format!("sample_batch_logits row={i}"))?
        };
        out.push(tok);
    }
    Ok(out)
}


#[cfg(test)]
mod phase1_policy_tests {
    use super::{
        COMP_KV_FP4_BYTES_PER_POS, COMP_KV_SF_BYTES_PER_POS,
        DEFAULT_KV_SLOT0_VRAM_MAX_TOKS_BF16, DEFAULT_KV_SLOT0_VRAM_MAX_TOKS_FP4,
        DEFAULT_KV_VRAM_MAX_TOKS_FP4, GPU_PREFAULT_TOKS, INDEX_K_FP4_BYTES_PER_POS,
        INDEX_K_SF_BYTES_PER_POS, Instant, KvDtype, UVM_KV_DISCARD_FREE_VRAM_WATERMARK_BYTES,
        UVM_KV_EMERGENCY_VRAM_FLOOR_BYTES, UVM_KV_PENDING_DISCARD_TTL, parse_kv_dtype,
        reconcile_and_select_hot_kv_discards, slot_gddr7_aligned_discard_bytes,
        slot_gddr7_kv_bytes, slot_kv_vram_max_toks,
        thp_defrag_policy_allows_nonblocking_madvise,
    };

    #[test]
    fn test_thp_defrag_policy_parser() {
        let madvise_enabled = "always [madvise] never\n";
        let always_enabled = "[always] madvise never\n";
        let never_enabled = "always madvise [never]\n";

        assert!(
            !thp_defrag_policy_allows_nonblocking_madvise(
                madvise_enabled,
                "always defer defer+madvise [madvise] never\n"
            ),
            "defrag=[madvise] can stall synchronously on direct compaction"
        );
        assert!(
            !thp_defrag_policy_allows_nonblocking_madvise(
                madvise_enabled,
                "always defer [defer+madvise] madvise never\n"
            ),
            "defrag=[defer+madvise] can stall synchronously on MADV_HUGEPAGE"
        );
        assert!(
            !thp_defrag_policy_allows_nonblocking_madvise(
                madvise_enabled,
                "[always] defer defer+madvise madvise never\n"
            ),
            "defrag=[always] can stall synchronously on direct compaction"
        );
        assert!(
            thp_defrag_policy_allows_nonblocking_madvise(
                madvise_enabled,
                "always [defer] defer+madvise madvise never\n"
            ),
            "enabled=[madvise] + defrag=[defer] must allow non-blocking MADV_HUGEPAGE"
        );
        assert!(
            thp_defrag_policy_allows_nonblocking_madvise(
                always_enabled,
                "always defer defer+madvise madvise [never]\n"
            ),
            "enabled=[always] + defrag=[never] must allow non-blocking MADV_HUGEPAGE"
        );
        assert!(
            !thp_defrag_policy_allows_nonblocking_madvise(
                never_enabled,
                "always [defer] defer+madvise madvise never\n"
            ),
            "enabled=[never] must disable MADV_HUGEPAGE even when defrag=[defer]"
        );
    }

    #[test]
    fn test_uvm_discard_lru_accounting() {
        let gib = 1024 * 1024 * 1024;
        let watermark = UVM_KV_DISCARD_FREE_VRAM_WATERMARK_BYTES; // 3.0 GiB
        let emergency = UVM_KV_EMERGENCY_VRAM_FLOOR_BYTES; // 1.5 GiB
        let ttl = UVM_KV_PENDING_DISCARD_TTL; // 5 s
        let t0 = Instant::now();
        let slot_vmax: Vec<usize> = (0..16)
            .map(|s| {
                slot_kv_vram_max_toks(
                    s,
                    262_144,
                    DEFAULT_KV_SLOT0_VRAM_MAX_TOKS_BF16,
                    KvDtype::Bf16,
                )
            })
            .collect();
        // Slot 0 (MRU, tick=30, 512K), Slot 1 (LRU, tick=10, 256K), Slot 2 (mid, tick=20, 256K).
        let mut ticks = vec![0u64; 16];
        ticks[0] = 30;
        ticks[1] = 10;
        ticks[2] = 20;

        let mut pending = 0usize;
        let mut pending_at: Option<Instant> = None;
        let mut last_free: Option<usize> = None;
        let hot_candidates = vec![(0, 524_288), (1, 262_144), (2, 262_144)];

        // Free VRAM = 2.5 GiB (< 3.0 GiB watermark by 0.5 GiB).
        // Slot 1 alone holds ~0.76 GiB aligned discardable bytes, enough to clear the 3.0 GiB
        // watermark — warm Slots 2 and 0 must NOT be shotgun-evicted!
        let chosen = reconcile_and_select_hot_kv_discards(
            t0,
            2 * gib + gib / 2,
            watermark,
            emergency,
            ttl,
            KvDtype::Bf16,
            &[],
            &hot_candidates,
            &slot_vmax,
            &ticks,
            &mut pending,
            &mut pending_at,
            &mut last_free,
        );
        assert_eq!(
            chosen,
            vec![(1, 262_144)],
            "must evict only the oldest LRU hot slot needed to restore watermark"
        );

        // Simulate successful cudaMemDiscardBatchAsync for Slot 1: credit aligned pending bytes.
        let slot1_bytes = slot_gddr7_aligned_discard_bytes(262_144, slot_vmax[1], KvDtype::Bf16);
        pending = pending.saturating_add(slot1_bytes);
        pending_at = Some(t0);
        assert!(
            slot1_bytes > gib / 2
                && slot1_bytes <= slot_gddr7_kv_bytes(262_144, slot_vmax[1], KvDtype::Bf16),
            "aligned discard bytes must be conservative yet exceed 0.5 GiB"
        );

        // 250 ms later: driver lazily kept free_b at 2.5 GiB. Effective free is 2.5 + 0.76 = 3.26 GiB
        // >= 3.0 GiB, so warm Slots 0 and 2 must remain resident (sticky watermark loop fixed!).
        let remaining_hot = vec![(0, 524_288), (2, 262_144)];
        let t_250ms = t0 + std::time::Duration::from_millis(250);
        let chosen_next = reconcile_and_select_hot_kv_discards(
            t_250ms,
            2 * gib + gib / 2,
            watermark,
            emergency,
            ttl,
            KvDtype::Bf16,
            &[],
            &remaining_hot,
            &slot_vmax,
            &ticks,
            &mut pending,
            &mut pending_at,
            &mut last_free,
        );
        assert!(
            chosen_next.is_empty(),
            "lazy UVM discard must not trigger sticky eviction of remaining warm hot slots"
        );

        // After TTL expires without free_b rising, stale pending credit clears and LRU Slot 2 evicts.
        let t_expired = t0 + ttl + std::time::Duration::from_millis(10);
        let chosen_after_ttl = reconcile_and_select_hot_kv_discards(
            t_expired,
            2 * gib + gib / 2,
            watermark,
            emergency,
            ttl,
            KvDtype::Bf16,
            &[],
            &remaining_hot,
            &slot_vmax,
            &ticks,
            &mut pending,
            &mut pending_at,
            &mut last_free,
        );
        assert_eq!(
            chosen_after_ttl,
            vec![(2, 262_144)],
            "expired pending credit must clear so stale estimates never blind eviction"
        );
        assert_eq!(
            pending, 0,
            "expired pending credit must reset to 0"
        );

        // Emergency raw-VRAM floor (< 1.5 GiB) must bypass even fresh pending credit!
        pending = 4 * gib;
        pending_at = Some(t_expired);
        let chosen_emergency = reconcile_and_select_hot_kv_discards(
            t_expired + std::time::Duration::from_millis(100),
            gib, // 1.0 GiB < 1.5 GiB emergency floor
            watermark,
            emergency,
            ttl,
            KvDtype::Bf16,
            &[],
            &remaining_hot,
            &slot_vmax,
            &ticks,
            &mut pending,
            &mut pending_at,
            &mut last_free,
        );
        assert_eq!(
            chosen_emergency,
            vec![(2, 262_144), (0, 524_288)],
            "emergency floor must bypass fresh pending credit and evict LRU-first until watermark"
        );
        assert_eq!(pending, 0, "emergency floor must clear pending credit");

        // Driver reclamation rise reconciles pending credit back to 0 without double-counting.
        pending = slot1_bytes;
        pending_at = Some(t_expired);
        last_free = Some(2 * gib + gib / 2);
        let chosen_after_reclaim = reconcile_and_select_hot_kv_discards(
            t_expired + std::time::Duration::from_millis(200),
            2 * gib + gib / 2 + slot1_bytes,
            watermark,
            emergency,
            ttl,
            KvDtype::Bf16,
            &[],
            &remaining_hot,
            &slot_vmax,
            &ticks,
            &mut pending,
            &mut pending_at,
            &mut last_free,
        );
        assert!(
            chosen_after_reclaim.is_empty(),
            "reclaimed free VRAM above watermark must not evict hot slots"
        );
        assert_eq!(
            pending, 0,
            "driver reclamation rise must reconcile pending_discarded_vram_bytes back to 0"
        );

        // Verify burst slot discard bytes are credited before touching any hot slot.
        let burst = vec![(12, 32_768)]; // 24K * 3200 = ~78.6 MiB
        let burst_bytes = slot_gddr7_aligned_discard_bytes(32_768, slot_vmax[12], KvDtype::Bf16);
        let chosen_with_burst = reconcile_and_select_hot_kv_discards(
            t_expired + std::time::Duration::from_millis(300),
            watermark - burst_bytes / 2,
            watermark,
            emergency,
            ttl,
            KvDtype::Bf16,
            &burst,
            &remaining_hot,
            &slot_vmax,
            &ticks,
            &mut pending,
            &mut pending_at,
            &mut last_free,
        );
        assert!(
            chosen_with_burst.is_empty(),
            "burst slot discard covering the deficit must spare all idle hot slots"
        );

        // Verify Slot-0 512K GDDR7 ceiling + high-water debit below prefault window.
        assert_eq!(
            slot_gddr7_kv_bytes(GPU_PREFAULT_TOKS, slot_vmax[0], KvDtype::Bf16),
            0,
            "prefaulted window must count as 0 discardable tail bytes"
        );
        assert_eq!(
            slot_gddr7_kv_bytes(1_048_576, slot_vmax[0], KvDtype::Bf16),
            (524_288 - GPU_PREFAULT_TOKS) * 3_200,
            "overflow tokens above Slot-0 512K ceiling live in host RAM, not GDDR7"
        );
    }

    #[test]
    fn test_phase2_fp4_kv_dtype_and_tiers() {
        // 1. DS_KV_DTYPE parser contract: default Fp4, explicit fp4/nvfp4/bf16, safe fallback.
        assert_eq!(parse_kv_dtype(None), KvDtype::Fp4, "unset DS_KV_DTYPE must default to Fp4");
        assert_eq!(parse_kv_dtype(Some("")), KvDtype::Fp4, "empty DS_KV_DTYPE must default to Fp4");
        assert_eq!(parse_kv_dtype(Some("fp4")), KvDtype::Fp4, "fp4 must parse to Fp4");
        assert_eq!(
            parse_kv_dtype(Some("NVFP4")),
            KvDtype::Fp4,
            "nvfp4 must parse case-insensitively to Fp4"
        );
        assert_eq!(parse_kv_dtype(Some(" bf16 ")), KvDtype::Bf16, "bf16 must parse to Bf16");
        assert_eq!(
            parse_kv_dtype(Some("BF16")),
            KvDtype::Bf16,
            "BF16 must parse case-insensitively to Bf16"
        );
        assert_eq!(
            parse_kv_dtype(Some("unknown_dtype")),
            KvDtype::Fp4,
            "unrecognized DS_KV_DTYPE must fall back to Fp4"
        );

        // 2. Exact per-position SoA byte sizes and per-raw-token footprint (890 B vs 3,200 B).
        assert_eq!(
            COMP_KV_FP4_BYTES_PER_POS, 256,
            "NVFP4 compress_kv payload must be 256 B/comp_pos"
        );
        assert_eq!(
            COMP_KV_SF_BYTES_PER_POS, 32,
            "NVFP4 compress_kv E4M3 scales must be 32 B/comp_pos"
        );
        assert_eq!(
            INDEX_K_FP4_BYTES_PER_POS, 64,
            "MXFP4 index_k payload must be 64 B/comp_pos"
        );
        assert_eq!(
            INDEX_K_SF_BYTES_PER_POS, 4,
            "MXFP4 index_k UE8M0 scales must be 4 B/comp_pos"
        );
        assert_eq!(
            KvDtype::Fp4.bytes_per_raw_tok(),
            890,
            "FP4 KV footprint must be 890 B/raw_tok (0.869 GiB @ 1M)"
        );
        assert_eq!(
            KvDtype::Bf16.bytes_per_raw_tok(),
            3_200,
            "BF16 KV footprint must be 3,200 B/raw_tok (3.125 GiB @ 1M)"
        );
        assert_eq!(
            1_048_576 * KvDtype::Fp4.bytes_per_raw_tok(),
            933_232_640,
            "1M FP4 stream must be exactly 933,232,640 bytes (0.869 GiB)"
        );

        // 3. FP4 GDDR7 per-slot ceiling tiers.
        let base_1m = DEFAULT_KV_VRAM_MAX_TOKS_FP4;
        let slot0_1m = DEFAULT_KV_SLOT0_VRAM_MAX_TOKS_FP4;
        assert_eq!(base_1m, 1_048_576, "FP4 default base ceiling must be full 1M");
        assert_eq!(slot0_1m, 1_048_576, "FP4 default Slot-0 ceiling must be full 1M");
        for s in 0..4 {
            assert_eq!(
                slot_kv_vram_max_toks(s, base_1m, slot0_1m, KvDtype::Fp4),
                1_048_576,
                "FP4 slots 0..4 must get full 1M GDDR7 ceiling"
            );
        }
        assert_eq!(
            slot_kv_vram_max_toks(0, 262_144, slot0_1m, KvDtype::Fp4),
            1_048_576,
            "FP4 Slot 0 must still default to 1M even when legacy base=262K"
        );
        assert_eq!(
            slot_kv_vram_max_toks(1, 262_144, slot0_1m, KvDtype::Fp4),
            262_144,
            "FP4 slots 1..4 must respect explicit DS_KV_VRAM_MAX_TOKS"
        );
        for s in 4..8 {
            assert_eq!(
                slot_kv_vram_max_toks(s, base_1m, slot0_1m, KvDtype::Fp4),
                524_288,
                "FP4 slots 4..8 must cap at 512K"
            );
        }
        for s in 8..32 {
            assert_eq!(
                slot_kv_vram_max_toks(s, base_1m, slot0_1m, KvDtype::Fp4),
                131_072,
                "FP4 slots 8..32 must cap at 128K"
            );
        }
        assert_eq!(
            slot_kv_vram_max_toks(32, base_1m, slot0_1m, KvDtype::Fp4),
            65_536,
            "FP4 slots 32.. must cap at 64K"
        );
    }

    #[test]
    fn test_phase2_fp4_kv_uvm_discard_accounting() {
        let base_1m = DEFAULT_KV_VRAM_MAX_TOKS_FP4;
        let slot0_1m = DEFAULT_KV_SLOT0_VRAM_MAX_TOKS_FP4;

        // 1. FP4 aligned discard bytes <= exact kv bytes and ~3.6x smaller than BF16.
        assert_eq!(
            slot_gddr7_aligned_discard_bytes(GPU_PREFAULT_TOKS, slot0_1m, KvDtype::Fp4),
            0,
            "prefault window must report 0 aligned discard bytes in FP4"
        );
        let fp4_kv_1m = slot_gddr7_kv_bytes(1_048_576, slot0_1m, KvDtype::Fp4);
        let fp4_aligned_1m = slot_gddr7_aligned_discard_bytes(1_048_576, slot0_1m, KvDtype::Fp4);
        let bf16_aligned_1m = slot_gddr7_aligned_discard_bytes(1_048_576, 1_048_576, KvDtype::Bf16);
        assert!(
            fp4_aligned_1m > 0 && fp4_aligned_1m <= fp4_kv_1m,
            "FP4 aligned discard bytes ({fp4_aligned_1m}) must be positive and <= exact tail ({fp4_kv_1m})"
        );
        // Exact BF16/FP4 ratio is 3200/890 = 3.5955x; aligned ratio at 1M stays in [3.55x, 3.65x].
        let ratio_x100 = (bf16_aligned_1m * 100) / fp4_aligned_1m;
        assert!(
            (355..=365).contains(&ratio_x100),
            "BF16/FP4 aligned discard ratio at 1M must be ~3.60x (got {ratio_x100}/100)"
        );

        // 2. Watermark LRU reconciliation in FP4 mode picks minimum oldest 1M slots (~0.86 GiB each).
        let gib = 1024 * 1024 * 1024;
        let slot_vmax: Vec<usize> = (0..16)
            .map(|s| slot_kv_vram_max_toks(s, base_1m, slot0_1m, KvDtype::Fp4))
            .collect();
        let mut ticks = vec![0u64; 16];
        ticks[0] = 30;
        ticks[1] = 10;
        ticks[2] = 20;
        let mut pending = 0usize;
        let mut pending_at: Option<Instant> = None;
        let mut last_free: Option<usize> = None;
        let chosen = reconcile_and_select_hot_kv_discards(
            Instant::now(),
            2 * gib + gib / 2, // 0.5 GiB below 3.0 GiB watermark -> 1 FP4 1M slot (~0.86 GiB) suffices
            UVM_KV_DISCARD_FREE_VRAM_WATERMARK_BYTES,
            UVM_KV_EMERGENCY_VRAM_FLOOR_BYTES,
            UVM_KV_PENDING_DISCARD_TTL,
            KvDtype::Fp4,
            &[],
            &[(0, 1_048_576), (1, 1_048_576), (2, 1_048_576)],
            &slot_vmax,
            &ticks,
            &mut pending,
            &mut pending_at,
            &mut last_free,
        );
        assert_eq!(
            chosen,
            vec![(1, 1_048_576)],
            "a single 1M FP4 LRU slot (~0.86 GiB) must cover a 0.5 GiB watermark deficit without touching MRU slots"
        );
    }
}

#[cfg(test)]
mod dspark_option1_tests {
    use super::{
        DSPARK_BATCH_MAX_DRAFT_LOGITS, DSPARK_BATCH_MAX_STREAMS, DSPARK_BATCH_MAX_TOKENS,
        dspark_batch_block_size, dspark_batch_k_drafts, dspark_draft_limits,
        dspark_max_draft_streams_for,
    };

    #[test]
    fn test_dspark_batch_block_size_clamping() {
        assert_eq!(dspark_batch_block_size(0), 2, "k=0 must clamp to ks=1 -> block=2");
        assert_eq!(dspark_batch_block_size(1), 2, "k=1 must use block=2");
        assert_eq!(dspark_batch_block_size(2), 3, "k=2 must use block=3");
        assert_eq!(dspark_batch_block_size(3), 4, "k=3 must use block=4");
        assert_eq!(dspark_batch_block_size(4), 5, "k=4 must use block=5");
        assert_eq!(dspark_batch_block_size(5), 5, "k=5 must use block=5");
        assert_eq!(dspark_batch_block_size(9), 5, "k>5 must clamp to block=5");
    }

    #[test]
    fn test_dspark_max_draft_streams_for_sizes() {
        let (b32, s32) = dspark_draft_limits(32);
        assert_eq!(
            (b32, s32),
            (32, 16),
            "max_batch=32 must yield max_draft_b=32, max_draft_streams=16"
        );
        assert_eq!(dspark_max_draft_streams_for(b32, s32, 1), 16, "max_batch=32 k=1 -> 16 streams");
        assert_eq!(dspark_max_draft_streams_for(b32, s32, 2), 10, "max_batch=32 k=2 -> 10 streams");
        assert_eq!(dspark_max_draft_streams_for(b32, s32, 3), 8, "max_batch=32 k=3 -> 8 streams");
        assert_eq!(dspark_max_draft_streams_for(b32, s32, 4), 6, "max_batch=32 k=4 -> 6 streams");
        assert_eq!(dspark_max_draft_streams_for(b32, s32, 5), 6, "max_batch=32 k=5 -> 6 streams");

        let (b16, s16) = dspark_draft_limits(16);
        assert_eq!(
            (b16, s16),
            (16, 8),
            "max_batch=16 must yield max_draft_b=16, max_draft_streams=8"
        );
        assert_eq!(dspark_max_draft_streams_for(b16, s16, 1), 8, "max_batch=16 k=1 -> 8 streams");
        assert_eq!(dspark_max_draft_streams_for(b16, s16, 2), 5, "max_batch=16 k=2 -> 5 streams");
        assert_eq!(dspark_max_draft_streams_for(b16, s16, 3), 4, "max_batch=16 k=3 -> 4 streams");
        assert_eq!(dspark_max_draft_streams_for(b16, s16, 4), 3, "max_batch=16 k=4 -> 3 streams");
        assert_eq!(dspark_max_draft_streams_for(b16, s16, 5), 3, "max_batch=16 k=5 -> 3 streams");

        let (b8, s8) = dspark_draft_limits(8);
        assert_eq!(
            (b8, s8),
            (8, 4),
            "max_batch=8 must yield max_draft_b=8, max_draft_streams=4"
        );
        assert_eq!(dspark_max_draft_streams_for(b8, s8, 1), 4, "max_batch=8 k=1 -> 4 streams");
        assert_eq!(dspark_max_draft_streams_for(b8, s8, 2), 2, "max_batch=8 k=2 -> 2 streams");
        assert_eq!(dspark_max_draft_streams_for(b8, s8, 3), 2, "max_batch=8 k=3 -> 2 streams");
        assert_eq!(dspark_max_draft_streams_for(b8, s8, 4), 1, "max_batch=8 k=4 -> 1 stream");
        assert_eq!(dspark_max_draft_streams_for(b8, s8, 5), 1, "max_batch=8 k=5 -> 1 stream");

        let (b48, s48) = dspark_draft_limits(48);
        assert_eq!(
            (b48, s48),
            (48, 16),
            "max_batch=48 must yield max_draft_b=48, max_draft_streams=16"
        );
        assert_eq!(dspark_max_draft_streams_for(b48, s48, 1), 16, "max_batch=48 k=1 -> 16 streams");
        assert_eq!(dspark_max_draft_streams_for(b48, s48, 2), 16, "max_batch=48 k=2 -> 16 streams");
        assert_eq!(dspark_max_draft_streams_for(b48, s48, 3), 12, "max_batch=48 k=3 -> 12 streams");
        assert_eq!(dspark_max_draft_streams_for(b48, s48, 4), 9, "max_batch=48 k=4 -> 9 streams");
        assert_eq!(dspark_max_draft_streams_for(b48, s48, 5), 9, "max_batch=48 k=5 -> 9 streams");

        let (b64, s64) = dspark_draft_limits(64);
        assert_eq!(
            (b64, s64),
            (64, 16),
            "max_batch=64 must yield max_draft_b=64, max_draft_streams=16 (fused B<=64 path)"
        );
        assert_eq!(dspark_max_draft_streams_for(b64, s64, 1), 16, "max_batch=64 k=1 -> 16 streams");
        assert_eq!(dspark_max_draft_streams_for(b64, s64, 2), 16, "max_batch=64 k=2 -> 16 streams");
        assert_eq!(dspark_max_draft_streams_for(b64, s64, 3), 16, "max_batch=64 k=3 -> 16 streams");
        assert_eq!(dspark_max_draft_streams_for(b64, s64, 4), 12, "max_batch=64 k=4 -> 12 streams");
        assert_eq!(dspark_max_draft_streams_for(b64, s64, 5), 12, "max_batch=64 k=5 -> 12 streams");
        let (b1, s1) = dspark_draft_limits(1);
        assert_eq!(
            (b1, s1),
            (5, 1),
            "tiny max_batch=1 must still allocate 5-row DSpark buffers with max_draft_streams=1"
        );
    }

    #[test]
    fn test_dspark_option1_single_chunk_all_schedules() {
        for max_batch in [16usize, 32, 48, 64] {
            let (max_draft_b, max_draft_streams) = dspark_draft_limits(max_batch);
            let upper = if max_batch >= 32 {
                DSPARK_BATCH_MAX_STREAMS
            } else {
                6
            };
            for nb in 2..=upper {
                let ks = dspark_batch_k_drafts(nb, max_batch)
                    .expect("supported concurrency must return Some(k_drafts)");
                let block = dspark_batch_block_size(ks);
                let max_s = dspark_max_draft_streams_for(max_draft_b, max_draft_streams, ks);
                let n_chunks = nb.div_ceil(max_s);
                assert_eq!(
                    n_chunks, 1,
                    "max_batch={max_batch} nb={nb} ks={ks} must launch in 1 chunk (max_s={max_s})"
                );
                assert!(
                    nb * (ks + 1) <= max_batch,
                    "verify rows overflow: nb={nb} ks={ks} max_batch={max_batch}"
                );
                assert!(
                    nb * block <= max_draft_b
                        && nb * block <= DSPARK_BATCH_MAX_TOKENS
                        && nb * block <= max_batch,
                    "draft rows overflow: nb={nb} block={block} max_draft_b={max_draft_b} max_batch={max_batch}"
                );
                assert!(
                    nb * ks <= DSPARK_BATCH_MAX_DRAFT_LOGITS
                        && 64 + nb * ks <= 128
                        && 128 + nb * ks <= 192,
                    "draft logits/meta overflow: nb={nb} ks={ks}"
                );
            }
        }
    }
}

mod decode;
mod dspark;
pub mod engram_gpu;
mod layers;
mod prefill;
mod prefix_cache;
pub mod tp4;
#[cfg(test)]
mod tests;
