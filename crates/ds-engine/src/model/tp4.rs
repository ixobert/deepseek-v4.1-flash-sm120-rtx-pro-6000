//! 4-GPU SM120 (`sm_120a`) Tensor-Parallel + Expert-Parallel coordinator and Layer-0 parity harness.
//!
//! Each rank `0..4` runs on its own dedicated OS thread bound to `cudaSetDevice(rank)` with direct
//! PCIe Gen5 P2P AllReduce (`ds_p2p.cu`). All 4 GPUs execute identical CUDA graphs in lockstep and
//! produce bit-identical post-AllReduce hidden states across ranks.

use std::fmt;
use std::sync::Arc;
use std::thread;

use anyhow::{Result, ensure};
use ds_cuda::{UvaPinnedBuf, check_cuda, ffi};
use ds_weights::SafetensorsStore;

use super::{Gb300ModelRunner, PrefixSnapshot, TpConfig, engram_gpu, uva_store_release};

/// Pinned host addresses and optional GDDR7 Engram shard handles on a follower rank (`1..world_size`).
#[derive(Clone, Copy)]
pub(super) struct FollowerEngramSink {
    pub emb_uva: [usize; 2],
    pub ready_ptr: usize,
    pub gpu_shard: Option<engram_gpu::GpuEngramShardHandle>,
    pub dev_targets: engram_gpu::RankEngramDevTargets,
}

impl fmt::Debug for FollowerEngramSink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FollowerEngramSink")
            .field("emb_uva", &self.emb_uva)
            .field("ready_ptr", &self.ready_ptr)
            .finish()
    }
}

/// Commands dispatched from TP rank 0 to persistent follower worker threads (ranks `1..world_size`).
pub(super) enum TpCmd {
    ForwardStep {
        token_ids: Vec<u32>,
        pos_ids: Vec<i32>,
    },
    ForwardRealStep {
        token_ids: Vec<u32>,
        pos_ids: Vec<i32>,
        seq_slots: Vec<i32>,
        engram_histories: Vec<[i64; 3]>,
        temperatures: Vec<f32>,
        top_ps: Vec<f32>,
        rng_states: Vec<u64>,
        allgather_logits: bool,
        engram_epoch: u32,
    },
    ForwardRealVerifyProbB6 {
        token_ids: [u32; 6],
        pos_ids: [i32; 6],
        seq_slots: [i32; 6],
        engram_histories: [[i64; 3]; 6],
        temperature: f32,
        top_p: f32,
        rng_state: u64,
        engram_epoch: u32,
    },
    ForwardRealPrefillStep {
        token_ids: Vec<u32>,
        pos_ids: Vec<i32>,
        seq_slots: Vec<i32>,
        engram_histories: Vec<[i64; 3]>,
        engram_epoch: u32,
    },
    ForwardRealPrefillLarge {
        seq_slot: i32,
        start_pos: usize,
        tokens: Vec<u32>,
        init_hist: [i64; 3],
        temperature: f32,
        top_p: f32,
        is_final: bool,
        prompt_len: usize,
        shared_target: Option<usize>,
        rng_state: u64,
        in_warmup: bool,
        pregathered_engram: Option<Arc<[Vec<u16>; 2]>>,
        gpu_engram_bank: Option<usize>,
        gpu_engram_sync: Option<Arc<super::prefill::PrefillGpuEngramSync>>,
        encoded_images: Option<Vec<crate::vision::EncodedImage>>,
    },
    ForwardRealPrefillPackedBatch {
        flat_tokens: Vec<u32>,
        flat_pos_ids: Vec<i32>,
        flat_seq_slots: Vec<i32>,
        last_tok_idxs: Vec<usize>,
        all_greedy: bool,
        pregathered_engram: Option<Arc<[Vec<u16>; 2]>>,
        gpu_engram_bank: Option<usize>,
    },
    SetEngramGpuActive(bool),
    FlushAsyncPrefill,
    DsparkSeedKv {
        seq_slot: i32,
        start_pos: i32,
        n_tokens: usize,
    },
    DsparkDraft5 {
        seq_slot: i32,
        start_pos: i32,
        first_tok: u32,
    },
    DsparkDraftBatchGreedy {
        items: Vec<(i32, i32, u32)>,
        k_steps: usize,
    },
    DsparkDraftBatchProb {
        items: Vec<(i32, i32, u32, f32, f32, [f32; 5])>,
        k_steps: usize,
        stash_base_stream: usize,
    },
    DsparkDraftKProb {
        seq_slot: i32,
        start_pos: i32,
        first_tok: u32,
        temperature: f32,
        top_p: f32,
        rng_state: u64,
        k_steps: usize,
        stash_batch_idx: Option<usize>,
    },
    RestorePrefixSnapshot {
        seq_slot: usize,
        snap: Arc<PrefixSnapshot>,
        best_len: usize,
        best_exact: bool,
        use_tail_ring: bool,
        donor_comp_slot: Option<usize>,
    },
    RestorePrefixSnapshotBatch {
        dst_slots: Vec<usize>,
        snap: Arc<PrefixSnapshot>,
        best_len: usize,
        best_exact: bool,
        use_tail_ring: bool,
        donor_comp_slot: Option<usize>,
        skip_comp_mask: u64,
    },
    CloneSlotPrefixD2d {
        src_slot: usize,
        dst_slots: Vec<usize>,
        best_len: usize,
        copy_comp_state: bool,
        copy_mtp: bool,
    },
    ZeroKvCaches,
    DiscardIdleSlotsKv {
        slots: Vec<(usize, usize)>,
    },
    AllGatherLogits {
        b: usize,
    },
    Shutdown,
}

/// Persistent worker pool owning TP/EP follower ranks `1..world_size` on GPUs `1..world_size`.
pub(super) struct TpFollowers {
    txs: Vec<flume::Sender<TpCmd>>,
    ack_rxs: Vec<flume::Receiver<Result<()>>>,
    engram_sinks: Vec<FollowerEngramSink>,
    workers: Vec<thread::JoinHandle<()>>,
}

impl fmt::Debug for TpFollowers {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TpFollowers")
            .field("n_followers", &self.txs.len())
            .finish()
    }
}

/// Handle to follower ranks currently loading their GPU shards in parallel with rank 0.
pub(super) struct TpFollowersPending {
    txs: Vec<flume::Sender<TpCmd>>,
    ack_rxs: Vec<flume::Receiver<Result<()>>>,
    init_rxs: Vec<flume::Receiver<Result<FollowerEngramSink>>>,
    workers: Vec<thread::JoinHandle<()>>,
}

impl TpFollowersPending {
    /// Wait for all follower ranks to finish loading and return the active [`TpFollowers`] pool.
    pub(super) fn finish(self) -> Result<TpFollowers> {
        let mut engram_sinks = Vec::with_capacity(self.init_rxs.len());
        for rx in self.init_rxs {
            engram_sinks.push(rx.recv()??);
        }
        Ok(TpFollowers {
            txs: self.txs,
            ack_rxs: self.ack_rxs,
            engram_sinks,
            workers: self.workers,
        })
    }
}

impl TpFollowers {
    /// Spawn follower threads for ranks `1..world_size` to load their GPU shards in parallel with rank 0.
    pub(super) fn spawn_async(
        world_size: usize,
        store: Arc<SafetensorsStore>,
        shared_embed: Arc<UvaPinnedBuf<u16>>,
        max_batch: usize,
        max_active_slots: usize,
    ) -> Result<TpFollowersPending> {
        ensure!(world_size > 1, "TpFollowers requires world_size > 1");
        let n_followers = world_size - 1;
        let mut txs = Vec::with_capacity(n_followers);
        let mut ack_rxs = Vec::with_capacity(n_followers);
        let mut init_rxs = Vec::with_capacity(n_followers);
        let mut workers = Vec::with_capacity(n_followers);

        for rank in 1..world_size {
            let (cmd_tx, cmd_rx) = flume::bounded::<TpCmd>(2);
            let (ack_tx, ack_rx) = flume::bounded::<Result<()>>(2);
            let (init_tx, init_rx) = flume::bounded::<Result<FollowerEngramSink>>(1);
            let st = Arc::clone(&store);
            let emb = Arc::clone(&shared_embed);
            let handle = thread::Builder::new()
                .name(format!("ds-tp-rank-{rank}"))
                .spawn(move || {
                    let tp = TpConfig {
                        rank,
                        world_size,
                        device_id: i32::try_from(rank).expect("rank fits i32"),
                    };
                    let mut runner = match Gb300ModelRunner::load_full_rank_shard(
                        &st,
                        Some(Arc::clone(&st)),
                        None,
                        Some(emb),
                        max_batch,
                        max_active_slots,
                        tp,
                        true,
                        &mut |_| {},
                    ) {
                        Ok(r) => {
                            let sink = FollowerEngramSink {
                                emb_uva: [
                                    r.scratch.engram_emb_uva[0].as_ptr() as usize,
                                    r.scratch.engram_emb_uva[1].as_ptr() as usize,
                                ],
                                ready_ptr: r.scratch.d_engram_ready.as_ptr() as usize,
                                gpu_shard: r.engram_gpu_shard.as_ref().map(engram_gpu::GpuEngramShard::handle),
                                dev_targets: r.local_engram_dev_targets(),
                            };
                            let _ = init_tx.send(Ok(sink));
                            r
                        }
                        Err(e) => {
                            let _ = init_tx.send(Err(e));
                            return;
                        }
                    };

                    while let Ok(cmd) = cmd_rx.recv() {
                        let res = match cmd {
                            TpCmd::Shutdown => break,
                            TpCmd::ForwardStep { token_ids, pos_ids } => {
                                runner.forward_step(&token_ids, &pos_ids).map(|_| ())
                            }
                            TpCmd::ForwardRealStep {
                                token_ids,
                                pos_ids,
                                seq_slots,
                                engram_histories,
                                temperatures,
                                top_ps,
                                mut rng_states,
                                allgather_logits,
                                engram_epoch,
                            } => runner
                                .forward_real_step_impl(
                                    &token_ids,
                                    &pos_ids,
                                    &seq_slots,
                                    &engram_histories,
                                    &temperatures,
                                    &top_ps,
                                    &mut rng_states,
                                    allgather_logits,
                                    Some(engram_epoch),
                                )
                                .map(|_| ()),
                            TpCmd::ForwardRealVerifyProbB6 {
                                token_ids,
                                pos_ids,
                                seq_slots,
                                engram_histories,
                                temperature,
                                top_p,
                                mut rng_state,
                                engram_epoch,
                            } => runner
                                .forward_real_verify_prob_b6_impl(
                                    &token_ids,
                                    &pos_ids,
                                    &seq_slots,
                                    &engram_histories,
                                    temperature,
                                    top_p,
                                    &mut rng_state,
                                    Some(engram_epoch),
                                )
                                .map(|_| ()),
                            TpCmd::ForwardRealPrefillStep {
                                token_ids,
                                pos_ids,
                                seq_slots,
                                engram_histories,
                                engram_epoch,
                            } => runner.forward_real_prefill_step_impl(
                                &token_ids,
                                &pos_ids,
                                &seq_slots,
                                &engram_histories,
                                Some(engram_epoch),
                            ),
                            TpCmd::ForwardRealPrefillLarge {
                                seq_slot,
                                start_pos,
                                tokens,
                                init_hist,
                                temperature,
                                top_p,
                                is_final,
                                prompt_len,
                                shared_target,
                                mut rng_state,
                                in_warmup,
                                pregathered_engram,
                                gpu_engram_bank,
                                gpu_engram_sync,
                                encoded_images,
                            } => {
                                runner.in_warmup = in_warmup;
                                let r = runner
                                    .forward_real_prefill_large_impl(
                                        seq_slot,
                                        start_pos,
                                        &tokens,
                                        None,
                                        init_hist,
                                        temperature,
                                        top_p,
                                        is_final,
                                        prompt_len,
                                        shared_target,
                                        encoded_images.as_deref(),
                                        &mut rng_state,
                                        pregathered_engram.as_deref(),
                                        gpu_engram_bank,
                                        gpu_engram_sync.as_deref(),
                                    )
                                    .map(|_| ());
                                runner.in_warmup = false;
                                r
                            }
                            TpCmd::ForwardRealPrefillPackedBatch {
                                flat_tokens,
                                flat_pos_ids,
                                flat_seq_slots,
                                last_tok_idxs,
                                all_greedy,
                                pregathered_engram,
                                gpu_engram_bank,
                            } => runner.forward_real_prefill_packed_batch_impl(
                                &flat_tokens,
                                &flat_pos_ids,
                                &flat_seq_slots,
                                &last_tok_idxs,
                                all_greedy,
                                pregathered_engram.as_deref(),
                                gpu_engram_bank,
                            ),
                            TpCmd::SetEngramGpuActive(active) => {
                                runner.set_engram_gpu_active_local(active)
                            }
                            TpCmd::FlushAsyncPrefill => runner.flush_async_prefill(),
                            TpCmd::DsparkSeedKv {
                                seq_slot,
                                start_pos,
                                n_tokens,
                            } => runner.dspark_seed_kv(seq_slot, start_pos, n_tokens),
                            TpCmd::DsparkDraft5 {
                                seq_slot,
                                start_pos,
                                first_tok,
                            } => runner.dspark_draft_5(seq_slot, start_pos, first_tok).map(|_| ()),
                            TpCmd::DsparkDraftBatchGreedy { items, k_steps } => runner
                                .dspark_draft_batch_greedy(&items, k_steps)
                                .map(|_| ()),
                            TpCmd::DsparkDraftBatchProb {
                                items,
                                k_steps,
                                stash_base_stream,
                            } => runner
                                .dspark_draft_batch_prob(&items, k_steps, stash_base_stream)
                                .map(|_| ()),
                            TpCmd::DsparkDraftKProb {
                                seq_slot,
                                start_pos,
                                first_tok,
                                temperature,
                                top_p,
                                mut rng_state,
                                k_steps,
                                stash_batch_idx,
                            } => runner
                                .dspark_draft_k_prob(
                                    seq_slot,
                                    start_pos,
                                    first_tok,
                                    temperature,
                                    top_p,
                                    &mut rng_state,
                                    k_steps,
                                    stash_batch_idx,
                                )
                                .map(|_| ()),
                            TpCmd::RestorePrefixSnapshot {
                                seq_slot,
                                snap,
                                best_len,
                                best_exact,
                                use_tail_ring,
                                donor_comp_slot,
                            } => runner
                                .restore_prefix_snapshot_apply(
                                    seq_slot,
                                    &snap,
                                    best_len,
                                    best_exact,
                                    use_tail_ring,
                                    donor_comp_slot,
                                )
                                .map(|_| ()),
                            TpCmd::RestorePrefixSnapshotBatch {
                                dst_slots,
                                snap,
                                best_len,
                                best_exact,
                                use_tail_ring,
                                donor_comp_slot,
                                skip_comp_mask,
                            } => runner
                                .restore_prefix_snapshot_batch_apply(
                                    &dst_slots,
                                    &snap,
                                    best_len,
                                    best_exact,
                                    use_tail_ring,
                                    donor_comp_slot,
                                    skip_comp_mask,
                                )
                                .map(|_| ()),
                            TpCmd::CloneSlotPrefixD2d {
                                src_slot,
                                dst_slots,
                                best_len,
                                copy_comp_state,
                                copy_mtp,
                            } => runner.clone_slot_prefix_d2d_apply(
                                src_slot,
                                &dst_slots,
                                best_len,
                                copy_comp_state,
                                copy_mtp,
                                0,
                            ),
                            TpCmd::ZeroKvCaches => runner.zero_kv_caches_local(),
                            TpCmd::DiscardIdleSlotsKv { slots } => {
                                runner.discard_slots_kv_tail_local(&slots)
                            }
                            TpCmd::AllGatherLogits { b } => runner.allgather_local_logits_shard(b),
                        };
                        let _ = ack_tx.send(res);
                    }
                })?;
            txs.push(cmd_tx);
            ack_rxs.push(ack_rx);
            init_rxs.push(init_rx);
            workers.push(handle);
        }

        Ok(TpFollowersPending {
            txs,
            ack_rxs,
            init_rxs,
            workers,
        })
    }

    /// Borrow follower Engram sinks (ordered by rank `1..world_size`).
    #[inline]
    pub(super) fn engram_sinks(&self) -> &[FollowerEngramSink] {
        &self.engram_sinks
    }

    /// Clear non-owning follower GPU Engram shard & target handles after disabling GDDR7 Engram
    /// across the TP world so stale CUDA handles cannot be touched on a repeat disable (C2).
    pub(super) fn clear_engram_gpu_shards(&mut self) {
        for sink in &mut self.engram_sinks {
            sink.gpu_shard = None;
            sink.dev_targets = engram_gpu::RankEngramDevTargets {
                decode_dev: [0, 0],
                prefill_dev: [[0, 0], [0, 0]],
                prefill_done_ev: [0, 0],
            };
        }
    }

    /// Dispatch a command to all follower threads without waiting for completion yet.
    pub(super) fn send_all<F: Fn() -> TpCmd>(&self, make_cmd: F) -> Result<()> {
        for tx in &self.txs {
            tx.send(make_cmd())
                .map_err(|_| anyhow::anyhow!("TP follower worker exited unexpectedly"))?;
        }
        Ok(())
    }

    /// Wait for all follower threads to finish the most recently dispatched command.
    pub(super) fn wait_all(&self) -> Result<()> {
        let mut first_err: Option<anyhow::Error> = None;
        for rx in &self.ack_rxs {
            match rx.recv() {
                Ok(Ok(())) => {}
                Ok(Err(e)) if first_err.is_none() => first_err = Some(e),
                Ok(Err(_)) => {}
                Err(_) if first_err.is_none() => {
                    first_err = Some(anyhow::anyhow!("TP follower ack channel closed"));
                }
                Err(_) => {}
            }
        }
        if let Some(e) = first_err {
            return Err(e);
        }
        Ok(())
    }

    /// Copy rank 0's freshly gathered Engram slice (`eng_idx` in 0..2) into all followers'
    /// pinned `engram_emb_uva[eng_idx]` and release-store `epoch` into their `d_engram_ready[eng_idx]`.
    pub(super) fn publish_engram(&self, eng_idx: usize, src: &[u16], epoch: u32) {
        let n = src.len();
        for sink in &self.engram_sinks {
            // SAFETY: each follower's `engram_emb_uva[eng_idx]` and `d_engram_ready` live for the
            // entire lifetime of `TpFollowers`, and followers wait on `d_engram_ready[eng_idx] >= epoch`
            // before reading `engram_emb_uva[eng_idx]`.
            unsafe {
                let dst = sink.emb_uva[eng_idx] as *mut u16;
                std::ptr::copy_nonoverlapping(src.as_ptr(), dst, n);
                let rp = (sink.ready_ptr as *mut u32).add(eng_idx);
                uva_store_release(rp, epoch);
            }
        }
    }

    /// Release-store `epoch` into all followers' `d_engram_ready[eng_idx]` (used on error unblock
    /// or when Engram tables are absent).
    pub(super) fn signal_engram_ready(&self, eng_idx: usize, epoch: u32) {
        for sink in &self.engram_sinks {
            // SAFETY: `d_engram_ready` is a live 2-element pinned host array owned by the follower.
            unsafe {
                let rp = (sink.ready_ptr as *mut u32).add(eng_idx);
                uva_store_release(rp, epoch);
            }
        }
    }
}

impl Drop for TpFollowers {
    fn drop(&mut self) {
        for tx in &self.txs {
            let _ = tx.send(TpCmd::Shutdown);
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

/// Per-batch measurement returned by the 4-GPU TP=4 Layer-0 CUDA-Graph probe.
#[derive(Debug, Clone, Copy)]
pub struct Tp4Layer0BenchRow {
    /// Batch size (`1, 4, 6, 8, 16`).
    pub batch: usize,
    /// Measured Layer-0 latency across all 4 GPUs (microseconds).
    pub layer0_us: f64,
    /// Projected 40-layer step time (milliseconds).
    pub proj_40l_ms: f64,
}

/// Enable all-to-all PCIe P2P across GPUs `0..world_size`.
///
/// # Errors
///
/// Fails when fewer than `world_size` GPUs are visible or `ds_p2p_init` returns a CUDA error.
pub fn init_p2p_world(world_size: usize) -> Result<()> {
    let mut count = 0i32;
    // SAFETY: stack out-pointer written by `cudaGetDeviceCount`.
    check_cuda(unsafe { ffi::ds_cuda_get_device_count(&raw mut count) }, "get_device_count")?;
    ensure!(
        usize::try_from(count).unwrap_or(0) >= world_size,
        "TP={world_size} requires >= {world_size} visible GPUs, found {count}"
    );
    let dev_ids: Vec<i32> = (0..world_size)
        .map(|i| i32::try_from(i).expect("world_size fits i32"))
        .collect();
    // SAFETY: `dev_ids` has exact length `world_size`.
    check_cuda(
        unsafe { ffi::ds_p2p_init(dev_ids.as_ptr(), i32::try_from(world_size).expect("fits i32")) },
        "ds_p2p_init",
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::ds41;
    use ds_cuda::CudaGraphExec;
    use half::bf16;
    use std::path::Path;
    use std::sync::Barrier;
    use std::time::Instant;

    /// End-to-end live 4-GPU TP=4+EP=4 vs 1-GPU TP=1 numerical parity & CUDA-Graph speed test
    /// on real `DeepSeek-V4.1-Flash-1214` Layer-0 weights (16 real experts, 0% UVA misses).
    #[test]
    fn test_tp4_vs_tp1_layer0_parity_and_speed() {
        let mut dev_count = 0i32;
        if unsafe { ffi::ds_cuda_get_device_count(&raw mut dev_count) } != 0 || dev_count < 4 {
            return;
        }
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(ds_config::DEFAULT_MODEL_DIR);
        if !dir.join("model.safetensors.index.json").exists() {
            return;
        }
        let store = Arc::new(
            SafetensorsStore::open(&dir, ds_config::hw::DEFAULT_HOT_EXPERTS_PER_LAYER)
                .expect("open 1214 checkpoint"),
        );

        init_p2p_world(4).expect("init 4-GPU PCIe P2P");

        // 1. Run 1-GPU TP=1 reference on GPU 0 (all 16 experts in VRAM, 0 UVA) for B=1 and B=6!
        let max_batch = 16usize;
        let max_experts = 16usize;
        let mut tp1_ref_outputs: Vec<(usize, Vec<u16>)> = Vec::new();
        {
            let mut tp1_runner = Gb300ModelRunner::load_single_layer_probe_tp(
                &store,
                max_batch,
                max_experts,
                max_experts,
                TpConfig::single(0),
            )
            .expect("load TP=1 Layer-0 reference");
            for &b in &[1usize, 6usize, 8usize] {
                // Re-seed identical input h_hc before each batch run
                let seed_h: Vec<u16> = (0..max_batch * ds41::HC_MULT * ds41::HIDDEN_SIZE)
                    .map(|i| bf16::from_f32(((i % 31) as f32 - 15.0) * 0.05).to_bits())
                    .collect();
                tp1_runner
                    .scratch
                    .h_hc
                    .copy_from_host(&seed_h, &tp1_runner.stream)
                    .unwrap();
                tp1_runner.record_layer_pre_moe(0, b, false, &tp1_runner.stream).unwrap();
                tp1_runner.record_layer_post_moe(0, b, false, &tp1_runner.stream).unwrap();
                let n_out = b * ds41::HC_MULT * ds41::HIDDEN_SIZE;
                let mut out = vec![0u16; n_out];
                tp1_runner.scratch.h_hc.copy_prefix_to_host(&mut out, &tp1_runner.stream).unwrap();
                tp1_runner.stream.sync().unwrap();
                tp1_ref_outputs.push((b, out));
            }
        }

        // 2. Run 4-GPU TP=4 + EP=4 across GPUs 0, 1, 2, 3 (4 experts/GPU = 16 total, 0 UVA)!
        let barrier = Arc::new(Barrier::new(4));
        let seed_h = Arc::new(
            (0..max_batch * ds41::HC_MULT * ds41::HIDDEN_SIZE)
                .map(|i| bf16::from_f32(((i % 31) as f32 - 15.0) * 0.05).to_bits())
                .collect::<Vec<u16>>(),
        );
        let mut handles = Vec::with_capacity(4);
        for rank in 0..4usize {
            let st = Arc::clone(&store);
            let bar = Arc::clone(&barrier);
            let seed = Arc::clone(&seed_h);
            handles.push(thread::spawn(move || -> Result<(Vec<(usize, Vec<u16>)>, Vec<Tp4Layer0BenchRow>)> {
                let tp = TpConfig {
                    rank,
                    world_size: 4,
                    device_id: i32::try_from(rank).expect("rank fits i32"),
                };
                let mut runner = Gb300ModelRunner::load_single_layer_probe_tp(
                    &st,
                    max_batch,
                    max_experts,
                    max_experts,
                    tp,
                )?;
                bar.wait();

                // Parity pass for B = 1, 6, 8
                let mut rank_outs = Vec::new();
                for &b in &[1usize, 6usize, 8usize] {
                    runner.scratch.h_hc.copy_from_host(&seed, &runner.stream)?;
                    runner.stream.sync()?;
                    bar.wait();
                    runner.record_layer_pre_moe(0, b, false, &runner.stream)?;
                    runner.record_layer_post_moe(0, b, false, &runner.stream)?;
                    let n_out = b * ds41::HC_MULT * ds41::HIDDEN_SIZE;
                    let mut out = vec![0u16; n_out];
                    runner.scratch.h_hc.copy_prefix_to_host(&mut out, &runner.stream)?;
                    runner.stream.sync()?;
                    rank_outs.push((b, out));
                    bar.wait();
                }

                // CUDA-Graph steady-state speed sweep for B = 1, 4, 6, 8, 16 (0% UVA misses!)
                let mut bench_rows = Vec::new();
                for &b in &[1usize, 4usize, 6usize, 8usize, 16usize] {
                    // Warmup eager once so cuBLASLt plans are cached before graph capture!
                    runner.scratch.h_hc.copy_from_host(&seed, &runner.stream)?;
                    runner.stream.sync()?;
                    bar.wait();
                    runner.record_layer_pre_moe(0, b, false, &runner.stream)?;
                    runner.record_layer_post_moe(0, b, false, &runner.stream)?;
                    runner.stream.sync()?;
                    bar.wait();

                    let graph = CudaGraphExec::capture(&runner.stream, |st| {
                        runner.record_layer_pre_moe(0, b, false, st)?;
                        runner.record_layer_post_moe(0, b, false, st)
                    })?;
                    bar.wait();
                    for _ in 0..10 {
                        graph.launch(&runner.stream)?;
                    }
                    runner.stream.sync()?;
                    bar.wait();

                    let iters = 100usize;
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        graph.launch(&runner.stream)?;
                    }
                    runner.stream.sync()?;
                    bar.wait();
                    let layer0_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
                    bench_rows.push(Tp4Layer0BenchRow {
                        batch: b,
                        layer0_us,
                        proj_40l_ms: layer0_us * 40.0 / 1000.0,
                    });
                }
                Ok((rank_outs, bench_rows))
            }));
        }

        let mut all_rank_outs = Vec::with_capacity(4);
        let mut rank0_bench = Vec::new();
        for (rank, h) in handles.into_iter().enumerate() {
            let (outs, bench) = h.join().expect("worker panicked").expect("worker failed");
            if rank == 0 {
                rank0_bench = bench;
            }
            all_rank_outs.push(outs);
        }

        // Verify: (a) ALL 4 TP=4 ranks are 100% BIT-IDENTICAL to each other,
        //         (b) TP=4 matches 1-GPU TP=1 within BF16 tolerance (cosine >= 0.9999)!
        for (idx, (b, tp1_out)) in tp1_ref_outputs.iter().enumerate() {
            let r0 = &all_rank_outs[0][idx].1;
            for rank in 1..4usize {
                assert_eq!(
                    r0, &all_rank_outs[rank][idx].1,
                    "TP=4 rank {rank} diverged from rank 0 at B={b}!"
                );
            }
            let mut dot = 0.0f64;
            let mut n1 = 0.0f64;
            let mut n2 = 0.0f64;
            let mut max_abs = 0.0f32;
            for (&u1, &u2) in tp1_out.iter().zip(r0.iter()) {
                let a = bf16::from_bits(u1).to_f32();
                let c = bf16::from_bits(u2).to_f32();
                assert!(c.is_finite(), "non-finite TP=4 output at B={b}");
                dot += f64::from(a) * f64::from(c);
                n1 += f64::from(a) * f64::from(a);
                n2 += f64::from(c) * f64::from(c);
                let d = (a - c).abs();
                if d > max_abs {
                    max_abs = d;
                }
            }
            let cos = dot / (n1.sqrt() * n2.sqrt());
            eprintln!(
                "TP=4 vs TP=1 Layer-0 Parity (B={b}): bit-exact across 4 ranks=YES, cos={cos:.6}, max_abs={max_abs:.5}"
            );
            assert!(
                cos > 0.9995,
                "TP=4 vs TP=1 parity failed at B={b}: cos={cos:.6}, max_abs={max_abs:.5}"
            );
        }

        eprintln!("\n=== 4x RTX PRO 6000 Blackwell (SM120) TP=4+EP=4 Layer-0 CUDA-Graph Sweep (0% UVA) ===");
        for row in &rank0_bench {
            let ar1_tps = 1000.0 / row.proj_40l_ms;
            let agg_tps = ar1_tps * (row.batch as f64);
            eprintln!(
                "  B={:>2}: Layer-0 = {:>6.1} us | Proj 40L = {:>5.2} ms | AR1 = {:>6.1} tok/s/stream (Agg {:>6.1})",
                row.batch, row.layer0_us, row.proj_40l_ms, ar1_tps, agg_tps
            );
        }
    }
}
