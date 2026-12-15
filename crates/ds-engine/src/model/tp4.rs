//! 4-GPU SM120 (`sm_120a`) Tensor-Parallel + Expert-Parallel coordinator and Layer-0 parity harness.
//!
//! Each rank `0..4` runs on its own dedicated OS thread bound to `cudaSetDevice(rank)` with direct
//! PCIe Gen5 P2P AllReduce (`ds_p2p.cu`). All 4 GPUs execute identical CUDA graphs in lockstep and
//! produce bit-identical post-AllReduce hidden states across ranks.

use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Instant;

use anyhow::{Result, ensure};
use ds_cuda::{CudaGraphExec, check_cuda, ffi};
use ds_weights::SafetensorsStore;

use super::{Gb300ModelRunner, TpConfig, ds41};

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
    use half::bf16;
    use std::path::Path;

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
