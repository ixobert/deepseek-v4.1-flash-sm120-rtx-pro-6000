# `ds-sm120` Autoresearch Session (`pi-autoresearch` Methodology)

## Objective
Improve end-to-end serving speed (single-stream decode latency/TPS, concurrent `C=4/8/16` throughput and TTFT, and long-context `4K–256K` prefill throughput) of **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** hosted on `sfuture` (`vllm-slot-1`, `ds-sm120:latest`), **without any loss in accuracy, numerical precision, determinism, or context capacity**.

## Hard Accuracy & Losslessness Contract (Backpressure Gates)
Every experiment is **automatically DISCARDED** if ANY of the following fails:
1. **Zero lossy quantization**: Preserve native MXFP4 routed experts, FP8 block-32 dense/Engram weights, BF16/FP32 norms/router/HC/embeddings/head, BF16/FP32 MLA KV cache, and **exact FP32 prefill FFN AllReduce** (`DS_PREFILL_FFN_AR_BF16` remains OFF).
2. **Zero distribution distortion**: DSpark speculative decoding must remain strictly exact (greedy argmax exact; stochastic rejection sampling mathematically distribution-preserving).
3. **Bit-exact greedy determinism**: `bench_parity.py` `python == python_repeat` must be **100% identical** (`common_prefix == len`).
4. **Quality & retrieval gates**:
   - `factual` == `"Canberra"`, `math` == `"432"`
   - `bench_scale.py` gates: `greedy_factual=True`, `python_exec=True`, `prefix_cache=True`
   - `NEEDLE 4K` == `"ALPHA-7391-OMEGA"` (`pass=True`)
   - `NEEDLE CTX64K` == `"749281"` (`pass=True`)
   - Full verification before finalization: `NEEDLE CTX128K` (`385194`), `NEEDLE CTX256K` (`916427`), **`1M` 10-needle determinism (`996K`, 10/10 exact)**, and unit tests (`ds-cuda`, `ds-engram`, `ds-engine`).
5. **Memory & stability invariants**: `1M` max context preserved, `--max-num-seqs 16`, `9 GiB/GPU` GDDR7 Engram (`36 GiB` total), `0 B` swap growth, comfortable free VRAM headroom across all 4 GPUs.

## Hardware & Production Contract (`sfuture`)
- **GPUs**: 4× NVIDIA RTX PRO 6000 Blackwell Workstation Edition (`sm_120a`, 188 SMs, 100 KB SMEM/SM, 1:64 FP64, 96 GiB GDDR7 each = 384 GiB total, PCIe Gen5, no NVLink, `DS_GPU_ORDER=1,2,0,3`).
- **Host**: Threadripper PRO 9955WX (16C/32T, AVX-512BW), 125 GiB DDR5, `/mnt/nvme2` Samsung 9100 PRO 2TB PCIe Gen5 NVMe.
- **Production deployment**: `setup-machine-vllm-slot-1-1` (`ds-sm120:latest`, backup tag `ds-sm120:backup-pre-autoresearch`), `--max-num-seqs 16`, `DS_ENGRAM_GPU_CACHE_GIB_PER_GPU=9`, `DS_KV_VRAM_MAX_TOKS=262144`, `DS_PREFIX_CACHE_MAX_MIB=16384`.

## Files in Scope
- CUDA kernels: `crates/ds-cuda/csrc/{ds_p2p.cu,ds_megakernel.cu,ds_attention.cu,ds_norm_rope.cu,ds_quant_gemm.cu,ds_moe.cu,ds_engram_gpu.cu,ds_cublaslt.cu,ds_kernels.h}` + `crates/ds-cuda/{src/lib.rs,build.rs}`
- Rust engine: `crates/ds-engine/src/{scheduler.rs,lane.rs,model/mod.rs,model/layers.rs,model/decode.rs,model/prefill.rs,model/dspark.rs,model/prefix_cache.rs,model/engram_gpu.rs,model/tp4.rs}`
- Engram loader: `crates/ds-engram/src/{lib.rs,uring_store.rs}`

## Benchmark Contract (`./autoresearch.sh`)
Fast loop suite (`gates,c1_6k,c8_6k,c16_6k,c8_64k` + full `bench_parity.py`):
- **Primary composite metric**: `geo_speed_score` (higher is better) = geometric mean of normalized ratios vs baseline across 7 orthogonal throughput pillars:
  1. `c1_greedy_tps` (`bench_parity.py` `python_repeat`, `T=0`)
  2. `c1_6k_tps` (`bench_scale.py` `c1_6k`, `T=0.6`)
  3. `c8_greedy_tps` (`bench_parity.py` `C=8`, `T=0`)
  4. `c8_6k_tps` (`bench_scale.py` `c8_6k`, `T=0.6`)
  5. `c16_6k_tps` (`bench_scale.py` `c16_6k`, `T=0.6`)
  6. `prefill_64k_tps` (`bench_scale.py` `CTX64K` cold prefill)
  7. `c8_64k_tps` (`bench_scale.py` `c8_64k`, `T=0.6`)
- **Tracked latency & secondary metrics**: `c4_greedy_tps`, `prefill_4k_tps`, `c8_6k_ttft_p50_ms`, `c16_6k_ttft_p50_ms`, `c16_6k_ttft_p95_ms`, `c1_6k_ttft_p50_ms`, `c8_64k_stream_tps`, `free_vram_min_mib`, `swap_used_mib`.
- **Keep rule**: Keep (`git commit` on `autoresearch/sm120-perf`) only when all accuracy gates pass, `geo_speed_score` improves (or a major latency/throughput pillar jumps dramatically with zero material regressions elsewhere), and no memory/stability invariant regresses. Otherwise discard (`git checkout -- .`) and log why in `autoresearch.jsonl` + this file.

## Profiling Baseline
*(To be filled right after `exp00_baseline` + `nsys` / `DS_PROFILE_STEP=1` capture.)*

## Experiment Ledger
| Exp | Commit | Verdict | `geo_score` | `C=1` (T=0) | `c1_6k` | `C=4` | `C=8` (T=0) | `c8_6k` (TTFT) | `c16_6k` (TTFT) | `4K pf` | `64K pf` | `c8_64k` | Summary & Learning |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
