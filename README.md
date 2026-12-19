# DeepSeek-V4.1-Flash-1214 SM120 Engine

Lossless native **Rust + CUDA (`sm_120a`)** inference engine for [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) on **4× NVIDIA RTX PRO 6000 Blackwell (384 GiB GDDR7, PCIe Gen5, no NVLink)** — ported and optimized from [`tobi/dgx-station-autoresearch`](https://github.com/tobi/dgx-station-autoresearch) (originally single-GPU GB300 `sm_103a`).

## Highlights

- **100% lossless & deterministic**: Native MXFP4 experts, FP8 attention, BF16/FP32 KV, exact FP32 prefill AllReduce, bit-exact GPU Engram (`0/65,536` mismatches), `839/839` greedy repeatability, and **`10/10` needles exact at ~1M (`996,248`) tokens**.
- **Beats Vanilla vLLM LIL on EVERY concurrent serving suite (`EXP #12`)**: **`22×` faster cold boot** (`57s` vs `20m54s`), **`1.84×–1.96×` `C=1` decode**, **`+63.6%` `c1_6k`** (`5.8×` lower p95 TTFT), **`+32.7%` `C=4`**, **`+28.4%` `C=8`** (`916.0 tok/s`), **`+22.7%` `c8_6k`** (`3.8×` lower TTFT), **`+4.8%` `c16_6k`** (`860.8 tok/s`, `203 ms` TTFT), **`+43.8%` `c8_64k`** (`638.0 tok/s`), **`+52.3%` `c8_128k`** (`610.3 tok/s`), **`+40.1%` `c4_256k`** (`368.3 tok/s`), and **`+14.5%` `4K` needle** — all while staying 100% lossless (BF16/FP32 KV vs vLLM's FP8 KV).
- **`C=16` specialist + `pi-autoresearch` (`EXP #12`)**: Decouples `--max-num-seqs 16` from `32`-token DSpark verify scratch (`runner_max_batch = 32`), funds a **`36 GiB` GDDR7 Hot-Engram cache** (`146.4M` rows) with zero-fault `pread` cold misses and ring-rotated 128-bit WT P2P writes, lifts the fused router+Sinkhorn megakernel & 1-pass Tensor Core sliding-window attention to `B<=32`, TP=4-shards DSpark MTP layers (`C=16` batched DSpark, `+302 MiB/GPU` VRAM saved), packs concurrent short-suffix prefills into a single 40-layer pass, and uses self-donor zero-copy + GDDR7 D2D prefix restore.
- **Production-ready stack**: OpenAI `/v1/chat/completions` & `/v1/responses`, native GPU-0 vision (`DS_GPU_ORDER=1,2,0,3`), UVM `3.0 GiB` watermark hardening (`0 B` swap growth, `~16–19 GiB` host RAM), Prometheus `/metrics`, and a **`~5.2 GB`** CUDA 13.4 Docker image with zero Python/vLLM.

![Step-by-Step Lossless SM120 Optimization Ladder](assets/progression_ladder.svg)

![Large-Scale Concurrency and Long-Context Gains](assets/scale_gains.svg)

*Full experiment history, autoresearch ledger ([autoresearch.md](autoresearch.md), [autoresearch.jsonl](autoresearch.jsonl)), A/B discards, and raw JSON receipts live in [docs/OPTIMIZATION_BACKLOG.md](docs/OPTIMIZATION_BACKLOG.md) and [results/](results/).*

## Key Insights

- **Where `ds-sm120` (`EXP #12`) dominates**: Cold boot (`57s`), **every interactive & concurrent decode suite from `C=1` to `C=16` and `6K` to `256K`** (`+4.8%` to `+63.6%` faster throughput, `3.8×–5.8×` lower TTFT), `4×` longer lossless context (`1M` BF16/FP32 KV vs `262K` FP8 KV), bit-exact greedy determinism, and `>53%` lower host RAM with `0 B` swap growth.
- **Where Vanilla vLLM LIL still leads**: Cold `64K–256K` prefill (`12.1–12.3K` vs `8.6–9.3K tok/s`), because Vanilla vLLM uses lossy FP8 KV + BF16 prefill AllReduce + lower-precision prefill whereas `ds-sm120` preserves exact BF16/FP32 KV and exact FP32 prefill AllReduce (`~4.3 ms/layer` PCIe Gen5 FP32 FFN AllReduce at 4K).
- **What unlocked `EXP #12` (`+21.2%` composite `geo_speed_score`, `+40%–73%` concurrent scale over `EXP #11`)**:
  1. **Packed multi-sequence short-suffix prefill + self-donor / live-slot GDDR7 D2D prefix restore**: Eliminated serial PCIe H2D prefix reloads (`52.5 ms → 1.98 ms` at 64K) and serial per-request suffix ramp-up (`16 × 74` toks packed into one 40-layer pass), slashing `c16_6k` TTFT `6.9×` (`1,408 → 203 ms`) and `c8_64k`/`c8_128k` TTFT `5.4×–5.5×`.
  2. **`B=32` 1-pass Tensor Core sliding-window attention + lifted `B<=32` router/Sinkhorn megakernel**: Removed the `B>16` fallback cliff and routed `B=32` decode onto 1-pass TC `launch_mla_fused_dispatch` instead of scalar `causal_window`.
  3. **TP=4 sharded DSpark MTP layers + zero-FP64 `uint64` sampling + fused `real_allgather_graphs`**: Enabled profitable `C=16` batched DSpark (`draft_ms` `1.24 → 0.95 ms`), saved `+302 MiB/GPU` VRAM, and removed 1:64 FP64 SMEM atomics on `sm_120a`.
  4. **Zero-incast 128-bit WT P2P GPU Engram + cross-chunk overlap + zero-fault `pread` + high-priority `engram_stream`**: Cut overlapped prefill chunks `1..7` Engram wait from `120 → 0.01 ms`, bypassed Linux `mmap_lock`/PTE contention across 32 threads on cold decode misses (`5–12×` faster cold reads, eliminating `9.3 ms` spikes).

---

## Benchmarks (`4× RTX PRO 6000 Blackwell sm_120a`, 125 GiB DDR5, PCIe Gen5 NVMe)

### 1. Core Progression (`bench_parity.py`)

| Metric | Vanilla vLLM LIL (`release-10152026`) | Initial Port (`56b3560`) | `EXP #11` (`C=16`, 36G) | **`EXP #12` (Autoresearch)** | `EXP #12` vs vLLM |
|---|---:|---:|---:|---:|---:|
| **Cold Boot Time** | `1,254s` (`20m54s`) | `~60s` | `57s` | **`57s`** | **22× faster** |
| **Greedy Determinism** | `FAIL` (`98/807` chars) | `PASS` (`790/790`) | `PASS` (`839/839`) | **`PASS` (`839/839`)** | **Bit-exact** |
| **Max Context / KV Precision** | `262K` (`FP8 KV`) | `1M` (`BF16/FP32`) | `1M` (`BF16/FP32`) | **`1M` (`BF16/FP32`)** | **4× ctx, lossless** |
| **Host RAM (cgroup / swap)** | `40.5 GiB` / `2.2 GiB` | — | `~16–19 GiB` / `0 B` | **`~16–19 GiB` / `0 B`** | **-53% RAM, 0 swap** |
| **`C=1` decode (`python` cold / warm)** | `159.9` / `171.0 tok/s` | `187` / `205 tok/s` | `305.2` / `314.4 tok/s` | **`312.7`** / **`315.0 tok/s`** | **1.96× / 1.84×** |
| **`C=1` `long_code` (`512` tok)** | — | — | `279.6 tok/s` | **`291.8 tok/s`** | **+4.4% vs #11** |
| **`C=4` aggregate decode** | `476.1 tok/s` (`119.0`/str) | `68.6 tok/s` (`17.2`/str) | `539.3 tok/s` (`134.8`/str) | **`631.9 tok/s`** (`158.0`/str) | **+32.7%** (`+17.2%` vs #11) |
| **`C=8` aggregate decode** | `713.6 tok/s` (`89.2`/str) | `180.9 tok/s` (`22.6`/str) | `716.1 tok/s` (`89.5`/str) | **`916.0 tok/s`** (`114.5`/str) | **+28.4%** (`+27.9%` vs #11) |
| **`4K` needle (`in=4433`)** | `0.579s` (`7,655 tok/s`) | `7.01s` (`632 tok/s`) | `0.526s` (`8,431 tok/s`) | **`0.506s`** (`8,764 tok/s`) | **+14.5%** (`13.9×` vs Base) |
| **4-GPU PCIe Gen5 AllReduce BW** | *(B12X PCIe AR)* | `4.78 GB/s/GPU` | `44.32 GB/s/GPU` | **`44.32 GB/s/GPU`** | **`9.27×` vs Base** |

### 2. Concurrency (`C=1..16`) & Long-Context (`64K–1M`) Scale (`bench_scale.py`, `T=0.6`)

| Suite | Vanilla vLLM LIL* | `EXP #11` (`C=16`, 36G) | **`EXP #12` (Autoresearch)** | `EXP #12` vs #11 | **`EXP #12` vs vLLM** |
|---|---:|---:|---:|---:|---:|
| `c1_6k` (`C=1` @ 6K) | `152.1 tok/s` (`p95 260ms`) | `244.1 tok/s` (`p95 56.9ms`) | **`248.8 tok/s` (`p95 44.8ms`)** | `+1.9%` (**`-21%` TTFT**) | **+63.6% / 5.8× TTFT** |
| `c8_6k` (`C=8` @ 6K) | `534.6 tok/s` (`p50 611ms`) | `530.6 tok/s` (`p50 475ms`) | **`655.9 tok/s` (`p50 159.5ms`)** | **+23.6%** (**`-66%` TTFT**) | **+22.7% / 3.8× TTFT** |
| `c16_6k` (`C=16` @ 6K) | `821.7 tok/s` (`67.7`/str) | `613.6 tok/s` (`p50 1408ms`) | **`860.8 tok/s` (`p50 202.8ms`)** | **+40.3%** (**`6.9×` TTFT**) | **+4.8%** *(was -25.3%!)* |
| `CTX64K` cold prefill | **`12,222 tok/s`** (`5.24s`) | `9,223.8 tok/s` (`6.95s`) | **`9,318.5 tok/s`** (`6.87s`) | `+1.0%` | `-23.8%` |
| `c8_64k` (`C=8` @ 64K) | `443.6 tok/s` (`82.2`/str) | `438.4 tok/s` (`p50 1211ms`) | **`638.0 tok/s` (`94.2`/str, `p50 222ms`)** | **+45.5%** (**`5.5×` TTFT**) | **+43.8% (`+14.6%`/str)** |
| `CTX128K` cold prefill | **`12,301 tok/s`** (`10.49s`) | `8,998.3 tok/s` (`14.34s`) | **`8,726.8 tok/s`** (`14.79s`) | `-3.0%` *(NVMe var)* | `-29.1%` |
| `c8_128k` (`C=8` @ 128K) | `400.7 tok/s` (`81.2`/str) | `353.2 tok/s` (`p50 2181ms`) | **`610.3 tok/s` (`89.9`/str, `p50 402ms`)** | **+72.8%** (**`5.4×` TTFT**) | **+52.3% (`+10.7%`/str)** |
| `CTX256K` cold prefill | **`12,062 tok/s`** (`21.22s`) | `8,584.8 tok/s` (`29.81s`) | **`8,581.3 tok/s`** (`29.82s`) | `0.0%` | `-28.9%` |
| `c4_256k` (`C=4` @ 256K) | `262.8 tok/s` (`128.5`/str) | `251.1 tok/s` (`p50 1878ms`) | **`368.3 tok/s` (`116.0`/str, `p50 458ms`)** | **+46.7%** (**`4.1×` TTFT**) | **+40.1%** |
| **`1M` 10-Needle (`996K`)** | *Unsupported (`262K` max)* | `10/10` exact | **`10/10` exact** (`warm TTFT -33%..-38%`) | **`1.11s` / `1.03s` TTFT** | **4× max context** |

*\*Vanilla vLLM baseline (`results/scale_vllm_lil_baseline.json`, `results/parity_vllm_lil_baseline.txt`): unpatched `ghcr.io/local-inference-lab/vllm:release-10152026` (B12X kernels, adaptive DSpark K7 at `C≤32`, FP8 KV, `io_uring` disk Engram, `max-model-len 262144`, `max-num-seqs 32`, OS page cache dropped pre-run). Upstream `vllm/vllm-openai` cannot boot this checkpoint on SM120 yet (`#62238`, `#58910`).*

*Live `EXP #12` receipts (`results/scale_exp12_autoresearch.json`, `results/parity_exp12_autoresearch.txt`, `results/scale_1m_exp12_autoresearch.json`): `36.00 GiB` GDDR7 Engram (`9 GiB/GPU`, `146.4M` rows), `127,390`-block KV pool, `6,185 MiB` free VRAM min post-`c8_64k` (`+202 MiB/GPU` vs `EXP #11` via TP=4 DSpark MTP sharding), `2,967 MiB` free VRAM post-`c4_256k`, and `0 B` swap growth.*

---

## Quick Start

### 1. Build & Test (CUDA 13.x, Rust nightly per `rust-toolchain.toml`, `sm_120a`)

```bash
mkdir -p models
ln -s /path/to/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/<rev> \
      models/deepseek-4.1-flash-1214

cargo build --release --bin ds

# CUDA, Engram, Weights, and Engine unit tests
cargo test --release -p ds-weights
cargo test --release -p ds-cuda -- --test-threads=1
cargo test --release -p ds-engram
cargo test --release -p ds-engine --lib scheduler::tests
cargo test --release -p ds-engine --lib engram_gpu
```

### 2. Serve on 4× RTX PRO 6000 (`EXP #12` `C=16` Recipe)

```bash
MALLOC_MMAP_THRESHOLD_=131072 MALLOC_ARENA_MAX=4 \
DS_GPU_ORDER=1,2,0,3 DS_ENGRAM_BACKEND=mmap DS_ENGRAM_GPU_CACHE_GIB_PER_GPU=9 \
DS_PREFIX_CACHE_MAX_MIB=16384 DS_KV_VRAM_MAX_TOKS=262144 \
  ./target/release/ds serve --host 0.0.0.0 --port 8000 --max-num-seqs 16
```

Or run the self-contained CUDA 13.4 Docker image ([deploy/Dockerfile](deploy/Dockerfile)):

```bash
docker build -f deploy/Dockerfile -t ds-sm120:latest .
docker run --rm --gpus all --ipc=host --security-opt seccomp=unconfined \
  -v /path/to/huggingface:/mnt/nvme2/huggingface:ro \
  -v /path/to/cache:/root/.cache/vllm \
  -p 127.0.0.1:8000:8000 \
  -e DS_GPU_ORDER=1,2,0,3 \
  -e DS_ENGRAM_GPU_CACHE_GIB_PER_GPU=9 \
  -e DS_PREFIX_CACHE_MAX_MIB=16384 \
  -e DS_KV_VRAM_MAX_TOKS=262144 \
  ds-sm120:latest --host 0.0.0.0 --port 8000 --max-num-seqs 16
```

### 3. Verify Parity, Scale, and 1M Determinism

```bash
python3 scripts/bench_parity.py
python3 scripts/bench_scale.py --url http://127.0.0.1:8000 --suites gates,c1_6k,c8_6k,c16_6k,c8_64k,c8_128k,c4_256k
python3 scripts/bench_1m_determinism.py --url http://127.0.0.1:8000 --segments 2070
```

---

## Architecture & Key Optimizations (All Lossless)

| Component | Design & `EXP #12` Specs |
|---|---|
| **TP=4 + EP=4 VRAM Experts** | All 40 layers, `384/384` routed MXFP4 experts, and TP=4-sharded DSpark-5 draft weights stay 100% in 4× 96 GiB GDDR7 (`7.6–9.0 GiB` free idle; `6.2 GiB` post-`c8_64k`; `3.0 GiB` post-`c4_256k`). |
| **Ring-Bijection P2P AllReduce** (`ds_p2p.cu`) | Synchronized 3-step ring eliminates PCIe Gen5 3-to-1 incast (`4.78 → 44.32 GB/s/GPU`, `9.27×`), with `P2P_SLOT_BYTES=42 MiB` (1-chunk 4K / 2-chunk 8K FP32 FFN AR), wrap-safe 32-bit epoch barriers, and zero-atomic fused EP partials up to `B <= 32`. |
| **Native `sm_120a` MoE & `B<=32` Megakernel** (`ds_quant_gemm.cu`, `ds_megakernel.cu`, `ds_attention.cu`) | Hardware block-scaled `m16n8k32` MXFP8×MXFP4 prefill MoE (`cp_async_ca_4` scales, bank-free `PRMT` unpack, coalesced 32B W13 epilogue, `red.v2.f32` W2, persistent grid, 0 spills), zero-atomic `bf_stream` decode MoE with 2× W2 prefetch, lifted `B<=32` fused router+Sinkhorn megakernel (`MEGA_HC_SPLITS=10`), and `B=32` 1-pass Tensor Core sliding-window MLA dispatch. |
| **TP=4 Batched DSpark-5 & Zero-FP64 Sampling** (`dspark.rs`, `ds_norm_rope.cu`, `decode.rs`) | TP=4-sharded MTP attention & shared FFN (`+302 MiB/GPU` VRAM saved, `draft_ms` `0.95 ms`), `C=16` batched DSpark (`k=5` at `nb=2..5`, `k=4` at `6`, `k=3` at `7..8`, `k=1` at `9..16`), step-major `nb*ks` LM head compaction, zero-FP64 `2^44` fixed-point `uint64` top-p/rejection sampling, and graphed `real_allgather_graphs`. |
| **36 GiB Sharded GDDR7 Hot-Engram + Zero-Fault `pread`** (`ds_engram_gpu.cu`, `engram_gpu.rs`, `ds-weights`) | `9 GiB/GPU × 4` column-sharded 4-way CLOCK cache (`146.4M` rows) with pure-integer bit-exact `FP8 E4M3FN + UE8M0 → BF16` (`0/65,536` mismatches), ring-rotated 128-bit `st.global.wt.v4.u32` P2P broadcast, overlapped TP=4 cross-chunk prefill (`120 → 0.01 ms`), high-priority `engram_stream`, and `POSIX_FADV_WILLNEED` + zero-fault `pread` bypassing Linux `mmap_lock` contention on cold NVMe misses. |
| **Packed Suffix Prefill & Self-Donor D2D Prefix Cache** (`prefill.rs`, `prefix_cache.rs`, `scheduler.rs`) | Packs concurrent final short suffixes (`1..=128` toks) into one batched 40-layer pass, reuses live GDDR7 `compress_kv`/`index_k` in-place via self-donor `skip_comp_mask` (`52.5 → 1.98 ms` at 64K) and peer GDDR7 D2D broadcast, plus `3.0 GiB` watermark-gated `cudaMemDiscardBatchAsync` and `1.87M+`-tok KV pool. |
| **OOM & Uncapped-`max_tokens` Hardening** (`scheduler.rs`, `ds-weights`) | Caps upfront decode KV reservation to `8K` tokens with peer-safe dynamic growth, reclaims host `WindowBlock`s on retirement without wiping live GDDR7 KV tags, and enforces `M_MMAP_THRESHOLD=128 KiB` + `malloc_trim(0)` (`0 B` swap growth). |
| **GPU-0 Vision & Multimodal Cache** (`vision.rs`, `prefix_cache.rs`) | Native DeepSeek-V4.1 bidirectional ViT + 3×3 Aligner (`~1.36 GiB`) on coolest physical GPU (`DS_GPU_ORDER=1,2,0,3`), strictly causal LLM image attention, MoE `bias_vl`, Engram image masking, and `2,048`-entry pageable content-hashed cache (`VmLck=0`). |

---

## Credits & Upstream

- Forked and ported from Tobi Lütke's [`tobi/dgx-station-autoresearch`](https://github.com/tobi/dgx-station-autoresearch) (`ds-*` Rust + CUDA engine, TLA+ protocol specs, DSpark-5 speculative decoding, Monoio `io_uring` server, and native DeepSeek-V4.1 frontend/vision).
- Benchmark suite structure modeled after [`ixobert/qwen4-35b-a3b-fp8-sm120-rtx-pro-6000`](https://github.com/ixobert/qwen4-35b-a3b-fp8-sm120-rtx-pro-6000).
- Iterative optimization campaign modeled after [`davebcn87/pi-autoresearch`](https://github.com/davebcn87/pi-autoresearch).
