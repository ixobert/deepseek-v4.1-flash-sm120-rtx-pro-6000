# DeepSeek-V4.1-Flash-1214 SM120 Engine

Lossless native **Rust + CUDA (`sm_120a`)** inference engine for [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) on **4× NVIDIA RTX PRO 6000 Blackwell (384 GiB GDDR7, PCIe Gen5, no NVLink)** — ported and optimized from [`tobi/dgx-station-autoresearch`](https://github.com/tobi/dgx-station-autoresearch) (originally single-GPU GB300 `sm_103a`).

## Highlights

- **100% lossless & deterministic**: Native MXFP4 experts, FP8 attention, BF16/FP32 KV, exact FP32 prefill AllReduce, bit-exact GPU Engram (`0/65,536` mismatches), `839/839` greedy repeatability, and **`10/10` needles exact at ~1M (`996,248`) tokens**.
- **Faster interactive serving than Vanilla vLLM**: **`22×` faster cold boot** (`57s` vs `20m54s`), **`1.84×–1.91×` `C=1` decode**, **`+60.5%` `c1_6k`** (`4.6×` lower TTFT), plus wins on `C=4` (`+13.3%`), `C=8` (`716.1 tok/s`), `4K` needle (`+10.1%`), and `c8_64k` per-stream (`82.5 tok/s`).
- **`C=16` specialist architecture (`EXP #11`)**: Decouples `--max-num-seqs 16` from `32`-token DSpark verify scratch (`runner_max_batch = 32`), funding a **`36 GiB` GDDR7 Hot-Engram cache** (`146.4M` rows, `95.8%` hit rate) and a **`1.87M`-token** KV pool.
- **Production-ready stack**: OpenAI `/v1/chat/completions` & `/v1/responses`, native GPU-0 vision (`DS_GPU_ORDER=1,2,0,3`), UVM `3.0 GiB` watermark hardening (`0 B` swap, `~16–19 GiB` host RAM), Prometheus `/metrics`, and a **`~5.2 GB`** CUDA 13.4 Docker image with zero Python/vLLM.

![Step-by-Step Lossless SM120 Optimization Ladder](assets/progression_ladder.svg)

![Large-Scale Concurrency and Long-Context Gains](assets/scale_gains.svg)

*Full experiment history, A/B discards (`io_uring O_DIRECT` vs `mmap`), and raw JSON receipts live in [docs/OPTIMIZATION_BACKLOG.md](docs/OPTIMIZATION_BACKLOG.md) and [results/](results/).*

## Key Insights

- **Where `ds-sm120` dominates**: Cold boot (`57s`), `C=1..8` latency/throughput, `4×` longer lossless context (`1M` BF16/FP32 KV vs `262K` FP8 KV), bit-exact greedy determinism, and `>53%` lower host RAM with `0 B` swap.
- **Where Vanilla vLLM LIL still leads**: Cold `64K–256K` prefill (`12.1–12.3K` vs `8.6–9.2K tok/s`) via overlapped chunked disk prefetch, and `C=16` aggregate (`821.7` vs `613.6 tok/s`) via lossy FP8 KV + adaptive K7 drafting above `C=10` (both tracked as lossless next steps in the backlog).
- **Why `C=16` + `36 GiB` Engram is the sweet spot**: Trimming active KV slots to `16` while retaining `32`-token verify scratch keeps full `B=2..10` batched DSpark and `B=11..16` fused megakernel decode, boosts `256K` cold prefill **`+20.0%`** and cuts `c8_6k` TTFT **`-20%`** vs `EXP #10`, and preserves **`3.42 GiB`** free VRAM on Rank 0 under `c4_256k`.

---

## Benchmarks (`4× RTX PRO 6000 Blackwell sm_120a`, 125 GiB DDR5, PCIe Gen5 NVMe)

### 1. Core Progression (`bench_parity.py`)

| Metric | Vanilla vLLM LIL (`release-10152026`) | Initial Port (`56b3560`) | **`EXP #11` (`C=16`, 36G Engram)** | `EXP #11` vs vLLM |
|---|---:|---:|---:|---:|
| **Cold Boot Time** | `1,254s` (`20m54s`) | `~60s` | **`57s`** | **22× faster** |
| **Greedy Determinism** | `FAIL` (`98/807` chars) | `PASS` (`790/790`) | **`PASS` (`839/839`)** | **Bit-exact** |
| **Max Context / KV Precision** | `262K` (`FP8 KV`) | `1M` (`BF16/FP32`) | **`1M` (`BF16/FP32`)** | **4× ctx, lossless** |
| **Host RAM (cgroup / swap)** | `40.5 GiB` / `2.2 GiB` | — | **`~16–19 GiB` / `0 B`** | **-53% RAM, 0 swap** |
| **`C=1` decode (`python` cold / warm)** | `159.9` / `171.0 tok/s` | `187` / `205 tok/s` | **`305.2`** / **`314.4 tok/s`** | **1.84×–1.91×** |
| **`C=4` aggregate decode** | `476.1 tok/s` (`119.0`/str) | `68.6 tok/s` (`17.2`/str) | **`539.3 tok/s`** (`134.8`/str) | **+13.3%** |
| **`C=8` aggregate decode** | `713.6 tok/s` (`89.2`/str) | `180.9 tok/s` (`22.6`/str) | **`716.1 tok/s`** (`89.5`/str) | **+0.4%** |
| **`4K` needle (`in=4433`)** | `0.579s` (`7,655 tok/s`) | `7.01s` (`632 tok/s`) | **`0.526s`** (`8,431 tok/s`) | **+10.1%** (`13.3×` vs Base) |
| **4-GPU PCIe Gen5 AllReduce BW** | *(B12X PCIe AR)* | `4.78 GB/s/GPU` | **`44.32 GB/s/GPU`** | **`9.27×` vs Base** |

### 2. Concurrency (`C=1..16`) & Long-Context (`64K–1M`) Scale (`bench_scale.py`, `T=0.6`)

| Suite | Vanilla vLLM LIL* | `EXP #10` (`C=32`, 32G) | **`EXP #11` (`C=16`, 36G)** | `EXP #11` vs vLLM |
|---|---:|---:|---:|---:|
| `c1_6k` (`C=1` @ 6K) | `152.1 tok/s` (`p95 260ms`) | `235.4 tok/s` (`p95 61.2ms`) | **`244.1 tok/s` (`p95 56.9ms`)** | **+60.5% / 4.6× TTFT** |
| `c8_6k` (`C=8` @ 6K) | **`534.6 tok/s`** (`p50 611ms`) | `512.4 tok/s` (`p50 592ms`) | **`530.6 tok/s`** (**`p50 475ms`**) | `-0.7%` (**`-22%` p50 TTFT**) |
| `c16_6k` (`C=16` @ 6K) | **`821.7 tok/s`** (`67.7`/str) | `620.0 tok/s` (`51.1`/str) | **`613.6 tok/s`** (`52.6`/str) | `-25.3%` (`+2.9%`/str vs #10) |
| `CTX64K` cold prefill | **`12,222 tok/s`** (`5.24s`) | `9,145.5 tok/s` (`7.00s`) | **`9,223.8 tok/s`** (`6.95s`) | `-24.5%` |
| `c8_64k` (`C=8` @ 64K) | `443.6 tok/s` (`82.2`/str) | `427.7 tok/s` (`78.5`/str) | **`438.4 tok/s`** (**`82.5`/str**) | **`+0.4%`/str** (`-1.2%` agg) |
| `CTX128K` cold prefill | **`12,301 tok/s`** (`10.49s`) | `9,013.7 tok/s` (`14.32s`) | **`8,998.3 tok/s`** (`14.34s`) | `-26.8%` |
| `c8_128k` (`C=8` @ 128K) | **`400.7 tok/s`** (`81.2`/str) | `357.8 tok/s` (`75.7`/str) | **`353.2 tok/s`** (`77.3`/str) | `-11.9%` (`+2.1%`/str vs #10) |
| `CTX256K` cold prefill | **`12,062 tok/s`** (`21.22s`) | `7,154.3 tok/s` (`35.77s`) | **`8,584.8 tok/s`** (`29.81s`) | `-28.8%` (**`+20.0%` vs #10**) |
| `c4_256k` (`C=4` @ 256K) | `262.8 tok/s` (`128.5`/str) | **`266.4 tok/s`** (`118.2`/str) | `251.1 tok/s` (`121.9`/str) | `-4.5%` (`+3.1%`/str vs #10) |
| **`1M` 10-Needle (`996K`)** | *Unsupported (`262K` max)* | **`10/10` exact** | **`10/10` exact** | **4× max context** |

*\*Vanilla vLLM baseline (`results/scale_vllm_lil_baseline.json`, `results/parity_vllm_lil_baseline.txt`): unpatched `ghcr.io/local-inference-lab/vllm:release-10152026` (B12X kernels, adaptive DSpark K7 at `C≤32`, FP8 KV, `io_uring` disk Engram, `max-model-len 262144`, `max-num-seqs 32`, OS page cache dropped pre-run). Upstream `vllm/vllm-openai` cannot boot this checkpoint on SM120 yet (`#62238`, `#58910`).*

*Live `EXP #11` telemetry (`results/scale_exp11_c16.json`, `results/parity_exp11_c16.txt`): `36.00 GiB` GDDR7 Engram (`9 GiB/GPU`, `146.4M` rows, `95.81%` hit rate, `0` bypasses), `1,870,464`-token KV pool (`116,904` blocks), free VRAM `7.18 GiB` (Rank 0 w/ ViT) / `8.55 GiB` (Ranks 1–3) idle, and `3.42 GiB` / `4.78 GiB` post-`c4_256k`.*

---

## Quick Start

### 1. Build & Test (CUDA 13.x, Rust nightly per `rust-toolchain.toml`, `sm_120a`)

```bash
mkdir -p models
ln -s /path/to/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/<rev> \
      models/deepseek-4.1-flash-1214

cargo build --release --bin ds

# CUDA, Engram, and Engine unit tests
cargo test --release -p ds-cuda -- --test-threads=1
cargo test --release -p ds-engram
cargo test --release -p ds-engine --lib scheduler::tests
cargo test --release -p ds-engine --lib engram_gpu
```

### 2. Serve on 4× RTX PRO 6000 (`EXP #11` `C=16` Recipe)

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

| Component | Design & `EXP #11` Specs |
|---|---|
| **TP=4 + EP=4 VRAM Experts** | All 40 layers, `384/384` routed MXFP4 experts, and DSpark-5 draft weights stay 100% in 4× 96 GiB GDDR7 (`7.18–8.55 GiB` free idle; `3.42 GiB` Rank-0 / `4.78 GiB` Ranks 1–3 free post-`c4_256k`). |
| **Ring-Bijection P2P AllReduce** (`ds_p2p.cu`) | Synchronized 3-step ring eliminates PCIe Gen5 3-to-1 incast (`4.78 → 44.32 GB/s/GPU`, `9.27×`), with wrap-safe 32-bit epoch barriers and zero-atomic fused EP partials up to `B <= 32`. |
| **Native `sm_120a` MoE** (`ds_quant_gemm.cu`) | Hardware block-scaled `m16n8k32` MXFP8×MXFP4 prefill MoE (`1.59 ms/layer` at 4K) + zero-atomic `bf_stream` direct-partials decode MoE across all `B <= 32` verify/decode shapes. |
| **Batched DSpark-5 & Decoupled Verify** (`dspark.rs`, `prefill.rs`) | Vocab-sharded `lm_head` + 1-CTA P2P argmax (`~6 µs`); `--max-num-seqs 16` decoupled from `32`-tok verify scratch keeps full `B=2..10` greedy/stochastic DSpark (`k=5,4,3,2`), `B=11..16` fused megakernel decode, and `aux_stream` overlapped KV seeding. |
| **36 GiB Sharded GDDR7 Hot-Engram** (`ds_engram_gpu.cu`, `engram_gpu.rs`) | `9 GiB/GPU × 4` column-sharded 4-way CLOCK cache (`146.4M` rows, `95.8%` hit rate, `0` bypasses) with pure-integer bit-exact `FP8 E4M3FN + UE8M0 → BF16` (`0/65,536` mismatches), direct P2P writes, and `>=4` parallel cold-miss reads. |
| **Watermark-Gated 1M KV & Prefix Cache** (`model/mod.rs`, `prefix_cache.rs`) | `1.87M`-tok KV pool (`116,904` blocks), min-index `BTreeSet` slots (`0..12` = 262K, overflow = 64K), CUDA 13.4 `cudaMemDiscardBatchAsync` gated by a `3.0 GiB` free-GDDR7 watermark (250 ms throttle), and pinned-bounce PCIe Gen5 DMA prefix cache. |
| **OOM & Uncapped-`max_tokens` Hardening** (`scheduler.rs`, `ds-weights`) | Caps upfront decode KV reservation to `8K` tokens with peer-safe dynamic growth, reclaims `slot_win_blocks` on retirement, and enforces `M_MMAP_THRESHOLD=128 KiB` + `malloc_trim(0)` (`0 B` swap). |
| **GPU-0 Vision & Multimodal Cache** (`vision.rs`, `prefix_cache.rs`) | Native DeepSeek-V4.1 bidirectional ViT + 3×3 Aligner (`~1.36 GiB`) on coolest physical GPU (`DS_GPU_ORDER=1,2,0,3`), strictly causal LLM image attention, MoE `bias_vl`, Engram image masking, and `2,048`-entry pageable content-hashed cache (`VmLck=0`). |

---

## Credits & Upstream

- Forked and ported from Tobi Lütke's [`tobi/dgx-station-autoresearch`](https://github.com/tobi/dgx-station-autoresearch) (`ds-*` Rust + CUDA engine, TLA+ protocol specs, DSpark-5 speculative decoding, Monoio `io_uring` server, and native DeepSeek-V4.1 frontend/vision).
- Benchmark suite structure modeled after [`ixobert/qwen4-35b-a3b-fp8-sm120-rtx-pro-6000`](https://github.com/ixobert/qwen4-35b-a3b-fp8-sm120-rtx-pro-6000).
