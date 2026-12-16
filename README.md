# DeepSeek-V4.1-Flash-1214 SM120 Engine for 4× RTX PRO 6000 Blackwell

Lossless native **Rust + CUDA (`sm_120a`)** inference engine for [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) on **4× NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GiB GDDR7 each, 384 GiB VRAM, PCIe Gen5, no NVLink)** — ported and extensively optimized from [`tobi/dgx-station-autoresearch`](https://github.com/tobi/dgx-station-autoresearch) (originally GB300 `sm_103a` single-GPU).

- **100% lossless predictions**: native MXFP4 routed experts, FP8 attention, BF16/FP32 KV, **exact FP32 prefill FFN AllReduce default**, pure-integer bit-exact SM120 GPU Engram dequant (**0 / 65,536 bit mismatches**), `790/790` bit-identical greedy determinism, and **`10/10` needles recalled verbatim across 5%–95% of ~1M (`996,248`) tokens**.
- **32 GiB Sharded GDDR7 Hot-Engram Cache (`EXP #9`) + OOM-Hardened**: `8 GiB/GPU × 4` disjoint 4-way CLOCK cache in 1.8 TB/s GDDR7 (`130.15M` rows, **`95.2%` hit rate**, `0` bypasses, direct P2P `engram_emb_dev` writes) pushing `4K needle` to **`8,382 tok/s` (`0.529s`, 13.3× vs Base)**, `128K` cold prefill to **`8,374 tok/s` (+15.7%)**, `256K` cold prefill to **`8,520 tok/s` (`30.0s`, 12.8× vs Pre-#8)**, `C=32 @ 6K` to **`746.7 tok/s` (+6.9%, TTFT p95 -13.5%)**, and `C=64 @ 6K` to **`913.6 tok/s`**, while holding cgroup memory at **`23.1 GiB / 110 GiB` (`0 B` `inactive_anon`)**.
- **Full production OpenAI API + native GPU-resident vision**: `/v1/chat/completions`, `/v1/responses`, `/v1/models`, `/metrics`, tool calling, reasoning (`<think>`), coolest-GPU0 ViT + 3×3 Aligner in GDDR7 (`DS_GPU_ORDER=1,2,0,3`), content-hashed multimodal prefix caching, and `2,048`-entry pageable vision cache on a **~58s boot**.

![Step-by-Step Lossless SM120 Optimization Ladder](assets/progression_ladder.svg)

![Large-Scale Concurrency and Long-Context Gains](assets/scale_gains.svg)

*Full experiment log, discarded A/B experiments (including `io_uring O_DIRECT` vs `mmap`), and raw JSON receipts live in [docs/OPTIMIZATION_BACKLOG.md](docs/OPTIMIZATION_BACKLOG.md) and [results/](results/).*

---

## Measured Performance (`4× RTX PRO 6000 Blackwell sm_120a`, 125 GiB DDR5, PCIe Gen5 NVMe)

### 1. Core Progression (Vanilla vLLM LIL Baseline vs `ds-sm120` Initial Port → `EXP #8c` → **`EXP #9`**)

| Metric | Vanilla vLLM LIL (`release-10152026`) | Initial Port (`56b3560`) | `EXP #8c` (`60e620d`) | **`EXP #9` (`95172b8`)** | `EXP #9` vs Vanilla vLLM |
|---|---:|---:|---:|---:|---:|
| **Cold Boot Time** | `1,254s` (`20m54s`) | `~60s` | `59s` | **`57.7s`** | **21.7× faster** |
| **Greedy Determinism (`python == repeat`)** | `FAIL` (`98/807` chars) | `PASS` (`790/790`) | `PASS` (`790/790`) | **`PASS` (`790/790`)** | **Bit-exact vs non-det** |
| **Max Context / KV Precision** | `262K` (`FP8 KV`) | `1M` (`BF16/FP32`) | `1M` (`BF16/FP32`) | **`1M` (`BF16/FP32`)** | **4× ctx, lossless KV** |
| **Host RAM (cgroup / swap)** | `40.5 GiB` / `2.2 GiB` | — | — | **`23.1 GiB` / `0 B`** | **-43% RAM, 0 swap** |
| **`C=1` decode (`python` cold / warm)** | `159.9` / `171.0 tok/s` | `187` / `205 tok/s` | `303.1` / `320.1 tok/s` | **`307.9`** / **`323.4 tok/s`** | **1.89×–1.93×** |
| **`C=4` aggregate decode** | `476.1 tok/s` (`119.0`/str) | `68.6 tok/s` (`17.2`/str) | `517.9 tok/s` (`129.5`/str) | **`529.1 tok/s`** (**`132.3`/str**) | **+11.1%** |
| **`C=8` aggregate decode** | **`713.6 tok/s`** (`89.2`/str) | `180.9 tok/s` (`22.6`/str) | `549.9 tok/s` (`68.7`/str) | `568.4 tok/s` (`71.0`/str) | `-20.4%` *(vLLM DSpark K7)* |
| **`4K` needle end-to-end (`in=4433`)** | `0.579s` (`7,655 tok/s`) | `7.01s` (`632 tok/s`) | `0.750s` (`5,909 tok/s`) | **`0.529s`** (**`8,382 tok/s`**) | **+9.5% (13.3× vs Base)** |
| **4-GPU PCIe Gen5 P2P AllReduce BW** | *(B12X PCIe AR)* | `4.78 GB/s/GPU` | `44.32 GB/s/GPU` | **`44.32 GB/s/GPU`** | **9.27× vs Base** |

### 2. High-Concurrency (`C=1..64`) & Long-Context (`64K–1M`) Scale (`--max-num-seqs 64`)

| Suite | Vanilla vLLM LIL (`release-10152026`)* | `Pre-EXP #8 mmap` | `EXP #8c` (`60e620d`) | **`EXP #9` GDDR7 Engram (`95172b8`)** | `EXP #9` vs Vanilla vLLM |
|---|---:|---:|---:|---:|---:|
| `c1_6k` (`C=1` @ 6K) | `152.1 tok/s` (`p95 260ms`) | `188.8 tok/s` (`234ms`) | `221.8 tok/s` (`p95 63ms`) | **`234.6 tok/s` (`p95 61.1 ms`)** | **+54.2% / 4.3× lower TTFT** |
| `c8_6k` (`C=8` @ 6K) | **`534.6 tok/s`** (`p95 613ms`) | `302.0 tok/s` (`p95 3.19s`) | `433.7 tok/s` (`p95 1.21s`) | `461.7 tok/s` (`p95 0.95s`) | `-13.6%` *(+6.5% vs #8c)* |
| `c16_6k` (`C=16` @ 6K) | **`821.7 tok/s`** (`p95 1.45s`) | `490.3 tok/s` (`p95 3.64s`) | `608.3 tok/s` (`p95 1.75s`) | `616.7 tok/s` (`p95 1.55s`) | `-24.9%` *(TTFT parity)* |
| `c32_6k` (`C=32` @ 6K) | **`1,151.3 tok/s`** (`p95 2.23s`) | `530.9 tok/s` (`p95 8.46s`) | `698.2 tok/s` (`p95 4.01s`) | `746.7 tok/s` (`p95 3.47s`) | `-35.1%` *(+6.9% vs #8c)* |
| `c64_6k` (`C=64` @ 6K) | **`1,183.6 tok/s`** (`p95 8.54s`) | `681.0 tok/s` (`p95 16.28s`) | `911.4 tok/s` (`p95 7.89s`) | `913.6 tok/s` (**`p95 7.93s`**) | `-22.8%` / **`-7.2%` TTFT p95** |
| `NEEDLE CTX64K` cold prefill | **`12,222 tok/s`** (`5.24s`) | `2,007 tok/s` (`31.9s`) | `6,130 tok/s` (`10.45s`) | `6,552 tok/s` (`9.78s`) | `-46.4%` *(+6.9% vs #8c)* |
| `c8_64k` (`C=8` @ 64K) | **`443.6 tok/s`** (`82.2`/str) | `157.3 tok/s` (`28.1`/str) | `381.8 tok/s` (`66.9`/str) | `390.2 tok/s` (`68.7`/str) | `-12.0%` *(+2.2% vs #8c)* |
| `NEEDLE CTX128K` cold prefill | **`12,301 tok/s`** (`10.49s`) | `958 tok/s` (`134.8s`) | `7,237 tok/s` (`17.83s`) | `8,374 tok/s` (`15.41s`) | `-31.9%` *(+15.7% vs #8c)* |
| `c8_128k` (`C=8` @ 128K) | **`400.7 tok/s`** (`81.2`/str) | `84.2 tok/s` (`15.5`/str) | `331.3 tok/s` (`67.4`/str) | `326.8 tok/s` (`65.6`/str) | `-18.4%` |
| `NEEDLE CTX256K` cold prefill | **`12,062 tok/s`** (`21.22s`) | `664 tok/s` (`385.6s`) | `7,557 tok/s` (`33.87s`) | `8,520 tok/s` (`30.04s`) | `-29.4%` *(12.8× pre-#8)* |
| `c4_256k` (`C=4` @ 256K) | **`262.8 tok/s`** (`128.5`/str) | `35.9 tok/s` (`16.3`/str) | `233.1 tok/s` (`104.0`/str) | `242.6 tok/s` (`111.4`/str, **`p95 1.87s`**) | `-7.7%` / **`-7.6%` TTFT p95** |
| **`1M` 10-Needle (`996,248` tok)** | *Unsupported (`262K` max)* | — | **`6,768 tok/s` / `340.9` dec** | *(supported via 256K+ overflow)* | **`10/10` needles exact** |

*\*Vanilla vLLM baseline (`results/scale_vllm_lil_baseline.json`, `results/parity_vllm_lil_baseline.txt`): unpatched `ghcr.io/local-inference-lab/vllm:release-10152026` (`ds41-flash` 4× RTX PRO 6000 runbook: B12X kernels, adaptive DSpark K7 at all `C≤32`, FP8 KV, `table_memory: disk` via `io_uring`, `max-model-len 262144`, `max-num-seqs 32`, OS page cache dropped pre-run). Upstream `vllm/vllm-openai` cannot boot this checkpoint on SM120 yet. `ds-sm120` currently caps DSpark at `C≤6` and keeps lossless BF16/FP32 KV + synchronous Engram prefill — enabling batched DSpark at `C≥8` and overlapped chunked prefill are the top items in [docs/OPTIMIZATION_BACKLOG.md](docs/OPTIMIZATION_BACKLOG.md).*

*Live `EXP #9` production telemetry (`results/scale_exp9_gddr7_engram.json`): `32.00 GiB` GDDR7 Engram cache (`95.23%` hit rate, `30.03M` hits / `1.50M` misses, `0` bypasses), cgroup v2 memory `23.07 GiB / 110 GiB` (`anon=10.91 GiB`, `inactive_anon=0 B`, `kernel=2.36 GiB`, `VmLck=0`, `VmSwap=0`).*

---

## Quick Start

### 1. Build `ds` (CUDA 12.8+ / 13.x, Rust nightly per `rust-toolchain.toml`, `sm_120a`)

```bash
# Link your local Hugging Face snapshot of deepseek-ai/DeepSeek-V4.1-Flash-1214
mkdir -p models
ln -s /path/to/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/<rev> \
      models/deepseek-4.1-flash-1214

# Build release binary
cargo build --release --bin ds

# Run CUDA + Engram unit tests
cargo test --release -p ds-cuda -- --test-threads=1
cargo test --release -p ds-engram
```

### 2. Serve on 4× RTX PRO 6000 (`sm_120a`)

```bash
# Default lossless EXP #9 recipe (32 GiB GDDR7 Hot-Engram + 256K VRAM KV + glibc arena cap + exact FP32 AR)
MALLOC_MMAP_THRESHOLD_=131072 MALLOC_ARENA_MAX=4 \
DS_GPU_ORDER=1,2,0,3 DS_ENGRAM_BACKEND=mmap DS_ENGRAM_GPU_CACHE_GIB_PER_GPU=8 DS_KV_VRAM_MAX_TOKS=262144 \
  ./target/release/ds serve --host 0.0.0.0 --port 8000 --max-num-seqs 64
```

Or package into the self-contained Docker image ([deploy/Dockerfile](deploy/Dockerfile)):

```bash
docker build -f deploy/Dockerfile -t ds-sm120:latest .
docker run --rm --gpus all --ipc=host --security-opt seccomp=unconfined \
  -v /path/to/huggingface:/mnt/nvme2/huggingface:ro \
  -v /path/to/cache:/root/.cache/vllm \
  -p 127.0.0.1:8000:8000 \
  -e DS_GPU_ORDER=1,2,0,3 \
  -e DS_ENGRAM_GPU_CACHE_GIB_PER_GPU=8 \
  -e DS_KV_VRAM_MAX_TOKS=262144 \
  ds-sm120:latest --host 0.0.0.0 --port 8000 --max-num-seqs 64
```

### 3. Verify Parity, Scale, and 1M-Context Determinism

```bash
python3 scripts/bench_parity.py
python3 scripts/bench_scale.py --url http://127.0.0.1:8000
python3 scripts/bench_1m_determinism.py --url http://127.0.0.1:8000 --segments 2070
```

---

## Key SM120 Optimizations (All Lossless)

- **TP=4 + EP=4 100% VRAM-resident experts (`384/384`)**: All 40 layers, routed MXFP4 experts, and DSpark-5 draft weights fit in 4× 96 GiB GDDR7 (`~80.9 GiB/GPU` at boot, `~16.9 GiB` free/GPU).
- **Synchronized 3-Step Ring-Bijection P2P AllReduce (`crates/ds-cuda/csrc/ds_p2p.cu`)**: Eliminates 3-to-1 PCIe Gen5 root-complex incast collapse (`4.78 → 44.32 GB/s/GPU`, **9.3×**), with wrap-safe 32-bit epoch barriers and zero-atomic fused EP MoE partial reductions.
- **Native `sm_120a` block-scaled MXFP8×MXFP4 Prefill MoE (`crates/ds-cuda/csrc/ds_quant_gemm.cu`)**: Hardware `mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X` with fused `W1+W3+SwiGLU` and warp-shuffle MXFP8 epilogue (`1.59 ms/layer` at 4K).
- **Vocab-sharded `lm_head` + 1-CTA P2P Argmax (`~6 µs`) + Batched Greedy DSpark-5 (`C=2..6`)**: Shards `head.weight` across TP=4 and runs balanced multi-stream DSpark drafting (`C=4` **518 tok/s**).
- **GDDR7 1M KV Residency + Pinned-Bounce PCIe Gen5 DMA Prefix Cache + MRU Slot Reuse (`crates/ds-engine/src/model/{mod,prefix_cache}.rs`, `scheduler.rs`)**: Eliminates PCIe UVM page-fault storms and swap growth across `64K–1M` contexts (`256K` prefill **11.4×**, `c4_256k` **6.5×**, 6K prefix restore **~5 ms**, 996K restore **0.70s** on hot `slot 0`).
- **4-GPU Sharded Hot-Engram Cache in GDDR7 (`crates/ds-cuda/csrc/ds_engram_gpu.cu`, `crates/ds-engine/src/model/engram_gpu.rs`)**: Carves `8 GiB/GPU` (`32 GiB` total, configurable via `DS_ENGRAM_GPU_CACHE_GIB_PER_GPU`) into a disjoint column-sharded 4-way CLOCK cache (`130.15M` rows, `~543 MiB` CPU `u32` tag directory, `95.2%` hit rate) with pure-integer bit-exact `FP8 E4M3FN + UE8M0 → BF16` SM120 kernels (`0 / 65,536` mismatches) and direct P2P writes into all 4 GPUs' GDDR7 `engram_emb_dev` (eliminating `1.50 GiB` pinned prefill staging and CPU `memcpy`s; `4K` needle `+41.9%`, `128K` prefill `+15.7%`, `256K` prefill `+12.7%`, `C=32` `+6.9%` / `-13.5%` TTFT).
- **Cgroup OOM Hardening & Host-RAM Stability (`scheduler.rs`, `model/mod.rs`, `ds-weights/src/lib.rs`)**: Reclaims `slot_win_blocks` immediately on every retired/cancelled/failed slot, sets `MALLOC_MMAP_THRESHOLD_=131072` + `mallopt` + `malloc_trim(0)` (`0 B` `inactive_anon`), drops GPU-loaded non-Engram weight shard page cache on `< 240 GiB` hosts (`+13.1 GiB` freed), caps `PagedKvAllocator` to physical GDDR7 (floored to 1M), and enforces a 75% cgroup v2 `memory.max` safety valve.
- **GPU-0 GDDR7 Vision + Content-Hashed Multimodal Prefix Cache (`crates/ds-engine/src/vision.rs`, `prefix_cache.rs`, `ds-sm120-entrypoint.sh`)**: Places ViT + 3×3 Aligner weights and scratch arena (`~1.36 GiB`) in coolest physical GPU's GDDR7 (`DS_GPU_ORDER=1,2,0,3`), caches up to `2,048` images / `20 GiB` in pageable host RAM with pooled portable pinned UVA staging (`VmLck=0`), and isolates/matches interleaved image spans by content hash.

---

## Credits & Upstream

- Forked and ported from Tobi Lütke's [`tobi/dgx-station-autoresearch`](https://github.com/tobi/dgx-station-autoresearch) (`ds-*` Rust + CUDA engine, TLA+ protocol specs, DSpark-5 speculative decoding, Monoio `io_uring` server, and native DeepSeek-V4.1 frontend/vision).
- Benchmark suite structure modeled after [`ixobert/qwen4-35b-a3b-fp8-sm120-rtx-pro-6000`](https://github.com/ixobert/qwen4-35b-a3b-fp8-sm120-rtx-pro-6000).
