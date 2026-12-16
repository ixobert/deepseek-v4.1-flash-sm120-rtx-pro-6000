# DeepSeek-V4.1-Flash-1214 SM120 Engine for 4× RTX PRO 6000 Blackwell

Lossless native **Rust + CUDA (`sm_120a`)** inference engine for [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) on **4× NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GiB GDDR7 each, 384 GiB VRAM, PCIe Gen5, no NVLink)** — ported and extensively optimized from [`tobi/dgx-station-autoresearch`](https://github.com/tobi/dgx-station-autoresearch) (originally GB300 `sm_103a` single-GPU).

- **100% lossless predictions**: native MXFP4 routed experts, FP8 attention, BF16/FP32 KV, **exact FP32 prefill FFN AllReduce default**, pure-integer bit-exact SM120 GPU Engram dequant (**0 / 65,536 bit mismatches**), `790/790` bit-identical greedy determinism, and **`10/10` needles recalled verbatim across 5%–95% of ~1M (`996,248`) tokens**.
- **`C=32` Specialist + Batched Greedy/Stochastic DSpark (`B=2..=10`) + Zero-Atomic `B<=32` MoE (`EXP #10`)**:
  - Specializing `--max-num-seqs 32` reclaims `+3.1 GiB/GPU` GDDR7 while keeping the full **`32 GiB` (`8 GiB/GPU × 4`) Sharded GDDR7 Hot-Engram Cache** (`130.15M` rows, **`95.64%` hit rate**, `0` bypasses) with `7.8–9.1 GiB/GPU` free at boot.
  - Extends **batched DSpark speculative drafting** to both greedy and stochastic (`T > 0`) batches up to `C=10` (`C=2..4` kept on `B <= 16` megakernel verify; `C=5..10` on `B <= 32` zero-atomic `bf_stream` MoE + overlapped `aux_stream` DSpark KV seeding across all `B <= max_batch`), **beating Vanilla vLLM LIL on `C=1` (+89%), `C=4` (+13%), `C=8` (`715.0` vs `713.6 tok/s`), `c1_6k` (+55%), `4K` (+8.6%), and `c4_256k` (`266.4` vs `262.8 tok/s`, `1.60s` TTFT p50!)**.
  - **24/7 UVM & OOM Hardened (`EXP #9b` + `#10`)**: CUDA 13.4 `cudaMemDiscardBatchAsync` with a `3.0 GiB` free-GDDR7 watermark on hot slots `0..12` + min-index `BTreeSet` slot allocator + `MAX_UPFRONT_DECODE_RESERVATION_BLOCKS = 512` (uncapped `max_tokens` never serializes admission) + glibc `M_MMAP_THRESHOLD=128 KiB` holding cgroup RAM at **`~19.6 GiB` (`0 B` `inactive_anon`, `0 B` swap)**.
- **Full production OpenAI API + native GPU-resident vision**: `/v1/chat/completions`, `/v1/responses`, `/v1/models`, `/metrics`, tool calling, reasoning (`<think>`), coolest-GPU0 ViT + 3×3 Aligner in GDDR7 (`DS_GPU_ORDER=1,2,0,3`), content-hashed multimodal prefix caching, and `2,048`-entry pageable vision cache on a **~58s boot**.

![Step-by-Step Lossless SM120 Optimization Ladder](assets/progression_ladder.svg)

![Large-Scale Concurrency and Long-Context Gains](assets/scale_gains.svg)

*Full experiment log, discarded A/B experiments (including `io_uring O_DIRECT` vs `mmap`), and raw JSON receipts live in [docs/OPTIMIZATION_BACKLOG.md](docs/OPTIMIZATION_BACKLOG.md) and [results/](results/).*

---

## Measured Performance (`4× RTX PRO 6000 Blackwell sm_120a`, 125 GiB DDR5, PCIe Gen5 NVMe)

### 1. Core Progression (Vanilla vLLM LIL Baseline vs `ds-sm120` Initial Port → `EXP #8c` → `EXP #9` → **`EXP #10`**)

| Metric | Vanilla vLLM LIL (`release-10152026`) | Initial Port (`56b3560`) | `EXP #8c` (`60e620d`) | `EXP #9` (`95172b8`) | **`EXP #10` (`C=32` Specialist)** | `EXP #10` vs Vanilla vLLM |
|---|---:|---:|---:|---:|---:|---:|
| **Cold Boot Time** | `1,254s` (`20m54s`) | `~60s` | `59s` | `57.7s` | **`58.4s`** | **21.5× faster** |
| **Greedy Determinism (`python == repeat`)** | `FAIL` (`98/807` chars) | `PASS` (`790/790`) | `PASS` (`790/790`) | `PASS` (`790/790`) | **`PASS` (`790/790`)** | **Bit-exact vs non-det** |
| **Max Context / KV Precision** | `262K` (`FP8 KV`) | `1M` (`BF16/FP32`) | `1M` (`BF16/FP32`) | `1M` (`BF16/FP32`) | **`1M` (`BF16/FP32`)** | **4× ctx, lossless KV** |
| **Host RAM (cgroup anon / swap)** | `40.5 GiB` / `2.2 GiB` | — | — | `23.1 GiB` / `0 B` | **`19.6 GiB` / `0 B`** | **-52% RAM, 0 swap** |
| **`C=1` decode (`python` cold / warm)** | `159.9` / `171.0 tok/s` | `187` / `205 tok/s` | `303.1` / `320.1 tok/s` | `307.9` / `323.4 tok/s` | **`304.3`** / **`322.5 tok/s`** | **1.89×–1.90×** |
| **`C=4` aggregate decode** | `476.1 tok/s` (`119.0`/str) | `68.6 tok/s` (`17.2`/str) | `517.9 tok/s` (`129.5`/str) | `529.1 tok/s` (`132.3`/str) | **`538.3 tok/s`** (**`134.6`/str**) | **+13.1%** |
| **`C=8` aggregate decode** | `713.6 tok/s` (`89.2`/str) | `180.9 tok/s` (`22.6`/str) | `549.9 tok/s` (`68.7`/str) | `568.4 tok/s` (`71.0`/str) | **`715.0 tok/s`** (**`89.4`/str**) | **+0.2% (beats vLLM!)** |
| **`4K` needle end-to-end (`in=4433`)** | `0.579s` (`7,655 tok/s`) | `7.01s` (`632 tok/s`) | `0.750s` (`5,909 tok/s`) | `0.529s` (`8,382 tok/s`) | **`0.533s`** (**`8,316 tok/s`**) | **+8.6% (13.2× vs Base)** |
| **4-GPU PCIe Gen5 P2P AllReduce BW** | *(B12X PCIe AR)* | `4.78 GB/s/GPU` | `44.32 GB/s/GPU` | `44.32 GB/s/GPU` | **`44.32 GB/s/GPU`** | **9.27× vs Base** |

### 2. High-Concurrency (`C=1..32`) & Long-Context (`64K–1M`) Scale (`bench_scale.py`, `T=0.6`)

| Suite | Vanilla vLLM LIL (`release-10152026`)* | `EXP #8c` (`60e620d`) | `EXP #9` (`95172b8`) | `EXP #9b` (`673779d`) | **`EXP #10` (`C=32` Specialist)** | `EXP #10` vs Vanilla vLLM |
|---|---:|---:|---:|---:|---:|---:|
| `c1_6k` (`C=1` @ 6K) | `152.1 tok/s` (`p95 260ms`) | `221.8 tok/s` (`p95 63ms`) | `234.6 tok/s` (`p95 61ms`) | `221.3 tok/s` (`p95 62ms`) | **`235.4 tok/s` (`p95 61.2 ms`)** | **+54.8% / 4.2× lower TTFT** |
| `c8_6k` (`C=8` @ 6K) | **`534.6 tok/s`** (`p95 613ms`) | `433.7 tok/s` (`p95 1.21s`) | `461.7 tok/s` (`p95 0.95s`) | `488.7 tok/s` (`p95 749ms`) | **`512.4 tok/s`** (`81.4`/str) | `-4.2%` *(+11.0% vs #9)* |
| `c16_6k` (`C=16` @ 6K) | **`821.7 tok/s`** (`p95 1.45s`) | `608.3 tok/s` (`p95 1.75s`) | `616.7 tok/s` (`p95 1.55s`) | `629.1 tok/s` (`p95 1.55s`) | `620.0 tok/s` (`p95 1.73s`) | `-24.5%` *(plain `B=16`)* |
| `c32_6k` (`C=32` @ 6K) | **`1,151.3 tok/s`** (`p95 2.23s`) | `698.2 tok/s` (`p95 4.01s`) | `746.7 tok/s` (`p95 3.47s`) | `774.5 tok/s` (`p95 3.63s`) | `766.1 tok/s` (`p95 3.76s`) | `-33.5%` *(+9.7% vs #8c)* |
| `NEEDLE CTX64K` cold prefill | **`12,222 tok/s`** (`5.24s`) | `6,130 tok/s` (`10.45s`) | `6,552 tok/s` (`9.78s`) | `6,705 tok/s` (`9.55s`) | **`9,145.5 tok/s`** (`7.00s`) | `-25.2%` *(+39.6% vs #9)* |
| `c8_64k` (`C=8` @ 64K) | **`443.6 tok/s`** (`82.2`/str) | `381.8 tok/s` (`66.9`/str) | `390.2 tok/s` (`68.7`/str) | `364.3 tok/s` (`64.6`/str) | **`427.7 tok/s`** (`78.5`/str) | `-3.6%` *(+17.4% vs #9b)* |
| `NEEDLE CTX128K` cold prefill | **`12,301 tok/s`** (`10.49s`) | `7,237 tok/s` (`17.83s`) | `8,374 tok/s` (`15.41s`) | `5,653 tok/s` (`22.83s`) | **`9,013.7 tok/s`** (`14.32s`) | `-26.7%` *(+59.5% vs #9b)* |
| `c8_128k` (`C=8` @ 128K) | **`400.7 tok/s`** (`81.2`/str) | `331.3 tok/s` (`67.4`/str) | `326.8 tok/s` (`65.6`/str) | `241.1 tok/s` (`54.0`/str) | **`357.8 tok/s`** (`75.7`/str) | `-10.7%` *(+48.4% vs #9b)* |
| `NEEDLE CTX256K` cold prefill | **`12,062 tok/s`** (`21.22s`) | `7,557 tok/s` (`33.87s`) | `8,520 tok/s` (`30.04s`) | `7,432 tok/s` (`34.44s`) | `7,154.3 tok/s` (`35.77s`) | `-40.7%` *(10.8× pre-#8)* |
| `c4_256k` (`C=4` @ 256K) | `262.8 tok/s` (`128.5`/str) | `233.1 tok/s` (`104.0`/str) | `242.6 tok/s` (`111.4`/str) | `188.8 tok/s` (`104.6`/str) | **`266.4 tok/s`** (`118.2`/str, **`p50 1.60s`**) | **+1.4% (beats vLLM!)** |
| **`1M` 10-Needle (`996,248` tok)** | *Unsupported (`262K` max)* | **`6,768 tok/s` / `340.9` dec** | *(supported via 256K+ overflow)* | *(supported)* | **`10/10` needles exact** | **4× max context** |

*\*Vanilla vLLM baseline (`results/scale_vllm_lil_baseline.json`, `results/parity_vllm_lil_baseline.txt`): unpatched `ghcr.io/local-inference-lab/vllm:release-10152026` (`ds41-flash` 4× RTX PRO 6000 runbook: B12X kernels, adaptive DSpark K7 at all `C≤32`, FP8 KV, `table_memory: disk` via `io_uring`, `max-model-len 262144`, `max-num-seqs 32`, OS page cache dropped pre-run). Upstream `vllm/vllm-openai` cannot boot this checkpoint on SM120 yet (`#62238` disk offload & `#58910` Xid 31 open).*

*Live `EXP #10` production telemetry (`results/scale_exp10_c32.json`): `32.00 GiB` GDDR7 Engram cache (`95.64%` hit rate, `23.51M` hits / `1.07M` misses, `0` bypasses), post-256K VRAM `92.56 GiB` (`4.69 GiB` free on GPUs 0, 2, 3) & `93.95 GiB` (`3.30 GiB` free on rank 0 with ViT), cgroup v2 `anon=19.61 GiB`, `inactive_anon=0 B`, `kernel=2.55 GiB`, `VmSwap=0`.*

---

## Quick Start

### 1. Build `ds` (CUDA 13.x, Rust nightly per `rust-toolchain.toml`, `sm_120a`)

```bash
# Link your local Hugging Face snapshot of deepseek-ai/DeepSeek-V4.1-Flash-1214
mkdir -p models
ln -s /path/to/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/<rev> \
      models/deepseek-4.1-flash-1214

# Build release binary
cargo build --release --bin ds

# Run CUDA + Engram + Engine unit tests
cargo test --release -p ds-cuda -- --test-threads=1
cargo test --release -p ds-engram
cargo test --release -p ds-engine --lib scheduler::tests
cargo test --release -p ds-engine --lib engram_gpu
```

### 2. Serve on 4× RTX PRO 6000 (`sm_120a`)

```bash
# Default lossless EXP #10 C=32 Specialist recipe
MALLOC_MMAP_THRESHOLD_=131072 MALLOC_ARENA_MAX=4 \
DS_GPU_ORDER=1,2,0,3 DS_ENGRAM_BACKEND=mmap DS_ENGRAM_GPU_CACHE_GIB_PER_GPU=8 \
DS_PREFIX_CACHE_MAX_MIB=16384 DS_KV_VRAM_MAX_TOKS=262144 \
  ./target/release/ds serve --host 0.0.0.0 --port 8000 --max-num-seqs 32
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
  -e DS_PREFIX_CACHE_MAX_MIB=16384 \
  -e DS_KV_VRAM_MAX_TOKS=262144 \
  ds-sm120:latest --host 0.0.0.0 --port 8000 --max-num-seqs 32
```

### 3. Verify Parity, Scale, and 1M-Context Determinism

```bash
python3 scripts/bench_parity.py
python3 scripts/bench_scale.py --url http://127.0.0.1:8000 --suites gates,c1_6k,c8_6k,c16_6k,c32_6k,c8_64k,c8_128k,c4_256k
python3 scripts/bench_1m_determinism.py --url http://127.0.0.1:8000 --segments 2070
```

---

## Key SM120 Optimizations (All Lossless)

- **TP=4 + EP=4 100% VRAM-resident experts (`384/384`)**: All 40 layers, routed MXFP4 experts, and DSpark-5 draft weights fit in 4× 96 GiB GDDR7 (`~88–89 GiB/GPU` with 32 GiB GDDR7 Engram + ViT loaded, `7.8–9.1 GiB` free/GPU at `--max-num-seqs 32`).
- **Synchronized 3-Step Ring-Bijection P2P AllReduce (`crates/ds-cuda/csrc/ds_p2p.cu`)**: Eliminates 3-to-1 PCIe Gen5 root-complex incast collapse (`4.78 → 44.32 GB/s/GPU`, **9.3×**), with wrap-safe 32-bit epoch barriers and zero-atomic fused EP MoE partial reductions up to `B <= 32`.
- **Native `sm_120a` block-scaled MXFP8×MXFP4 Prefill MoE & Zero-Atomic `B<=32` Decode MoE (`crates/ds-cuda/csrc/ds_quant_gemm.cu`)**: Hardware `mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X` for prefill (`1.59 ms/layer` at 4K) + zero-atomic `bf_stream` direct-partials decode MoE extended to `B <= 32` on TP=4+EP=4 (eliminating `cudaMemsetAsync`, `atomicAdd`, and `w13_buf` HBM round-trips across all `C=1..32` decode & DSpark verify shapes).
- **Batched Greedy & Stochastic DSpark-5 (`C=2..=10`) + Full-Batch Overlapped KV Seeding (`dspark.rs`, `prefill.rs`, `layers.rs`)**: Vocab-sharded `lm_head` + 1-CTA P2P Argmax (`~6 µs`), single-launch batched MTP drafting (`max_draft_streams = 6`, `b <= 30`) for both greedy (`T = 0`) and stochastic (`T > 0`, `MB_MAX_ROWS = 64` disjoint `ws->meta` staging) batches, empirically tuned schedule (`C=2..4` on `B<=16` megakernel verify, `C=5..10` on `B<=32` `bf_stream`, `C>=11` plain decode), and `aux_stream` overlapped DSpark KV seeding across all `1..=max_batch` (`C=8` **715 tok/s**, `c8_64k` **428 tok/s**, `c8_128k` **358 tok/s**, `c4_256k` **266 tok/s**).
- **Watermark-Gated GDDR7 1M KV Residency + Pinned-Bounce PCIe Gen5 DMA Prefix Cache (`model/mod.rs`, `prefix_cache.rs`, `scheduler.rs`)**: Min-index `BTreeSet` slot allocator + tiered GDDR7 KV ceilings (`0..12` = 262K, `12..32` = 64K) + CUDA 13.4 stream-ordered `cudaMemDiscardBatchAsync` gated by a `3.0 GiB` free-GDDR7 watermark on hot slots (rate-limited to 250 ms) — eliminating both multi-hour UVM PCIe thrashing and eager-discard `128K`/`256K` re-fault penalties (`0 B` `inactive_anon`, `1.60s` `c4_256k` TTFT).
- **4-GPU Sharded Hot-Engram Cache in GDDR7 (`crates/ds-cuda/csrc/ds_engram_gpu.cu`, `engram_gpu.rs`)**: Carves `8 GiB/GPU` (`32 GiB` total) into a disjoint column-sharded 4-way CLOCK cache (`130.15M` rows, `95.64%` hit rate, `0` bypasses) with pure-integer bit-exact `FP8 E4M3FN + UE8M0 → BF16` SM120 kernels (`0 / 65,536` mismatches) and direct P2P writes into all 4 GPUs' GDDR7 `engram_emb_dev`.
- **Uncapped-`max_tokens` Admission & Cgroup OOM Hardening (`scheduler.rs`, `model/mod.rs`, `ds-weights/src/lib.rs`)**: Caps upfront KV reservation to `MAX_UPFRONT_DECODE_RESERVATION_BLOCKS = 512` (8K tokens) with peer-safe dynamic decode growth so uncapped `max_tokens` (131K–1M) requests admit concurrently without serializing the pool; reclaims `slot_win_blocks` immediately on retirement; sets `MALLOC_MMAP_THRESHOLD_=131072` + `mallopt` + `malloc_trim(0)`.
- **GPU-0 GDDR7 Vision + Content-Hashed Multimodal Prefix Cache (`vision.rs`, `prefix_cache.rs`, `ds-sm120-entrypoint.sh`)**: Places ViT + 3×3 Aligner (`~1.36 GiB`) in coolest physical GPU's GDDR7 (`DS_GPU_ORDER=1,2,0,3`), caches up to `2,048` images / `20 GiB` in pageable host RAM (`VmLck=0`), and isolates/matches interleaved image spans by content hash.

---

## Credits & Upstream

- Forked and ported from Tobi Lütke's [`tobi/dgx-station-autoresearch`](https://github.com/tobi/dgx-station-autoresearch) (`ds-*` Rust + CUDA engine, TLA+ protocol specs, DSpark-5 speculative decoding, Monoio `io_uring` server, and native DeepSeek-V4.1 frontend/vision).
- Benchmark suite structure modeled after [`ixobert/qwen4-35b-a3b-fp8-sm120-rtx-pro-6000`](https://github.com/ixobert/qwen4-35b-a3b-fp8-sm120-rtx-pro-6000).
