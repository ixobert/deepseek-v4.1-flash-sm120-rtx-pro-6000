# DeepSeek-V4.1-Flash-1214 SM120 Engine

Native **Rust + CUDA (`sm_120a`)** inference engine for [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) on **4× NVIDIA RTX PRO 6000 Blackwell** (384 GiB GDDR7, PCIe Gen5, no NVLink). Ported and optimized from [`tobi/dgx-station-autoresearch`](https://github.com/tobi/dgx-station-autoresearch).

## Highlights

- **Native NVFP4/MXFP4 KV (`v20261226-wave3`):** Official `fp4` KV (`890 B/tok`, **3.6× smaller** than BF16) puts **7.07M KV tokens** directly in GDDR7 on one unified `C=16` profile (up to **7× full 1M contexts** simultaneously with zero UVM overflow) while retaining the 36 GiB GPU Engram cache. `DS_KV_DTYPE=bf16` remains available for lossless BF16 KV.
- **2.75× faster than vLLM — and 10.3× faster at 1M:** **`471 tok/s`** `C=1` decode (`7.79 ms` verify), **`1,402 tok/s`** `C=8` greedy (**1.96×**), **`1,250 tok/s`** `c16_6k` (**+52%**), **`807 tok/s`** `c8_128k` (**+101%**), **3.4–7.7×** lower TTFT, **15.9×** faster cold boot (`79s` vs. `21m`), and **`74.5s` cold ~1M prefill** (`13.4k tok/s`) with **`0.94s` warm TTFT** and **`515–555 tok/s` decode** at ~1M tokens.
- **Audited quality & vision:** **84.5–87.0% MMLU-Pro** (`200q`, `T=1.0`, `effort=high`, `C=8` at **`774 tok/s`**, `0` errors), **10/10 needles at ~1M tokens**, 100% bit-exact greedy repeatability, SM120 Tensor-Core ViT SDPA (`204–222 ms` cold / `19.5 ms` cached), DSML tool parsing, and 262K default output cap.
- **Production-hardened runtime:** State-machine audited across TP4 collectives and CUDA graphs, MoE hot-swap stream fencing, KV prefix ownership, fail-closed HTTP/SSE streams, and clean `SIGTERM` drain (`3.05s`, exit `0`).
- **Zero Python runtime:** Self-contained ~5.2 GB CUDA 13.4 Docker image (`6.3 GiB` idle / `14.4 GiB` peak host RAM, `0 MiB` swap) serving `/v1/chat/completions`, `/v1/responses`, and `/metrics`.

![Vanilla vLLM vs. SM120 Optimization Ladder](assets/progression_ladder.svg)

![Scale and Long-Context Throughput vs. Vanilla vLLM](assets/scale_gains.svg)

*Full kernel history, A/B discards, and raw JSON receipts live in [docs/OPTIMIZATION_BACKLOG.md](docs/OPTIMIZATION_BACKLOG.md), [autoresearch.md](autoresearch.md), and [results/](results/).*

---

## Latency, Quality & Long-Context Summary

Throughput bars are shown above; this table covers boot time, quality, TTFT, cold prefill, and 1M context on `4× RTX PRO 6000` (125 GiB DDR5, PCIe Gen5 NVMe).

| Metric | Vanilla vLLM LIL* | `ds-sm120` (`Wave 3`)† | Delta |
|---|---:|---:|---:|
| Cold boot time | 20m 54s (1,254s) | **79s** | **15.9× faster** |
| Greedy repeatability | Fail (98/807 chars) | **Pass (762/762)** | **Bit-exact** |
| Max context / GDDR7 KV | 262K (FP8 KV) | **1M (NVFP4/MXFP4, 7.07M tok)** | **4× ctx, 3.6× denser** |
| Stratified MMLU-Pro (200q) | — | **84.5–87.0% @ 774 tok/s** | `T=1.0`, `effort=high`, `C=8`, 0 err |
| Host RAM / swap | 40.5 GiB / 2.2 GiB | **6.3–14.4 GiB / 0 MiB** | **-64% peak RAM, 0 swap** |
| 6K warm prefix TTFT | 263.2 ms | **37.3 ms** | **7.1× lower** |
| `c1_6k` / `c16_6k` TTFT | 258.6 ms p50 / 1.45s p95 | **41.3 ms p50 / 189 ms p95** | **6.3× / 7.7× lower** |
| `c8_64k` / `c8_128k` p50 TTFT | 793 ms / 1.83s | **236 ms / 356 ms** | **3.4× / 5.2× lower** |
| `c4_256k` p50 TTFT | 1.61s | **427 ms** | **3.8× lower** |
| Cold prefill (`4K` / `64K`) | 7.7k / 12.2k tok/s | **12.9k / 14.6k tok/s** | **+67% / +19.3%** |
| Cold prefill (`128K` / `256K`) | 12.3k / 12.1k tok/s | **14.5k / 14.4k tok/s** | **+18.0% / +19.1%** |
| 1M cold prefill (`996K` tok) | Unsupported | **74.5s (13.4k tok/s)** | **10.3× faster** vs. BF16 UVM (`764s`) |
| 1M warm TTFT / decode (`996K`) | Unsupported | **0.94s / 515–555 tok/s** | **4.1× lower / 4.7× faster** vs. BF16 UVM |
| 1M 10-needle (`996K–997K`) | Unsupported | **10/10 exact** | Exact sum `5,060,698`‡ |

*\*Unpatched `ghcr.io/local-inference-lab/vllm:release-10152026` (B12X, FP8 KV, `max-model-len 262144`, [results/scale_vllm_lil_baseline.json](results/scale_vllm_lil_baseline.json)). Upstream vLLM cannot boot this checkpoint on SM120 yet (`#62238`, `#58910`).*
*†Live production receipts in [results/bench_20261226_wave3/](results/bench_20261226_wave3/) (`5,783–7,049 MiB` free VRAM per GPU post-1M sweep, `0 MiB` swap). Wave 3 MMLU-Pro `169/200` (`84.5% ± 2.6%`); Waves 1–3 range `84.5–87.0%` at `T=1.0`, `effort=high`. ‡Turn 1 cold==warm (`308/308` chars) and Turn 3 (`192/192` chars) bit-exact; Turn 2 uncached `k=191` tie-break tracked in `EXP #16`.*

---

## How It Works

- **Official NVFP4/MXFP4 KV cache:** Compresses MLA KV latents + RoPE keys to `890 B/tok` (3.6× smaller than BF16) with single-barrier SM120 `cvt.rn.f16x2.e2m1x2` unpack and SplitKV MLA kernels, fitting **7.07M tokens** in GDDR7 with zero UVM spillover up to 1M context.
- **Native SM120 TC decode kernels:** Single-launch hybrid FP16 Tensor-Core + bandwidth MoE decode (`384×576`/GPU TP=4 sharded), Zero-SplitK `m16n8k32` MXFP8 decode GEMMs, 24-way parallel TC router + single-pass top-k, TC Hyper-Connections mixes, and GDDR7-resident step metadata.
- **PCIe Gen5 ring-bijection P2P:** Reaches 44.3 GB/s/GPU without NVLink, fuses decode AllReduces with residual RMSNorm, and overlaps prefill compute with AllReduce.
- **36 GiB GPU Hot-Engram cache:** Holds the hottest 146M n-gram rows in GDDR7 and uses zero-fault `pread` for cold NVMe misses.
- **TP=4 batched DSpark-5 drafting:** Compact block-sized speculative drafting up to `C=16` with fast integer sampling and a single-barrier rank-0 logits gather.
- **SM120 TC ViT & prefix reuse:** Runs 0-spill Tensor-Core ViT SDPA on the coolest GPU with a bounded host vision LRU cache, and restores cached prefixes via GDDR7 D2D copy + sparse long-context checkpoints.

---

## Quick Start

### 1. Build & Test (CUDA 13.x, Rust nightly, `sm_120a`)

```bash
mkdir -p models
ln -s /path/to/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/<rev> \
      models/deepseek-4.1-flash-1214

cargo build --release --bin ds

# Unit and CUDA kernel tests
cargo test --release -p ds-cuda -- --test-threads=1
cargo test -p ds-engram -p ds-frontend -p ds-server
cargo test -p ds-engine --lib
```

### 2. Serve on 4× RTX PRO 6000

**Unified production profile (`C=16`, 7.07M GDDR7 NVFP4/MXFP4 KV + 36 GiB GPU Engram, native 1M context):**

```bash
MALLOC_MMAP_THRESHOLD_=131072 MALLOC_ARENA_MAX=4 \
DS_GPU_ORDER=1,2,0,3 DS_ENGRAM_BACKEND=mmap DS_ENGRAM_GPU_CACHE_GIB_PER_GPU=9 \
DS_PREFIX_CACHE_MAX_MIB=16384 DS_KV_DTYPE=fp4 DS_KV_VRAM_MAX_TOKS=1048576 \
DS_DEFAULT_MAX_OUTPUT_TOKENS=262144 \
  ./target/release/ds serve --host 0.0.0.0 --port 8000 --max-num-seqs 16
```

*For bit-exact BF16/FP32 KV fallback, set `DS_KV_DTYPE=bf16` (and `DS_KV_VRAM_MAX_TOKS=262144` for `C=16`, or `DS_ENGRAM_GPU_CACHE_GIB_PER_GPU=6` + `--max-num-seqs 2` for full-GDDR7 1M BF16 KV).*

**Docker ([deploy/Dockerfile](deploy/Dockerfile)):**

```bash
docker build -f deploy/Dockerfile -t ds-sm120:latest .
docker run --rm --gpus all --ipc=host --ulimit memlock=-1:-1 \
  -v /path/to/huggingface:/mnt/nvme2/huggingface:ro \
  -v /path/to/cache:/root/.cache/vllm \
  -p 127.0.0.1:8000:8000 \
  -e DS_GPU_ORDER=1,2,0,3 \
  -e DS_ENGRAM_GPU_CACHE_GIB_PER_GPU=9 \
  -e DS_PREFIX_CACHE_MAX_MIB=16384 \
  -e DS_KV_DTYPE=fp4 \
  -e DS_KV_VRAM_MAX_TOKS=1048576 \
  -e DS_DEFAULT_MAX_OUTPUT_TOKENS=262144 \
  ds-sm120:latest --host 0.0.0.0 --port 8000 --max-num-seqs 16
```

### 3. Benchmark & Verify

```bash
python3 scripts/bench_parity.py
python3 scripts/bench_scale.py --url http://127.0.0.1:8000 --suites gates,c1_6k,c8_6k,c16_6k,c8_64k,c8_128k,c4_256k
python3 scripts/bench_1m_determinism.py --url http://127.0.0.1:8000 --segments 2070
```

---

## Credits

- Forked and ported from Tobi Lütke's [`tobi/dgx-station-autoresearch`](https://github.com/tobi/dgx-station-autoresearch).
- Benchmark harness modeled after [`ixobert/qwen4-35b-a3b-fp8-sm120-rtx-pro-6000`](https://github.com/ixobert/qwen4-35b-a3b-fp8-sm120-rtx-pro-6000).
- Autoresearch workflow modeled after [`davebcn87/pi-autoresearch`](https://github.com/davebcn87/pi-autoresearch).
