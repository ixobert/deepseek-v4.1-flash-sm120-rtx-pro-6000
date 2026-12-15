# DeepSeek-V4.1-Flash-1214 SM120 Engine for 4× RTX PRO 6000 Blackwell

Lossless native **Rust + CUDA (`sm_120a`)** inference engine for [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) on **4× NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GiB GDDR7 each, 384 GiB VRAM, PCIe Gen5, no NVLink)** — ported and extensively optimized from [`tobi/dgx-station-autoresearch`](https://github.com/tobi/dgx-station-autoresearch) (originally GB300 `sm_103a` single-GPU).

- **100% lossless predictions**: native MXFP4 routed experts, FP8 attention, BF16/FP32 KV, **exact FP32 prefill FFN AllReduce default**, `790/790` bit-identical greedy determinism, and **`10/10` needles recalled verbatim across 5%–95% of ~1M (`996,248`) tokens** with 100% bit-exact 3-turn determinism.
- **1.6×–7.5× faster than the initial SM120 port** (`C=1` **320 tok/s**, `C=4` **518 tok/s**, `C=64 @ 6K` **911 tok/s**, `4K needle` **0.75s**).
- **3.1×–11.4× faster at 64K–256K & full 1M context**: `256K` cold prefill in **33.9s (`7,557 tok/s`)**, `C=4 @ 256K` at **104 tok/s/stream**, `1M (996K)` cold prefill in **147.2s (`6,768 tok/s`)** and **324–341 tok/s** decode with **`0 GiB` swap growth**.
- **Full production OpenAI API + native vision**: `/v1/chat/completions`, `/v1/responses`, `/v1/models`, `/metrics`, tool calling, reasoning (`<think>`), and TP=4 native ViT + 3×3 Aligner vision on a ~67s boot.

![Step-by-Step Lossless SM120 Optimization Ladder](assets/progression_ladder.svg)

![Large-Scale Concurrency and Long-Context Gains](assets/scale_gains.svg)

*Full experiment log, discarded A/B experiments (including `io_uring O_DIRECT` vs `mmap`), and raw JSON receipts live in [docs/OPTIMIZATION_BACKLOG.md](docs/OPTIMIZATION_BACKLOG.md) and [results/](results/).*

---

## Measured Performance (`4× RTX PRO 6000 Blackwell sm_120a`, 125 GiB DDR5, PCIe Gen5 NVMe)

### 1. Core Progression (Initial SM120 Port → Final Lossless `EXP #8c`)

| Metric | Initial SM120 Port (`56b3560`) | **Final Lossless (`EXP #8c`)** | Speedup |
|---|---:|---:|---:|
| **`C=1` decode (`python` cold / warm)** | `187` / `205 tok/s` | **`303.1`** / **`320.1 tok/s`** | **1.56×–1.62×** |
| **`C=4` aggregate decode** | `68.6 tok/s` (`17.2`/str) | **`517.9 tok/s`** (**`129.5`/str**) | **7.55×** |
| **`C=8` aggregate decode** | `180.9 tok/s` (`22.6`/str) | **`549.9 tok/s`** (**`68.7`/str**) | **3.04×** |
| **`4K` needle end-to-end (`in=4433`)** | `7.01s` (`632 tok/s`) | **`0.750s`** (**`5,909 tok/s`**) | **9.35×** |
| **4-GPU PCIe Gen5 P2P AllReduce BW** | `4.78 GB/s/GPU` | **`44.32 GB/s/GPU`** | **9.27×** |

### 2. High-Concurrency (`C=1..64`) & Long-Context (`64K–1M`) Scale (`--max-num-seqs 64`)

| Suite | `EXP #7 io_uring` | `Pre-EXP #8 mmap` | **Final Lossless (`EXP #8c`)** | Gain vs `Pre-EXP #8` |
|---|---:|---:|---:|---:|
| `c1_6k` (`C=1` @ 6K) | `140.9 tok/s` (`401ms`) | `188.8 tok/s` (`234ms`) | **`221.8 tok/s` (`57.1 ms` TTFT)** | **+17.5% / 4.09× TTFT** |
| `c8_6k` (`C=8` @ 6K) | `286.3 tok/s` (`p95 2.90s`) | `302.0 tok/s` (`p95 3.19s`) | **`433.7 tok/s` (`p95 1.21s`)** | **1.44× / 2.63× TTFT** |
| `c16_6k` (`C=16` @ 6K) | `357.3 tok/s` (`p95 5.33s`) | `490.3 tok/s` (`p95 3.64s`) | **`608.3 tok/s` (`p95 1.75s`)** | **1.24× / 2.08× TTFT** |
| `c32_6k` (`C=32` @ 6K) | `342.3 tok/s` (`p95 14.98s`) | `530.9 tok/s` (`p95 8.46s`) | **`698.2 tok/s` (`p95 4.01s`)** | **1.32× / 2.11× TTFT** |
| `c64_6k` (`C=64` @ 6K) | `535.2 tok/s` (`p95 21.16s`) | `681.0 tok/s` (`p95 16.28s`) | **`911.4 tok/s` (`p95 7.89s`)** | **1.34× / 2.06× TTFT** |
| `NEEDLE CTX64K` cold prefill | `1,743 tok/s` (`36.7s`) | `2,007 tok/s` (`31.9s`) | **`6,130 tok/s` (`10.45s`)** | **3.05×** |
| `c8_64k` (`C=8` @ 64K) | `121.7 tok/s` (`24.0`/str) | `157.3 tok/s` (`28.1`/str) | **`381.8 tok/s` (`66.9`/str)** | **2.43×** |
| `NEEDLE CTX128K` cold prefill | `915 tok/s` (`141.0s`) | `958 tok/s` (`134.8s`) | **`7,237 tok/s` (`17.83s`)** | **7.56×** |
| `c8_128k` (`C=8` @ 128K) | `57.6 tok/s` (`13.2`/str) | `84.2 tok/s` (`15.5`/str) | **`331.3 tok/s` (`67.4`/str)** | **3.93×** |
| `NEEDLE CTX256K` cold prefill | `649 tok/s` (`394.2s`) | `664 tok/s` (`385.6s`) | **`7,557 tok/s` (`33.87s`)** | **11.39×** |
| `c4_256k` (`C=4` @ 256K) | `34.2 tok/s` (`14.9`/str) | `35.9 tok/s` (`16.3`/str) | **`233.1 tok/s` (`104.0`/str)** | **6.49×** |
| **`1M` 10-Needle (`996,248` tok)** | — | — | **`6,768 tok/s` cold / `340.9 tok/s` decode** | **`10/10` needles, 100% bit-exact** |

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
# Default lossless recipe (mmap Engram + 1M GDDR7 KV residency + exact FP32 prefill AllReduce)
DS_ENGRAM_BACKEND=mmap DS_KV_VRAM_MAX_TOKS=1048576 \
  ./target/release/ds serve --host 0.0.0.0 --port 8000 --max-num-seqs 64
```

Or package into the self-contained Docker image ([deploy/Dockerfile](deploy/Dockerfile)):

```bash
docker build -f deploy/Dockerfile -t ds-sm120:latest .
docker run --rm --gpus all --ipc=host --security-opt seccomp=unconfined \
  -v /path/to/huggingface:/mnt/nvme2/huggingface:ro \
  -v /path/to/cache:/root/.cache/vllm \
  -p 127.0.0.1:8000:8000 \
  -e DS_KV_VRAM_MAX_TOKS=1048576 \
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
- **Parallel Rayon Engram Gather + AVX-512BW Dequant (`crates/ds-engram`)**: Default parallel `mmap` + `POSIX_FADV_WILLNEED` for `5.72 GiB` scales (outperforming opt-in `DS_ENGRAM_BACKEND=uring` `O_DIRECT` by `+27%`–`+55%` on 125 GiB host RAM due to dynamic ~90 GiB OS page cache).
- **TP=4 Vision Broadcast & Cross-Image Prefix Isolation (`crates/ds-engine/src/vision.rs`, `tp4.rs`, `scheduler.rs`)**: Broadcasts portable pinned UVA ViT + 3×3 Aligner embeddings to all 4 ranks and isolates image spans from token-only prefix matching.

---

## Credits & Upstream

- Forked and ported from Tobi Lütke's [`tobi/dgx-station-autoresearch`](https://github.com/tobi/dgx-station-autoresearch) (`ds-*` Rust + CUDA engine, TLA+ protocol specs, DSpark-5 speculative decoding, Monoio `io_uring` server, and native DeepSeek-V4.1 frontend/vision).
- Benchmark suite structure modeled after [`ixobert/qwen4-35b-a3b-fp8-sm120-rtx-pro-6000`](https://github.com/ixobert/qwen4-35b-a3b-fp8-sm120-rtx-pro-6000).
