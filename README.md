# DeepSeek-V4.1-Flash-1214 SM120 Engine

Native **Rust + CUDA (`sm_120a`)** inference engine for [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) on **4× NVIDIA RTX PRO 6000 Blackwell** (384 GiB GDDR7, PCIe Gen5, no NVLink). Ported and optimized from [`tobi/dgx-station-autoresearch`](https://github.com/tobi/dgx-station-autoresearch).

## Highlights

- **Lossless and audited (`v20261222`):** Native MXFP4 experts, FP8 attention, and BF16/FP32 KV up to 1M tokens — **87.5% on MMLU-Pro** (175/200, 0 errors), a bit-exact greedy repeat gate (768/768), and **10/10 needles at ~1M tokens**.
- **Faster than vLLM across the board:** Up to **2.23×** faster single-stream decode, **14–79%** higher concurrent throughput, **3–7×** lower TTFT, and **16.9×** faster cold boot (~74s vs. 21m).
- **Official API & vision parity:** Matches the official DeepSeek-V4.1 chat template, reasoning effort controls, DSML tool parsing, 262K default output cap, and native GPU-0 vision. One known gap: images that need a resize are not pixel-identical to the official preprocessing ([limits](#known-limits)).
- **Two memory profiles:** Balanced `C=16` default (256K GDDR7 KV + 36 GiB GPU Engram) and a `1m` specialist (`C=2`, full 1M KV resident in GDDR7 with zero UVM overflow).
- **Zero Python runtime:** Self-contained ~5.2 GB CUDA 13.4 Docker image serving `/v1/chat/completions`, `/v1/responses`, and `/metrics` with zero swap usage.
- **Repeatable and steady under mixed traffic (`main`, 2026-12-24):** A request computed from scratch returns the same result every time, and running text streams keep their turns while a new image or a long prompt is processed. See [Mixed Traffic and Repeatability](#mixed-traffic-and-repeatability).

![Vanilla vLLM vs. Lossless SM120 Optimization Ladder](assets/progression_ladder.svg)

![Scale and Long-Context Throughput vs. Vanilla vLLM](assets/scale_gains.svg)

*Full kernel history, A/B discards, and raw JSON receipts live in [docs/OPTIMIZATION_BACKLOG.md](docs/OPTIMIZATION_BACKLOG.md), [autoresearch.md](autoresearch.md), and [results/](results/).*

---

## Latency, Quality & Long-Context Summary

Throughput bars are shown above; this table covers boot time, quality, TTFT, cold prefill, and 1M context on `4× RTX PRO 6000` (125 GiB DDR5, PCIe Gen5 NVMe).

| Metric | Vanilla vLLM LIL* | `ds-sm120` (`v20261222`)† | Delta |
|---|---:|---:|---:|
| Cold boot time | 20m 54s (1,254s) | **~74s** | **16.9× faster** |
| Greedy repeatability | Fail (98/807 chars) | **Pass (768/768)** | **Bit-exact** |
| Max context / KV dtype | 262K (FP8 KV) | **1M (BF16/FP32 KV)** | **4× ctx, lossless** |
| Stratified MMLU-Pro (200q) | — | **87.5% (175/200)** | `T=1.0`, `effort=low` |
| Host RAM / swap | 40.5 GiB / 2.2 GiB | **~16–19 GiB / 0 KB** | **-53% RAM, 0 swap** |
| 6K warm prefix TTFT | 263.2 ms | **47.6 ms** | **5.5× lower** |
| `c1_6k` / `c16_6k` TTFT | 258.6 ms p50 / 1.45s p95 | **43.8 ms p50 / 209 ms p95** | **5.9× / 6.9× lower** |
| `c8_64k` / `c8_128k` p50 TTFT | 793 ms / 1.83s | **243 ms / 411 ms** | **3.3× / 4.5× lower** |
| `c4_256k` p50 TTFT | 1.61s | **569 ms** | **2.8× lower** |
| Cold prefill (`4K` / `64K`) | 7.7k / 12.2k tok/s | **11.5k / 13.0k tok/s** | **+50% / +6.3%** |
| Cold prefill (`128K` / `256K`) | 12.3k / 12.1k tok/s | **10.8k / 7.1k tok/s**‡ | Cold NVMe Engram |
| 1M 10-needle (`996K–997K`) | Unsupported | **10/10 exact** (`3.82s` warm) | Exact sum `5,060,698`§ |

*\*Unpatched `ghcr.io/local-inference-lab/vllm:release-10152026` (B12X, FP8 KV, `max-model-len 262144`, `results/scale_vllm_lil_baseline.json`). Upstream vLLM cannot boot this checkpoint on SM120 yet (`#62238`, `#58910`).*
*†Live production receipts in [results/audit_20261222/](results/audit_20261222/) (`3,237–4,635 MiB` free VRAM post-`c4_256k`). ‡Unprimed live container saw NVMe Engram variance (`EXP #13` hit `13.0k` / `12.8k` warm). §Turn 1 & Turn 3 bit-exact; Turn 2 (uncached `k=191`) differed in a tie-break, attributed in `EXP #16` to the unordered MoE sum. That sum is fixed on `main` (`aaf6740`); the 1M run was not repeated.*
*This table is `v20261222`. `c37fd01` (2026-12-24) re-measured only the 6K and 64K rows: see the next section.*

---

## Mixed Traffic and Repeatability

Changes on `main` since `v20261222`, measured on the same host on 2026-12-23 and 2026-12-24. Receipts and method: [results/audit_20261224/](results/audit_20261224/).

| Change | Effect | Setting |
|---|---|---|
| Draft model re-syncs after a partial prefix restore (`898741f`) | Prompts sharing a cached header: 1 stream 193 → 281 tok/s, 6 streams 510 → 650 tok/s | — |
| Prefix-cache huge pages only when the kernel will not stall on them (`84c1c2f`) | New 5K prompt on a host with fragmented memory: the step that saves it to the prefix cache, p90 1,625 → 181 ms | `DS_PREFIX_THP=0` or `1` overrides the check |
| Tensor Core attention in the image encoder (`3d6efd5`) | New 1344×1344 image: encoder 1,600 → 97 ms | — |
| Image encode in slices of whole ViT layers (`3fc94a6`) | Text streams keep their turns while an image is encoded | `DS_VISION_SLICE_MS`, default `8` |
| Long prompts computed in turns (`0ac7d0d`) | Text streams keep their turns while a long prompt is computed | `DS_PREFILL_TURN_MAX_TOKENS`, default off |
| Prefill MoE rows summed in routing order (`aaf6740`, `EXP #16`) | The same request from scratch gives the same result: 22 of 22 prompts of 63 to 12,464 tokens, across engine restarts. Before: 2 of 22, with every prompt of 64 or more tokens differing from run to run | `DS_PREFILL_MOE_ATOMIC=1` restores the old sum |

Longest stall of running text streams while another request arrives, before and after the last three changes (`217ff86` → `c37fd01` with `DS_VISION_SLICE_MS=48 DS_PREFILL_TURN_MAX_TOKENS=4096`):

| Arriving request | Before | After |
|---|---:|---:|
| 1 new image | 256–257 ms | **161 ms** |
| 9 new images in one request | 1,503 ms | **474 ms** |
| New 12K-token prompt | 946–1,004 ms | **346–454 ms** |
| New 60K-token prompt | 1,678 ms | **632 ms** |

*One run per build for the 9-image and 60K rows and for the 1-image `After` figure; two runs for the rest.*

**Cost.** Decode throughput is unchanged (`c1_6k` 256–271 tok/s, `c16_6k` 959–971 tok/s over three runs). Image requests beside text streams finish 4–34% later. In one run per build, cold prefill read about 5% lower (64K: 13.0k → 12.4k tok/s) and first token under concurrent arrivals was later (`c8_64k` p50 268 → 323 ms); the cause of neither was isolated.

### Known limits

- **State still matters.** A result depends on how much of the prompt came from the prefix cache, on which other requests share a pass, and on the turn setting. Each case is repeatable.
- **Image resize.** Images that need a resize differ from the official preprocessing in some pixel values; grids and padding match. Answers on 50 reading images were identical with the engine's resize and with the official one. Not fixed.
- **Not re-measured on `c37fd01`:** MMLU-Pro, 128K/256K, 1M, the `1m` profile and the vLLM comparison.

---

## How It Works

- **TP=4 sharded MoE & Engram:** Shards all 384 experts (`384×576`/GPU) and Engram projections across all 4 GPUs to remove EP stragglers and save 243 MiB/GPU.
- **PCIe Gen5 ring-bijection P2P:** Reaches 44.3 GB/s/GPU without NVLink, fuses decode AllReduces with residual RMSNorm, and overlaps prefill compute with AllReduce.
- **36 GiB GPU Hot-Engram cache:** Holds the hottest 146M n-gram rows in GDDR7 and uses zero-fault `pread` for cold NVMe misses.
- **TP=4 batched DSpark-5 drafting:** Runs speculative decoding up to `C=16` with fast integer sampling and a single-barrier rank-0 logits gather.
- **GPU-local prefix reuse & UVM guardrails:** Restores cached prefixes via GDDR7 copy, runs ViT vision on the coolest GPU, and reclaims idle KV above a 3 GiB free-VRAM watermark.
- **Turn-based prefill beside decode:** Image encodes run in slices of whole ViT layers and long prompts in near-equal chunks, each one scheduler turn, so decode steps run in between. Prefill sums routed experts in routing order, without FP32 atomics.

---

## Quick Start

### 1. Build & Test (CUDA 13.x, Rust nightly, `sm_120a`)

```bash
mkdir -p models
ln -s /path/to/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/<rev> \
      models/deepseek-4.1-flash-1214

cargo build --release --bin ds

# Unit and CUDA kernel tests
cargo test --release -p ds-weights
cargo test --release -p ds-cuda -- --test-threads=1
cargo test --release -p ds-engram
cargo test --release -p ds-engine --lib scheduler::tests
cargo test --release -p ds-engine --lib engram_gpu
```

### 2. Serve on 4× RTX PRO 6000

**Default balanced profile (`C=16`, 256K GDDR7 KV + 36 GiB GPU Engram, 1M via UVM tail):**

```bash
MALLOC_MMAP_THRESHOLD_=131072 MALLOC_ARENA_MAX=4 \
DS_GPU_ORDER=1,2,0,3 DS_ENGRAM_BACKEND=mmap DS_ENGRAM_GPU_CACHE_GIB_PER_GPU=9 \
DS_PREFIX_CACHE_MAX_MIB=16384 DS_KV_VRAM_MAX_TOKS=262144 DS_DEFAULT_MAX_OUTPUT_TOKENS=262144 \
DS_VISION_SLICE_MS=48 DS_PREFILL_TURN_MAX_TOKENS=4096 \
  ./target/release/ds serve --host 0.0.0.0 --port 8000 --max-num-seqs 16
```

`DS_VISION_SLICE_MS` and `DS_PREFILL_TURN_MAX_TOKENS` are the mixed-traffic settings measured above. Unset, images are encoded in 8 ms slices and long prompts in chunks of up to 8,192 tokens. With `DS_PREFILL_TURN_MAX_TOKENS=4096`, a prompt with more than 4,096 tokens left to compute is cut into near-equal chunks of 2,048 to 4,096 tokens.

**`1m` full-GDDR7 profile (`C=2`, full 1M KV in GDDR7 + 24 GiB GPU Engram):**

Each 1M slot uses 3.125 GiB/GPU of KV; capping `C=2` keeps worst-case active KV at ≤6.25 GiB/GPU (~4.6 GiB free on Rank 0 above the 3 GiB watermark). The 16 GiB host prefix cache holds 1 independent (8.1 GiB) or up to 3 deduplicated 1M snapshots (14.4 GiB).

```bash
MALLOC_MMAP_THRESHOLD_=131072 MALLOC_ARENA_MAX=4 \
DS_GPU_ORDER=1,2,0,3 DS_ENGRAM_BACKEND=mmap DS_ENGRAM_GPU_CACHE_GIB_PER_GPU=6 \
DS_PREFIX_CACHE_MAX_MIB=16384 DS_KV_VRAM_MAX_TOKS=1048576 DS_DEFAULT_MAX_OUTPUT_TOKENS=262144 \
  ./target/release/ds serve --host 0.0.0.0 --port 8000 --max-num-seqs 2
```

**Docker ([deploy/Dockerfile](deploy/Dockerfile)):**

Swap `DS_ENGRAM_GPU_CACHE_GIB_PER_GPU=6`, `DS_KV_VRAM_MAX_TOKS=1048576`, and `--max-num-seqs 2` for the `1m` profile, and drop `DS_VISION_SLICE_MS` and `DS_PREFILL_TURN_MAX_TOKENS`, which are untested there.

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
  -e DS_DEFAULT_MAX_OUTPUT_TOKENS=262144 \
  -e DS_VISION_SLICE_MS=48 \
  -e DS_PREFILL_TURN_MAX_TOKENS=4096 \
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
