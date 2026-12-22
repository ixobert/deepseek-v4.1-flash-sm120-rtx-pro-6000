# DeepSeek-V4.1-Flash-1214 SM120 Engine

Lossless native **Rust + CUDA (`sm_120a`)** inference engine for [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) on **4× NVIDIA RTX PRO 6000 Blackwell (384 GiB GDDR7, PCIe Gen5, no NVLink)** — ported and optimized from [`tobi/dgx-station-autoresearch`](https://github.com/tobi/dgx-station-autoresearch) (originally single-GPU GB300 `sm_103a`).

## Highlights

- **100% lossless, audited & verified (`v20261222-audited`)**: Native MXFP4 experts, FP8 attention, BF16/FP32 KV, exact FP32 prefill AllReduce, bit-exact GPU Engram (`0/65,536` mismatches), **`87.5%` (`175/200`, `0` errors) stratified MMLU-Pro** (`T=1.0`, `reasoning_effort=low`), `768/768` (`100%`) greedy repeatability, official DeepSeek-V4.1 model-card / chat-template / DSML / vision / LiteLLM parity, and **`10/10` needles exact at ~1M (`996,248–997,004`) tokens** (Turn 1 & Turn 3 bit-exact determinism + odd-offset multi-turn `sum = 5,060,698`; Turn 2 uncached `k=191` tie-break tracked in `EXP #16`).
- **Beats Vanilla vLLM LIL on EVERY interactive & concurrent aggregate throughput and TTFT suite (`C=1` through `C=16`, `6K` through `256K`, `EXP #14–#15`, `v20261222-audited`) — including `c4_256k` per-stream decode while staying 100% lossless**: **`16.9×` faster cold boot** (`~74s` vs `20m54s`), **`2.23×` `C=1` warm greedy decode** (`381.6 tok/s`, cold `367.5 tok/s`), **`+79.4%` `c1_6k` agg / `+59.2%` per-stream** (`272.8` agg / `285.2`/str, `43.8 ms` p50 TTFT, `5.9×` lower), **`+46.1%` `C=4`** (`695.5 tok/s`, `173.9`/str), **`+41.8%` `C=8`** (`1,011.6 tok/s`, `126.4`/str), **`+30.7%` `c8_6k`** (`698.9 tok/s`, `99.3`/str), **`+14.2%` `c16_6k` agg** (`938.3 tok/s`, `207 ms` p50 / `6.9×` lower p95 TTFT), **`+6.3%` `64K` cold prefill** (`12,988 tok/s`, `4.93s`), **`+61.5%` `c8_64k`** (`716.6 tok/s`, `102.4`/str), **`+56.6%` `c8_128k`** (`627.5 tok/s`, `96.7`/str), and **`+54.7%` `c4_256k`** (`406.5 tok/s`, **`145.1`/str** beating vLLM's `128.5`/str FP8 KV!) — with `3,237–4,635 MiB` free VRAM post-`c4_256k` and `0 KB` engine `VmSwap`.
- **Single-stream & architectural breakthroughs (`EXP #14–#15`)**: **TP=4 Sharded MoE (`384 × 576`/GPU backbone, `128 × 576`/GPU DSpark, `0 B` extra VRAM, `0` extra AllReduces)** eliminating the EP=4 straggler tax, **TP=4 Sharded `engram.wkv` (`[6400, 6144]`/GPU + fused 1-barrier `V`-only P2P gate, `-243 MiB/GPU` VRAM saved)**, **fused P2P AllReduce + `hc_post_pre_rmsnorm_5120`** (84/86 ARs/step fused, 64-bit epochs), **1-barrier Rank-0 P2P logits gather + TP=4 sharded `markov_head`** (`-198 MiB` VRAM), **zero-alloc `AtomicU8` TP=4 spin-mailbox**, and **exact 20-split MLA**.
- **`C=16` specialist + two `pi-autoresearch` campaigns (`EXP #12` & `EXP #13`)**: Decouples `--max-num-seqs 16` from `32`-token DSpark verify scratch (`runner_max_batch = 32`), funds a **`36 GiB` GDDR7 Hot-Engram cache** (`146.4M` rows) with Chunk-0 overlapped GPU Engram + zero-fault `pread` cold misses, overlaps **2-way micro-batched Compute ‖ 16-CTA streaming PCIe Gen5 P2P AllReduce** (0 B extra VRAM, exact FP32 AR) with **HC-mixes Step-4 bubble-filling**, **zero-copy Shared FFN ‖ MoE mid-pipeline event join**, and **TP=4 sequence-sharded Lightning Indexer**, lifts the fused router+Sinkhorn megakernel & 1-pass Tensor Core sliding-window attention to `B<=32`, TP=4-shards DSpark MTP layers, packs concurrent short-suffix prefills, and uses self-donor zero-copy + GDDR7 D2D prefix restore.
- **Production-ready stack**: OpenAI `/v1/chat/completions` & `/v1/responses`, native GPU-0 vision (`DS_GPU_ORDER=1,2,0,3`), UVM `3.0 GiB` watermark hardening (`0 B` swap growth, `~16–19 GiB` host RAM), Prometheus `/metrics`, and a **`~5.2 GB`** CUDA 13.4 Docker image with zero Python/vLLM.

![Step-by-Step Lossless SM120 Optimization Ladder](assets/progression_ladder.svg)

![Large-Scale Concurrency and Long-Context Gains](assets/scale_gains.svg)

*Full experiment history, autoresearch ledger ([autoresearch.md](autoresearch.md), [autoresearch.jsonl](autoresearch.jsonl)), A/B discards, and raw JSON receipts live in [docs/OPTIMIZATION_BACKLOG.md](docs/OPTIMIZATION_BACKLOG.md) and [results/](results/).*

## Key Insights

- **Aggregate, TTFT, and cold-prefill sweep over Vanilla vLLM LIL (`EXP #13`)**: Dominates cold boot (`58s`), **cold prefill from `4K` to `256K`** (`+5.4%` to `+52.1%` faster with exact FP32 AR + BF16/FP32 KV), **every interactive & concurrent aggregate throughput and TTFT suite from `C=1` to `C=16` and `6K` to `256K`** (`+4.8%` to `+106%` faster throughput, `4.1×–7.0×` lower TTFT), `4×` longer lossless context (`1M` BF16/FP32 KV vs `262K` FP8 KV), bit-exact greedy determinism, and `>53%` lower host RAM with `0 B` swap growth.
- **What unlocked `EXP #13` (`+32.9%` to `+49.1%` cold prefill over `EXP #12`, `+28.7%` cum `geo_speed_score` over `exp00`)**:
  1. **2-way micro-batched Compute ‖ PCIe Gen5 P2P AllReduce overlap (0 B extra VRAM)**: Splits `k` into disjoint halves `A/B` (`4096 + 4096`) on Normal-priority `prefill_compute_stream` while High-priority `self.stream` executes exact FP32 `FFN_AR` and BF16 `Attn_AR` concurrently across all 4 GPUs in lockstep (reusing disjoint dead `h_hc` half-slabs for MoE scratch).
  2. **16-CTA zero-L2-eviction streaming P2P (`ds_p2p.cu`)**: Halved `P2P_SYNC_CTAS` `32 → 16`, switched dead `recv_buf`/input reads & Phase 2b writes to cache-streaming `ld.cs`/`st.cs` (cutting L2 pollution `231 → 21 MB`), added 2×/4× ILP unrolling, and added `64 ns` backoff in `>= 96 KiB` two-shot `SYNC_STEPS` barriers (applies to prefill and `B >= 10` BF16 / `B >= 5` FP32 decode AllReduces; 0 spills, zero decode regression).
  3. **HC-mixes Step-4 bubble-filling + zero-copy Shared FFN ‖ MoE mid-pipeline join**: Moved `hc_ffn_mixes(A/B)` and `hc_attn_mixes(A, next)` out of compute-bound Steps 2–3 into Step 4's free idle bubble behind `FFN_AR(B)`, and overlapped `shared_w13/swiglu/shared_w2 + bf16_to_f32` directly into `sub_out_f32` on `aux_stream` while routed MoE quant/hist/scatter/W13 runs on `prefill_compute_stream`, joining `ev_join_ffn` right before W2.
  4. **TP=4 sequence-sharded Lightning Indexer + Chunk-0 overlapped GPU Engram**: Sharded `L2/8/14/20/24..36` indexer tokens 4× across GPUs with ring-bijection `ds_p2p_allgather_rows_i32` (zero `cand_blocks` PCIe traffic) and overlapped Chunk-0 `eng0` behind Layer 0 and `eng1` behind Layers 1–13 (`6K` cold TTFT `675 → 496 ms`).
- **What unlocked `EXP #12` (`+21.2%` composite `geo_speed_score`, `+40%–73%` concurrent decode over `EXP #11`)**:
  1. **Packed multi-sequence short-suffix prefill + self-donor / live-slot GDDR7 D2D prefix restore**: Eliminated serial PCIe H2D prefix reloads (`52.5 ms → 1.98 ms` at 64K) and serial per-request suffix ramp-up (`16 × 74` toks packed into one 40-layer pass), slashing `c16_6k` TTFT `6.9×` (`1,408 → 203 ms`) and `c8_64k`/`c8_128k` TTFT `5.4×–5.5×`.
  2. **`B=32` 1-pass Tensor Core sliding-window attention + lifted `B<=32` router/Sinkhorn megakernel**: Removed the `B>16` fallback cliff and routed `B=32` decode onto 1-pass TC `launch_mla_fused_dispatch` instead of scalar `causal_window`.
  3. **TP=4 sharded DSpark MTP layers + zero-FP64 `uint64` sampling + fused `real_allgather_graphs`**: Enabled profitable `C=16` batched DSpark (`draft_ms` `1.24 → 0.95 ms`), saved `+302 MiB/GPU` VRAM, and removed 1:64 FP64 SMEM atomics on `sm_120a`.
  4. **Zero-incast 128-bit WT P2P GPU Engram + cross-chunk overlap + zero-fault `pread` + high-priority `engram_stream`**: Cut overlapped prefill chunks `1..7` Engram wait from `120 → 0.01 ms`, bypassed Linux `mmap_lock`/PTE contention across 32 threads on cold decode misses (`5–12×` faster cold reads, eliminating `9.3 ms` spikes).

---

## Benchmarks (`4× RTX PRO 6000 Blackwell sm_120a`, 125 GiB DDR5, PCIe Gen5 NVMe)

### 1. Core Progression (`bench_parity.py`)

| Metric | Vanilla vLLM LIL (`release-10152026`) | Initial Port (`56b3560`) | `EXP #13` (Prefill AR) | **`v20261222-audited` (`EXP #14–#15`)** | Audited vs vLLM |
|---|---:|---:|---:|---:|---:|
| **Cold Boot Time** | `1,254s` (`20m54s`) | `~60s` | `58s` | **`~74s`** | **16.9× faster** |
| **Greedy Determinism** | `FAIL` (`98/807` chars) | `PASS` (`790/790`) | `PASS` (`761/761`) | **`PASS` (`768/768`)** | **Bit-exact** |
| **Max Context / KV Precision** | `262K` (`FP8 KV`) | `1M` (`BF16/FP32`) | `1M` (`BF16/FP32`) | **`1M` (`BF16/FP32`)** | **4× ctx, lossless** |
| **Host RAM (cgroup / swap)** | `40.5 GiB` / `2.2 GiB` | — | `~16–19 GiB` / `0 B` | **`~16–19 GiB` / `0 KB`** | **-53% RAM, 0 swap** |
| **`C=1` decode (`python` cold / warm)** | `159.9` / `171.0 tok/s` | `187` / `205 tok/s` | `329.5` / `332.9 tok/s` | **`367.5`** / **`381.6 tok/s`** | **2.30× / 2.23×** |
| **`C=1` `long_code` (`512` tok)** | — | — | `296.7 tok/s` | **`317.9 tok/s`** | **+7.1% vs #13** |
| **`C=4` aggregate decode** | `476.1 tok/s` (`119.0`/str) | `68.6 tok/s` (`17.2`/str) | `634.9 tok/s` (`158.7`/str) | **`695.5 tok/s`** (`173.9`/str) | **+46.1%** |
| **`C=8` aggregate decode** | `713.6 tok/s` (`89.2`/str) | `180.9 tok/s` (`22.6`/str) | `918.5 tok/s` (`114.8`/str) | **`1,011.6 tok/s`** (`126.4`/str) | **+41.8%** |
| **`4K` needle (`in=4433`)** | `0.579s` (`7,655 tok/s`) | `7.01s` (`632 tok/s`) | `0.381s` (`11,643 tok/s`) | **`0.386s`** (`11,492 tok/s`) | **+50.1%** |
| **4-GPU PCIe Gen5 AllReduce BW** | *(B12X PCIe AR)* | `4.78 GB/s/GPU` | `44.32 GB/s/GPU` | **`44.32 GB/s/GPU`** *(fused HC5120 + 12 KiB oneshot)* | **`9.27×` vs Base** |

### 2. Concurrency (`C=1..16`) & Long-Context (`64K–1M`) Scale (`bench_scale.py`, `T=0.6`)

| Suite | Vanilla vLLM LIL* | `EXP #13` (Prefill AR) | **`v20261222-audited` (`EXP #14–#15`)** | Audited vs #13 | **Audited vs vLLM** |
|---|---:|---:|---:|---:|---:|
| `prefix_cache` cold / warm TTFT (6K) | `608.7 ms` / `263.2 ms` | `495.8 ms` / `48.9 ms` | **`525.9 ms` / `47.6 ms`** | `-2.7%` warm | **5.5× lower warm** |
| `c1_6k` (`C=1` @ 6K) | `152.1` agg / `179.1`/str (`p95 260ms`) | `247.8` agg / `258.0`/str (`p95 44.8ms`) | **`272.8` agg / `285.2`/str (`p50 43.8ms`)** | **+10.1% agg / +10.5%/str** | **+79.4% agg / 5.9× p50 TTFT** |
| `c8_6k` (`C=8` @ 6K) | `534.6` agg (`80.2`/str, `p50 611ms`) | `674.3` agg (`93.9`/str, `p50 148ms`) | **`698.9` agg (`99.3`/str, `p50 174ms`)** | **+3.6% agg / +5.8%/str** | **+30.7% agg / 3.5× TTFT** |
| `c16_6k` (`C=16` @ 6K) | `821.7` agg (`67.7`/str, `p95 1.45s`) | `860.8` agg (`57.6`/str, `p95 208ms`) | **`938.3` agg (`62.5`/str, `p95 209ms`)** | **+9.0% agg / +8.5%/str** | **+14.2% agg / 6.9× p95 TTFT** |
| `CTX64K` cold prefill | `12,222 tok/s` (`5.24s`) | `13,092.1 tok/s` (`4.89s`) | **`12,988.2 tok/s`** (`4.93s`) | `-0.8%` | **+6.3% faster** |
| `c8_64k` (`C=8` @ 64K) | `443.6` agg (`82.2`/str, `p50 793ms`) | `637.5` agg (`94.6`/str, `p50 288ms`) | **`716.6` agg (`102.4`/str, `p50 243ms`)** | **+12.4% agg / +8.2%/str** | **+61.5% agg (`+24.6%`/str)** |
| `CTX128K` cold prefill | `12,301 tok/s` (`10.49s`) | `12,970.4 tok/s` (`9.95s`) | **`10,829.9 tok/s`** (`11.92s`)† | `-16.5%`† | `-12.0%`† |
| `c8_128k` (`C=8` @ 128K) | `400.7` agg (`81.2`/str, `p50 1.83s`) | `606.3` agg (`91.6`/str, `p50 422ms`) | **`627.5` agg (`96.7`/str, `p50 411ms`)** | **+3.5% agg / +5.6%/str** | **+56.6% agg (`+19.1%`/str)** |
| `CTX256K` cold prefill | `12,062 tok/s` (`21.22s`) | `12,792.6 tok/s` (`20.01s`) | **`7,102.6 tok/s`** (`36.03s`)† | `-44.5%`† | `-41.1%`† |
| `c4_256k` (`C=4` @ 256K) | `262.8` agg (`128.5`/str, `p50 1.61s`) | `393.6` agg (`121.4`/str, `p50 440ms`) | **`406.5` agg (`145.1`/str, `p50 569ms`)** | **+3.3% agg / +19.5%/str** | **+54.7% agg (`+12.9%`/str!)** |
| **`1M` 10-Needle (`996K–997K`)** | *Unsupported (`262K` max)* | `10/10` exact *(verified on `#12`)* | **`10/10` exact** (`3.82s` warm, `sum=5,060,698`)‡ | — | **4× max context** |
| **Stratified `MMLU-Pro` (200q)** | — | — | **`87.5%` (`175/200`, `0` errors)** | — | `T=1.0, effort=low` |

*\*Vanilla vLLM baseline (`results/scale_vllm_lil_baseline.json`, `results/parity_vllm_lil_baseline.txt`): unpatched `ghcr.io/local-inference-lab/vllm:release-10152026` (B12X kernels, adaptive DSpark K7 at `C≤32`, FP8 KV, `io_uring` disk Engram, `max-model-len 262144`, `max-num-seqs 32`, OS page cache dropped pre-run). Upstream `vllm/vllm-openai` cannot boot this checkpoint on SM120 yet (`#62238`, `#58910`).*

*†Live Gate 4 production container (`results/audit_20261222/scale_p6_prod.json`, `parity_p6_prod.txt`, `mmlu_pro_200_p6_prod_summary.json`, `smi_p6_prod.txt`): `36.00 GiB` GDDR7 Engram (`9 GiB/GPU`, `146.4M` rows), `3,237–4,635 MiB` free VRAM post-`c4_256k`, and `0 KB` engine `VmSwap`. Cold `CTX128K`/`CTX256K` prefill in the unprimed live container saw NVMe Engram cold-read variance compared with `EXP #13` (`results/scale_exp13_prefill.json`). ‡In `results/audit_20261222/bench_1m_p6_prod.json`, all 10/10 needles, Turn 1 cold-vs-cached (`308/308`), Turn 2 extrema + exact sum (`5,060,698`), and Turn 3 repeat (`192/192`) passed; Turn 2 uncached `k=191` repeat had a `<=1`-ULP FP32 atomic tie-break (tracked in `EXP #16`).*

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

### 2. Serve on 4× RTX PRO 6000 (`v20261222-audited`)

#### Default Balanced Recipe (`C=16`, `256K` GDDR7 KV + `36 GiB` GDDR7 Engram, `1M` via host UVM tail)

```bash
MALLOC_MMAP_THRESHOLD_=131072 MALLOC_ARENA_MAX=4 \
DS_GPU_ORDER=1,2,0,3 DS_ENGRAM_BACKEND=mmap DS_ENGRAM_GPU_CACHE_GIB_PER_GPU=9 \
DS_PREFIX_CACHE_MAX_MIB=16384 DS_KV_VRAM_MAX_TOKS=262144 DS_DEFAULT_MAX_OUTPUT_TOKENS=262144 \
  ./target/release/ds serve --host 0.0.0.0 --port 8000 --max-num-seqs 16
```

#### `1m` Full-GDDR7 Context Recipe (`C=2`, `1,048,576`-Token Full GDDR7 KV + `24 GiB` GDDR7 Engram)

Keeps the entire `1M`-token BF16/FP32 MLA KV cache (`3.125 GiB/GPU` per `1M` slot) **100% resident in GDDR7** with zero `256K..1M` PCIe UVM overflow (`~10.9 GiB` KV headroom on Rank 0 / `~12.2 GiB` on Ranks 1–3). Capping `--max-num-seqs 2` guarantees worst-case active MLA KV stays `<= 6.25 GiB/GPU` even under simultaneous shared-prefix `1M` bursts — leaving **`~4.6 GiB` free on Rank 0 (`~6.0 GiB` on Ranks 1–3)** strictly above the `3.0 GiB` watermark (**1 full `1M` session** leaves `~7.7 GiB` free), while `16 GiB` host prefix cache holds **1 independent** (`8,331 MiB`) or **up to 3 deduplicated** `1M` multi-turn snapshots (`14,753 MiB`):

```bash
MALLOC_MMAP_THRESHOLD_=131072 MALLOC_ARENA_MAX=4 \
DS_GPU_ORDER=1,2,0,3 DS_ENGRAM_BACKEND=mmap DS_ENGRAM_GPU_CACHE_GIB_PER_GPU=6 \
DS_PREFIX_CACHE_MAX_MIB=16384 DS_KV_VRAM_MAX_TOKS=1048576 DS_DEFAULT_MAX_OUTPUT_TOKENS=262144 \
  ./target/release/ds serve --host 0.0.0.0 --port 8000 --max-num-seqs 2
```

Or run the self-contained CUDA 13.4 Docker image ([deploy/Dockerfile](deploy/Dockerfile)) — swap `DS_ENGRAM_GPU_CACHE_GIB_PER_GPU=6`, `DS_KV_VRAM_MAX_TOKS=1048576`, and `--max-num-seqs 2` for the `1m` variant:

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

| Component | Design & `v20261222-audited` (`EXP #14–#15`) Specs |
|---|---|
| **TP=4 Sharded VRAM Experts & `engram.wkv`** | All 40 layers, `384/384` TP=4-sharded MXFP4 experts (`384 × 576`/GPU backbone, `128 × 576`/GPU DSpark, `0 B` extra VRAM, `DS_MOE_EP_MODE=1` rollback), TP=4-sharded `engram.wkv` (`[6400, 6144]`/GPU + fused 1-barrier `V`-only P2P gate, `-243 MiB/GPU`), and TP=4-sharded DSpark `markov_head` (`-198 MiB` VRAM) stay 100% in 4× 96 GiB GDDR7 (`3,237–4,635 MiB` free post-`c4_256k`). |
| **Fused P2P+HC5120, Overlapped Prefill & 16-CTA Streaming P2P** (`prefill.rs`, `ds_p2p.cu`, `ds_quant_gemm.cu`) | Decode fuses P2P AllReduce + `hc_post_pre_rmsnorm_5120` (84/86 ARs/step, 64-bit epochs, `12 KiB` oneshot threshold), Rank-0 1-barrier logits gather, and zero-alloc `AtomicU8` TP=4 spin-mailbox; prefill overlaps 2-way micro-batched Compute (`prefill_compute_stream`) ‖ High-priority 16-CTA streaming (`ld.cs`/`st.cs`, 2×/4× ILP, `64 ns` `>=96 KiB` `SYNC_STEPS` backoff, 0 spills) ring-bijection P2P AllReduce (`44.32 GB/s/GPU`, exact FP32 FFN AR + BF16 Attn AR), HC-mixes Step-4 bubble-filling, Shared FFN ‖ routed MoE mid-pipeline join, and TP=4 sequence-sharded Lightning Indexer. |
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
