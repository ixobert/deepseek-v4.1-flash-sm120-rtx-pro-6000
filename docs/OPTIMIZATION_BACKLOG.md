# `ds-sm120` Lossless Optimization Log & Backlog

Hardware target: `sfuture` — **4× NVIDIA RTX PRO 6000 Blackwell (`sm_120a`, 96 GiB GDDR7 each)**, Threadripper PRO 9955WX (16C/32T, AVX-512BW), 125 GiB DDR5, `/mnt/nvme2` NVMe.
Model: `deepseek-ai/DeepSeek-V4.1-Flash-1214`.
Strict invariant: **100% lossless predictions** (`factual=Canberra`, `math=432`, `4K needle=ALPHA-7391-OMEGA`, `python == python_repeat` 790/790 chars bit-identical).

## Completed Milestones

| Exp | Commit | Summary | Key Measured Win |
|---|---|---|---|
| Baseline | `56b3560` | Full 40L TP=4+EP=4 port + 100% VRAM experts | `C=1` 187–205 tok/s, `C=4` 68.6, `C=8` 180.9, `4K needle` 7.01s |
| EXP #1+#2 | `328674d` | Ring-bijection P2P + zero-atomic fused EP MoE partials + Cauchy-Schwarz Markov + 188-SM grids | `C=1` 267 tok/s, `C=4` 387, `C=8` 501, 790/790 deterministic |
| EXP #3 | `8d6731c` | Parallel Rayon Engram gather + skip 189 GiB RAM-thrash warmup + vocab-sharded `lm_head` & 1-CTA P2P argmax | `C=1` **325 tok/s**, `b=1` 7.58ms (`engram0` 4.2ms → 159µs), `C=4` 464, `C=8` 560 |
| EXP #4 | `509af96` | Native `sm_120a` hardware block-scaled `m16n8k32` MXFP8×MXFP4 Prefill MoE + zero-sync TP=4 prefill | `4K` MoE down to **1.59 ms/layer** |
| EXP #5 | `628fc92` | Synchronized 3-step Ring-Bijection P2P AllReduce (`>= 96 KB`) + 32 MiB slots | PCIe Gen5 P2P `4.78 → 44.3 GB/s/GPU` (**9.3×**), `4K` GPU prefill `1,186 → 428 ms` |
| EXP #6 | `708ec5f` | Batched greedy DSpark drafting (`C=2..6`) + idle warmup + BF16-wire prefill FFN AllReduce + 0-warning build | `C=4` **520.4 tok/s**, `4K` GPU prefill **366.7 ms (`11.2k tok/s`)**, `8K` **851.9 ms (`9.6k tok/s`)** |

---

## Backlog

### EXP #7 (High Priority) — MFlashKV-Inspired Batched Async `io_uring` (`O_DIRECT`) + RAM Hot-Row Cache for Engram (`crates/ds-engram`)

**Motivation & Measured Current Stall (`DS_PROFILE_STEP=1` on `708ec5f`):**
- `DeepSeek-V4.1-Flash-1214` Engram tables (`L1` + `L14`, 768.02M rows × 256) are block-32 MXFP8 (`F8_E4M3` weights = `183.11 GiB` + `F8_E8M0` scales = `5.72 GiB`, total `188.83 GiB` on `/mnt/nvme2`), exceeding `sfuture`'s `125 GiB` DDR5.
- Current `mmap` (`MADV_RANDOM`) + Rayon page-fault stalls observed in live 40L runs:
  - `b = 6` (`C=1` verify): `engram0_us = 600–1,050 µs` (stalls all 4 GPUs at Layer 1 since Layer 0 takes `~160 µs` → **~0.75 ms/step exposed**; projected `C=1` `325 → 345–355 tok/s`).
  - `b = 16` (`C=4` verify): `engram0_us = 1,173–1,977 µs` (**~1.2–1.7 ms/step exposed**; projected `C=4` `520 → 560+ agg tok/s`).
  - `k = 4432` cold prefill: `engram_ms = 64.8 ms` (~15% of total 4K prefill latency).
- Inspired by MiniMax's `MFlashKV` (hiding NVMe latency behind multi-layer lookahead via high-QD async direct I/O), Engram is even better suited than KV cache: **100% read-only** (zero SSD wear) and depends solely on token IDs known at `t = 0` (1-layer lookahead for L1, 14-layer lookahead for L14, plus DSpark-5 draft tokens known before verify).

**Proposed Lossless Design (`crates/ds-engram`):**
1. **Pin `F8_E8M0` scales (`5.72 GiB`) in host RAM** (matching `vllm-slot-0`'s `disk_resident_scales: false`), eliminating scale page faults completely.
2. **In-RAM Zipf hot-row cache (`~20–30 GiB`)** storing the hottest 256-byte `F8_E4M3` rows (~90–95%+ hit rate on realistic text/code workloads).
3. **Batched async `io_uring` (`O_DIRECT`, 4 KiB-aligned reads)** on cold misses: submit all cold misses for a batch (`24 × B` lookups across `L1` and `L14`) at `t = 0` in one parallel **QD 64–256** submission overlapped behind Layer 0 (for `L1`) and Layers 0..13 (for `L14`), then dequantize via our existing AVX-512BW path.
4. **Verification & A/B Benchmark:**
   - Strict bit-exactness check vs plain `mmap` (`MADV_RANDOM` + OS page cache) on every token (`cos = 1.000000`, 790/790 determinism).
   - Benchmark `C=1`, `C=4`, `C=8`, `C=16..64`, and cold `4K`/`8K` prefill against the `708ec5f` `mmap` baseline (`DS_ENGRAM_BACKEND=mmap|uring` runtime toggle).

### EXP #8 — TP=4 Sharding of DSpark MTP Attention & Shared FFN
- Currently DSpark's 3 MTP layers replicate `wq_b`, `wo_a`, `wo_b`, `shared_w13`, `shared_w2` (~381 MB across 3 layers). TP=4 sharding saves ~290 MB VRAM/GPU and ~150–170 µs/draft step (`draft_ms` `1.22 → ~1.05 ms`).
