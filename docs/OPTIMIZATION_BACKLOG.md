# `ds-sm120` Lossless Optimization Log & Backlog

Hardware target: `sfuture` — **4× NVIDIA RTX PRO 6000 Blackwell (`sm_120a`, 96 GiB GDDR7 each)**, Threadripper PRO 9955WX (16C/32T, AVX-512BW), 125 GiB DDR5, `/mnt/nvme2` Samsung 9100 PRO 2TB PCIe Gen5 NVMe.
Model: `deepseek-ai/DeepSeek-V4.1-Flash-1214`.
Strict invariant: **100% lossless predictions** (`factual=Canberra`, `math=432`, `python == python_repeat` 790/790 bit-identical, `4K`/`64K`/`128K`/`256K` needle retrieval 100% pass, exact FP32 prefill FFN AllReduce default).

## Completed Milestones

| Exp | Commit | Summary | Key Measured Win |
|---|---|---|---|
| Baseline | `56b3560` | Full 40L TP=4+EP=4 port + 100% VRAM experts | `C=1` 187–205 tok/s, `C=4` 68.6, `C=8` 180.9, `4K needle` 7.01s |
| EXP #1+#2 | `328674d` | Ring-bijection P2P + zero-atomic fused EP MoE partials + Cauchy-Schwarz Markov + 188-SM grids | `C=1` 267 tok/s, `C=4` 387, `C=8` 501, 790/790 deterministic |
| EXP #3 | `8d6731c` | Parallel Rayon Engram gather + skip 189 GiB RAM-thrash warmup + vocab-sharded `lm_head` & 1-CTA P2P argmax | `C=1` **325 tok/s**, `b=1` 7.58ms (`engram0` 4.2ms → 159µs), `C=4` 464, `C=8` 560 |
| EXP #4 | `509af96` | Native `sm_120a` hardware block-scaled `m16n8k32` MXFP8×MXFP4 Prefill MoE + zero-sync TP=4 prefill | `4K` MoE down to **1.59 ms/layer** |
| EXP #5 | `628fc92` | Synchronized 3-step Ring-Bijection P2P AllReduce (`>= 96 KB`) + 32 MiB slots | PCIe Gen5 P2P `4.78 → 44.3 GB/s/GPU` (**9.3×**), `4K` GPU prefill `1,186 → 428 ms` |
| EXP #6 | `708ec5f` | Batched greedy DSpark drafting (`C=2..6`) + idle warmup + 0-warning build | `C=4` **520.4 tok/s**, `4K` GPU prefill **424.8 ms** (FP32 AR) / **366.7 ms** (opt-in BF16 AR) |
| EXP #7 | *(this commit)* | MFlashKV-inspired batched `io_uring` (`O_DIRECT`, QD=256) + pinned 5.72 GiB scales + 4-way CLOCK cache (`DS_ENGRAM_BACKEND=uring|mmap`); A/B tested on full scale suite | Bit-exact vs `mmap` verified; A/B proved default `mmap` + `POSIX_FADV_WILLNEED` scales beats `O_DIRECT` by `+27%`–`+55%` on 125 GiB host (OS page cache holds ~100 GiB dynamically); `uring` kept opt-in (`4K needle` 0.59s) |
| Audit + EXP #8 | *(this commit)* | **SM120 Large-Context & High-Concurrency Overhaul + Audit Hardening**: GDDR7 KV residency up to 256K (`gpu_prefault_toks=8192`, `DS_KV_VRAM_MAX_TOKS=262144`), pinned-bounce PCIe Gen5 DMA prefix save/restore (`5 ms` 6K restore), 188-SM Lightning Indexer grids, idle warmup of `DecodeGraph(17..=64)`, skip redundant unique-suffix prefix saves, revert prefill FFN AR default to exact FP32, plus 4 P2P/DSpark safety fixes | **`256K` cold prefill `385.6s → 33.9s` (`7,557 tok/s`, 11.4×!)**, **`c4_256k` `35.9 → 233.1 tok/s` (`104.0`/stream, 6.5×!)**, **`c8_128k` `84.2 → 331.3 tok/s` (3.9×!)**, **`c64_6k` `681 → 911.4 tok/s` (+34%, TTFT p95 2.1× lower)**, **`c1_6k` TTFT `233.6 → 57.1 ms` (4.1× lower)**, **0 GiB swap growth** |

---

## Qwen4-Parity Scale Benchmark Summary (`scripts/bench_scale.py`, `--max-num-seqs 64`)

All runs pass `greedy_factual` (`Canberra`), `python_exec`, `prefix_cache`, `python == python_repeat` (790/790), and `4K`/`64K`/`128K`/`256K` needle retrieval.

| Suite | `io_uring` (EXP #7) | `mmap` Baseline (pre-EXP #8) | **EXP #8c (Final Lossless, FP32 AR)** | Gain vs `mmap` Baseline |
|---|---:|---:|---:|---:|
| `prefix_cache` warm TTFT (6K) | `241.1 ms` | `153.6 ms` | **`59.0 ms`** | **2.60× lower** |
| `c1_6k` (`C=1`, 6K) | `140.9 tok/s` (401ms) | `188.8 tok/s` (234ms) | **`221.8 tok/s` (`57.1 ms`)** | **+17.5% / 4.09× TTFT** |
| `c8_6k` (`C=8`, 6K) | `286.3 tok/s` (p95 2.90s) | `302.0 tok/s` (p95 3.19s) | **`433.7 tok/s` (p95 `1.21s`)** | **+43.6% / 2.63× TTFT** |
| `c16_6k` (`C=16`, 6K) | `357.3 tok/s` (p95 5.33s) | `490.3 tok/s` (p95 3.64s) | **`608.3 tok/s` (p95 `1.75s`)** | **+24.1% / 2.08× TTFT** |
| `c32_6k` (`C=32`, 6K) | `342.3 tok/s` (p95 14.98s) | `530.9 tok/s` (p95 8.46s) | **`698.2 tok/s` (p95 `4.01s`)** | **+31.5% / 2.11× TTFT** |
| `c64_6k` (`C=64`, 6K) | `535.2 tok/s` (p95 21.16s) | `681.0 tok/s` (p95 16.28s) | **`911.4 tok/s` (p95 `7.89s`)** | **+33.8% / 2.06× TTFT** |
| `NEEDLE CTX64K` cold prefill | `1,743 tok/s` (`36.7s`) | `2,007 tok/s` (`31.9s`) | **`6,130 tok/s` (`10.45s`)** | **3.05× faster** |
| `c8_64k` (`C=8`, 64K) | `121.7 tok/s` (24.0/str) | `157.3 tok/s` (28.1/str) | **`381.8 tok/s` (`66.9`/str)** | **2.43× faster** |
| `NEEDLE CTX128K` cold prefill | `915 tok/s` (`141.0s`) | `958 tok/s` (`134.8s`) | **`7,237 tok/s` (`17.83s`)** | **7.56× faster** |
| `c8_128k` (`C=8`, 128K) | `57.6 tok/s` (13.2/str) | `84.2 tok/s` (15.5/str) | **`331.3 tok/s` (`67.4`/str)** | **3.93× faster** |
| `NEEDLE CTX256K` cold prefill | `649 tok/s` (`394.2s`) | `664 tok/s` (`385.6s`) | **`7,557 tok/s` (`33.87s`)** | **11.39× faster** |
| `c4_256k` (`C=4`, 256K) | `34.2 tok/s` (14.9/str) | `35.9 tok/s` (16.3/str) | **`233.1 tok/s` (`104.0`/str)** | **6.49× faster** |

---

## Future Backlog

### EXP #9 — TP=4 Sharding of DSpark MTP Attention & Shared FFN
- Currently DSpark's 3 MTP layers replicate `wq_b`, `wo_a`, `wo_b`, `shared_w13`, `shared_w2` (~381 MB across 3 layers). TP=4 sharding saves ~290 MB VRAM/GPU and ~150–170 µs/draft step (`draft_ms` `1.22 → ~1.05 ms`).

### EXP #10 — Batched Suffix Prefill (`C=16..64` Admission Coalescing)
- Currently `Lane::Prefill` prefills one newly admitted sequence's 65-token unique suffix per prefill turn while alternating with `Lane::Decode`. Coalescing short suffix prefills (or draining short cached-prefix tails before switching to decode) can cut `c64_6k` TTFT p95 (`7.89s`) down to `< 1.5s` and push `c64_6k` aggregate throughput past `1,100+ tok/s`.
