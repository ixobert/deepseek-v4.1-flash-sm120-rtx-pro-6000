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
| Audit + EXP #8 | `60e620d` | **SM120 Large-Context & High-Concurrency Overhaul + Audit Hardening**: GDDR7 KV residency up to 256K (`gpu_prefault_toks=8192`, `DS_KV_VRAM_MAX_TOKS=262144`), pinned-bounce PCIe Gen5 DMA prefix save/restore (`5 ms` 6K restore), 188-SM Lightning Indexer grids, idle warmup of `DecodeGraph(17..=64)`, skip redundant unique-suffix prefix saves, revert prefill FFN AR default to exact FP32, plus 4 P2P/DSpark safety fixes | **`256K` cold prefill `385.6s → 33.9s` (`7,557 tok/s`, 11.4×!)**, **`c4_256k` `35.9 → 233.1 tok/s` (`104.0`/stream, 6.5×!)**, **`c8_128k` `84.2 → 331.3 tok/s` (3.9×!)**, **`c64_6k` `681 → 911.4 tok/s` (+34%, TTFT p95 2.1× lower)**, **`c1_6k` TTFT `233.6 → 57.1 ms` (4.1× lower)**, **0 GiB swap growth** |
| Vision + Audit | `18e6ab5` / `6694c86` | Coolest-GPU0 GDDR7 ViT + Aligner (`DS_GPU_ORDER=1,2,0,3`), content-hashed multimodal prefix caching (`ImageSpanKey`), `2,048`-entry / `20 GiB` pageable vision cache with pooled pinned staging (`VmLck=0`), Control Center KV pool + live `tok/s` telemetry, and full adversarial critic audit fixes (`C1–C3`, `H1–H3`, `H6–H8`, `M1/M3–M5`) | Multimodal `1024×1024` 2-image cached turn `0.51s`, bit-exact partial-restore + tail-ring branching, HTTP 400 placeholder guard, `VmLck=0` |
| EXP #9 | `95172b8` | **4-GPU Sharded GDDR7 Hot-Engram Cache (`8 GiB/GPU = 32 GiB`, `130.15M` rows) + Cgroup OOM Hardening**: pure-integer bit-exact SM120 FP8+UE8M0→BF16 kernels (`0/65,536` mismatches) with P2P GDDR7 `engram_emb_dev` writes, `slot_win_blocks` retirement reclamation, glibc `M_MMAP_THRESHOLD=128 KiB` + `malloc_trim(0)`, unconditional non-Engram shard page-cache drop on `<240 GiB` hosts, physical KV cap + 75% cgroup pressure guard | **`4K needle` `5,909 → 8,382 tok/s` (+41.9%)**, **`128K` cold `7,237 → 8,374 tok/s` (+15.7%)**, **`256K` cold `7,557 → 8,520 tok/s` (+12.7%)**, **`c32_6k` `698 → 746.7 tok/s` (+6.9%, TTFT -13.5%)**, **`95.2%` GPU Engram hit rate**, cgroup memory **`110 GiB OOM → 23.1 GiB`** (`0 B` `inactive_anon`) |

---

## Qwen4-Parity Scale Benchmark Summary (`scripts/bench_scale.py`, `--max-num-seqs 64`)

All runs pass `greedy_factual` (`Canberra`), `python_exec`, `prefix_cache`, `python == python_repeat` (790/790), and `4K`/`64K`/`128K`/`256K` needle retrieval.

| Suite | `Pre-EXP #8 mmap` | `EXP #8c` (`60e620d`) | **`EXP #9` GDDR7 Engram (`95172b8`)** | `EXP #9` vs `#8c` |
|---|---:|---:|---:|---:|
| `prefix_cache` warm TTFT (6K) | `153.6 ms` | `59.0 ms` | **`62.4 ms`** | parity |
| `c1_6k` (`C=1`, 6K) | `188.8 tok/s` (234ms) | `221.8 tok/s` (`57.1 ms`) | **`234.6 tok/s` (`55.6 ms`)** | **+5.8% / -2.6% TTFT** |
| `c8_6k` (`C=8`, 6K) | `302.0 tok/s` (p95 3.19s) | `433.7 tok/s` (p95 `1.21s`) | **`461.7 tok/s` (p95 `0.95s`)** | **+6.5% / -21.5% TTFT** |
| `c16_6k` (`C=16`, 6K) | `490.3 tok/s` (p95 3.64s) | `608.3 tok/s` (p95 `1.75s`) | **`616.7 tok/s` (p95 `1.55s`)** | **+1.4% / -11.7% TTFT** |
| `c32_6k` (`C=32`, 6K) | `530.9 tok/s` (p95 8.46s) | `698.2 tok/s` (p95 `4.01s`) | **`746.7 tok/s` (p95 `3.47s`)** | **+6.9% / -13.5% TTFT** |
| `c64_6k` (`C=64`, 6K) | `681.0 tok/s` (p95 16.28s) | `911.4 tok/s` (p95 `7.89s`) | **`913.6 tok/s` (p95 `7.93s`)** | **+0.2%** |
| `NEEDLE CTX64K` cold prefill | `2,007 tok/s` (`31.9s`) | `6,130 tok/s` (`10.45s`) | **`6,552 tok/s` (`9.78s`)** | **+6.9%** |
| `c8_64k` (`C=8`, 64K) | `157.3 tok/s` (28.1/str) | `381.8 tok/s` (`66.9`/str) | **`390.2 tok/s` (`68.7`/str)** | **+2.2%** |
| `NEEDLE CTX128K` cold prefill | `958 tok/s` (`134.8s`) | `7,237 tok/s` (`17.83s`) | **`8,374 tok/s` (`15.41s`)** | **+15.7%** |
| `c8_128k` (`C=8`, 128K) | `84.2 tok/s` (15.5/str) | `331.3 tok/s` (`67.4`/str) | **`326.8 tok/s` (`65.6`/str)** | parity |
| `NEEDLE CTX256K` cold prefill | `664 tok/s` (`385.6s`) | `7,557 tok/s` (`33.87s`) | **`8,520 tok/s` (`30.04s`)** | **+12.7%** |
| `c4_256k` (`C=4`, 256K) | `35.9 tok/s` (16.3/str) | `233.1 tok/s` (`104.0`/str) | **`242.6 tok/s` (`111.4`/str)** | **+4.1% (+7.1%/str)** |

---

## Future Backlog

### EXP #10 — TP=4 Sharding of DSpark MTP Attention & Shared FFN
- Currently DSpark's 3 MTP layers replicate `wq_b`, `wo_a`, `wo_b`, `shared_w13`, `shared_w2` (~381 MB across 3 layers). TP=4 sharding saves ~290 MB VRAM/GPU and ~150–170 µs/draft step (`draft_ms` `1.22 → ~1.05 ms`).

### EXP #11 — Batched Suffix Prefill (`C=16..64` Admission Coalescing)
- Currently `Lane::Prefill` prefills one newly admitted sequence's 65-token unique suffix per prefill turn while alternating with `Lane::Decode`. Coalescing short suffix prefills (or draining short cached-prefix tails before switching to decode) can cut `c64_6k` TTFT p95 (`7.89s`) down to `< 1.5s` and push `c64_6k` aggregate throughput past `1,100+ tok/s`.
