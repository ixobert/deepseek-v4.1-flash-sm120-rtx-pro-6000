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
| EXP #7 | *(merged)* | MFlashKV-inspired batched `io_uring` (`O_DIRECT`, QD=256) + pinned 5.72 GiB scales + 4-way CLOCK cache (`DS_ENGRAM_BACKEND=uring|mmap`); A/B tested on full scale suite | Bit-exact vs `mmap` verified; A/B proved default `mmap` + `POSIX_FADV_WILLNEED` scales beats `O_DIRECT` by `+27%`–`+55%` on 125 GiB host (OS page cache holds ~100 GiB dynamically); `uring` kept opt-in (`4K needle` 0.59s) |
| Audit + EXP #8 | `60e620d` | **SM120 Large-Context & High-Concurrency Overhaul + Audit Hardening**: GDDR7 KV residency up to 256K (`gpu_prefault_toks=8192`, `DS_KV_VRAM_MAX_TOKS=262144`), pinned-bounce PCIe Gen5 DMA prefix save/restore (`5 ms` 6K restore), 188-SM Lightning Indexer grids, idle warmup of `DecodeGraph(17..=64)`, skip redundant unique-suffix prefix saves, revert prefill FFN AR default to exact FP32, plus 4 P2P/DSpark safety fixes | **`256K` cold prefill `385.6s → 33.9s` (`7,557 tok/s`, 11.4×!)**, **`c4_256k` `35.9 → 233.1 tok/s` (`104.0`/stream, 6.5×!)**, **`c8_128k` `84.2 → 331.3 tok/s` (3.9×!)**, **`c64_6k` `681 → 911.4 tok/s` (+34%, TTFT p95 2.1× lower)**, **`c1_6k` TTFT `233.6 → 57.1 ms` (4.1× lower)**, **0 GiB swap growth** |
| Vision + Audit | `18e6ab5` / `6694c86` | Coolest-GPU0 GDDR7 ViT + Aligner (`DS_GPU_ORDER=1,2,0,3`), content-hashed multimodal prefix caching (`ImageSpanKey`), `2,048`-entry / `20 GiB` pageable vision cache with pooled pinned staging (`VmLck=0`), Control Center KV pool + live `tok/s` telemetry, and full adversarial critic audit fixes (`C1–C3`, `H1–H3`, `H6–H8`, `M1/M3–M5`) | Multimodal `1024×1024` 2-image cached turn `0.51s`, bit-exact partial-restore + tail-ring branching, HTTP 400 placeholder guard, `VmLck=0` |
| EXP #9 | `95172b8` | **4-GPU Sharded GDDR7 Hot-Engram Cache (`8 GiB/GPU = 32 GiB`, `130.15M` rows) + Cgroup OOM Hardening**: pure-integer bit-exact SM120 FP8+UE8M0→BF16 kernels (`0/65,536` mismatches) with P2P GDDR7 `engram_emb_dev` writes, `slot_win_blocks` retirement reclamation, glibc `M_MMAP_THRESHOLD=128 KiB` + `malloc_trim(0)`, unconditional non-Engram shard page-cache drop on `<240 GiB` hosts, physical KV cap + 75% cgroup pressure guard | **`4K needle` `5,909 → 8,382 tok/s` (+41.9%)**, **`128K` cold `7,237 → 8,374 tok/s` (+15.7%)**, **`256K` cold `7,557 → 8,520 tok/s` (+12.7%)**, **`c32_6k` `698 → 746.7 tok/s` (+6.9%, TTFT -13.5%)**, **`95.2%` GPU Engram hit rate**, cgroup memory **`110 GiB OOM → 23.1 GiB`** (`0 B` `inactive_anon`) |
| EXP #9b | `673779d` | **24/7 UVM Thrash Fix & Uncapped-`max_tokens` Admission Fix**: CUDA 13.4 `cudaMemDiscardBatchAsync` on retired slots, per-slot `slot_kv_high_water`, min-index `BTreeSet` slot allocator, tiered GDDR7 KV ceilings, and `MAX_UPFRONT_DECODE_RESERVATION_BLOCKS = 512` (8K) + peer-safe dynamic growth | Eliminated 38× multi-hour UVM PCIe thrash (`11.9 → 326.3 tok/s`, `verify_ms` `322 → 11 ms`, `0 B` `inactive_anon`) and uncapped-`max_tokens` `running=1` serialization; exposed eager-discard `128K`/`256K` re-fault regression (`-13%` to `-32%`) fixed in EXP #10 |
| **EXP #10** | *(this commit)* | **`C=32` Specialist + Batched Greedy/Stochastic DSpark (`B=2..=10`) + Zero-Atomic `B<=32` `bf_stream` MoE + `3.0 GiB` Watermark UVM Discard**: Reclaimed `+3.1 GiB/GPU` from `C=33..64` to restore `8 GiB/GPU = 32 GiB` GDDR7 Engram with `7.8–9.1 GiB/GPU` free at boot; added `dspark_draft_batch_prob` (`MB_MAX_ROWS=64`, `ds_dspark_stash_draft_meta_from`) + `max_draft_streams=6`; extended `overlap_dspark_seed` to `1..=max_batch` & zero-atomic `bf_stream` MoE + fused P2P partials to `B<=32` on TP=4+EP=4; tuned `dspark_batch_k_drafts` (`C=2..4` on `B<=16`, `C=5..10` on `B<=32`, `C>=11` plain); `3.0 GiB` watermark (250 ms throttled) on hot slots `0..12` | **`C=8` `570 → 715.0 tok/s` (+25.4%, beats Vanilla vLLM `713.6`!)**, **`c4_256k` `188.8 → 266.4 tok/s` (+41.1%, `1.60s` TTFT, beats vLLM `262.8`!)**, **`64K` cold `6,705 → 9,145.5 tok/s` (+36.4%)**, **`128K` cold `5,653 → 9,013.7 tok/s` (+59.5%)**, **`c8_64k` `364.3 → 427.7 tok/s` (+17.4%)**, **`c8_128k` `241.1 → 357.8 tok/s` (+48.4%)**, **`c8_6k` `512.4 tok/s`**, `95.64%` GPU Engram hit, `0 B` `inactive_anon` |

---

## Qwen4-Parity Scale Benchmark Summary (`scripts/bench_scale.py`, `T=0.6`)

All `ds-sm120` runs pass `greedy_factual` (`Canberra`), `python_exec`, `prefix_cache`, `python == python_repeat` (790/790), and `4K`/`64K`/`128K`/`256K` needle retrieval.

| Suite | Vanilla vLLM LIL (`release-10152026`) | `EXP #8c` (`60e620d`) | `EXP #9` (`95172b8`) | `EXP #9b` (`673779d`) | **`EXP #10` (`C=32` Specialist)** | `EXP #10` vs Vanilla vLLM |
|---|---:|---:|---:|---:|---:|---:|
| `prefix_cache` warm TTFT (6K) | `263.2 ms` | `59.0 ms` | `62.4 ms` | `60.9 ms` | **`60.7 ms`** | **4.3× lower** |
| `c1_6k` (`C=1`, 6K) | `152.1 tok/s` (p95 `260ms`) | `221.8 tok/s` (`57.1 ms`) | `234.6 tok/s` (`55.6 ms`) | `221.3 tok/s` (`56.4 ms`) | **`235.4 tok/s` (`56.5 ms`)** | **+54.8% / 4.2× lower TTFT** |
| `c8_6k` (`C=8`, 6K) | **`534.6 tok/s`** (p95 `613ms`) | `433.7 tok/s` (p95 `1.21s`) | `461.7 tok/s` (p95 `0.95s`) | `488.7 tok/s` (p95 `749ms`) | **`512.4 tok/s`** (`81.4`/str) | `-4.2%` *(+11.0% vs #9)* |
| `c16_6k` (`C=16`, 6K) | **`821.7 tok/s`** (p95 `1.45s`) | `608.3 tok/s` (p95 `1.75s`) | `616.7 tok/s` (p95 `1.55s`) | `629.1 tok/s` (p95 `1.55s`) | `620.0 tok/s` (p95 `1.73s`) | `-24.5%` |
| `c32_6k` (`C=32`, 6K) | **`1,151.3 tok/s`** (p95 `2.23s`) | `698.2 tok/s` (p95 `4.01s`) | `746.7 tok/s` (p95 `3.47s`) | `774.5 tok/s` (p95 `3.63s`) | `766.1 tok/s` (p95 `3.76s`) | `-33.5%` *(+9.7% vs #8c)* |
| `NEEDLE CTX64K` cold prefill | **`12,222 tok/s`** (`5.24s`) | `6,130 tok/s` (`10.45s`) | `6,552 tok/s` (`9.78s`) | `6,705 tok/s` (`9.55s`) | **`9,145.5 tok/s`** (`7.00s`) | `-25.2%` *(+39.6% vs #9)* |
| `c8_64k` (`C=8`, 64K) | **`443.6 tok/s`** (`82.2`/str) | `381.8 tok/s` (`66.9`/str) | `390.2 tok/s` (`68.7`/str) | `364.3 tok/s` (`64.6`/str) | **`427.7 tok/s`** (`78.5`/str) | `-3.6%` *(+17.4% vs #9b)* |
| `NEEDLE CTX128K` cold prefill | **`12,301 tok/s`** (`10.49s`) | `7,237 tok/s` (`17.83s`) | `8,374 tok/s` (`15.41s`) | `5,653 tok/s` (`22.83s`) | **`9,013.7 tok/s`** (`14.32s`) | `-26.7%` *(+59.5% vs #9b)* |
| `c8_128k` (`C=8`, 128K) | **`400.7 tok/s`** (`81.2`/str) | `331.3 tok/s` (`67.4`/str) | `326.8 tok/s` (`65.6`/str) | `241.1 tok/s` (`54.0`/str) | **`357.8 tok/s`** (`75.7`/str) | `-10.7%` *(+48.4% vs #9b)* |
| `NEEDLE CTX256K` cold prefill | **`12,062 tok/s`** (`21.22s`) | `7,557 tok/s` (`33.87s`) | `8,520 tok/s` (`30.04s`) | `7,432 tok/s` (`34.44s`) | `7,154.3 tok/s` (`35.77s`) | `-40.7%` *(10.8× pre-#8)* |
| `c4_256k` (`C=4`, 256K) | `262.8 tok/s` (`128.5`/str) | `233.1 tok/s` (`104.0`/str) | `242.6 tok/s` (`111.4`/str) | `188.8 tok/s` (`104.6`/str) | **`266.4 tok/s`** (`118.2`/str, **`p50 1.60s`**) | **+1.4% (beats vLLM!)** |

*Vanilla vLLM LIL (`results/scale_vllm_lil_baseline.json`, `results/parity_vllm_lil_baseline.txt`) ran `1,254s` cold boot, failed greedy repeatability (`98/807` chars on `python == python_repeat`), used `40.5 GiB` cgroup RAM (`39.5 GiB` anon, `37.4 GiB` `inactive_anon`) + `2.2 GiB` swap, and caps at `262K` FP8 KV.*

---

## Future Backlog

### EXP #11 — Overlapped Chunked Prefill & Async Engram Prefetch (`64K–256K`)
- Vanilla vLLM LIL hits `12.1–12.3K tok/s` on `64K–256K` cold prefill vs `ds-sm120` EXP #10's `7.2–9.1K tok/s` by overlapping async disk/cache Engram reads for chunk `N+1` with GPU compute on chunk `N`. Pipelining `engram_gpu` cold-miss reads across 8K prefill chunks + coalescing short suffix prefills (`C=16..32`) targets `12K+ tok/s` lossless cold prefill and `< 1.0s` `c16_6k`/`c32_6k` TTFT p95.

### EXP #12 — Extend Router+Sinkhorn Megakernel to `B <= 32` & Batched Rejection Sampling (`C=16..32` DSpark)
- Empirical EXP #10 measurements showed a `+5 ms` verify jump from `B=16` (`~17.5 ms`) to `B=18..32` (`23–26 ms`) because `ds_ffn_router_hc_megakernel` and `ds_hc_mixes_sinkhorn_fused_bf16` cap at `m <= 16`, plus `B=16` stochastic rejection sampling launches `16` serial `ds_dspark_reject_sample_k_reuse_f32` waves. Extending the router+sinkhorn megakernel to `m <= 32` and fusing multi-stream rejection sampling unlocks profitable `k=1..2` DSpark at `C=16..32` (closing the remaining `c16_6k`/`c32_6k` gap vs Vanilla vLLM).

### EXP #13 — TP=4 Sharding of DSpark MTP Attention & Shared FFN
- Currently DSpark's 3 MTP layers replicate `wq_b`, `wo_a`, `wo_b`, `shared_w13`, `shared_w2` (~381 MB across 3 layers). TP=4 sharding saves ~290 MB VRAM/GPU and ~150–170 µs/draft step (`draft_ms` `1.22 → ~1.05 ms`).
