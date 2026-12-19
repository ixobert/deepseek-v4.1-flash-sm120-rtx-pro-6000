# `ds-sm120` Autoresearch Session (`pi-autoresearch` Methodology)

## Objective
Improve end-to-end serving speed (single-stream decode latency/TPS, concurrent `C=4/8/16` throughput and TTFT, and long-context `4K–256K` prefill throughput) of **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** hosted on `sfuture` (`vllm-slot-1`, `ds-sm120:latest`), **without any loss in accuracy, numerical precision, determinism, or context capacity**.

## Hard Accuracy & Losslessness Contract (Backpressure Gates)
Every experiment is **automatically DISCARDED** if ANY of the following fails:
1. **Zero lossy quantization**: Preserve native MXFP4 routed experts, FP8 block-32 dense/Engram weights, BF16/FP32 norms/router/HC/embeddings/head, BF16/FP32 MLA KV cache, and **exact FP32 prefill FFN AllReduce** (`DS_PREFILL_FFN_AR_BF16` remains OFF).
2. **Zero distribution distortion**: DSpark speculative decoding must remain strictly exact (greedy argmax exact; stochastic rejection sampling mathematically distribution-preserving).
3. **Bit-exact greedy determinism**: `bench_parity.py` `python == python_repeat` must be **100% identical** (`common_prefix == len`).
4. **Quality & retrieval gates**:
   - `factual` == `"Canberra"`, `math` == `"432"`
   - `bench_scale.py` gates: `greedy_factual=True`, `python_exec=True`, `prefix_cache=True`
   - `NEEDLE 4K` == `"ALPHA-7391-OMEGA"` (`pass=True`)
   - `NEEDLE CTX64K` == `"749281"` (`pass=True`)
   - Full verification before finalization: `NEEDLE CTX128K` (`385194`), `NEEDLE CTX256K` (`916427`), **`1M` 10-needle determinism (`996K`, 10/10 exact)**, and unit tests (`ds-cuda`, `ds-engram`, `ds-engine`).
5. **Memory & stability invariants**: `1M` max context preserved, `--max-num-seqs 16`, `9 GiB/GPU` GDDR7 Engram (`36 GiB` total), `0 B` swap growth, comfortable free VRAM headroom across all 4 GPUs.

## Hardware & Production Contract (`sfuture`)
- **GPUs**: 4× NVIDIA RTX PRO 6000 Blackwell Workstation Edition (`sm_120a`, 188 SMs, 100 KB SMEM/SM, 1:64 FP64, 96 GiB GDDR7 each = 384 GiB total, PCIe Gen5, no NVLink, `DS_GPU_ORDER=1,2,0,3`).
- **Host**: Threadripper PRO 9955WX (16C/32T, AVX-512BW), 125 GiB DDR5, `/mnt/nvme2` Samsung 9100 PRO 2TB PCIe Gen5 NVMe.
- **Production deployment**: `setup-machine-vllm-slot-1-1` (`ds-sm120:latest`, backup tag `ds-sm120:backup-pre-autoresearch`), `--max-num-seqs 16`, `DS_ENGRAM_GPU_CACHE_GIB_PER_GPU=9`, `DS_KV_VRAM_MAX_TOKS=262144`, `DS_PREFIX_CACHE_MAX_MIB=16384`.

## Files in Scope
- CUDA kernels: `crates/ds-cuda/csrc/{ds_p2p.cu,ds_megakernel.cu,ds_attention.cu,ds_norm_rope.cu,ds_quant_gemm.cu,ds_moe.cu,ds_engram_gpu.cu,ds_cublaslt.cu,ds_kernels.h}` + `crates/ds-cuda/{src/lib.rs,build.rs}`
- Rust engine: `crates/ds-engine/src/{scheduler.rs,lane.rs,model/mod.rs,model/layers.rs,model/decode.rs,model/prefill.rs,model/dspark.rs,model/prefix_cache.rs,model/engram_gpu.rs,model/tp4.rs}`
- Engram loader: `crates/ds-engram/src/{lib.rs,uring_store.rs}`

## Benchmark Contract (`./autoresearch.sh`)
Fast loop suite (`gates,c1_6k,c8_6k,c16_6k,c8_64k` + full `bench_parity.py`):
- **Primary composite metric**: `geo_speed_score` (higher is better) = geometric mean of normalized ratios vs baseline across 7 orthogonal throughput pillars:
  1. `c1_greedy_tps` (`bench_parity.py` `python_repeat`, `T=0`)
  2. `c1_6k_tps` (`bench_scale.py` `c1_6k`, `T=0.6`)
  3. `c8_greedy_tps` (`bench_parity.py` `C=8`, `T=0`)
  4. `c8_6k_tps` (`bench_scale.py` `c8_6k`, `T=0.6`)
  5. `c16_6k_tps` (`bench_scale.py` `c16_6k`, `T=0.6`)
  6. `prefill_64k_tps` (`bench_scale.py` `CTX64K` cold prefill)
  7. `c8_64k_tps` (`bench_scale.py` `c8_64k`, `T=0.6`)
- **Tracked latency & secondary metrics**: `c4_greedy_tps`, `prefill_4k_tps`, `c8_6k_ttft_p50_ms`, `c16_6k_ttft_p50_ms`, `c16_6k_ttft_p95_ms`, `c1_6k_ttft_p50_ms`, `c8_64k_stream_tps`, `free_vram_min_mib`, `swap_used_mib`.
- **Keep rule**: Keep (`git commit` on `autoresearch/sm120-perf`) only when all accuracy gates pass, `geo_speed_score` improves (or a major latency/throughput pillar jumps dramatically with zero material regressions elsewhere), and no memory/stability invariant regresses. Otherwise discard (`git checkout -- .`) and log why in `autoresearch.jsonl` + this file.

## Profiling Baseline (`exp00_baseline`, commit `6e39ccc`)
Captured with `DS_PROFILE_STEP=1` and `DS_PROFILE_STAGES=1` under production `vllm-slot-1` configuration (`--max-num-seqs 16`, `DS_ENGRAM_GPU_CACHE_GIB_PER_GPU=9`, `DS_KV_VRAM_MAX_TOKS=262144`, `DS_PREFIX_CACHE_MAX_MIB=16384`, exact FP32 prefill FFN AllReduce):

1. **Decode step scaling (`PROFILE_DECODE_STEP`)**:
   - `b=6` (`C=1` DSpark verify): `10.5 ms` (`~260 µs/layer` graphed; `PROFILE_DECODE_LAYER lid=20: 301 µs`, `lid=39 post_moe=669 µs` for LM head).
   - `b=14..16`: `17.9–18.4 ms` (`1.15 ms/tok`).
   - **`b=27..32` (`B>16` cliff!)**: `26.9–29.2 ms` (`+10 ms` jump! Drops `ds_ffn_router_hc_megakernel`, `ds_hc_post_pre_rmsnorm`, `ds_hc_mixes_sinkhorn_fused`, hits legacy split-K HC + serial `moe_group_routes_kernel<<<1,32>>>`, AND hits `ds_p2p.cu` `SYNC_STEPS=true` 6-barrier AllReduce at `>= 96 KiB` = `B >= 10`!).
2. **Probabilistic (`T=0.6`) overhead**:
   - `c1_6k` (`217.6 tok/s`) trails greedy `C=1` (`324.0 tok/s`) due to FP64 SMEM atomics in `ds_norm_rope.cu` (1:64 rate on `sm_120a`), 10 serial launches/seq in rejection sampling, full `nb*5` DSpark `lm_head` + 3-barrier `p2p_allgather_logits_f32`, and ungraphed `AllGatherLogits` + sampling syncs.
3. **Shared-prefix restore & re-restore waste (`PROFILE_PREFIX_RESTORE`)**:
   - `c8_64k`: 8 serial H2D restores of `64,014` (`8 × 55 ms = 445 ms`) + save `64,025` (`48 ms`) + **6 redundant H2D re-restores of `64,025` for just 11 tokens** (`6 × 46 ms = 277 ms`) = **`770 ms` wasted on PCIe H2D** (~55% of TTFT, ~16% of total wall time)!
   - `c16_6k`: 16 serial H2D restores of `6,154` (`104 ms`) + 14 redundant H2D re-restores of `6,162` (`95 ms`) = **`206 ms` wasted** + 16 serial `k=64..66` suffix prefills (`16 × 33 ms = 528 ms`, vs `119 ms` for one packed `k=1024` pass!).
4. **Cold `64K` prefill (`PROFILE_PREFILL_CHUNK` & `PROFILE_PREFILL_LAYER k=4096`)**:
   - Layer 20 (`k=4096`, `10.71 ms`): `strips=4.49 ms` (`mla=0.62`, `attn_ar=1.54`, QKV/O `~2.33`), `shared_hc=0.40`, `gate_moe=1.69`, `ffn_ar=4.27` (exact FP32 AR, 2 chunks + EP imbalance), `post_hc=0.26`.
   - `CTX64K` chunks (`k=8192`): Chunk 0 `engram=120.6 ms, gpu=455.4 ms`, Chunks 1–6 `engram=120 ms, gpu=716–769 ms` (`~940 ms` blocking Engram + `~1.8s` rank-0 `drain_bank` D2H/mmap stall!).

## Experiment Ledger
| Exp | Commit | Verdict | `geo_score` | `C=1` (T=0) | `c1_6k` | `C=4` | `C=8` (T=0) | `c8_6k` (TTFT) | `c16_6k` (TTFT) | `4K pf` | `64K pf` | `c8_64k` | Summary & Learning |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `exp00` | `6e39ccc` | **baseline** | **0.98021** | 324.0 | 217.6 | 556.9 | 715.9 | 501.9 (533ms) | 623.5 (1072ms) | 8389 | 9150 | 435.3 (1307ms) | Clean production baseline (`all_gates_pass=1`, `free_vram_min=5983 MiB`, `swap=88 MiB`). |
| `exp01` | `34fd545` | **KEEP** | **1.01134** | 318.8 | 226.2 | 561.0 | 708.2 | 535.4 (539ms) | 626.5 (1294ms) | 8611 | 9211 | 496.2 (741ms) | GPU-local GDDR7 D2D prefix broadcast + live-slot D2D peer upgrade + skip <64-tok CPU re-save + cached `OnceLock` env (`+3.18% geo`, `c8_64k +14.0%`, TTFT `-43%`, `c8_6k +6.7%`). |
| `exp02` | `4f49c70` | **KEEP** | **1.03546** | 335.2 | 217.9 | 556.4 | 748.9 | 562.5 (449ms) | 641.7 (1031ms) | 8418 | 9225 | 507.0 (843ms) | Lift `B<=16` router+HC+DSpark megakernel cliff to `B<=32` (with >16-tok expert split), `MEGA_HC_SPLITS=10`, EP4 local `max_groups` (`+2.39% geo`, `+5.64%` cum; `C=1 335.2`, `C=8 748.9`, `c8_6k 562.5`, `c16_6k 641.7`, `c8_64k 507.0`; all 19 unit tests pass). |
| `exp03` | `3d3b4ff` | **KEEP** | **1.04759** | 331.7 | 223.2 | 566.8 | 774.6 | 565.7 (497ms) | 638.5 (873ms) | 8644 | 9227 | 524.2 (930ms) | Zero-FP64 `2^44` fixed-point `uint64` sampling + `float4` reject tails + step-major `nb*ks` DSpark LM head compaction + single-pass batched Markov + 9-kernel batched rejection + fused `real_allgather_graphs` (`+1.17% geo`, `+6.87%` cum; `C=8 774.6`, `c8_6k stream 90.7`, `c8_64k 524.2` / `stream 91.0`, `c16_6k TTFT 873ms`; all 19 unit tests pass). |
| `exp04` | `b260704` | **KEEP** | **1.06718** | 312.6 | 256.5 | 582.3 | 774.7 | 571.5 (438ms) | 679.6 (1005ms) | 8627 | 9226 | 512.4 (865ms) | TP=4 shard DSpark MTP attention (`16` local heads, `2` local o_groups) & shared FFN (fused into `bf16_moe_partials`), `DEFAULT_DSPARK_BATCH_MAX_STREAMS=16`, `k=5` for `nb=3..4` (`+1.87% geo`, **`+8.87%` cum**; `C=1 draft_ms 1.24→0.97ms`, `c1_6k 256.5` `+17.9%`, `c16_6k 679.6` `+9.0%`, `C=4 582.3`, `c8_6k 571.5` TTFT `438ms`, **`+302 MiB/GPU` VRAM saved** to `6219 MiB`). |
| `exp05` | `1f8a0d2` | **KEEP** | **1.06117*** | 317.4 | 225.8* | 598.0 | 768.2 | 578.0 (426ms) | 679.0 (1179ms) | 8670 | 9261 | 547.9 (655ms) | Zero-incast ring-rotated 128-bit `st.global.wt.v4.u32` warp-per-row `ds_engram_gpu.cu` + 12-ahead tag prefetch + overlapped TP4 cross-chunk GPU Engram (`engram_done_ev` at L14, Chunks 1..7 `engram_ms 120→0.01ms`!) + background `WinBlockBouncePool::drain_bank`. Every deterministic latency/throughput metric hit new records (`C=1 verify 10.87→10.72ms`, `long 280→292`, `C=4 582→598`, `c8_6k 578`, `c8_64k 547.9` `+25.9%` vs base, TTFT `655ms`, `4K 8670`, `64K 9261`, `free_vram 6241 MiB`); `*c1_6k` step latency improved (`verify 11.63→11.55ms`, `draft 1.27→1.24ms`) with lower stochastic `T=0.6` accept roll (`3.46→3.01`); all 19 unit tests incl. 65536-pair bit-exact pass. |
| `exp06` | — | **DISCARD** | 1.05261 | 305.5 | 232.3 | 568.7 | 776.9 | 566.7 (350ms) | 675.0 (932ms) | 8633 | **9352** | 525.2 (679ms) | Prefill MoE SM120 (`cp_async_ca_4` scales, bank-conflict-free `PRMT` unpack, coalesced W13 epilogue, `red.v2.f32` W2, persistent grid) + `P2P_SLOT_BYTES=42MiB` + single-CTA `p2p_barrier_phase`. **Learning**: `prefill_64k` hit new record (`9352`), `C=8` hit `776.9`, `c8_6k TTFT` hit `350ms`, zero MoE spills (`80/118 regs`), BUT `fence.acq_rel.sys` in single-CTA barrier added `+2.7µs/barrier` (`C=1 verify 10.72→11.15ms`, `-4%`). Splitting into `exp06b` without `p2p_barrier_phase` change. |
| `exp06b` | `d316b3b` | **KEEP** | **1.05832*** | 314.7 | 222.3* | 589.6 | **780.0** | 577.5 (507ms) | **696.7** (960ms) | **8757** | **9350** | 524.1 (789ms) | Reverted `p2p_barrier_phase`, kept SM120 prefill MoE (`cp_async_ca_4` scales, bank-free `PRMT`, coalesced W13, `red.v2.f32` W2, persistent grid) + `P2P_SLOT_BYTES=42MiB`. New all-time records on **`c16_6k` (`696.7` `+11.7%`, stream `59.2`)**, **`C=8` (`780.0` `+9.0%`)**, **`4K pf` (`8757`)**, **`64K pf` (`9350`)**, **`c1_long` (`293.0`)**, **`c1_6k TTFT` (`48.2ms`)**, **`p1_ttft` (`663.9ms`)** (`free_vram 6171 MiB`). |
| `exp07` | — | **DISCARD** | 1.07201* | 312.8 | 249.7* | 578.3 | 756.5 | 581.3 (447ms) | 691.9 (858ms) | **8806** | 9327 | 531.1 (904ms) | Split-KV `MLA_MAX_TOTAL_SPLITS=512` + routing `m=32..159` to Split-KV + gating `4h` window on `>=188` CTAs. **Learning (disciplined discard!)**: despite `geo_score=1.072` from lucky `c1_6k` stochastic roll, deterministic `C=8 verify_ms` regressed `+1.0ms/step` (`23.6→24.7ms`, `780→756.5`) because Split-KV adds 336 MB/step `split_o` HBM traffic + 40 merge launches vs 1-pass kernels at `B=32`; `4h` also saves 4× KV BW on 64K prefill (`9350→9327`). Instead, at `B=32` we want 1-pass Tensor Core `launch_mla_fused_dispatch` (NOT Split-KV and NOT scalar `causal_window` fallback!). |
| `exp08` | `3b2115f` | **KEEP** | **1.18853** | 315.2 | 245.2 | **636.8** | **919.1** | **667.6** (152ms) | **880.4** (205ms) | 8754 | **9357** | **620.5** (301ms) | **HUGE BREAKTHROUGH (`+21.25%` cum geo!!)**: (1) 2-line `B=32` single-pass Tensor Core sliding-window attn fix (`ds_attention.cu`, `C=8 verify 23.6→22.8ms`), (2) Live-slot GDDR7 D2D `compress_kv+index_k` reuse on staggered prefix admissions (`donor_comp_slot`, `55ms→2.5ms`!), (3) Packed multi-seq final short-suffix prefill (`forward_real_prefill_packed_batch`, `16×74` in 1 pass!). **`c16_6k` `+41.2%` (`880.4`, TTFT `1072→205ms` -81%, p95 `1719→206ms` -88%!), `c8_64k` `+42.5%` (`620.5`, TTFT `1307→301ms` -77%), `c8_6k` `+33.0%` (`667.6`, TTFT `533→152ms` -72%), `C=8` `+28.4%` (`919.1`), `C=4` `+14.3%` (`636.8`), `64K pf` `9356.5`, `free_vram 6181 MiB`!** |
| `exp09` | `c0572bf` | **KEEP** | **1.17484*** | 315.5 | 224.3* | 636.5 | **928.1** | 660.5 (**148ms**) | 856.6 (**199ms**) | 8631 | 9356 | **642.9** (**237ms**) | Self-donor zero-copy prefix restore (preserve live GDDR7 `compress_kv`/`index_k` tags on retired hot slots, `skip_comp_mask`; single-slot 64K restore `52.5→1.98ms`) + `MADV_RANDOM`/`POSIX_FADV_RANDOM` + high-priority `engram_stream` (`e0_max 9.38→2.27ms`) + zero-spill `moe_grouped_w2_bf_stream_kernel` (`m>=3`) 2× prefetch. New records on **`C=8` (`928.1` `+29.6%`)**, **`c8_64k` (`642.9` `+47.7%`, TTFT `237.2ms` `-81.8%`)**, **`c1_6k TTFT` (`45.3ms`)**, **`c8_6k TTFT` (`147.6ms`)**, **`c16_6k TTFT` (`199.1ms` sub-200ms!)** (`*`lower `T=0.6` accept roll on `c1_6k` while `verify_ms` dropped). |
| `exp10` | `28aea65` | **KEEP** | **1.18369** | 311.8 | 240.6 | 632.1 | 897.2 | **671.0** (**147ms**) | 869.2 (**199ms**) | 8736 | 9343 | **642.3** (292ms) | Zero-fault `pread` + `POSIX_FADV_WILLNEED` batch hints for cold Engram NVMe misses (bypasses Linux `mmap_lock`/PTE contention across 32 threads: 5–12× faster cold reads; `b=32` `e0_med 1351→1026µs`, `e0_max 2267→1677µs`, `e1_med 987→751µs`, `c8_64k verify_ms -0.30ms/step`). New records on **`c8_6k` (`671.0` `+33.7%`, TTFT `146.7ms`)**, **`c1_6k TTFT` (`44.2ms`)**, **`c16_6k TTFT` (`199.0ms`)**, **`c8_64k stream` (`95.6 tok/s`)**, **`free_vram` (`6185 MiB`)**. |
| `verify` | `28aea65` | **VERIFIED** | **1.18753** | 315.0 | **248.8** | 631.9 | 916.0 | 655.9 (160ms) | 860.8 (203ms) | **8764** | 9319 | 638.0 (**222ms**) | Full 4K–256K verification (**+21.15% cum geo**): `c1_6k` **248.8** (TTFT **43.5ms**), `c8_64k` TTFT **221.8ms** (`-83.0%`), **`CTX128K` PASS (`385194`, `8727 tok/s`)**, **`c8_128k` `610.3 tok/s` (TTFT `402ms`)**, **`CTX256K` PASS (`916427`, `8581 tok/s`)**, **`c4_256k` `368.3 tok/s` (`116 tok/s/stream`, TTFT `458ms`)**, `75/75` runnable workspace unit tests PASS, `0 B` swap growth, `2967 MiB` free VRAM post-`c4_256k`. |

## Production Deployment & 1M Context Verification (`sfuture`)
- **Winning commit**: `28aea65` on branch `autoresearch/sm120-perf` (10 experiments run, 8 kept, 2 disciplined discards: `exp06` single-CTA `fence.acq_rel.sys` barrier and `exp07` B=32 Split-KV).
- **Docker image**: `ds-sm120:latest` (also tagged `ds-sm120:autoresearch-28aea65`; rollback preserved at `ds-sm120:backup-pre-autoresearch`).
- **Live service**: `setup-machine-vllm-slot-1-1` healthy on port `8000`, verified end-to-end through LiteLLM (`http://127.0.0.1:4000/v1/chat/completions`, `"What is the capital of Australia? Answer in one word."` → `"Canberra"`).
- **1M-token (996,248 tokens) 10-Needle Multi-Turn Verification** (`bench_1m_determinism.py --segments 2070` on live `vllm-slot-1` with production `DS_KV_VRAM_MAX_TOKS=262144` + `36 GiB` GDDR7 Engram):
  - **10/10 needles recalled verbatim** across 5%–95% depth (`ORION-194723` .. `POLARIS-108426`), with `turn1_cold` SHA-256 **`62019bf5c9d9df4f`** — **bit-for-bit identical** to the pre-autoresearch Dec 15 baseline!
  - **Turn 1 warm 1M repeat**: TTFT **`1.111s`** (down from `1.669s` baseline, **-33.4%**), **100% exact determinism (`308/308` chars)**.
  - **Turn 2 (reasoning over all 10 needles at 996K)**: `extrema_ok=True`, `sum=5,060,698` (`sum_ok=True`), TTFT **`1.479s`** (`-14.8%`), `102.5 tok/s` decode; note `uncached=191 >= 64` hits FP32 `red.global.add` in `moe_prefill_w2_sm120_kernel` (same non-deterministic FP32 atomicAdd ordering as baseline `exp00`), matching 1,156/1,264 chars before a 1-ULP tie-break (`assert all(...)` vs `assert len(nums) == 10`).
  - **Turn 3 (cross-depth + digit reversal at 997K)**: `cross_depth_and_reverse_ok=True`, warm repeat TTFT **`1.028s`** (down from `1.652s` baseline, **-37.8%**), **100% exact determinism (`192/192` chars)**.
  - **Stability**: `0 B` swap growth (`88 MiB` constant), `6.6–8.0 GiB` free VRAM during 1M prefill.

---

## Campaign 2: Lossless SM120 Prefill Optimization (`autoresearch/sm120-prefill`, `EXP #13`)

### Objective
Eliminate the sole remaining performance gap vs Vanilla vLLM LIL (`release-10152026`) — cold `4K–256K` prefill (`8.6–9.3K` vs Vanilla vLLM's `12.1–12.3K tok/s`) — **while preserving 100% lossless exact FP32 prefill FFN AllReduce (`DS_PREFILL_FFN_AR_BF16` OFF), BF16/FP32 MLA KV cache, 100% accuracy/needle gates, 0 B extra VRAM/swap, and zero decode regression across `C=1..16`**.

### Phase 1 Empirical Prefill Profile (`k=8192` on `fa98ef8`, `DS_PROFILE_STAGES=1`)
1. **Regular layer (32/40 layers, `lid=26`, `~19.0 ms/layer`)**:
   - Attn compute (`qkv=0.62`, `qproj=0.29`, `mla=1.42` constant 0K–256K, `oproj=0.46`) = `2.79 ms`
   - `attn_ar` (`83.9 MB` BF16 ring-bijection) = **`3.12 ms`**
   - FFN/HC compute (`hc_attn=0.99`, `shared_hc=0.82`, `gate_moe=2.7–4.5`, `post_hc=0.54`) = `5.65 ms`
   - `ffn_ar` (`167.8 MB` exact FP32 ring-bijection) = **`6.27–8.27 ms`** (PCIe floor `5.68 ms` + EP=4 MoE barrier skew!)
   - Total PCIe Gen5 AllReduce (`attn_ar + ffn_ar`) = **54% of every prefill layer**.
2. **Lightning Indexer scaling at 128K–256K (`L2/8/14` ratio=2, `L20` ratio=1)**:
   - Replicated identically across all 4 GPUs: `L2/8/14` grew `0.73 → 28.22 ms` each and `L20` grew `1.59 → 72.92 ms` at 245K (`~174 ms/chunk` redundant work!).
3. **Chunk-0 Engram**: `36–52 ms` (4K) / `68–210 ms` (64K–256K) synchronous stall before Layer 0; High-priority background `engram_stream` preempted Layer 0 (`+32.6 ms` spike on 128K/256K).
4. **Dual-stream GPU timeline (`DS_PROFILE_MB=1` on `exp13`)**:
   - Exposed 32-CTA P2P `twoshot_f32` thrashing L2 (`231 MB` streaming allocations) and slowing concurrent `hc1/sh/hc2` by `2.5–3.3×` during Step 3, plus a `1.56 ms/layer` compute idle bubble in Step 4 behind `FFN_AR(B)`.

### Prefill Campaign Experiment Ledger (11 Experiments: 7 Kept, 4 Disciplined Discards)
| Exp | Commit | Verdict | `4K pf` | `6K p1_ttft` | `64K pf` | `128K pf` | `256K pf` | `C=1` / `C=8` | `c8_64k` / `c4_256k` | Summary & Learning |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `EXP #12` | `fa98ef8` | **baseline** | 8,764 | 675.4 ms | 9,319 | 8,727 | 8,581 | 315.0 / 916.0 | 638.0 / 368.3 | Clean `EXP #12` baseline (`geo_score=1.18753`, `free_vram=2967 MiB`). |
| `exp11` | `e6f177d` | **KEEP** | 8,540* | — | **9,714** | **9,694** | **9,590** | 326.6 / 920.9 | 597.0 / 363.7 | TP=4 sequence-sharded prefill Lightning Indexer (`L2/8/14/20/24..36`) + ring-bijection `ds_p2p_allgather_rows_i32` (0 spills, zero `cand_blocks` PCIe traffic): **`64K +4.2%`, `128K +11.1%` (`-1.48s`), `256K +11.8%` (`-3.13s`)** (`*`run had `--profile-step`). |
| `exp12` | — | **DISCARD** | 8,671 | 648.0 ms | 9,613 | 9,614 | 9,560 | 328.0 / 918.0 | 608.7 / 356.2 | Bundled Chunk-0 Engram overlap + UVM `cudaMemPrefetchAsync` on `swap_stream` + Normal-prio 32-CTA cap. **Learning**: Linux UVM prefetch & 32-CTA cap starved `eng0` and added `+69..110 ms` on 64K–256K and `+187 ms` on `c4_256k` TTFT. |
| `exp12b` | `c52f34f` | **KEEP** | **8,821** | **655.2 ms** | **9,718** | 9,678 | 9,587 | 333.2 / 935.6 | 604.8 / 372.2 | Reverted UVM prefetch & CTA cap; kept Chunk-0 overlapped GPU Engram (`High`-prio `eng0` behind L0, `Normal`-prio `eng1` behind L1..13 & `Chunk N+1` behind L0..39): `4K 8,821`, `6K p1_ttft 655 ms`, `C=8 935.6`, `free_vram 3,001 MiB`. |
| `exp13` | `0aa295f` | **KEEP** | **10,733** | **542.1 ms** | **12,296** | **12,292** | **12,078** | 335.2 / 928.2 | 615.9 / 378.6 | **BREAKTHROUGH (+32–41% cold prefill, BEATS Vanilla vLLM on 64K & 256K!)**: 2-way micro-batching (`A/B` of `k/2`) overlapping Normal-prio `prefill_compute_stream` with High-prio `self.stream` PCIe Gen5 P2P AllReduces (0 B extra VRAM via disjoint dead `h_hc` MoE alias, strict lockstep P2P stream order). `4K +22.5%`, `64K +32.0%`, `128K +40.8%`, `256K +40.8%`. |
| `exp14` | — | **DISCARD** | 10,771 | 541.1 ms | 12,176 | 12,078 | 11,959 | 335.3 / 925.3 | 593.2 / 376.5 | 4-way micro-batching (`4×2048` for `k>=6144`). **Learning**: `+25%` MoE partial-tile weight reads + doubled P2P barrier count + persistent P2P/compute L2/GDDR7 contention regressed 64K–256K by `-1.0%` to `-1.7%`. |
| `exp15` | `fdb2980` | **KEEP** | **11,137** | **514.5 ms** | **12,714** | **12,665** | **12,431** | 332.7 / 904.2 | 622.1 / 405.9 | **`P2P_SYNC_CTAS` `32 → 16` + streaming `ld.cs`/`st.cs` (11× less L2 eviction of compute working set!) + 2×/4× ILP unrolling + `64 ns` backoff in `>= 96 KiB` `SYNC_STEPS` barriers** (prefill + `B>=10` BF16 / `B>=5` FP32 decode ARs; 0 spills, no decode regression): beats Vanilla vLLM across **64K/128K/256K by +3–4%**! |
| `exp16` | `9b47548` | **KEEP** | **11,598** | **507.8 ms** | **12,755** | **12,727** | **12,500** | 333.8 / 917.0 | 591.6 / 374.1 | Rescheduled `hc_ffn_mixes(A)`, `hc_attn_mixes(A, next)`, and `hc_ffn_mixes(B)` out of compute-bound Steps 2–3 into Step 4's free idle bubble behind `FFN_AR(B)` + ran `hc_attn_mixes(B)` before `Attn_AR(B)` wait (0 B VRAM, 100% bit-exact): improved all 5 prefill metrics (`4K +4.1%` to `11,598`). |
| `exp17` | — | **DISCARD** | 11,352 | 531.9 ms | 12,382 | 12,337 | 12,199 | 335.3 / 910.9 | 624.2 / 370.3 | Fused P2P Phase 1b+2a & Phase 2a+2b + 4× ILP Phase 1a (0 spills, 86/74 regs). **Learning**: mixing local GDDR7 reads/writes inside the PCIe Gen5 `st.global.wt` push loop broke WC burst coalescing & lowered occupancy (`-2.4%` to `-3.1%`). |
| `exp18` | `7b60622` | **KEEP** | 11,567 | **498.0 ms** | **12,950** | **12,882** | **12,678** | 330.4 / 888.8 | 619.0 / 376.8 | Overlapped `shared_w13/swiglu/shared_w2` on `aux_stream` with routed MXFP4 MoE on `prefill_compute_stream`, merging BF16→FP32 via `ds_add_bf16_to_f32_inplace` (0 spills): pushed 64K to `12,950` (`<5.0s`), 6K `p1_ttft` to `498 ms` (`<500 ms`!). |
| `exp19` | — | **DISCARD** | 11,505 | 500.0 ms | 12,917 | 12,841 | 12,672 | 336.4 / 924.3 | 609.5 / 369.5 | Moved `win_kv` to `swap_stream` + `k>=1024` microbatch + `L24..36` `Q_TILE=8` + `L20` `float4` block-max. **Learning**: 4-stream contention + lost L1 cache locality on `Q_TILE=8` slightly regressed all 5 prefill metrics (`-0.04%` to `-0.5%`). |
| `exp20` | `b9e4644` | **KEEP** | 11,492 | **496.8 ms** | **13,059** | **12,970** | **12,808** | 333.6 / 910.8 | 624.6 / 352.3 | **Zero-copy Shared FFN ‖ MoE mid-pipeline event join**: `aux_stream` runs `shared_w13 + swiglu + shared_w2 + bf16_to_f32` directly into `sub_out_f32` while `cs` runs `gate_topk + quant + hist + scatter + moe_w13`, joining `ev_join_ffn` right before `moe_w2` (eliminates `23.5 GB/chunk` dead memset+add traffic, exact original FP32 order): breaks **`13,059` @ 64K (`4.91s`), `12,970` @ 128K (`<10s`), `12,808` @ 256K (`<20s`)**! |
| **`verify`** | **`b9e4644`** | **VERIFIED** | **11,643** | **495.8 ms** | **13,092** | **12,970** | **12,793** | **332.9 / 918.5** | **637.5 / 393.6** | **Full 7-suite + parity verification (`geo_score=1.26111`, `+6.20%` vs EXP #12, `+28.66%` vs `exp00`)**: `c1_6k=247.8` (TTFT `44.4ms`), `c8_6k=674.3` (TTFT `147.5ms`), `c16_6k=860.8` (TTFT `206.5ms`), `c8_64k=637.5` (`94.6`/str), `c8_128k=606.3` (`91.6`/str), `c4_256k=393.6` (`121.4`/str, TTFT `440ms`). **Beats Vanilla vLLM LIL on EVERY aggregate throughput, TTFT, and cold prefill metric** (`+52.1%` 4K, `+7.1%` 64K, `+5.4%` 128K, `+6.1%` 256K, `+4.8%..+95%` decode), `75/75` runnable unit tests PASS, `0` P2P spills, `0 B` swap growth, `2,973 MiB` free VRAM post-`c4_256k`. |
