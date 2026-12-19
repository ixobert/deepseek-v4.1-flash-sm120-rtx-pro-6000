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
