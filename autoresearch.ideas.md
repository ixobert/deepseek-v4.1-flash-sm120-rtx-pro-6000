# Prioritized Lossless Autoresearch Backlog (`ds-sm120`)

Ranked by expected end-to-end impact × engineering cleanliness (to be re-ranked after live `nsys` + `DS_PROFILE_STEP=1` baseline profiling).

## Tier 1 — High-Impact, Clean Wins (CUDA + Orchestration)

### Idea 1: Fix `ds_p2p.cu` Barrier Thresholds + Add One-Shot to `f32_moe_partials` + Single-CTA Sys-Flag Polling
- **Hypothesis**:
  1. `ds_p2p_allreduce_f32_moe_partials` (`B=5` DSpark = `102,400 B >= 96 KiB`) has NO One-Shot path and triggers `SYNC_STEPS=true` = **6 cross-GPU system barriers** per MTP layer (18 barriers per draft step!) for just 25 KiB/step.
  2. `B=10..32` BF16 decode (`102.4..327.7 KiB`) triggers `SYNC_STEPS=true` = **6 barriers × 80 ARs = 480 system barriers/step**!
  3. `B=3..9` BF16 decode (`30..92 KiB`) triggers Two-Shot (2 barriers + Phase 2b copy) because `g_p2p_oneshot_max_bytes = 24 KiB`.
  4. `p2p_allgather_logits_f32` runs 3 system barriers unconditionally even for `B=1..6` (`129 KB/row`).
  5. All 32–48 CTAs busy-spin on `ld.acquire.sys` simultaneously instead of 1 CTA polling + GPU-scope release.
- **Target**: Big win across `C=1` (DSpark draft + B=6 verify), `C=4`, `C=8`, `C=16`, and `64K` prefill.

### Idea 2: Lift `B <= 16` Megakernel Cliff to `B <= 32` + Fix `MEGA_HC_SPLITS` (125 -> 250 CTAs on 188 SMs) + Extend `dspark_router_megakernel`
- **Hypothesis**:
  - `ds_ffn_router_hc_megakernel`, `ds_hc_mixes_sinkhorn_fused_bf16`, `ds_hc_post_pre_rmsnorm_5120_bf16`, and `ds_moe_grouped_mxfp4_forward` (`a_f16` / `moe_indices == null`) hard-cap at `m <= 16`.
  - For `B=17..32` (`C=5..10` DSpark verify and `C=11..16` `k=1` DSpark verify!), `layers.rs` falls off the cliff into unfused `hc_post` + `hc_pre_rmsnorm` + legacy `hc_mixes_dot_splitk_kernel` (reloading 1.97 MB `hc_fn` per token!), cuBLASLt gate + `ds_moe_gate_topk` + **single-thread `moe_group_routes_kernel<<<1,32>>>`**!
  - Also `ds_dspark_router_megakernel` only accepts `m == 5`, forcing all batched DSpark (`nb >= 2`) onto cuBLASLt + serial grouper.
  - Also `MEGA_HC_SPLITS = 5` (125 CTAs) leaves 63/188 SMs idle; `MEGA_HC_SPLITS = 10` (250 CTAs) saturates 188 SMs cleanly.
  - Also pass EP=4 local expert count (`96` vs `384`) to `ds_moe_grouped_mxfp4_forward` `max_groups` to cut 44–75% wasted empty CTAs.
- **Target**: Cuts `+5 ms` verify cliff at `B=18..32` (`C=5..10` and `C=11..16` DSpark), speeds up `C=1..16` decode!

### Idea 3: Eliminate 1:64 FP64 Atomics + Collapse & Batch `ds_dspark_reject_sample_*` & `ds_dspark_markov_add_sample_*` + Compact `nb * k_steps` DSpark `lm_head`
- **Hypothesis**:
  - On `sm_120a` (GB202), FP64 runs at 1:64 rate, yet `mb_hist_s1`, `mb_subhist_s1`, `mb_sample_*`, `mb_reject_tail_*` use FP64 + `atomicAdd(double*)` in SMEM! Replacing with exact fixed-point `uint64_t` (`atomicAdd(unsigned long long*)`, 40-bit fractional precision since `expf(-d) in (0, 1]`) eliminates 1:64 FP64 stalls completely while preserving mathematical exactness.
  - Collapse 10 serial launches/seq in rejection sampling (`40–60` launches at `C=4..8`!) into batched multi-stream kernels + fuse `allgather_logits` + sampling into CUDA graphs (`real_prob_graphs[&b]` for plain `T>0` decode and batched DSpark verify!).
  - Compact `h_norm` to `[nb * k_steps, 5120]` before `dspark_lm_head_sharded` & `p2p_allgather_logits_f32` (5× less LM head & AllGather at `k=1`, 2.5× at `k=2`, 1.67× at `k=3`!).
- **Target**: Massive win on ALL `T=0.6` suites (`c1_6k`, `c8_6k`, `c16_6k`, `c8_64k`, `c8_128k`, `c4_256k`)!

### Idea 4: Unlock Fast `C=11..16` Batched DSpark (Single-Launch Draft + `k=1`/`k=2` + TP=4 DSpark MTP Sharding)
- **Hypothesis**:
  - Currently `C=11..16` disables DSpark (`DEFAULT_DSPARK_BATCH_MAX_STREAMS=10`) because drafting splits into 3 serial chunks (`7.3 ms`) AND `B=22..32` verify hits the `B>16` cliff!
  - With Idea 2 (`B<=32` megakernel) + Idea 3 (fast batched prob draft/reject + `nb*k_steps` LM head) + raising `max_draft_streams` to 16 (tiny ~15 MiB dedicated draft scratch for `80` rows, or aliasing prefill scratch) + **TP=4 sharding of DSpark MTP attention (`wq_b`, `wo_a`, `wo_b`) & shared FFN (`shared_w13`, `shared_w2`)** (Idea 4b — also speeds up `C=1` `draft_ms` by ~15–20% and saves ~290 MB VRAM/GPU!), `C=11..16` DSpark (`k=1` or `k=2`) will shatter the `613.6 tok/s` ceiling toward `800–1000+ tok/s`!

### Idea 5: Multi-Sequence Packed Suffix Prefill + GPU-Local D2D Shared-Snapshot Restore (`c8_6k` / `c16_6k` TTFT!)
- **Hypothesis**:
  - `c16_6k` TTFT is `1,407 ms` p50 / `1,929 ms` p95 (`c8_6k` `475 / 927 ms`) when 6,161/6,226 tokens are cached!
  - Root causes: (a) 16 serial `restore_prefix_snapshot` calls with 48 `stream.sync()`s + 2 GiB redundant PCIe H2D; (b) 16 serial 65-token `forward_real_prefill_large` calls interleaved 1:1 with 15 decode steps!
  - **Fix A**: GPU-local D2D broadcast for shared-snapshot restores (restore slot 0 once via H2D, then D2D clone into slots `1..N-1` in ~17 µs/slot!) + double-buffered 32 MiB bounce.
  - **Fix B**: Pack concurrent short-suffix prefills (`rem <= 128` per seq) into ONE single batched 40-layer forward pass (or coalesced batch using per-token `seq_slots` / `pos_ids` directly into `window_kv`)!
- **Target**: `c16_6k` TTFT `1407ms -> ~150-300ms` (5–10×!), `c8_6k` TTFT `475ms -> ~100-150ms`, and higher aggregate `c8_6k` / `c16_6k` E2E TPS!

### Idea 6: Fix TP=4 (`n_heads=16`, `n_hgrp=1`) SM Under-Utilization in `ds_attention.cu` & Lightning Indexer (`ds_norm_rope.cu`)
- **Hypothesis**:
  - `choose_mla_splits` (`ds_attention.cu:3215`) launches 20 CTAs on 188 SMs at `m=1,2` (10.6% SM util!) and an unbalanced 21-split grid at `m=6` (leaving split 20 empty and missing the 4x-unrolled merge!).
  - Single-pass fused MLA kicks in at `m >= 32` → only 32 CTAs on 188 SMs (17% util!) for `n_heads=16`.
  - `4h` sliding-window kernel starves SMs at `m=128..512` (17–68% util).
  - `__launch_bounds__(128, 4)` with 38.5 KB SMEM on 100 KB SM120 caps occupancy at 2 CTAs/SM while starving registers (or compact SMEM <= 33 KB for 3 CTAs/SM).
  - Lightning Indexer `M=1024..2048` leaves 32% SMs idle, and `indexer_select_candidate_blocks_kernel` runs 6 passes instead of 2-pass radix12!
- **Target**: Faster `C=1` verify, `C=8/16`, `c8_64k`, `c8_128k`, `c4_256k`, and `64K–256K` cold prefill!

### Idea 7: Optimize `ds_engram_gpu.cu` + Overlapped Prefill Engram + Async `drain_bank` (`64K–256K` Cold Prefill!)
- **Hypothesis**:
  - `engram_cache_gather_dequant_bf16_kernel` writes `dst0->dst1->dst2->dst3` in identical rank order from all 4 GPUs → **PCIe Gen5 3-to-1 incast**! Rotate `(self_rank + step) % world_size` + 128-bit `st.global.wt.v4.u32` warp-per-row stores + 256-entry constant LUT for exact FP8+UE8M0→BF16!
  - Even bigger for prefill: push raw FP8+UE8M0 (264 B) over PCIe (1.94× less traffic!) and dequant locally at 1.8 TB/s GDDR7!
  - Add 8–16-ahead software prefetch in `ShardClockDir::plan_batch` (543 MiB tag table).
  - Overlap L14 Engram behind Layers 0..13 + Chunk `N+1` Engram behind Layers 15..39 (with early post-L14 bank release event + GPU-side `cudaStreamWaitEvent` instead of 4× host `cudaEventSync`).
  - Move `WinBlockBouncePool::drain_bank` off rank-0's critical path (background thread + coalesced 40–80 D2H calls instead of 2,560 calls/8K chunk!).
- **Target**: Push `64K–256K` cold prefill from `8.6–9.2K` → `12–15K+ tok/s` (beating Vanilla vLLM LIL losslessly!).

### Idea 8: Optimize `sm_120a` Prefill & Decode MoE (`ds_quant_gemm.cu`) + Zero-Alloc Spin-Mailbox `TpFollowers` (`tp4.rs`)
- **Hypothesis**:
  - Prefill MoE: `cp_async_ca_4` for scales (un-stall pipeline), `BM=16/32, BN=128` specialization for `M=64..2048` (eliminate 50–75% idle warps!), swizzled 64B `s_b` (eliminate 2-way bank conflicts), coalesced W13 epilogue, `red.global.add.noftz.v2.f32` in W2 (halve L2 atomics), EP=4 `max_tiles` bound, fuse `moe_bf16_to_mxfp8` into `hc_post_pre_rmsnorm`.
  - Decode MoE: 2× weight prefetch in `rem >= 3` branch of `bf_stream`, and `BM=16` native `mxf8f6f4` for `count >= 5` to eliminate 2–4× weight reloads at `B=16..32`!
  - `tp4.rs`: zero-alloc inline command mailbox + short adaptive spin before park, plus `OnceLock` env caching (`prefill.rs:2017`).

### Idea 9: AllReduce + Hyper-Connections `hc_post` Fusion + Direct-Out Two-Shot P2P (`ds_p2p.cu`)
- **Hypothesis**:
  - Fuse `hc_post` / `hc_post_pre_rmsnorm` into `ds_p2p_allreduce_bf16` / `_bf16_moe_partials` (eliminates 80 launches + 80 full `sub_out` GDDR7 round-trips per step!).
  - Direct-out Two-Shot Phase 2a writes directly into `peer_out[p]` (eliminates Phase 2b GDDR7 copy!).
- **Target**: Direct `C=1..16` decode latency reduction (`~0.5–1.5 ms/step`!).

### Idea 10: Build-Time Speedup (`crates/ds-cuda/build.rs` Parallel `nvcc`)
- **Note**: Parallelizing the 9 `.cu` compiles in `build.rs` with `std::thread::scope` + content-hash skip for unchanged `.cu` files doesn't change runtime speed, only cuts autoresearch compile latency from ~60s to ~12s! Let's check `task-90` first to see how fast incremental builds already are.
