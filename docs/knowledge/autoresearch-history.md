# Autoresearch history: 78 runs, and what they cost

Source: prior autoresearch campaign logs (`log.jsonl`, `ideas.md`,
branch `autoresearch/deepseek-tps-20261128`). This is the only place the best
numbers live — see the `latest.md` provenance note in
[benchmarking-and-receipts.md](benchmarking-and-receipts.md).

Tally: **22 keep, 43 discard, 13 crash** over one session. Objective:
`decode_tps_c1`, higher is better, with C=4/8/16 monitored as co-equal goals.

## The curve

| | C=1 decode | Note |
| --- | ---: | --- |
| run #1 baseline | 47.7 tok/s | TTFT 22,802 ms, C=16 agg 129 |
| historical pre-session | ~81 tok/s | short-context, ~809 input tokens, max batch 8 |
| run #52 (best kept) | **458.8 tok/s** | ITL 2.18 ms, draft 0.87 ms, verify 9.69 ms, 4.85 tok/step |
| run #54/#55 (discarded) | 424.4 / 285.6 | TTFT **1,837 ms**, C=8 533.6 agg, C=16 599.6 agg |

Keep ladder: 47.7, 126, 159, 167, 174, 180, 186, 193, 199, 202, 203, 207, 208, 269,
298, 394, 405, 408, 417, 426, 429, **459**.

## What actually moved the needle

- **#20 — DSpark-5 lossless greedy speculation** (207.5 -> 269). A B=5 draft graph
  proposes 5 tokens, a B=6 causal verify graph scores them, ~3.5-4.85 are accepted.
  Lossless, so legal under the no-quality-loss rule. This was the largest single
  structural win and it converted the MoE from per-token weight traffic to
  per-step weight traffic.
- **#37 — Engram overlap + UVA-first wave-aligned MoE grid** (297.6 -> 393.6).
  Issuing cold Grace-UVA experts in Wave 0 alongside HBM experts
  (`2-UVA+4-HBM` interleaving) hid 1-2 cold misses per layer behind HBM work, and
  moving the Engram gather behind GPU L0..L13 took it to 0.00 ms critical path.
- **#48 — compute-engine table patching** (see
  [memory-and-expert-residency.md](memory-and-expert-residency.md)). Removed a
  0.50-0.70 ms/step Copy-Engine head-of-line stall.
- **#52 — cuBLASLt determinism** (428.8 -> 458.8). Not a kernel win: 6 warmups,
  32 autotune iterations, 5% hysteresis to stop random splitK flips. See the noise
  hazard below.

## Negatives — do not re-try these blind

**The persistent megakernel has been tried and lost by 10x.** #50 "Stage 2a
Persistent 640-CTA Fused MoE (w13+SwiGLU -> per-expert L2-hot w2)" scored
**44.1 tok/s** against ~426 at the time. `ideas.md` correctly defers it: *"Revisit
persistent MoE megakernel (Exp#50) once `tcgen05` cuts register pressure to ~40-50
regs"*. Do not restate the "full GPU-resident megakernel" goal as if it were
untried — it was tried, and register pressure is the named blocker.

**The Blackwell `tcgen05` path went 0-for-16 in decode, then broke through in prefill.**
In the single-stream decode sweep (`B <= 16`), 16 `tcgen05` / `m16n8k32` MXFP8–MXFP4
attempts scored **11 crashes, 5 discards, 0 keeps** (the sole measured run, #65, hit
279.4 tok/s vs cuBLASLt's 425.9), so cuBLASLt still owns dense GEMMs and BF16/FP16
grouped MoE still owns `B <= 16` decode. In Board Campaign `#469` (large-M prefill,
`main@ba0e021`), native Blackwell 5th-Gen
`tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale` + TMEM (`UTCCP` + `UTCQMMA` +
`LDTM.x16`, 0 spills, `W13=80r`, `W2=69r`) **succeeded on real weights** (`#1841`,
`8f81228`), jumping `+12.4%` (`5,785 → 6,503 tok/s`) with all needles, cache, and
decode gates passing. Two key prefill negatives from Campaign `#469` not to re-try
blind:
- **Unscaled `mma.m16n8k32.e4m3.e4m3` + software `fp4→e4m3` + per-K32 FP32 scale FMAs**
  (`#1530`, `-18.1%`): only true hardware `block_scale` (`kind::mxf8f6f4`) beats BF16 TC.
- **Blind pre-routing C2C DMA of all 54 cold experts during Attention** (`#1550`, `-11.2%`):
  contends with Grace-ATS KV reads; host-filtered exact-tile cold staging behind HBM MoE
  already hides `>98%` of Grace-C2C cost at `M = 8192`.
- **5-warp `tcgen05` v3 `mbarrier` K-loop** (`#1932`): deadlocked in warmup (needs standalone
  CUDA unit-test verification of `cp.async.mbarrier.arrive` arrival counts & phase parity
  before retrying).

## Campaign `#469` (Board parallel autoresearch: prefill `938.59 → 7,227.89 tok/s`, 7.70×)

Receipts live in `results/prefill-20261129-*.json` on `main@ba0e021` (measured via
`scripts/bench_prefill.sh` across ~3.8k / ~15.7k / ~63.2k cold prompts, guarded by
8k & 32k deep needle retrieval, 99.85% different-tail partial-prefix reuse, `fib(10)`,
and C=1 DSpark-5 decode `>= 420 tok/s`):

| Commit | Change | `prefill_tok_s` | 63.2k TTFT | Note |
| --- | --- | ---: | ---: | --- |
| `0a86911` | Baseline (`k <= 16` decode graphs) | 938.59 | 68.22 s | `results/prefill-20261129-123244.json` |
| `001d817` | Skip dead L39/LM-head & non-tail DSpark seed (`#481`) | 972.33 | 65.46 s | `+3.59%` |
| `c9a0c41` | `M=512` `PrefillScratch` + 0-spill TC MXFP4 MoE (`#484`) | 2,314.37 | 27.75 s | `+138.02%` |
| `551af5f` | 72-core Grace AArch64 NEON + `prfm` Engram gather (`#656`) | 2,326.26 | 27.60 s | `75.2 µs` at `M=512` |
| `b53f5af` | Q-tiled SM103 TC Indexer + fused FlashMLA (`#934`) | 2,667.65 | 23.64 s | `+14.68%` |
| `befe4b7` | `M=2048` + 2-bank CE C2C staging + fused W13+SwiGLU (`#855`) | 4,652.54 | 13.72 s | `+74.41%` |
| `0a1e39d` | `M=4096` + multi-bank C2C ring + zero-`cudaHostAlloc` bounce (`#1536`) | 5,108.38 | 12.51 s | `+9.80%` |
| `1a087cf` | 512-tok 4-stage Indexer + 4-stage FlashMLA (`#1733`) | 5,785.30 | 10.84 s | `+13.25%`; 63k matches 16k |
| `8f81228` | Blackwell `tcgen05` `UTCQMMA` + TMEM MXFP4 MoE v2 (`#1841`) | 6,502.51 | 9.61 s | `+12.40%`; 0 spills |
| `9141d51` | `M=8192` + compact rolling ring (`#1889`) | 6,534.99 | 9.58 s | proved C2C >98% hidden |
| `0365ce4` | `M=1024` dense/attn strips + 32 MiB large-M cuBLASLt ws (`#1853`) | 6,591.93 | 9.47 s | `7.02×` baseline |
| `ba0e021` | `nsys`-targeted `hc_mixes_dot_sq_m16_kernel` (`#2452`) | **7,227.89** | **8.62 s** | `+9.65%`, **`7.70×` baseline** |

**The 1M-context ATS KV line costs C=1.** #75-#78 all carry "HBM3e Node-1 ATS KV +
RoPE" and scored 423.9 / 305.7 / 399.4 — all discarded, ~35-60 tok/s below #52. It
was landed in `main` anyway, because it is what makes the 1,048,576-token admission
real. That is the correct call under the context floor, but it means **main's C=1 is
not the session best**.

## The governance problem this log exposes

The metric gate is `decode_tps_c1` only. Consequence: the *best concurrency and
TTFT* numbers in the whole session — TTFT 1,837 ms, C=8 533.6 agg, C=16 599.6 agg —
were recorded inside runs #54/#55 that were **discarded** because C=1 fell to
424.4. Likewise #52's own note says *"lazy capture regressed TTFT 2388ms, C=8 396,
C=16 338"*.

So the kept line buys C=1 latency with TTFT and concurrent throughput. AGENTS.md
says never buy a microbenchmark gain by degrading another goal. The single-metric
gate cannot see that tradeoff. Do not "fix" it by changing the metric mid-flight
(that is forbidden); raise it as a harness change with the evidence above.

## Hazards for the next session

- **cuBLASLt autotune noise is ~1.5%.** Without warmups + hysteresis, run-to-run
  flips look like signal. Any C=1 delta under ~1.5% needs the A/B shape from
  `results/fp4-b8-ab-*` before it is believable.
- **Copy Engine head-of-line blocking is invisible in timings.** A tiny H2D on a
  busy stream can cost half a millisecond. Prefer compute-engine patching for small
  table updates.
- **`checks.sh` does not gate on context or reference parity.** It gates build, unit
  tests, CUDA kernels, coherence, `timed_out`, `failure` — and then prints *"Full-
  context and reference-model quality NOT VALIDATED"*. A green check is not a
  quality claim.
- **Draft-side pruning is legal** (#45 Cauchy-Schwarz on the DSpark Markov head):
  verification preserves the target distribution. Target-side pruning is not.
- **The 300 s cap is real.** 13 crashes plus a 226 s agent timeout show the cap
  binds. Split evaluations rather than raising `MAX_CYCLE_SECONDS` (it cannot be
  raised above 300).
