# Memory and expert residency

Where the 475.24 GiB actually lives, and the four things that are easy to get wrong.

All arithmetic below is **derived** from constants in the code, not measured by a
receipt, unless a path is cited. The tiering closes to ~473 of 475.24 GiB, which is
why the plan is credible.

## The four tiers

| Tier | Size | Symbol |
| --- | ---: | --- |
| Dense / attention / shared experts / norms / HC / embed / head | ~8.2 GiB HBM3e | `load_fp8_hbm`, `load_u16_hbm`, `load_u16_uva` |
| Hot routed experts, 330/384 per layer x 40 | **231.1 GiB HBM3e** | `hw::DEFAULT_HOT_EXPERTS_PER_LAYER` |
| Cold routed experts, 54/384 per layer x 40 | **37.8 GiB Grace UVA** | `load_layer_slabs` |
| DSpark-5 MTP experts, up to 128/128 x 3 | up to 6.7 GiB HBM3e | `DsparkState::load` |
| Reusable large-chunk prefill scratch (`PREFILL_MAX_M=8192`, `PREFILL_ATTN_STRIP_M=1024`, `PREFILL_WIN_RING=1536`, adaptive multi-bank cold-expert CE staging keeping `>=384 MiB` free HBM reserve) | ~0.5–0.9 GiB HBM3e (allocated after DSpark) | `PrefillScratch::alloc` |
| Arbitrary partial-prefix KV cache (`128`-token `Arc<WindowBlock>`s in Grace RAM via `WinBlockBouncePool`, `MAX_PREFIX_SNAPSHOTS=64`) | up to 16 GiB Grace UVA LRU cap (0 HBM) | `PrefixSnapshot`, `WinBlockBouncePool` |
| Engram tables, layers 1 and 14 | 189.1 GiB Grace mmap | `ds-engram`, `store.advise_engram_random()` |

Per-expert stride is `EXP_STRIDE = 18,800,640 B` (`crates/ds-engine/src/model.rs`):
`w1`/`w2`/`w3` at 5,120 x 2,304 MXFP4 nibbles each, plus three UE8M0 scale planes.
Check: `18,800,640 x 330 x 40 = 231.1 GiB`, `x 54 x 40 = 37.8 GiB`.

## 1. The 330/384 split is a prior, not a measurement

`load_layer_slabs` ranks every routed expert and puts the top 330 in HBM:

```
hotness(e) = sqrt(softplus(2.15 * ||W_gate[e]||_2)) + gate_bias[e]
```

`softplus`/`sqrt` are the checkpoint's own `scoring_func: sqrtsoftplus`. The `2.15`
and the outer `sqrt` are hand-tuned, not derived. The claim it preserves exactness
is structural, not empirical: routing still reads the same experts, only the memory
they are read *from* changes. Nothing about this ranking has been validated against
a reference model's expert-frequency distribution.

## 2. Residency is dynamic — do not read the split as fixed

Each layer holds `expert_ptr_table: DeviceBuf<DsMxfp4ExpertPtrs>` — per expert,
`{w1, w1_scale, w2, w2_scale, w3, w3_scale, is_hbm}`. Moving an expert between HBM
and Grace is a **pointer patch**, never a weight copy:

- `step_async_hot_swap(max_swaps, min_hits)` stages a patch list and issues
  `ds_patch_expert_tables` — a 1-CTA *compute* kernel over ATS UVA.
- `commit_completed_hot_swaps` drains up to 32 patches per step whose `CudaEvent`
  has fired, through a 2-bank ping-pong staging buffer.
- `max_swaps` is sized by batch so the work lands inside the draft graph:
  `12` at `b == 6`, `4` at `b <= 8`, `20` at `b <= 16`, `0` above.
- Aging is LFU, not LRU: `expert_last_seen`, `expert_activity`, `uva_miss_hits`.
- The Grace slab is `total_uva_slots * EXP_STRIDE` split into a cold part and an
  **LFU shadow part** (`split_at_mut(uva_exp * EXP_STRIDE)`), so a recently
  evicted expert can be promoted without an Engram-style round trip.

Why this is a compute kernel and not `cudaMemcpyAsync`: autoresearch #48. The H2D
copies were head-of-line blocking behind `swap_stream` on the Copy Engine and cost
**+0.50–0.70 ms per step** on the draft graph. Moving 56/48-byte table patches onto
the SM recovered that.

## 3. KV is Grace UVA, and it is 3.12 GiB per full-context request

`ScratchBuffers::alloc` allocates KV as `UvaAtsBuf<u16>` — ATS-coherent Grace
virtual memory, demand-paged — not as an HBM `DeviceBuf`:

```
compress_max_lens = [max_seq_len/2, /2, /2, max_seq_len]   // [524288, 524288, 524288, 1048576]
compress_kv[src]  = max_batch * clen * HEAD_DIM       (512) * 2 B
index_k[src]      = max_batch * clen * INDEX_HEAD_DIM (128) * 2 B
```

Per request, over the 4 sources (`sum(clen) = 2,621,440`):

- `compress_kv` = 2,621,440 x 512 x 2 = **2.50 GiB**
- `index_k` = 2,621,440 x 128 x 2 = **0.625 GiB**
- total = **3.125 GiB per 1,048,576-token request**

At `max_batch = 16` slots that is ~50 GiB of ATS virtual memory. The slot count is
not a fixed constant: it is `--max-num-seqs` (default **16**, arenas capped at 32),
so it is the one serving flag that changes the KV allocation size. 16 x 3.125 GiB is
where the ~50 GiB figure comes from. The *only* HBM
part is a prefault: the first `GPU_PREFAULT_TOKS = 8,192` tokens/slot are
GPU-first-touched so ATS places those pages on NUMA Node 1 (HBM3e) while the rest
demand-pages to Node 0 (Grace). That is ~26 MB/slot, ~400 MiB for 16 slots — three
orders of magnitude below a HBM KV budget.

**So neither "30–36 GiB HBM" nor "0 HBM" is correct.** The truthful sentence is:
*KV is one ATS Grace UVA allocation per slot at 3.12 GiB/request, with ~400 MiB of
HBM-resident hot pages across 16 slots.*

## 4. You cannot see the residency from a receipt

`run_test_cycle.sh` fills `gb300_free_gib` / `gb300_total_gib` from a **passive
`nvidia-smi` query taken before the cycle runs** — i.e. with the GPU empty. A
receipt reporting `248.81 / 249.50 GiB` is telling you nothing about a loaded model.

Two different totals also circulate: `nvidia-smi` reports ~249.5 GiB, while
`cudaMemGetInfo` (the in-process path, `hardware.gb300_total_gib`) reports
250.6865234375 GiB = `256_703 MiB / 1024`. Do not mix them in one comparison.

There is currently **no cycle receipt that records the loaded tiering**. If you
need it, `DSPARK_EXPERT_PLAN` and `HBM_AFTER_LOAD` are logged via `tracing::info!`
at load time in `model.rs` (run with `RUST_LOG=info`) — capture those, do not infer
from the pre-load `nvidia-smi` HBM line.

## Guards

- Full-model load refuses below **215 GiB free HBM** (`free_gib < 215.0` bail), so a
  live service holding HBM fails clearly instead of OOM-killing.
- `max_batch` must be in `1..=MAX_RUNNER_TOKENS` (`64`).
- Probe mode allocates `max_seq_len = 128` and loads Layer 0 only with 16 experts
  (12 hot), which is why it is safe to iterate beside `vllm-current.service`.
