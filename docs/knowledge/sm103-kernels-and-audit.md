# SM103 kernels and our own audit

Six compiled TUs under `crates/ds-cuda/csrc/` (plus `ds_common.cuh` and
`ds_kernels.h`), 113 `__global__` kernels, ~12.8k lines of CUDA.

| TU | Lines | What it owns |
| --- | ---: | --- |
| `ds_quant_gemm.cu` | 3,574 | MXFP4/FP8 GEMV+GEMM, grouped MoE w13/w2, SwiGLU, act-quant |
| `ds_norm_rope.cu` | 3,458 | RMSNorm, YaRN RoPE, HC pre/post, scatter/write |
| `ds_megakernel.cu` | 1,390 | Router+HC and Attn-HC fusion |
| `ds_attention.cu` | 1,319 | sparse MLA (FlashMLA), indexer topk |
| `ds_cublaslt.cu` | 1,311 | cuBLASLt wrappers + prequant |
| `ds_moe.cu` | 828 | gate, topk, group |

Rust side: 60+ distinct `ffi::ds_*` entrypoints in `crates/ds-engine/src/model.rs`.
The dense GEMMs are **cuBLASLt** (`ds_cublaslt_mxfp8_gemm_bf16` is the most-called
entrypoint); the native SM103 kernels own MoE (including native Blackwell 5th-Gen
`tcgen05` `UTCQMMA` + TMEM + hardware `block_scale` MXFP4×MXFP8 for large-M prefill
in `ds_quant_gemm.cu`), FlashMLA attention, Lightning Indexer, norms, RoPE, HC,
routing, Engram, and CUDA-graph plumbing.

## The last-arriver pattern (the one real decode fusion trick)

`ds_megakernel.cu` fuses FFN-router + HC into one launch of **584 CTAs** (384 gate
+ 200 HC) and Attn-HC into **200 CTAs**:

- every CTA does its work tile, then
  `atom.global.acq_rel.gpu.add.u32` on a per-layer `DsRouterHcSync`;
- the CTA that observes `old == N-1` is the last arriver and immediately runs the
  reduction (`topk_and_group_384_6`, or multi-warp Sinkhorn-20 for all M tokens);
- GPU-scope release/acquire gives it visibility of every prior write, so there is
  **no `__threadfence`, no `__nanosleep`, no polling, no epoch barrier**.

This is genuinely Blackwell-shaped: correct because of acq_rel semantics, not
because of a spin loop. Two things to keep in mind:

1. It **serializes** the reduction into one CTA. `MEGA_HC_SPLITS = 8` partial
   lanes (`[16, 25, 8]`, row 24 = sum_sq) are what keeps that from dominating.
2. It is gated to `b <= 16` (`use_router_hc_mega = b <= 16 && n_loaded == 384`).
   Above B=16 the non-fused path runs. The 24+ concurrent-agent target is
   therefore *outside* the megakernel path today.

## Cache-hint PTX worth reusing

```
ld.global.nc.L1::no_allocate.L2::256B.v4.u32      // no L1 allocate, 256B L2 sectors
ld.global.nc.L1::no_allocate.L2::256B.v8.f32      // 256-bit loads
st.global.cg.f32                                  // L2-only store
```

Streaming expert weights through `L1::no_allocate` + 256B L2 sectors is a measured
win (autoresearch #43, #44, #52) — it stops a one-shot GEMV from evicting the
reused working set out of L1.

## The audit has three blind spots — know them before citing it

`scripts/sm103_static_audit.ts` is a CPU-only `nvcc` + `cuobjdump` audit. It is
careful about provenance (128-bit per-kernel SASS SHA-256 over opcode and
scheduling/control words; `-Xptxas=-v` and `-lineinfo` produce **0/113 SASS
diffs**, so the profiling flags do not perturb codegen) — but three columns lie:

1. **`MMA` does not count the MMA we use.** The regex is
   `^(HMMA|IMMA|QMMA|OMMA|DMMA|BMMA|UTCMMA|UTCQMMA|UTCHMMA|UTCOMMA|TCGEN)` — 5th-gen
   tcgen05-class opcodes only. `ds_attention.cu` issues
   `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` and
   `ldmatrix.sync.aligned.m8n8.x4.shared.b16` (`.trans` for K^T) for FlashMLA, and
   every one of those rows reports `MMA 0`. The column cannot answer "are we on
   Tensor Cores?" — which is exactly what a reader wants it for.
2. **`LDGSTS/TMA` counts `UTMA*/TMA*` only.** `ldmatrix` is not counted anywhere, so
   `0/0` means "no bulk-tensor TMA", not "no async matrix movement".
3. **`BAR` includes `MEMBAR|FENCE|SYNCS`**, not just `BAR`/`BSYNC`. A high BAR count
   is not automatically a barrier-heavy kernel.

## Spills: the header is wrong at B=16

`ds_megakernel.cu`'s banner says *"ZERO __threadfence(), ZERO __nanosleep() spin-waits,
ZERO polling loops, ZERO epoch barriers, ZERO stack spills!"*

- Fences: **true**. `__threadfence` appears once in the file, in that comment.
- Spills: **false**. The audit finds exactly one kernel with static register spills —
  `ffn_router_hc_megakernel_16`, `Stack 8 B, Spill S/L 8/8`. Zero-spill holds at
  B <= 8 and breaks at B = 16.

Do not repeat the banner as a fact; quote the audit row.

## Profiling state (`nsys` vs `ncu`)

- **`nsys` kernel timing (collected on `main@0365ce4`, 2×14.6k cold prefill = `4,189.9 ms` GPU):**
  48.9% `tcgen05` HBM MoE (`2,050 ms`), 14.8% L2..39 `sparse_mla_tc_fused_kernel` (`620 ms`),
  13.6% cold 4-expert `tcgen05` MoE (`569 ms` across 3,968 small launches), 11.8%
  `hc_mixes_dot_splitk_kernel` (`495 ms` — immediately fixed in `ba0e021` for `+9.65%`
  → `7,227.89 tok/s`), 4.5% dense FP8 cuBLASLt GEMMs, and `426.8 ms` Grace-C2C H2D DMA
  (`344.4 GB/s`, overlapped behind HBM MoE).
- **`ncu` hardware stall/roofline counters are still not automated in scripts or receipts.**
  Full counter access is enabled on this host (`/usr/local/cuda/bin/ncu`), and static
  zero-spill reports still do not prove stall-free execution or zero dynamic local-memory
  traffic.

## Plumbing that is easy to miss

- The 40-layer pipeline is **CUDA-graph captured per batch size**
  (`CudaGraphExec::capture`, `real_graphs: HashMap<usize, GraphExec>`). Timings at a
  new batch size pay a capture; timings at a seen batch size do not.
- `self.stream.is_idle()` after the graph launch is not a wait — it is the doorbell
  push that lets the GPU start Layer 0 *while* the Grace CPU gathers Engram. If you
  ever "clean that up" into a real sync, you pay the full Engram latency.
- Sampling: at `temperature <= 1e-4` the GPU's `out_ids` are taken directly;
  otherwise `b * 129,280` f32 logits come to the host and are sampled there.
