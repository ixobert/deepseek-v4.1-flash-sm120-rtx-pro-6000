# Knowledge notes

Notes on the non-obvious parts of this engine — the things that are expensive to
rediscover and easy to get wrong in prose. **These are notes, not contracts.**
[AGENTS.md](../../AGENTS.md) and [README.md](../../README.md) are the contracts.

## Rules for these files

1. **Every number names the symbol that produces it.** If a number here disagrees
   with the code, this file is wrong. Fix the file, and say which one moved.
2. **Distinguish measured from derived.** "Derived" means arithmetic over
   constants in the code, not a receipt. Never let a derived number wear the
   clothes of a measurement.
3. **Distinguish whole-model from probe.** `EngineMode::Gb300Probe` runs Layer 0
   only; a probe number is a kernel number and never a model TPS.
4. **A receipt you cannot reproduce from this checkout is not evidence.** Cite the
   path, and check the revision it claims.

## Index

| File | What it holds |
| --- | --- |
| [deepseek-v41-architecture.md](deepseek-v41-architecture.md) | The model shape that drives every engine decision: 4-layer compressed MLA KV, Engram, DSpark-5, HC, indexer |
| [memory-and-expert-residency.md](memory-and-expert-residency.md) | Where the 475 GiB actually lives, the 330/384 hot-expert plan, dynamic residency, the real KV budget |
| [sm103-kernels-and-audit.md](sm103-kernels-and-audit.md) | The last-arriver megakernel pattern, native Blackwell `tcgen05` prefill MoE, cache-hint PTX, `nsys` profile findings, and the blind spots in our own static audit |
| [benchmarking-and-receipts.md](benchmarking-and-receipts.md) | How to read a cycle/prefill/cache receipt, what each mode proves, the `8192` constant, the `latest.md` provenance problem |
| [autoresearch-history.md](autoresearch-history.md) | The 78-run decode sweep + Board campaign `#469` (prefill `939 → 7,228 tok/s`): what won, what lost, and the negative results that should not be re-tried blind |

## Doc drift is a recurring failure mode

The KV placement has been documented as HBM, as Grace UVA, and as "0 HBM" at
different times, and the hot-expert count has been 295, 336, and 330. All three
were true at some point. Before writing a memory or placement number into prose,
read the symbol — do not copy the previous paragraph.
