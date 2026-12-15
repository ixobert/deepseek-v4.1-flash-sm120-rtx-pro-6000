# d1-3B decision endpoint feasibility

Status: investigation only; no endpoint or inference provider implemented.

Branch: `feat/d1-decision-endpoint`
Base: `0096e70` (clean HEAD, excluding the original worktree's unrelated edits).
Inspection: 2026-11-30 (host local time).

## Requested use case

A separate, low-latency decision endpoint using `LiquidAI/d1-3B` on this
machine's RTX PRO 2000 Blackwell. Useful workloads include agent routing,
tool-result checks, guardrails, and triage without generating an answer string.
This is not a substitute for the DeepSeek coding/chat provider.

## Findings

- Native checkpoint: approximately 6.25 GB / 5.82 GiB, BF16, 3.12B parameters.
- Native context: 32,768 tokens, including state, question, and prompt framing.
- Backbone: LFM2.5-VL; text config has 30 layers, of which 8 use full attention
  and 22 use convolution. Hidden width 2,048; 32 query heads, 8 KV heads;
  intermediate width 10,752. Vision is SigLIP2 NaFlex, 400M parameters.
- This is not chat generation: answers are probabilities read at the answer
  slot, with zero generated tokens. A generic chat wrapper is not equivalent.
- Reference question types: `noul` (P(yes)), `choice` (named options and their
  probabilities), and `score` (expected ordinal level, 2–10 levels).
- Readout max-pools logits across each option's token aliases, then softmaxes
  over options. Native option order, aliases, yes/no forms, state rendering,
  and score legends must be preserved, not replaced with a text parser.
- The reference shares state computation across question branches using its
  hybrid attention/convolution tree implementation. Questions must not attend
  to sibling questions. A native implementation must reproduce both attention
  and convolution branch isolation.
- Liquid's current documentation deprecates d1-3B in favor of d1-2B. Do not
  silently substitute another checkpoint; the request explicitly names 3B.

## Blocking repository contracts

The existing `AGENTS.md` explicitly reserves the RTX for display, requires every
provider/launcher to enforce the GB300 UUID and ATS modality, requires native
SM103 compute, and requires at least 500,000 tokens of context per request.
The requested GPU and this model's native 32k context conflict with those rules.
Do not weaken the GB300 guard, change its CUDA build target, silently extend
RoPE/context, or claim this model meets the repository's context requirement.

A scoped decision-provider policy change is required before implementation or
GPU loading. It would need to permit a separate RTX-only process and this
model's actual native context, while preserving existing DeepSeek invariants.
The policy change was not made during this investigation.

## Observed hardware and estimated memory

`nvidia-smi` at inspection:

| GPU | Total MiB | Used MiB | Free MiB |
| --- | ---: | ---: | ---: |
| RTX PRO 2000 Blackwell | 16,311 | 18 | 15,811 |
| GB300 | 256,703 | 255,481 | 8 |

The RTX UUID is `GPU-286193ac-34a5-bcf6-1b1d-516e184c0e00`.
These observations are not reservations. No CUDA context was initialized by this
investigation, no weights downloaded or loaded, and no service stopped or
reconfigured. `vllm-current.service` reported inactive; this does not imply the
GB300 is idle or identify the process occupying its memory.

An initial budget for investigation, **not a validated fit**:

| Category | Budget GiB |
| --- | ---: |
| Full BF16 weights including vision | 5.83 |
| Attention/convolution state and question branches | 1.00 |
| Activations and attention/linear workspace | 3.00 |
| CUDA/runtime/allocator overhead | 1.00 |
| Display and safety headroom | 2.00 |
| Total | 12.83 |

Do not allocate an unused full-vocabulary logit tensor at every state position.
Use exact answer-position readout. Do not quantize weights/activations or lower
native precision to fit. A single 32k BF16 KV layout for eight attention layers
would occupy 0.5 GiB (8 layers × K/V × 8 KV heads × 64 head dimension × 2 bytes
× 32,768 tokens), but a decision call need not retain an autoregressive cache.
This arithmetic does not establish actual transient memory or branch capacity.
Prefix-cache allowance for an initial uncached baseline is zero; concurrency
and full-context operation are not validated. Recheck live free memory and
measure peak allocations before selecting any admission limits.

## Proposed implementation after policy resolution

1. A separate Rust executable/crate, without linking the GB300/ATS engine or
   changing existing `ds serve` behavior. No Python/GIL inference hot path.
2. Fixed checkpoint entry `./models/d1-3b`, required to be a symlink to an
   existing compatible checkpoint; load exclusively through that entry.
   No downloads on startup, alternate paths, device flags, or GPU fallbacks.
3. `POST /v1/decisions` accepting `state` and named `questions`, returning
   `answers` and `usage: {input_tokens, output_tokens: 0}`. Start text/JSON-only
   with images explicitly rejected, not ignored; image parity is a separate
   implementation gate. Add `GET /health` and `GET /v1/models`.
4. Port native prompt/alias/readout semantics to Rust. Use reference fixtures
   to verify exact token IDs, JSON rendering and option ordering. Reject
   over-context requests without truncation. Begin with independent exact
   question forwards before implementing shared-trunk optimization; measure
   baseline cost and preserve reference usage accounting.
5. Implement native BF16 LFM2 text computation for the permitted device,
   preserving reference accumulation/normalization behavior. Do not assume
   that existing DeepSeek kernels or SM103 binaries support the RTX.
6. Bounded admission/queueing, request size limits, disconnect handling, and
   readiness only after load succeeds. Include TLA+ protocol/route specs,
   bug-catching mutations, and Rust conform traces as required by this repo.
7. Keep Python/Transformers restricted to an offline correctness oracle. Audit
   checkpoint code rather than executing unaudited `trust_remote_code` in the
   server. Pin the reference checkpoint revision in evaluation receipts.

## Correctness and measurement gates

Correctness oracle: the checkpoint's `modeling_d1.py`, `api.py`, `prompt.py`,
`runner.py`, `hybrid.py`, and `lfm2_vl.py`, using the native BF16 model. Verify
single-question and multi-question probabilities, non-ASCII JSON, null/string
states, tokenizer aliases, score endpoints, and reordered choice labels.
Numerical tolerances must be established against repeated/reference shape
variation, not chosen after seeing a failed comparison.

Representative workloads: short agent routing; three-question ticket triage;
3.4k-token tool-result checking; native-context boundary prompts; C=1 then
bounded C=4 mixed lengths. Add calibrated-label quality evaluation, not only
plausible-looking examples. Images remain unsupported until explicitly validated.

Record cold load, warm p50/p95 decision latency, queue time, input tokens/s,
decisions/s, per-request latency at each concurrency, and peak device memory.
Decode TPS/ITL and generation TTFT are **not applicable** to a zero-output-token
model; do not invent them. Published 4090 latency is not an RTX 2000 measurement.

All test/benchmark cycles must use `./scripts/run_test_cycle.sh` with its
300-second cap and fresh receipts. All host performance, numerical parity,
full-context behavior, concurrency, and quality are **not measured**: blocked
before implementation. This documentation-only investigation ran no tests,
CUDA probes, builds, or benchmarks. No existing provider behavior changed.

## Sources reviewed

- Model card: https://huggingface.co/LiquidAI/d1-3B
- Config: https://huggingface.co/LiquidAI/d1-3B/raw/main/config.json
- Files/checkpoint size: https://huggingface.co/LiquidAI/d1-3B/tree/main
- Prompt/readout: https://huggingface.co/LiquidAI/d1-3B/raw/main/prompt.py
- Reference execution: https://huggingface.co/LiquidAI/d1-3B/raw/main/runner.py
- Current vendor guidance/deprecation: https://docs.liquid.ai/lfm/models/d1-3b

Web `main` was inspected rather than a downloaded/pinned checkpoint. Pin and
record an immutable revision before producing correctness or speed receipts.
