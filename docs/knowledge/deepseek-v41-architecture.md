# DeepSeek-V4.1-Flash-1017: the shape that matters

Source of truth: `models/deepseek-4.1-flash-1017/config.json` (checkpoint metadata,
not configuration) and the compile-time mirror in `crates/ds-config/src/lib.rs`
(`mod ds41`). A `#[test]` asserts the mirror against the real `config.json` when the
symlink resolves.

Checkpoint: **475.24 GiB**, 48 safetensors shards, 96,085 tensors.
Quantization: `quant_method: fp8`, `activation_scheme: dynamic`, weight block
`[32, 32]`, `scale_fmt: ue8m0`, `expert_dtype: fp4`. Dense/attention/Engram weights
are FP8 block-32; routed experts are MXFP4 E2M1 with UE8M0 scales.

## Backbone

| Field | Value |
| --- | --- |
| `vocab_size` | 129,280 |
| `hidden_size` | 5,120 |
| `moe_intermediate_size` | 2,304 |
| `num_hidden_layers` | 40 (plus 3 MTP layers) |
| `num_attention_heads` / `num_key_value_heads` | 64 / **1** |
| `head_dim` / `qk_rope_head_dim` | 512 / 64 |
| `q_lora_rank` / `o_lora_rank` / `o_groups` | 1,280 / 1,024 / 8 |
| `n_routed_experts` / `n_shared_experts` / `num_experts_per_tok` | 384 / 1 / 6 |
| `scoring_func` | `sqrtsoftplus` |
| `routed_scaling_factor` | 1.5 |
| `swiglu_limit` / `rms_norm_eps` | 10.0 / 1e-20 |
| `sliding_window` | 128 |
| `max_position_embeddings` | **1,048,576** |

## The single most consequential fact: KV lives in 4 layers

`kv_source_layer_ids = [2, 8, 14, 20]`, `num_key_value_heads = 1`,
`head_dim = 512`. Every one of the 40 layers attends against KV stored by those four
source layers, and the sliding window (128 tokens, ring capacity
`WINDOW_RING_CAP = 256`) is kept separately per layer.

Consequence: the whole 40-layer model caches **~3.12 GiB per 1,048,576-token
request** (arithmetic in
[memory-and-expert-residency.md](memory-and-expert-residency.md)), i.e. ~3.35 KB per
token. That is roughly an order of magnitude below a KV-per-layer layout and it is
the reason 16 full-context slots fit at all. Any change that makes KV per-layer
again would end the serving contract on this box.

`compress_ratios` in `config.json` is `2` for layers 2..19 and `1` for layers
20..39, which is what produces `compress_max_lens = [524288, 524288, 524288,
1048576]` in `ScratchBuffers::alloc`.

## Engram: 189.1 GiB of CPU-resident n-gram memory

`engram_layer_ids = [1, 14]`, `engram_num_embeddings = [384,006,168, 384,016,682]`,
`engram_max_ngram_size = 4`, `engram_vocab_size = 16,000,000`,
`engram_n_heads = 8`, `engram_head_dim = 256`, `engram_compressed_vocab_size =
99,092`, giving `ENGRAM_HASH_COLS = (4-1) * 8 = 24` gathered rows per token.

The hashing must be bit-exact or the model produces garbage:
`ENGRAM_MULTIPLIERS` in `crates/ds-engram/src/lib.rs` are hardcoded 64-bit values
reverse-engineered from the reference `engram.py`
(`np.random.default_rng(10007 * layer_id)`). There is no way to re-derive them
cheaply — treat them as checkpoint data.

Grace path: `hash_and_gather_dequant_bf16` (rayon over 72 Neoverse-V2 cores with
AArch64 `prfm` 4-row prefetch and bit-exact NEON FP8/UE8M0→BF16 dequant verified
across all 65,536 pairs; `75.2 µs` at `M=512`) hashes n-grams, gathers 24 x 256
FP8+UE8M0 rows straight out of the mmap/RAM tables into a coherent NVLink-C2C staging
buffer, and releases a UVA epoch flag the GB300 `wkv` GEMM spin-waits on
(`ds_wait_uva_flag_u32`). The gather is issued *after* the CUDA graph doorbell is
pushed, so it hides behind layers 0..13 — that overlap is autoresearch #37 and it was
worth ~96 tok/s.

## DSpark-5: lossless greedy speculation

`num_nextn_predict_layers = 3` (`[37, 38, 39]`), `dspark_block_size = 5`,
`dspark_markov_rank = 256`, `dspark_n_routed_experts = 128`,
`dspark_num_experts_per_tok = 3`, `dspark_noise_token_id = 128,799`.

Engine shape: a B=5 draft graph proposes 5 tokens, a B=6 causal verify graph scores
them, ~4.85 are accepted per step. It is **lossless** — the target model verifies
every token, so the output distribution is the target's, not a compromise. That is
what makes speculation legal under the no-quality-loss rule, and it is also why
pruning the draft (autoresearch #45, Cauchy-Schwarz on the Markov head) is legal:
a worse draft only changes the acceptance rate.

## HC and the indexer

`hc_mult = 4`, `hc_sinkhorn_iters = 20`, `hc_eps = 1e-6`, `MIX_HC = 24` mixing
columns. The activation is `sqrtsoftplus`: `sqrt(max(x,0) + log(1 + exp(-|x|)))`,
computed in a numerically stable form in `ds_megakernel.cu` as `r_sqrt_softplus`.

The indexer is a sparse-attention selector: `index_source_layer_ids` (8 layers),
`index_n_heads = 32`, `index_head_dim = 128`, `index_topk = 512`, plus
`candidate_source_layer_id = 20`, `candidate_topk_blocks = 2048`,
`candidate_block_size = 8`. `ds_attention.cu` consumes the resulting topk as
`sparse_mla_attn`.

## Prompt format is native

`crates/ds-frontend/src/template.rs` writes DeepSeek-V4.1 prompt tokens directly
into a `ds_arena::ArenaString`. There is no Jinja interpreter and there should not
be one — the model-specific tokens are `BOS 0`, `EOS 1`, `PAD 2`,
`SYSTEM 128,799`, `USER 128,803`, `ASSISTANT 128,804`, `THINK_START 128,821`,
`THINK_END 128,822`, `DSML 128,825`, `IMAGE 129,264`.

Note that `resolve_v41_reasoning_effort` emits DeepSeek-V4.1's official numeric
`Reasoning Effort: {1..100}` system directive (matching `encoding/encoding.py`:
`minimal=25`, `low=50`, `medium=65`, `high/default=75`, `xhigh=90`, `max=100`,
`none/off/0=chat`) with `<｜System｜>` at index 0. Text you see in a client's
system prompt may come from this file.
