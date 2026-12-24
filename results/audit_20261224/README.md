# Audit 2026-12-24: `c37fd01` against `217ff86`

Host: 4× RTX PRO 6000 Blackwell, default `C=16` profile, one engine at a time. `217ff86` is `v20261222` plus the two 2026-12-23 fixes and the Tensor Core image attention. `c37fd01` adds the sliced image encode, prompt turns and the ordered prefill MoE sum, and ran with `DS_VISION_SLICE_MS=48 DS_PREFILL_TURN_MAX_TOKENS=4096`.

The gates of both builds were measured in the same hour (15:59 to 16:12 EST), `217ff86` 55 minutes after its load and `c37fd01` 5 minutes after. The other sections give their own times.

## Files

| File | Produced by |
|---|---|
| `parity_<commit>_r{1,2,3}.txt` | `scripts/bench_parity.py`, three runs |
| `scale_<commit>_r{1,2,3}.json` | `scripts/bench_scale.py --suites gates,c1_6k,c8_6k,c16_6k`, three runs |
| `scale_<commit>_long.json` | `scripts/bench_scale.py --suites c32_6k,c8_64k`, one run |

In run 1 the 4K and 6K prompts are computed from scratch. Runs 2 and 3 restore them from the prefix cache, which is why `NEEDLE 4K prefill_tps` reads about 119k there.

## Gates

Three values are the three runs in order. Tokens per second are totals.

| Measure | `217ff86` | `c37fd01` |
|---|---|---|
| `python`, 1 stream, 256 tokens (tok/s) | 373, 383, 385 | 366, 384, 384 |
| `long_code`, 1 stream, 512 tokens (tok/s) | 319, 330, 328 | 317, 330, 329 |
| `C=4` / `C=8` (tok/s) | 686, 708, 692 / 1,034, 1,030, 1,030 | 655, 732, 770 / 1,059, 1,026, 1,044 |
| `c1_6k` (tok/s) | 265, 287, 267 | 271, 269, 256 |
| `c8_6k` (tok/s) | 731, 753, 764 | 733, 756, 808 |
| `c16_6k` (tok/s) | 941, 972, 974 | 963, 971, 959 |
| `c32_6k` / `c8_64k` (tok/s, one run) | 943 / 712 | 973 / 710 |
| `c1_6k` TTFT p50 (ms) | 42, 41, 41 | 43, 42, 42 |
| `c8_6k` TTFT p50 (ms) | 174, 138, 138 | 180, 154, 150 |
| `c16_6k` TTFT p50 / p95 (ms) | 206, 190, 191 / 207, 192, 192 | 208, 193, 195 / 209, 194, 196 |
| `c8_64k` TTFT p50 (ms, one run) | 268 | 323 |
| 6K warm prefix TTFT (ms) | 46, 44, 44 | 47, 45, 44 |
| New 6,173-token prompt TTFT (ms, run 1) | 521 | 553 |
| 4K needle cold prefill (tok/s, run 1) | 11,600 | 11,000 |
| 64K needle cold prefill (tok/s) / TTFT | 13,021 / 4.92 s | 12,361 / 5.18 s |
| `greedy_factual`, `python_exec`, `prefix_cache`, 4K and 64K needle, `python == python_repeat` (768/768) | pass in every run | pass in every run |

Decode throughput is unchanged. Cold prefill read about 5% lower on `c37fd01` in one run per build, and first token was later when several requests arrive together (`c8_6k` in two of three runs, `c8_64k` in its one run). The cause of neither was isolated: the builds differ in prompt turns, the ordered sum and time since load.

## Mixed traffic

**The harness for this section is not in this repository.** Method: 4 to 8 text streams generate a counting sequence (checked token by token) while one other request arrives. The stall is the longest gap between two consecutive tokens of any stream, timed by the client. Images are generated text cards never sent before; a "new" prompt is text never sent to this host, so its Engram rows come from NVMe. `217ff86` was measured from 14:39 to 14:57 on an earlier load of the same image, and its 30K and 60K rows at 16:01. `c37fd01` was measured from 16:10 to 16:22.

| Arriving request | `217ff86`: seconds / longest stall | `c37fd01` |
|---|---|---|
| 1 new image (8 streams) | 0.35 to 0.36 s / 256 to 257 ms | 0.45 s / 161 ms |
| 8 new images, one request each: last one done | 2.36 to 2.47 s / 256 to 275 ms | 3.10 s / 160 ms |
| 4 new images in one request | 0.97 to 0.98 s / 722 to 727 ms | 1.31 s / 346 ms |
| 5 new images in one request | 1.67 s / 902 ms | 2.07 s / 273 ms |
| 6 new images in one request | 2.06 s / 1,062 ms | 2.38 s / 313 ms |
| 9 new images in one request | 2.93 s / 1,503 ms | 3.05 s / 474 ms |
| New 3K-token prompt | 0.42 to 0.45 s / 351 to 373 ms | 0.39 to 0.41 s / 324 to 325 ms |
| New 6K-token prompt | 0.75 to 0.80 s / 675 to 718 ms | 0.64 to 0.66 s / 343 to 344 ms |
| New 12K-token prompt | 1.34 to 1.39 s / 946 to 1,004 ms | 1.17 to 1.18 s / 346 to 454 ms |
| New 30K-token prompt | 2.75 s / 1,008 ms | 2.66 s / 470 ms |
| New 60K-token prompt | 5.98 s / 1,678 ms | 5.29 s / 632 ms |

- Runs per cell: two for the 3K to 12K prompts; one for the 30K and 60K prompts and for 5, 6 and 9 images; for 1, 8 and 4 images two on `217ff86` and one on `c37fd01`.
- Content checks, on both builds: every stream exact and every image line and hidden code right in all rows except 1, 8 and 4 images, which check the HTTP status only (all 200).
- The same image requests sent alone take the same time on both builds. Beside streams they finish 4 to 34% later on `c37fd01`, because the streams get turns in between.
- A health-check client sent three short requests about every five minutes during these runs and was not paused.

## Repeatability

- **Kernel test** (`kopt_prefill_moe_repeat` in `crates/ds-cuda/src/lib.rs`, 200 runs each at 64, 512, 2,048 and 8,192 tokens, one card): the atomic sum gives 200 distinct outputs of 200; the ordered sum gives 1, with 0 elements different from a fixed-order reference.
- **Live, `c37fd01`:** 22 prompts of 63 to 12,464 tokens, each computed from scratch twice (0 cached tokens): 22 of 22 identical, and identical again on two earlier engine starts with the same turn setting.
- **Control:** the fixed binary with `DS_PREFILL_MOE_ATOMIC=1`: 2 of 22 identical (the two 63-token prompts, which do not reach this kernel).
- **Still state-dependent, each case repeatable:** a result depends on how much of the prompt was restored from the prefix cache, on which other requests share a pass, and on the turn setting for prompts of 4,096 tokens or more.

## Image resize (found, not fixed)

**The harness for this section is not in this repository.** Compared with the official `image_processor.py` on 27 images: grids and padding match on all. Images that need no resize are pixel-identical. Images that are resized differ in 0.01 to 24% of pixel values, by at most 1 to 24 of 255 levels and by up to 0.3 of a level on average. Each of 50 reading images, 33 of which need a resize, was sent as it is and already resized by the official code: the answers were identical on all 50. The effect on free-text answers was not measured.

## Earlier steps since `v20261222`

| Change | Compared | Result |
|---|---|---|
| Draft re-sync (`898741f`) | 2026-12-23, before / after, prompts sharing a header with a longer cached prompt, 512 tokens | 1 stream 193 → 281 tok/s, 6 streams 510 → 650 tok/s, TTFT unchanged |
| Huge-page policy (`84c1c2f`) | 2026-12-23, same binary, `DS_PREFIX_THP=1` / default, 30 and 60 new prompts of about 5,000 tokens on a host that ran out of free 2 MiB blocks | step that saves the prompt to the prefix cache (wait for the cards, then copy to host memory): median / p90 / max 263 / 1,625 / 1,923 ms → 179 / 181 / 183 ms; the copy alone, median 62 → 7 ms |
| Tensor Core image attention (`3d6efd5`) | 2026-12-24 morning, the two fixes above alone / with `3d6efd5` (`217ff86`), one new 1344×1344 image | encoder 1,600 → 97 ms; request on an idle engine 1,794 → 295 ms; stall of 8 text streams 1,759 → 255 ms |

## Not measured on `c37fd01`

MMLU-Pro, `c8_128k`, `c4_256k`, the 1M suites, the `1m` profile and the vLLM comparison. Those receipts are in `../audit_20261222/` and belong to `v20261222`. The longest soak on `c37fd01` was 12 mixed rounds (8 streams and 24 images each) over 6 minutes.
