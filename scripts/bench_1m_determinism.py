#!/usr/bin/env python3
"""
1,000,000-Token (1M) 10-Needle Lossless & Multi-Turn Determinism Benchmark for ds-sm120
(DeepSeek-V4.1-Flash-1214 on 4x NVIDIA RTX PRO 6000 Blackwell SM120).

Tests:
  1. Turn 1 (Cold ~1M prefill): 10 needles planted evenly from 5% to 95% depth across ~1,000,000 tokens.
     Verifies all 10 needles are recalled verbatim + measures cold 1M prefill & decode speed.
  2. Turn 1 Repeat (Warm ~1M prefix-cached replay):
     Verifies bit-exact character-for-character determinism (Turn 1 cold == Turn 1 cached repeat),
     proving both 1M determinism AND bit-exact pinned-DMA prefix snapshot save/restore at 1M tokens.
  3. Turn 2 + Turn 2 Repeat (Multi-turn conversation ~1M tokens):
     Builds on Turn 1's reply, asks for the largest/smallest needle codes, exact sum of all 10
     6-digit integers, and a Python assertion snippet, then replays identically for determinism.
  4. Turn 3 + Turn 3 Repeat (3rd turn deep cross-depth recall ~1M tokens):
     References N01 (5% depth), N05 (45% depth), and N10 (95% depth) with digit reversals,
     verifying long-range attention + 100% multi-turn determinism.
"""

import argparse
import asyncio
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx

from bench_scale import _REPO_BLOCK

MODEL_ID = "deepseek-v4.1-flash-1214"

NEEDLES_10 = [
    ("N01", 0.05, "ORION-194723"),
    ("N02", 0.15, "VEGA-281649"),
    ("N03", 0.25, "SIRIUS-372914"),
    ("N04", 0.35, "ALTAIR-468205"),
    ("N05", 0.45, "LYRA-539812"),
    ("N06", 0.55, "CYGNUS-614378"),
    ("N07", 0.65, "RIGEL-725941"),
    ("N08", 0.75, "DENEB-841063"),
    ("N09", 0.85, "DRACO-913587"),
    ("N10", 0.95, "POLARIS-108426"),
]


def build_1m_haystack(num_segments: int = 2070) -> str:
    positions = {int(num_segments * frac): (label, code) for label, frac, code in NEEDLES_10}
    parts: list[str] = []
    for i in range(num_segments):
        if i in positions:
            label, code = positions[i]
            parts.append(
                f"\n[ARCHIVAL RECORD {label} — SEGMENT {i:04d}]: "
                f"The verified telemetry authorization code for sector {label} is {code}. "
                f"Record this exact code ({code}) verbatim for later audit.\n"
            )
        parts.append(f"\n--- Section {i:04d} (cluster={(i * 13) % 97:02d}, rev={i % 19}) ---\n")
        parts.append(_REPO_BLOCK)
    return "".join(parts)


async def stream_chat_greedy(
    client: httpx.AsyncClient,
    url: str,
    messages: list[dict[str, str]],
    max_tokens: int,
) -> dict[str, Any]:
    payload = {
        "model": MODEL_ID,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": "none",
    }
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    chunks: list[str] = []
    usage: dict[str, Any] = {}
    finish_reason: str | None = None

    async with client.stream("POST", f"{url}/v1/chat/completions", json=payload) as r:
        if r.status_code != 200:
            body = await r.aread()
            raise RuntimeError(f"HTTP {r.status_code}: {body.decode('utf-8', 'replace')[:500]}")
        async for line in r.aiter_lines():
            if not line.startswith("data: "):
                continue
            raw = line[6:].strip()
            if raw == "[DONE]":
                break
            obj = json.loads(raw)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                ch = choices[0]
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                delta = ch.get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    chunks.append(txt)

    t1 = time.perf_counter()
    text = "".join(chunks)
    ttft_s = (first_tok_t - t0) if first_tok_t is not None else (t1 - t0)
    decode_s = max(t1 - (first_tok_t or t0), 1e-6)
    prompt_toks = int(usage.get("prompt_tokens", 0))
    comp_toks = int(usage.get("completion_tokens", 0))
    cached_toks = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    uncached_toks = max(prompt_toks - cached_toks, 0)
    prefill_tps = (uncached_toks / ttft_s) if ttft_s > 0 else 0.0
    decode_tps = ((comp_toks - 1) / decode_s) if comp_toks > 1 else (comp_toks / decode_s)

    return {
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "uncached_tokens": uncached_toks,
        "completion_tokens": comp_toks,
        "finish_reason": finish_reason,
        "ttft_s": round(ttft_s, 3),
        "wall_s": round(t1 - t0, 3),
        "prefill_tps": round(prefill_tps, 1),
        "decode_tps": round(decode_tps, 1),
        "sha256": hashlib.sha256(text.encode()).hexdigest()[:16],
        "len_chars": len(text),
        "text": text,
    }


def common_prefix_len(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a, b):
        if x == y:
            n += 1
        else:
            break
    return n


async def main_async(args: argparse.Namespace) -> None:
    expected_nums = [int(code.split("-")[1]) for _, _, code in NEEDLES_10]
    expected_sum = sum(expected_nums)
    assert expected_sum == 5060698, f"unexpected sum {expected_sum}"

    print(f"Building ~1M-token haystack ({args.segments} segments, 10 needles at 5%..95%)...")
    t_build = time.perf_counter()
    haystack = build_1m_haystack(args.segments)
    print(f"Haystack built: {len(haystack) / (1024*1024):.2f} MiB in {time.perf_counter() - t_build:.2f}s")

    timeout = httpx.Timeout(connect=30.0, read=1800.0, write=120.0, pool=30.0)
    out: dict[str, Any] = {
        "url": args.url,
        "segments": args.segments,
        "haystack_mib": round(len(haystack) / (1024 * 1024), 2),
        "needles": [{"label": l, "depth": d, "code": c} for l, d, c in NEEDLES_10],
        "expected_sum": expected_sum,
        "turns": {},
        "checks": {},
    }

    async with httpx.AsyncClient(timeout=timeout) as client:
        # ---- Turn 1: Cold ~1M Prefill + 10-Needle Recall ----
        msgs_t1 = [
            {
                "role": "system",
                "content": "You are a precise archival auditor. Follow instructions concisely and accurately.",
            },
            {
                "role": "user",
                "content": (
                    haystack
                    + "\n\nList all 10 archival telemetry authorization codes (N01 through N10) "
                    + "found in the document above, one per line in the format `LABEL: CODE`, "
                    + "followed by a one-sentence confirmation."
                ),
            },
        ]
        print("\n=== TURN 1 (COLD ~1M PREFILL + 10-NEEDLE RECALL) ===")
        t1_cold = await stream_chat_greedy(client, args.url, msgs_t1, max_tokens=256)
        needles_found = {f"{lbl}:{code}": (code in t1_cold["text"]) for lbl, _, code in NEEDLES_10}
        n_recalled = sum(1 for v in needles_found.values() if v)
        print(
            f"TURN 1 COLD   | in={t1_cold['prompt_tokens']:7d} (cached={t1_cold['cached_tokens']:7d}) "
            f"| out={t1_cold['completion_tokens']:3d} | ttft={t1_cold['ttft_s']:7.3f}s "
            f"| prefill={t1_cold['prefill_tps']:7.1f} tok/s | decode={t1_cold['decode_tps']:5.1f} tok/s "
            f"| sha={t1_cold['sha256']}"
        )
        print(f"  Needles recalled: {n_recalled}/10 -> {needles_found}")
        print(f"  Output:\n{t1_cold['text']}\n")
        out["turns"]["turn1_cold"] = t1_cold

        # ---- Turn 1 Repeat: Warm ~1M Prefix-Cached Exact Replay ----
        print("=== TURN 1 REPEAT (WARM ~1M PREFIX-CACHED DETERMINISM CHECK) ===")
        t1_rep = await stream_chat_greedy(client, args.url, msgs_t1, max_tokens=256)
        t1_exact = t1_cold["text"] == t1_rep["text"]
        t1_pref = common_prefix_len(t1_cold["text"], t1_rep["text"])
        print(
            f"TURN 1 REPEAT | in={t1_rep['prompt_tokens']:7d} (cached={t1_rep['cached_tokens']:7d}) "
            f"| out={t1_rep['completion_tokens']:3d} | ttft={t1_rep['ttft_s']:7.3f}s "
            f"| decode={t1_rep['decode_tps']:5.1f} tok/s | sha={t1_rep['sha256']}"
        )
        print(f"  EXACT DETERMINISM (cold == cached_repeat): {t1_exact} (common_prefix={t1_pref}/{max(len(t1_cold['text']), len(t1_rep['text']))} chars)\n")
        out["turns"]["turn1_repeat"] = t1_rep

        # ---- Turn 2: Multi-Turn Reasoning Over All 10 Needles (~1M tokens) ----
        msgs_t2 = msgs_t1 + [
            {"role": "assistant", "content": t1_cold["text"]},
            {
                "role": "user",
                "content": (
                    "Great. Using the 10 codes (N01..N10): "
                    "(1) identify which code has the largest 6-digit integer and which has the smallest, "
                    "(2) compute the exact sum of all 10 6-digit integers, and "
                    "(3) write a short Python snippet that asserts the sum."
                ),
            },
        ]
        print("=== TURN 2 (MULTI-TURN REASONING OVER ALL 10 NEEDLES AT ~1M CONTEXT) ===")
        t2_a = await stream_chat_greedy(client, args.url, msgs_t2, max_tokens=512)
        t2_clean = t2_a["text"].replace(",", "")
        t2_extrema_ok = ("DRACO-913587" in t2_a["text"]) and ("POLARIS-108426" in t2_a["text"])
        t2_sum_ok = str(expected_sum) in t2_clean
        print(
            f"TURN 2 RUN A  | in={t2_a['prompt_tokens']:7d} (cached={t2_a['cached_tokens']:7d}) "
            f"| out={t2_a['completion_tokens']:3d} | ttft={t2_a['ttft_s']:7.3f}s "
            f"| decode={t2_a['decode_tps']:5.1f} tok/s | sha={t2_a['sha256']} "
            f"| extrema_ok={t2_extrema_ok} sum_ok={t2_sum_ok}"
        )
        print(f"  Output:\n{t2_a['text']}\n")
        out["turns"]["turn2_a"] = t2_a

        t2_b = await stream_chat_greedy(client, args.url, msgs_t2, max_tokens=512)
        t2_exact = t2_a["text"] == t2_b["text"]
        t2_pref = common_prefix_len(t2_a["text"], t2_b["text"])
        print(
            f"TURN 2 RUN B  | in={t2_b['prompt_tokens']:7d} (cached={t2_b['cached_tokens']:7d}) "
            f"| out={t2_b['completion_tokens']:3d} | ttft={t2_b['ttft_s']:7.3f}s "
            f"| decode={t2_b['decode_tps']:5.1f} tok/s | sha={t2_b['sha256']}"
        )
        print(f"  EXACT DETERMINISM (Turn2 A == Turn2 B): {t2_exact} (common_prefix={t2_pref}/{max(len(t2_a['text']), len(t2_b['text']))} chars)\n")
        out["turns"]["turn2_b"] = t2_b

        # ---- Turn 3: 3rd Turn Cross-Depth Recall + Determinism (~1M tokens) ----
        msgs_t3 = msgs_t2 + [
            {"role": "assistant", "content": t2_a["text"]},
            {
                "role": "user",
                "content": (
                    "Finally, give the exact codes for N01 (5% depth), N05 (45% depth), and N10 (95% depth), "
                    "and write the 6 digits of N01 and N05 in reverse order. Reply concisely."
                ),
            },
        ]
        print("=== TURN 3 (3RD TURN CROSS-DEPTH RECALL + DETERMINISM AT ~1M CONTEXT) ===")
        t3_a = await stream_chat_greedy(client, args.url, msgs_t3, max_tokens=160)
        t3_ok = (
            "ORION-194723" in t3_a["text"]
            and "LYRA-539812" in t3_a["text"]
            and "POLARIS-108426" in t3_a["text"]
            and "327491" in t3_a["text"]
            and "218935" in t3_a["text"]
        )
        print(
            f"TURN 3 RUN A  | in={t3_a['prompt_tokens']:7d} (cached={t3_a['cached_tokens']:7d}) "
            f"| out={t3_a['completion_tokens']:3d} | ttft={t3_a['ttft_s']:7.3f}s "
            f"| decode={t3_a['decode_tps']:5.1f} tok/s | sha={t3_a['sha256']} | t3_ok={t3_ok}"
        )
        print(f"  Output:\n{t3_a['text']}\n")
        out["turns"]["turn3_a"] = t3_a

        t3_b = await stream_chat_greedy(client, args.url, msgs_t3, max_tokens=160)
        t3_exact = t3_a["text"] == t3_b["text"]
        t3_pref = common_prefix_len(t3_a["text"], t3_b["text"])
        print(
            f"TURN 3 RUN B  | in={t3_b['prompt_tokens']:7d} (cached={t3_b['cached_tokens']:7d}) "
            f"| out={t3_b['completion_tokens']:3d} | ttft={t3_b['ttft_s']:7.3f}s "
            f"| decode={t3_b['decode_tps']:5.1f} tok/s | sha={t3_b['sha256']}"
        )
        print(f"  EXACT DETERMINISM (Turn3 A == Turn3 B): {t3_exact} (common_prefix={t3_pref}/{max(len(t3_a['text']), len(t3_b['text']))} chars)\n")
        out["turns"]["turn3_b"] = t3_b

    all_needles = (n_recalled == 10)
    all_det = t1_exact and t2_exact and t3_exact
    out["checks"] = {
        "needles_recalled": f"{n_recalled}/10",
        "all_10_needles_recalled": all_needles,
        "needles_detail": needles_found,
        "turn1_cold_vs_cached_exact": t1_exact,
        "turn2_extrema_ok": t2_extrema_ok,
        "turn2_sum_5060698_ok": t2_sum_ok,
        "turn2_repeat_exact": t2_exact,
        "turn3_cross_depth_and_reverse_ok": t3_ok,
        "turn3_repeat_exact": t3_exact,
        "all_determinism_exact": all_det,
        "overall_pass": all_needles and all_det and t2_extrema_ok and t2_sum_ok and t3_ok,
    }

    print("=== 1M 10-NEEDLE MULTI-TURN SUMMARY ===")
    print(json.dumps(out["checks"], indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2))
        print(f"Saved results to {args.out}")

    if not out["checks"]["overall_pass"]:
        sys.exit(2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8002")
    ap.add_argument("--segments", type=int, default=2070)
    ap.add_argument("--out", default="/work/results/scale_1m_10needles.json")
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
