#!/usr/bin/env python3
"""
Exact greedy output & sha256 parity check across short, 4K, 6K, and 64K prompts
to compare DS_PREFILL_FFN_AR_FP32=1 vs default BF16-wire FFN AllReduce (and TC32 vs SM120 MoE).
"""
import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path

from bench_scale import SHARED_PREFIX_6K, build_haystack


def call_chat(url: str, messages: list[dict], max_tokens: int) -> tuple[str, dict, float]:
    body = json.dumps({
        "model": "deepseek-v4.1-flash-1214",
        "messages": messages,
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "reasoning_effort": "none",
    }).encode()
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        data = json.loads(r.read().decode())
    dt = time.perf_counter() - t0
    text = data["choices"][0]["message"].get("content") or ""
    return text, data.get("usage", {}), dt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8002")
    ap.add_argument("--out", required=True)
    ap.add_argument("--compare", default="")
    args = ap.parse_args()

    filler4k = "The quick brown fox jumps over the lazy dog. " * 220
    p_4k = filler4k + "\nRemember this secret code: ALPHA-7391-OMEGA.\n" + filler4k + "\nExplain briefly where the secret code appears and repeat it verbatim."
    hay64k = build_haystack(125, "CTX64K", "749281")

    cases = [
        ("factual", [{"role": "user", "content": "What is the capital of Australia? Answer in one word."}], 32),
        ("math", [{"role": "user", "content": "Compute 17 * 23 + 41. Show only the final integer."}], 32),
        ("python_256", [{"role": "user", "content": "Write a Python function fib(n) that prints fib(10)."}], 256),
        ("needle_4k", [{"role": "user", "content": p_4k}], 64),
        ("prefix_6k", [
            {"role": "system", "content": "You are a senior systems engineer. Answer concisely."},
            {"role": "user", "content": SHARED_PREFIX_6K + "\n\nSummarize the two main risks in this scheduler module in 3 bullet points."},
        ], 128),
        ("needle_64k", [
            {"role": "system", "content": "You are a precise assistant."},
            {"role": "user", "content": hay64k + "\n\nWhat is the exact 6-digit CTX64K code? Reply with the code and one sentence confirming the surrounding section."},
        ], 64),
    ]

    results = {}
    for name, msgs, mt in cases:
        txt, usage, dt = call_chat(args.url, msgs, mt)
        sha = hashlib.sha256(txt.encode()).hexdigest()[:16]
        results[name] = {
            "sha": sha,
            "len": len(txt),
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "dt_s": round(dt, 3),
            "text": txt,
        }
        print(f"PARITY {name:12s} | in={usage.get('prompt_tokens', 0):6d} out={usage.get('completion_tokens', 0):3d} | dt={dt:6.3f}s | sha={sha}")

    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"Saved to {args.out}")

    if args.compare and Path(args.compare).exists():
        ref = json.loads(Path(args.compare).read_text())
        print("\n=== EXACT COMPARISON VS REFERENCE ===")
        all_exact = True
        for name in results:
            a = results[name]["text"]
            b = ref[name]["text"]
            exact = (a == b)
            if not exact:
                all_exact = False
            pref = 0
            for x, y in zip(a, b):
                if x == y:
                    pref += 1
                else:
                    break
            print(f"  {name:12s}: exact={exact} common_prefix={pref}/{max(len(a), len(b))} chars | dt={results[name]['dt_s']}s vs ref={ref[name]['dt_s']}s")
        print(f"ALL_EXACT={all_exact}")


if __name__ == "__main__":
    main()
