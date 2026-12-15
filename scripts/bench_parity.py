#!/usr/bin/env python3
"""Strict lossless parity + throughput benchmark harness for ds-sm120 (4x RTX PRO 6000)."""
import concurrent.futures
import json
import sys
import time
import urllib.request
from pathlib import Path

BASE_URL = "http://127.0.0.1:8002/v1/responses"
BASELINE_PATH = Path("/work/results/vllm_1214_parity_baseline.json")


def call_resp(prompt: str, max_tokens: int = 256, temperature: float = 0.0):
    body = json.dumps({
        "model": "deepseek-v4.1-flash-1214",
        "input": prompt,
        "temperature": temperature,
        "top_p": 1.0,
        "max_output_tokens": max_tokens,
        "reasoning": {"effort": "none"},
    }).encode()
    req = urllib.request.Request(BASE_URL, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.loads(r.read().decode())
    dt = time.perf_counter() - t0
    text = ""
    for item in data.get("output", []):
        if item.get("type") == "message":
            for c in item.get("content", []):
                if c.get("type") in ("output_text", "text"):
                    text += c.get("text", "")
    return text, data.get("usage", {}), dt


def main():
    baseline = json.loads(BASELINE_PATH.read_text()) if BASELINE_PATH.exists() else {"cases": {}}
    ok = True

    print("=== 1. STRICT PARITY & C=1 THROUGHPUT ===")
    py_outputs = []
    for name, prompt, mt in [
        ("factual", "What is the capital of Australia? Answer in one word.", 32),
        ("math", "Compute 17 * 23 + 41. Show only the final integer.", 32),
        ("python", "Write a Python function fib(n) that prints fib(10).", 256),
        ("python_repeat", "Write a Python function fib(n) that prints fib(10).", 256),
        ("long_code", "Write a complete, well-commented Rust implementation of a lock-free ring buffer with unit tests.", 512),
    ]:
        txt, usage, dt = call_resp(prompt, mt)
        out_t = usage.get("output_tokens", 0)
        in_t = usage.get("input_tokens", 0)
        tps = out_t / dt if dt > 0 else 0.0
        status = "OK"
        if name in ("factual", "math") and name in baseline["cases"]:
            exp = baseline["cases"][name]["content"].strip()
            if txt.strip() != exp:
                status = f"MISMATCH (got {txt.strip()!r}, exp {exp!r})"
                ok = False
        if name.startswith("python"):
            py_outputs.append(txt)
        print(f"CASE {name:14s} | {status:8s} | in={in_t:4d} out={out_t:4d} | dt={dt:.3f}s | {tps:6.1f} tok/s")

    if len(py_outputs) == 2:
        det = py_outputs[0] == py_outputs[1]
        prefix_match = 0
        for a, b in zip(py_outputs[0], py_outputs[1]):
            if a == b:
                prefix_match += 1
            else:
                break
        print(f"DETERMINISM python == python_repeat: {det} (common_prefix={prefix_match}/{len(py_outputs[0])} chars)")

    print("\n=== 2. 4K-TOKEN PREFILL + NEEDLE TEST ===")
    filler = "The quick brown fox jumps over the lazy dog. " * 220
    needle_prompt = filler + "\nRemember this secret code: ALPHA-7391-OMEGA.\n" + filler + "\nWhat is the secret code? Reply with only the code."
    txt, usage, dt = call_resp(needle_prompt, 32)
    in_t = usage.get("input_tokens", 0)
    out_t = usage.get("output_tokens", 0)
    needle_ok = "ALPHA-7391-OMEGA" in txt
    if not needle_ok:
        ok = False
    print(f"NEEDLE 4K | pass={needle_ok} | in={in_t} out={out_t} | dt={dt:.3f}s | prefill_tps={in_t/dt:.0f} | ans={txt!r}")

    print("\n=== 3. CONCURRENCY SWEEP (C=4, C=8) ===")
    for c in [4, 8]:
        prompts = [f"Write a short Rust function example #{i} implementing binary search with comments." for i in range(c)]
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
            res = [f.result() for f in [ex.submit(call_resp, p, 256) for p in prompts]]
        wall = time.perf_counter() - t0
        tot_out = sum(u.get("output_tokens", 0) for _, u, _ in res)
        print(f"C={c} | total_out={tot_out} | wall={wall:.3f}s | agg={tot_out/wall:6.1f} tok/s | per_stream={tot_out/wall/c:5.1f} tok/s")

    if not ok:
        sys.exit(2)


if __name__ == "__main__":
    main()
