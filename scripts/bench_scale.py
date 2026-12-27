#!/usr/bin/env python3
"""
Qwen4-parity Large-Concurrency & Long-Context Benchmark + Quality Gate for ds-sm120
(DeepSeek-V4.1-Flash-1214 on 4x NVIDIA RTX PRO 6000 Blackwell SM120).

Mirrors bench_qwen4.py loads:
  - Quality gates:
      * greedy_factual (temp=0)
      * python_exec (fib + is_prime via ast.parse + exec)
      * prefix_cache (6k shared prefix reuse & isolation)
      * needle_64k (plus needle_128k, needle_256k when those suites run)
  - Concurrency sweep (6k shared prefix, 256 out, ignore_eos=True):
      * c1_6k (3 trials), c8_6k, c16_6k, c32_6k, c64_6k
  - Long-context suites (cold prefill + warm shared-prefix decode, 256 out):
      * c8_64k  (cold ~62k prefill + C=8 decode)
      * c8_128k (cold ~125k prefill + C=8 decode)
      * c4_256k (cold ~248k prefill + C=4 decode)
"""

import argparse
import ast
import asyncio
import hashlib
import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx

MODEL_ID = "deepseek-v4.1-flash-1214"

_REPO_BLOCK = """
### Module: engine/scheduler.py
```python
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import heapq
import time

@dataclass(order=True)
class ScheduledRequest:
    priority: int
    arrival_ts: float
    request_id: str = field(compare=False)
    prompt_tokens: int = field(compare=False)
    max_tokens: int = field(compare=False)
    prefix_hash: str = field(compare=False)
    kv_blocks: List[int] = field(default_factory=list, compare=False)
    state: str = field(default="waiting", compare=False)

class ContinuousBatchScheduler:
    \"\"\"Manages prefill chunking, decode reservations, and prefix-cache affinity.\"\"\"
    def __init__(self, max_num_seqs: int, max_batched_tokens: int, total_kv_blocks: int):
        self.max_num_seqs = max_num_seqs
        self.max_batched_tokens = max_batched_tokens
        self.total_kv_blocks = total_kv_blocks
        self.free_blocks: List[int] = list(range(total_kv_blocks))
        self.running: Dict[str, ScheduledRequest] = {}
        self.waiting: List[ScheduledRequest] = []
        self.prefix_index: Dict[str, List[int]] = {}

    def admit_next(self) -> List[Tuple[str, int]]:
        scheduled: List[Tuple[str, int]] = []
        token_budget = self.max_batched_tokens
        for req_id, req in self.running.items():
            if token_budget <= 0:
                break
            scheduled.append((req_id, 1))
            token_budget -= 1
        while self.waiting and len(self.running) < self.max_num_seqs and token_budget > 0:
            req = heapq.heappop(self.waiting)
            chunk = min(req.prompt_tokens, token_budget)
            self.running[req.request_id] = req
            req.state = "running"
            scheduled.append((req.request_id, chunk))
            token_budget -= chunk
        return scheduled
```
"""

SHARED_PREFIX_6K = (
    "You are an expert systems and compiler engineer assisting with a high-performance "
    "distributed inference engine codebase. Below is the shared repository context.\n"
    + "\n".join(f"## Section {i:02d}\n{_REPO_BLOCK}" for i in range(1, 14))
    + "\n--- END SHARED REPOSITORY CONTEXT ---\n"
)

TASK_VARIANTS = [
    "Implement a lock-free ring buffer in Python with bounded capacity, backpressure metrics, and unit tests explaining memory ordering trade-offs.",
    "Refactor ContinuousBatchScheduler to support preemptive swap-out with LRU prefix-block preservation and explain the state invariants.",
    "Write a detailed performance audit of chunked prefill interaction with speculative decoding at batch sizes 8, 16, and 32.",
    "Design an intrusive free-list allocator for paged KV blocks with reference counting and O(1) eviction, including complete code.",
    "Implement a streaming SSE parser that handles partial UTF-8 boundaries, reasoning blocks, and tool-call JSON fragments safely.",
    "Write a Triton-style tiled matrix multiplication explanation and Python reference simulator comparing block shapes 16x64 vs 64x64.",
    "Analyze head-of-line blocking in CUDA copy engines versus compute-engine scatter updates for dynamic routing tables.",
    "Implement a token-bucket rate limiter with burst absorption, per-tenant fairness, and Prometheus histogram tracking in Python.",
]


def build_haystack(num_segments: int, tag: str, needle: str) -> str:
    needle_pos = num_segments // 2
    chunks = [f"=== ARCHIVE {tag} (segments={num_segments}) ==="]
    for i in range(num_segments):
        chunks.append(
            f"[{tag}-SEG-{i:04d}] worker=gpu0 shard={i%8} epoch={1000+i} "
            f"status=healthy latency_us={420 + (i*17)%300} kv_blocks={1200+i*3} "
            f"checksum=0x{((i + len(tag))*2654435761) & 0xffffffff:08x}\n{_REPO_BLOCK}"
        )
        if i == needle_pos:
            chunks.append(
                f"\n[BUILD-METADATA-{tag}] The archived release ticket number for "
                f"project {tag} on SFUTURE-GPU0 is {needle}.\n"
            )
    return "\n".join(chunks)


def percentile(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = (len(s) - 1) * p / 100.0
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


async def stream_chat_request(
    client: httpx.AsyncClient,
    base_url: str,
    messages: list[dict[str, Any]],
    max_tokens: int = 256,
    temperature: float = 0.6,
    top_p: float = 0.95,
    ignore_eos: bool = True,
    reasoning_effort: str = "none",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": MODEL_ID,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": ignore_eos,
        "reasoning_effort": reasoning_effort,
    }
    t_start = time.perf_counter()
    t_first: float | None = None
    t_last: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage: dict[str, Any] = {}
    finish_reason: str | None = None

    async with client.stream("POST", f"{base_url}/v1/chat/completions", json=payload) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if not data or data == "[DONE]":
                continue
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            ch = choices[0]
            if ch.get("finish_reason"):
                finish_reason = ch["finish_reason"]
            delta = ch.get("delta") or {}
            c = delta.get("content")
            r = delta.get("reasoning_content") or delta.get("reasoning")
            if bool(c) or bool(r):
                now = time.perf_counter()
                if t_first is None:
                    t_first = now
                t_last = now
            if c:
                content_parts.append(c)
            if r:
                reasoning_parts.append(r)

    t_end = time.perf_counter()
    prompt_tokens = usage.get("prompt_tokens", 0)
    completion_tokens = usage.get("completion_tokens", 0)
    cached_tokens = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)

    ttft_ms = (t_first - t_start) * 1000.0 if t_first is not None else None
    decode_span_s = (t_last - t_first) if (t_first is not None and t_last is not None and t_last > t_first) else None
    decode_tps = ((completion_tokens - 1) / decode_span_s) if (decode_span_s and completion_tokens > 1) else None
    e2e_s = t_end - t_start
    e2e_tps = completion_tokens / e2e_s if e2e_s > 0 else 0.0
    tpot_ms = (decode_span_s * 1000.0 / (completion_tokens - 1)) if (decode_span_s and completion_tokens > 1) else None

    return {
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "decode_tps": decode_tps,
        "e2e_s": e2e_s,
        "e2e_tps": e2e_tps,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "finish_reason": finish_reason,
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
    }


async def run_needle_check(
    client: httpx.AsyncClient,
    base_url: str,
    haystack: str,
    tag: str,
    needle: str,
) -> dict[str, Any]:
    r = await stream_chat_request(
        client,
        base_url,
        [
            {"role": "system", "content": haystack},
            {
                "role": "user",
                "content": f"According to the [BUILD-METADATA-{tag}] entry in the archive above, what is the 6-digit release ticket number for project {tag}? Output ONLY the 6 digits.",
            },
        ],
        max_tokens=64,
        temperature=0.0,
        top_p=1.0,
        ignore_eos=False,
    )
    ok = needle in r["content"]
    prefill_tps = round(r["prompt_tokens"] / (r["ttft_ms"] / 1000.0), 1) if (r["ttft_ms"] and r["ttft_ms"] > 0) else None
    return {
        "pass": ok,
        "prompt_tokens": r["prompt_tokens"],
        "ttft_ms": round(r["ttft_ms"], 1) if r["ttft_ms"] else None,
        "cold_prefill_tps": prefill_tps,
        "content_preview": r["content"][:80].strip(),
    }


async def run_concurrency_suite(
    client: httpx.AsyncClient,
    base_url: str,
    name: str,
    prefix: str,
    concurrency: int,
    max_tokens: int = 256,
    trials: int = 1,
    temperature: float = 0.6,
    top_p: float = 0.95,
    measure_cold_prefill: bool = False,
) -> dict[str, Any]:
    cold_prefill = None
    w = await stream_chat_request(
        client,
        base_url,
        [
            {"role": "system", "content": prefix},
            {"role": "user", "content": f"Acknowledge context {name} with OK."},
        ],
        max_tokens=16,
        temperature=0.0,
        top_p=1.0,
        ignore_eos=False,
    )
    if measure_cold_prefill:
        cold_prefill = {
            "prompt_tokens": w["prompt_tokens"],
            "ttft_ms": round(w["ttft_ms"], 1) if w["ttft_ms"] else None,
            "cold_prefill_tps": round(w["prompt_tokens"] / (w["ttft_ms"] / 1000.0), 1)
            if (w["ttft_ms"] and w["ttft_ms"] > 0)
            else None,
        }

    trial_summaries = []
    for trial in range(trials):
        tasks = []
        for i in range(concurrency):
            task_prompt = (
                f"[Session {name}-{trial}-{i:02d}] "
                + TASK_VARIANTS[i % len(TASK_VARIANTS)]
                + f"\nInclude specific analysis for worker partition #{i + 100 * trial} "
                + f"with unique trace id TRACE-{name}-{trial:02d}-{i:03d}-{(i*7919)%9973:04d}. "
                + "Write a thorough, detailed technical response."
            )
            tasks.append(
                stream_chat_request(
                    client,
                    base_url,
                    [
                        {"role": "system", "content": prefix},
                        {"role": "user", "content": task_prompt},
                    ],
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    ignore_eos=True,
                )
            )
        t0 = time.perf_counter()
        results = await asyncio.gather(*tasks)
        wall_s = time.perf_counter() - t0
        total_out = sum(r["completion_tokens"] for r in results)
        ttfts = [r["ttft_ms"] for r in results if r["ttft_ms"] is not None]
        tpots = [r["tpot_ms"] for r in results if r["tpot_ms"] is not None]
        dtps = [r["decode_tps"] for r in results if r["decode_tps"] is not None]
        cached_avg = statistics.mean(r["cached_tokens"] for r in results) if results else 0.0
        prompt_avg = statistics.mean(r["prompt_tokens"] for r in results) if results else 0.0
        trial_summaries.append({
            "wall_s": round(wall_s, 3),
            "total_out_tokens": total_out,
            "agg_output_tps": round(total_out / wall_s, 1) if wall_s > 0 else 0.0,
            "per_stream_decode_tps_p50": round(percentile(dtps, 50) or 0.0, 1),
            "ttft_p50_ms": round(percentile(ttfts, 50) or 0.0, 1),
            "ttft_p95_ms": round(percentile(ttfts, 95) or 0.0, 1),
            "tpot_p50_ms": round(percentile(tpots, 50) or 0.0, 2),
            "avg_prompt_tokens": round(prompt_avg, 0),
            "avg_cached_tokens": round(cached_avg, 0),
        })

    med_agg = round(statistics.median(t["agg_output_tps"] for t in trial_summaries), 1)
    med_stream = round(statistics.median(t["per_stream_decode_tps_p50"] for t in trial_summaries), 1)
    med_ttft = round(statistics.median(t["ttft_p50_ms"] for t in trial_summaries), 1)
    res = {
        "name": name,
        "concurrency": concurrency,
        "agg_output_tps": med_agg,
        "per_stream_decode_tps": med_stream,
        "ttft_p50_ms": med_ttft,
        "trials": trial_summaries,
    }
    if cold_prefill is not None:
        res["cold_prefill"] = cold_prefill
    return res


async def main_async(args: argparse.Namespace) -> None:
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    temp = 0.0 if args.greedy else (args.temperature if args.temperature is not None else 0.6)
    top_p = 1.0 if args.greedy else (args.top_p if args.top_p is not None else 0.95)
    limits = httpx.Limits(max_connections=128, max_keepalive_connections=128)
    timeout = httpx.Timeout(connect=30.0, read=600.0, write=120.0, pool=60.0)

    out: dict[str, Any] = {
        "url": args.url,
        "greedy": args.greedy,
        "temperature": temp,
        "top_p": top_p,
        "suites": {},
    }

    async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:
        if "gates" in suites:
            print("=== QUALITY GATES ===")
            r1 = await stream_chat_request(
                client, args.url,
                [{"role": "user", "content": "What is the capital of Australia? Answer concisely."}],
                max_tokens=32, temperature=0.0, top_p=1.0, ignore_eos=False,
            )
            factual_ok = "canberra" in r1["content"].lower()
            sha = hashlib.sha256(r1["content"].encode()).hexdigest()[:16]
            print(f"  greedy_factual: pass={factual_ok} sha={sha} text={r1['content'].strip()!r}")

            r2 = await stream_chat_request(
                client, args.url,
                [{
                    "role": "user",
                    "content": (
                        "Write a standalone Python script inside a ```python``` block that defines "
                        "`fib(n)` (0-indexed: fib(0)=0, fib(1)=1) and `is_prime(n)`, asserts "
                        "`fib(10) == 55` and `is_prime(97) is True` and `is_prime(91) is False`, "
                        "and prints `PASS:55`. Be concise."
                    ),
                }],
                max_tokens=384, temperature=0.0, top_p=1.0, ignore_eos=False,
            )
            m = re.search(r"```python\s*(.*?)```", r2["content"], re.DOTALL)
            py_ok = False
            if m:
                code = m.group(1)
                try:
                    ast.parse(code)
                    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=5)
                    py_ok = p.returncode == 0 and "PASS:55" in p.stdout
                except Exception:
                    py_ok = False
            print(f"  python_exec:    pass={py_ok}")

            p1 = await stream_chat_request(
                client, args.url,
                [
                    {"role": "system", "content": SHARED_PREFIX_6K},
                    {"role": "user", "content": "State the exact class name of the scheduler in the context. Reply with just the class name."},
                ],
                max_tokens=32, temperature=0.0, top_p=1.0, ignore_eos=False,
            )
            p2 = await stream_chat_request(
                client, args.url,
                [
                    {"role": "system", "content": SHARED_PREFIX_6K},
                    {"role": "user", "content": "What exact method name on ContinuousBatchScheduler schedules the next batch? Reply with just the method name."},
                ],
                max_tokens=32, temperature=0.0, top_p=1.0, ignore_eos=False,
            )
            pc_ok = ("ContinuousBatchScheduler" in p1["content"]) and ("admit_next" in p2["content"])
            print(
                f"  prefix_cache:   pass={pc_ok} p1_in={p1['prompt_tokens']} p1_ttft={p1['ttft_ms']:.1f}ms "
                f"p2_ttft={p2['ttft_ms']:.1f}ms p2_cached={p2['cached_tokens']}"
            )
            out["gates"] = {
                "greedy_factual": factual_ok,
                "python_exec": py_ok,
                "prefix_cache": pc_ok,
                "p1_ttft_ms": round(p1["ttft_ms"] or 0.0, 1),
                "p2_ttft_ms": round(p2["ttft_ms"] or 0.0, 1),
                "p2_cached_tokens": p2["cached_tokens"],
            }

        # 6k concurrency sweep
        for sname, conc, default_trials in [
            ("c1_6k", 1, 2),
            ("c8_6k", 8, 1),
            ("c16_6k", 16, 1),
            ("c32_6k", 32, 1),
            ("c64_6k", 64, 1),
        ]:
            if sname in suites:
                trials = args.trials if args.trials is not None else default_trials
                res = await run_concurrency_suite(
                    client, args.url, sname, SHARED_PREFIX_6K, conc,
                    max_tokens=args.max_tokens, trials=trials, temperature=temp, top_p=top_p,
                )
                out["suites"][sname] = res
                t0 = res["trials"][0]
                print(
                    f"SUITE {sname:8s} | C={conc:2d} | in={int(t0['avg_prompt_tokens']):6d} (cached={int(t0['avg_cached_tokens']):6d}) "
                    f"| agg={res['agg_output_tps']:7.1f} tok/s | stream={res['per_stream_decode_tps']:5.1f} tok/s "
                    f"| ttft_p50={res['ttft_p50_ms']:7.1f}ms ttft_p95={t0['ttft_p95_ms']:7.1f}ms"
                )

        # Long-context suites: 64k, 128k, 256k (cold needle + shared-prefix concurrent decode)
        for sname, segs, tag, needle, conc in [
            ("c8_64k", 125, "CTX64K", "749281", 8),
            ("c8_128k", 252, "CTX128K", "385194", 8),
            ("c4_256k", 500, "CTX256K", "916427", 4),
        ]:
            if sname in suites:
                hay = build_haystack(segs, tag, needle)
                nd = await run_needle_check(client, args.url, hay, tag, needle)
                print(
                    f"NEEDLE {tag:7s} | pass={nd['pass']} | in={nd['prompt_tokens']:6d} "
                    f"| cold_ttft={nd['ttft_ms']:8.1f}ms | cold_prefill={nd['cold_prefill_tps']:7.1f} tok/s "
                    f"| ans={nd['content_preview']!r}"
                )
                res = await run_concurrency_suite(
                    client, args.url, sname, hay, conc,
                    max_tokens=args.max_tokens, trials=(args.trials if args.trials is not None else 1), temperature=temp, top_p=top_p,
                    measure_cold_prefill=False,
                )
                res["needle"] = nd
                out["suites"][sname] = res
                t0 = res["trials"][0]
                print(
                    f"SUITE {sname:8s} | C={conc:2d} | in={int(t0['avg_prompt_tokens']):6d} (cached={int(t0['avg_cached_tokens']):6d}) "
                    f"| agg={res['agg_output_tps']:7.1f} tok/s | stream={res['per_stream_decode_tps']:5.1f} tok/s "
                    f"| ttft_p50={res['ttft_p50_ms']:7.1f}ms ttft_p95={t0['ttft_p95_ms']:7.1f}ms"
                )

    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2))
        print(f"Saved results to {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8002")
    ap.add_argument(
        "--suites",
        default="gates,c1_6k,c8_6k,c16_6k,c32_6k,c64_6k,c8_64k,c8_128k,c4_256k",
    )
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--trials", type=int, default=None)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
