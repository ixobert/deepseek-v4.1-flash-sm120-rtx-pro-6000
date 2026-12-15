#!/usr/bin/env python3
"""Benchmark live ds-d1 HTTP decision endpoint (C=1 and C=4)."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import time
import urllib.request


def post_json(url: str, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def bench_c1(url: str, name: str, payload: dict, warmup: int = 3, iters: int = 20) -> dict:
    for _ in range(warmup):
        post_json(url, payload)
    times = []
    tokens = 0
    for _ in range(iters):
        t0 = time.perf_counter()
        out = post_json(url, payload)
        times.append((time.perf_counter() - t0) * 1000.0)
        tokens = out["usage"]["input_tokens"]
    times.sort()
    p50 = statistics.median(times)
    p95 = times[int(len(times) * 0.95) - 1]
    return {
        "name": name,
        "concurrency": 1,
        "tokens": tokens,
        "p50_ms": round(p50, 2),
        "p95_ms": round(p95, 2),
        "decisions_per_sec": round(1000.0 / p50, 1),
        "input_tok_per_sec": round(tokens / (p50 / 1000.0), 0),
    }


def bench_concurrent(url: str, name: str, payload: dict, concurrency: int = 4, total_reqs: int = 32) -> dict:
    t_start = time.perf_counter()
    latencies = []
    tokens = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        def one(_):
            t0 = time.perf_counter()
            out = post_json(url, payload)
            return (time.perf_counter() - t0) * 1000.0, out["usage"]["input_tokens"]

        for dt, tok in ex.map(one, range(total_reqs)):
            latencies.append(dt)
            tokens = tok
    wall_s = time.perf_counter() - t_start
    latencies.sort()
    return {
        "name": name,
        "concurrency": concurrency,
        "tokens": tokens,
        "p50_ms": round(statistics.median(latencies), 2),
        "p95_ms": round(latencies[int(len(latencies) * 0.95) - 1], 2),
        "decisions_per_sec": round(total_reqs / wall_s, 1),
        "input_tok_per_sec": round((total_reqs * tokens) / wall_s, 0),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18003/v1/decisions")
    args = ap.parse_args()

    q1 = {
        "state": "I was charged twice this month, please refund one of them.",
        "questions": {
            "refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"},
        },
    }
    q3 = {
        "state": "I was charged twice this month, please refund one of them.",
        "questions": {
            "refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"},
            "team": {
                "type": "choice",
                "instructions": "Which team should handle this?",
                "criteria": {
                    "billing": "Charges, refunds, invoices",
                    "technical": "App or site faults",
                    "fraud": "Suspected unauthorised use",
                },
            },
            "urgency": {
                "type": "score",
                "instructions": "How urgent is this?",
                "criteria": ["Can wait", "Today", "Blocking the customer now"],
            },
        },
    }
    long_log = "\n".join(
        f"[2026-11-30T10:{i//60:02d}:{i%60:02d}Z] INFO worker-{i%8} processed job={1000+i} status=ok latency_ms={12 + (i % 19)}"
        for i in range(120)
    ) + "\n[2026-11-30T10:02:01Z] ERROR db-primary connection pool exhausted: timeout after 30000ms\n"
    q_long = {
        "state": long_log,
        "questions": {
            "has_db_error": {"type": "noul", "instructions": "Does the log contain a database error?"},
            "component": {
                "type": "choice",
                "instructions": "Which component failed?",
                "criteria": {"auth": "Authentication", "database": "Database pool", "cache": "Redis cache"},
            },
        },
    }

    rows = [
        bench_c1(args.url, "1q_noul_39tok", q1, iters=25),
        bench_c1(args.url, "3q_triage_116tok", q3, iters=25),
        bench_c1(args.url, "2q_log_4172tok", q_long, warmup=2, iters=6),
        bench_concurrent(args.url, "1q_noul_39tok_C4", q1, concurrency=4, total_reqs=40),
        bench_concurrent(args.url, "3q_triage_116tok_C4", q3, concurrency=4, total_reqs=40),
    ]
    print(f"{'workload':<22} {'C':>2} {'tok':>5} {'p50_ms':>8} {'p95_ms':>8} {'dec/s':>7} {'in_tok/s':>9}")
    for r in rows:
        print(
            f"{r['name']:<22} {r['concurrency']:>2} {r['tokens']:>5} "
            f"{r['p50_ms']:>8.2f} {r['p95_ms']:>8.2f} {r['decisions_per_sec']:>7.1f} {r['input_tok_per_sec']:>9.0f}"
        )


if __name__ == "__main__":
    main()
