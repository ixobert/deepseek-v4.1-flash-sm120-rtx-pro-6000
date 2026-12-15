#!/usr/bin/env python3
"""Replay a SIGUSR1-captured `ds serve` trace (`requests.jsonl`) for realistic speed benchmarking.

Usage:
  ./scripts/replay_trace.py /tmp/ds-trace-latest --url http://127.0.0.1:8002
  ./scripts/replay_trace.py results/traces/trace-20261130-143500 --pace 0.0 --max-requests 20
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def load_requests(trace_path: Path, max_requests: int | None) -> list[dict]:
    req_file = trace_path / "requests.jsonl" if trace_path.is_dir() else trace_path
    if not req_file.exists():
        raise SystemExit(f"requests.jsonl not found at {req_file}")
    rows: list[dict] = []
    with req_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if max_requests and len(rows) >= max_requests:
                break
    rows.sort(key=lambda r: r.get("arrival_ms", 0))
    return rows


def send_one(base_url: str, row: dict, idx: int, base_arrival_ms: int, pace: float, t_start: float, timeout_s: float) -> dict:
    delay_s = max(0.0, ((row.get("arrival_ms", 0) - base_arrival_ms) / 1000.0) * pace)
    if delay_s > 0.0:
        wait = (t_start + delay_s) - time.perf_counter()
        if wait > 0:
            time.sleep(wait)

    endpoint = row.get("endpoint", "/v1/responses")
    body = row["body"]
    is_stream = bool(body.get("stream", False))
    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}{endpoint}",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft_ms: float | None = None
    prompt_tokens = 0
    cached_tokens = 0
    output_tokens = 0
    status = 200
    err_msg = None
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            status = resp.status
            if is_stream:
                for raw in resp:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]" or not data_str:
                        continue
                    try:
                        ev = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    ev_type = ev.get("type", "")
                    if ttft_ms is None and (
                        ev_type.endswith(".delta")
                        or (ev.get("choices") and (ev["choices"][0].get("delta", {}).get("content") or ev["choices"][0].get("delta", {}).get("reasoning_content")))
                    ):
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    # Extract usage from terminal Responses or Chat chunk
                    usage = ev.get("usage") or (ev.get("response") or {}).get("usage")
                    if isinstance(usage, dict):
                        prompt_tokens = int(usage.get("input_tokens") or usage.get("prompt_tokens") or prompt_tokens)
                        output_tokens = int(usage.get("output_tokens") or usage.get("completion_tokens") or output_tokens)
                        details = usage.get("input_tokens_details") or usage.get("prompt_tokens_details") or {}
                        if isinstance(details, dict):
                            cached_tokens = int(details.get("cached_tokens") or cached_tokens)
            else:
                obj = json.loads(resp.read().decode("utf-8"))
                ttft_ms = (time.perf_counter() - t0) * 1000.0
                usage = obj.get("usage") or {}
                prompt_tokens = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
                output_tokens = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
                details = usage.get("input_tokens_details") or usage.get("prompt_tokens_details") or {}
                if isinstance(details, dict):
                    cached_tokens = int(details.get("cached_tokens") or 0)
    except urllib.error.HTTPError as e:
        status = e.code
        err_msg = e.read().decode("utf-8", errors="replace")[:200]
    except Exception as e:
        status = 0
        err_msg = str(e)[:200]

    e2e_ms = (time.perf_counter() - t0) * 1000.0
    decode_ms = (e2e_ms - ttft_ms) if (is_stream and ttft_ms is not None and e2e_ms > ttft_ms + 1.0) else e2e_ms
    per_stream_tps = output_tokens / max(1e-3, decode_ms / 1000.0)
    return {
        "idx": idx,
        "endpoint": endpoint,
        "status": status,
        "error": err_msg,
        "orig_ttft_ms": row.get("ttft_ms"),
        "orig_e2e_ms": row.get("e2e_ms"),
        "ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else None,
        "e2e_ms": round(e2e_ms, 2),
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "output_tokens": output_tokens,
        "decode_tps": round(per_stream_tps, 1),
        "temp": body.get("temperature"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Replay a SIGUSR1-captured ds serve trace.")
    ap.add_argument("trace", type=Path, help="Trace directory (e.g. /tmp/ds-trace-latest) or requests.jsonl")
    ap.add_argument("--url", default="http://127.0.0.1:8002", help="Target server base URL")
    ap.add_argument("--pace", type=float, default=1.0, help="Arrival pacing multiplier (1.0=real-time, 0.0=burst)")
    ap.add_argument("--max-concurrency", type=int, default=8, help="Max concurrent in-flight replay requests")
    ap.add_argument("--max-requests", type=int, default=None, help="Optional cap on number of requests to replay")
    ap.add_argument("--timeout", type=float, default=180.0, help="Per-request HTTP timeout seconds")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON receipt output path")
    args = ap.parse_args()

    rows = load_requests(args.trace, args.max_requests)
    if not rows:
        raise SystemExit("No requests found in trace.")

    base_arrival = rows[0].get("arrival_ms", 0)
    t_wall0 = time.perf_counter()
    results: list[dict] = []
    with cf.ThreadPoolExecutor(max_workers=max(1, min(args.max_concurrency, len(rows)))) as ex:
        futs = [
            ex.submit(send_one, args.url, row, i, base_arrival, args.pace, t_wall0, args.timeout)
            for i, row in enumerate(rows)
        ]
        for fut in cf.as_completed(futs):
            results.append(fut.result())
    wall_s = time.perf_counter() - t_wall0
    results.sort(key=lambda r: r["idx"])

    ok = [r for r in results if r["status"] == 200]
    tot_in = sum(r["prompt_tokens"] for r in ok)
    tot_cached = sum(r["cached_tokens"] for r in ok)
    tot_out = sum(r["output_tokens"] for r in ok)
    ttfts = [r["ttft_ms"] for r in ok if r["ttft_ms"] is not None]
    e2es = [r["e2e_ms"] for r in ok]
    tpss = [r["decode_tps"] for r in ok if r["output_tokens"] > 0]
    cache_pct = (100.0 * tot_cached / tot_in) if tot_in > 0 else 0.0

    print(f"\n=== Replay Summary ({len(ok)}/{len(results)} OK, wall={wall_s:.2f}s, pace={args.pace}) ===")
    print(f"  Prompt tokens: {tot_in:,}  (cached: {tot_cached:,} = {cache_pct:.1f}%)")
    print(f"  Output tokens: {tot_out:,}  (aggregate: {tot_out / max(1e-3, wall_s):.1f} tok/s)")
    if ttfts:
        ttfts_s = sorted(ttfts)
        p50 = statistics.median(ttfts_s)
        p95 = ttfts_s[min(len(ttfts_s) - 1, int(len(ttfts_s) * 0.95))]
        print(f"  TTFT ms:       p50={p50:.1f}  p95={p95:.1f}  max={ttfts_s[-1]:.1f}")
    if e2es:
        e2es_s = sorted(e2es)
        p50 = statistics.median(e2es_s)
        p95 = e2es_s[min(len(e2es_s) - 1, int(len(e2es_s) * 0.95))]
        print(f"  E2E ms:        p50={p50:.1f}  p95={p95:.1f}  max={e2es_s[-1]:.1f}")
    if tpss:
        print(f"  Per-req tok/s: median={statistics.median(tpss):.1f}  mean={statistics.mean(tpss):.1f}")

    summary = {
        "trace": str(args.trace),
        "url": args.url,
        "pace": args.pace,
        "wall_s": round(wall_s, 3),
        "ok": len(ok),
        "total": len(results),
        "prompt_tokens": tot_in,
        "cached_tokens": tot_cached,
        "cache_hit_pct": round(cache_pct, 2),
        "output_tokens": tot_out,
        "agg_tok_s": round(tot_out / max(1e-3, wall_s), 2),
        "requests": results,
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2))
        print(f"  Saved receipt: {args.out}")


if __name__ == "__main__":
    main()
