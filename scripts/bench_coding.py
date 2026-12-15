#!/usr/bin/env python3
"""Multi-turn agentic coding benchmark (C=1 and C=4) via POST /v1/responses.

Measures single-stream and 4-way concurrent throughput on a realistic 3-turn
coding-agent conversation with a shared ~4k-token repository context, tool
declarations, reasoning, and warm prefix-cache reuse.

Usage:
  uv run python scripts/bench_coding.py [--url http://127.0.0.1:8002]
                                        [--temperature 1.0] [--top-p 1.0]
                                        [--effort high] [--max-tokens 384]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import http.client
import json
import os
import statistics
import sys
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

TOOLS = [
    {
        "type": "function",
        "name": "read_file",
        "description": "Read a source file from the repository workspace.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Workspace-relative file path"},
                "offset": {"type": "integer", "description": "1-indexed start line"},
                "limit": {"type": "integer", "description": "Max lines to return"},
            },
            "required": ["path"],
        },
    },
    {
        "type": "function",
        "name": "run_tests",
        "description": "Execute cargo test for a crate or filter.",
        "parameters": {
            "type": "object",
            "properties": {
                "package": {"type": "string"},
                "filter": {"type": "string"},
            },
            "required": ["package"],
        },
    },
]


def build_shared_repo_context(salt: str) -> str:
    """Build a realistic ~4k-token shared Rust/CUDA repository system prompt."""
    sections = [
        f"You are a senior Rust + CUDA systems engineer working on workspace session {salt}.",
        "Preserve native precision, zero per-token heap churn, and explicit safety invariants.",
        "Repository snapshot (excerpted modules):",
    ]
    for mod_idx in range(36):
        sections.append(
            f"// --- crates/ds-engine/src/mod_{mod_idx:02d}.rs ---\n"
            f"pub struct RingSlot{mod_idx:02d} {{ pub head: u32, pub tail: u32, pub mask: u32, pub gen: u64 }}\n"
            f"impl RingSlot{mod_idx:02d} {{\n"
            f"    #[inline] pub fn len(&self) -> u32 {{ self.tail.wrapping_sub(self.head) }}\n"
            f"    #[inline] pub fn is_full(&self) -> bool {{ self.len() >= self.mask + 1 }}\n"
            f"    #[inline] pub fn index(&self, pos: u32) -> usize {{ (pos & self.mask) as usize }}\n"
            f"    pub fn checksum(&self, seed: u64) -> u64 {{\n"
            f"        let mut h = seed ^ ((self.head as u64) << 32) ^ (self.tail as u64) ^ {(mod_idx + 1) * 2654435761};\n"
            f"        h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);\n"
            f"        h ^ (h >> 31)\n"
            f"    }}\n"
            f"}}\n"
        )
    return "\n\n".join(sections)


def fetch_json(url: str, timeout: float = 10.0) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def fetch_metrics(base_url: str) -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        with urllib.request.urlopen(f"{base_url}/metrics", timeout=5.0) as r:
            for line in r.read().decode("utf-8", errors="replace").splitlines():
                if line.startswith("#") or not line.strip():
                    continue
                parts = line.rsplit(" ", 1)
                if len(parts) != 2:
                    continue
                k, v = parts
                base_k = k.split("{", 1)[0]
                try:
                    out[base_k] = float(v)
                except ValueError:
                    pass
    except Exception:
        pass
    return out


def stream_responses_turn(
    base_url: str,
    payload: dict[str, Any],
    timeout: float = 180.0,
) -> dict[str, Any]:
    """Stream one POST /v1/responses turn and record exact TTFT, ITL, decode TPS, usage, and output."""
    parsed = urllib.parse.urlparse(base_url)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = parsed.path.rstrip("/") + "/v1/responses"
    body = json.dumps(payload).encode("utf-8")

    t_start = time.perf_counter()
    t_first: float | None = None
    delta_times: list[float] = []
    reasoning_parts: list[str] = []
    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    usage: dict[str, Any] = {}
    status = "unknown"

    conn = conn_cls(parsed.hostname or "127.0.0.1", port, timeout=timeout)
    try:
        conn.request("POST", path, body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            err_body = resp.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"HTTP {resp.status} on /v1/responses: {err_body}")

        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if not data or data == "[DONE]":
                continue
            ev = json.loads(data)
            etype = ev.get("type", "")
            now = time.perf_counter()
            if etype in (
                "response.reasoning_summary_text.delta",
                "response.reasoning_text.delta",
                "response.output_text.delta",
                "response.function_call_arguments.delta",
            ):
                if t_first is None:
                    t_first = now
                delta_times.append(now)
                if "reasoning" in etype:
                    reasoning_parts.append(ev.get("delta", ""))
                elif etype == "response.output_text.delta":
                    text_parts.append(ev.get("delta", ""))
            elif etype == "response.output_item.done":
                item = ev.get("item") or {}
                if item.get("type") == "function_call":
                    tool_calls.append(item)
            elif etype in ("response.completed", "response.incomplete", "response.failed"):
                r_obj = ev.get("response") or {}
                status = r_obj.get("status", etype)
                usage = r_obj.get("usage") or {}
                if etype == "response.failed":
                    raise RuntimeError(f"response.failed: {r_obj.get('error')}")
    finally:
        conn.close()

    t_end = time.perf_counter()
    prompt_tokens = int(usage.get("input_tokens") or 0)
    output_tokens = int(usage.get("output_tokens") or len(delta_times))
    cached_tokens = int((usage.get("input_tokens_details") or {}).get("cached_tokens") or 0)
    reasoning_tokens = int((usage.get("output_tokens_details") or {}).get("reasoning_tokens") or 0)

    ttft_s = (t_first - t_start) if t_first is not None else (t_end - t_start)
    e2e_s = max(t_end - t_start, 1e-6)
    decode_s = max((t_end - t_first) if t_first is not None else 0.0, 1e-6)
    decode_toks = max(output_tokens - 1, 0)
    decode_tps = (decode_toks / decode_s) if (output_tokens > 1 and t_first is not None) else (output_tokens / e2e_s)
    e2e_tps = output_tokens / e2e_s
    itl_ms = (decode_s * 1000.0 / decode_toks) if (output_tokens > 1 and t_first is not None) else 0.0

    return {
        "status": status,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "ttft_ms": round(ttft_s * 1000.0, 2),
        "itl_ms": round(itl_ms, 2),
        "e2e_s": round(e2e_s, 4),
        "decode_s": round(decode_s, 6),
        "decode_tps": round(decode_tps, 2),
        "e2e_tps": round(e2e_tps, 2),
        "reasoning_text": "".join(reasoning_parts),
        "assistant_text": "".join(text_parts),
        "tool_calls": tool_calls,
    }


def run_coding_session(
    base_url: str,
    shared_sys: str,
    stream_id: int,
    temperature: float,
    top_p: float,
    effort: str,
    max_tokens: int,
) -> dict[str, Any]:
    """Run one realistic 3-turn coding session (audit -> implement -> test) with history & tool round-trip."""
    history: list[dict[str, Any]] = []
    turns: list[dict[str, Any]] = []
    t_sess_start = time.perf_counter()

    # Turn 1: Architecture check + ask for a concise plan and ring-buffer implementation
    history.append({
        "role": "user",
        "content": (
            f"[Stream #{stream_id}] Audit `RingSlot{stream_id:02d}` in our workspace and write a "
            "complete, idiomatic, lock-free SPSC ring buffer `SpscRing<T>` in Rust with "
            "`push`, `pop`, `len`, and `is_empty` using `Acquire`/`Release` atomics."
        ),
    })
    t1 = stream_responses_turn(base_url, {
        "model": "current",
        "instructions": shared_sys,
        "tools": TOOLS,
        "reasoning": {"effort": effort},
        "temperature": temperature,
        "top_p": top_p,
        "max_output_tokens": max_tokens,
        "stream": True,
        "input": history,
    })
    turns.append({"turn": 1, **{k: v for k, v in t1.items() if k not in ("reasoning_text", "assistant_text", "tool_calls")}})

    # Echo assistant output (preserving reasoning + tool call round-trip if any) into Turn 2
    if t1["reasoning_text"]:
        history.append({"type": "reasoning", "content": [{"type": "reasoning_text", "text": t1["reasoning_text"]}]})
    if t1["assistant_text"]:
        history.append({"role": "assistant", "content": t1["assistant_text"]})
    if t1["tool_calls"]:
        for tc in t1["tool_calls"]:
            cid = tc.get("call_id") or f"call_{stream_id}_1"
            history.append({
                "type": "function_call",
                "call_id": cid,
                "name": tc.get("name", "read_file"),
                "arguments": tc.get("arguments", "{}"),
            })
            history.append({
                "type": "function_call_output",
                "call_id": cid,
                "output": f"pub struct RingSlot{stream_id:02d} {{ pub head: u32, pub tail: u32, pub mask: u32, pub gen: u64 }}\n",
            })

    # Turn 2 (warm prefix hit!): add batch push/pop + cache-line padding
    history.append({
        "role": "user",
        "content": (
            "Now optimize `SpscRing<T>` to avoid false sharing between producer `tail` and consumer `head` "
            "with `#[repr(align(128))]` (Grace Neoverse-V2 cache line), and add `push_slice` / `pop_slice`."
        ),
    })
    t2 = stream_responses_turn(base_url, {
        "model": "current",
        "instructions": shared_sys,
        "tools": TOOLS,
        "reasoning": {"effort": effort},
        "temperature": temperature,
        "top_p": top_p,
        "max_output_tokens": max_tokens,
        "stream": True,
        "input": history,
    })
    turns.append({"turn": 2, **{k: v for k, v in t2.items() if k not in ("reasoning_text", "assistant_text", "tool_calls")}})

    if t2["reasoning_text"]:
        history.append({"type": "reasoning", "content": [{"type": "reasoning_text", "text": t2["reasoning_text"]}]})
    if t2["assistant_text"]:
        history.append({"role": "assistant", "content": t2["assistant_text"]})
    if t2["tool_calls"]:
        for tc in t2["tool_calls"]:
            cid = tc.get("call_id") or f"call_{stream_id}_2"
            history.append({
                "type": "function_call",
                "call_id": cid,
                "name": tc.get("name", "run_tests"),
                "arguments": tc.get("arguments", "{}"),
            })
            history.append({
                "type": "function_call_output",
                "call_id": cid,
                "output": "test result: ok. 4 passed; 0 failed; finished in 0.01s\n",
            })

    # Turn 3 (warm prefix hit!): write thorough wrap-around & memory-ordering unit tests
    history.append({
        "role": "user",
        "content": (
            "Write a concise `#[cfg(test)]` module testing wrap-around across `u32::MAX`, "
            "full/empty boundary conditions, and multi-threaded producer/consumer stress."
        ),
    })
    t3 = stream_responses_turn(base_url, {
        "model": "current",
        "instructions": shared_sys,
        "tools": TOOLS,
        "reasoning": {"effort": effort},
        "temperature": temperature,
        "top_p": top_p,
        "max_output_tokens": max_tokens,
        "stream": True,
        "input": history,
    })
    turns.append({"turn": 3, **{k: v for k, v in t3.items() if k not in ("reasoning_text", "assistant_text", "tool_calls")}})

    wall_s = max(time.perf_counter() - t_sess_start, 1e-6)
    tot_in = sum(t["prompt_tokens"] for t in turns)
    tot_cached = sum(t["cached_tokens"] for t in turns)
    tot_out = sum(t["output_tokens"] for t in turns)
    tot_decode_s = sum(t["decode_s"] for t in turns)
    max_turn_decode_tps = max(t["decode_tps"] for t in turns)
    mean_decode_tps = (sum(max(t["output_tokens"] - 1, 0) for t in turns) / max(tot_decode_s, 1e-6))

    return {
        "stream_id": stream_id,
        "wall_s": round(wall_s, 3),
        "total_prompt_tokens": tot_in,
        "total_cached_tokens": tot_cached,
        "cache_hit_pct": round(100.0 * tot_cached / tot_in, 1) if tot_in > 0 else 0.0,
        "total_output_tokens": tot_out,
        "max_turn_decode_tps": round(max_turn_decode_tps, 2),
        "mean_decode_tps": round(mean_decode_tps, 2),
        "e2e_tps": round(tot_out / wall_s, 2),
        "turns": turns,
    }


def run_concurrency_stage(
    base_url: str,
    concurrency: int,
    salt: str,
    temperature: float,
    top_p: float,
    effort: str,
    max_tokens: int,
) -> dict[str, Any]:
    shared_sys = build_shared_repo_context(salt)
    m_before = fetch_metrics(base_url)
    t0 = time.perf_counter()
    if concurrency == 1:
        sessions = [run_coding_session(base_url, shared_sys, 0, temperature, top_p, effort, max_tokens)]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
            futs = [
                ex.submit(run_coding_session, base_url, shared_sys, i, temperature, top_p, effort, max_tokens)
                for i in range(concurrency)
            ]
            sessions = [f.result() for f in futs]
    wall_s = max(time.perf_counter() - t0, 1e-6)
    m_after = fetch_metrics(base_url)

    all_turns = [t for s in sessions for t in s["turns"]]
    warm_turns = [t for t in all_turns if t["turn"] >= 2]
    cold_turns = [t for t in all_turns if t["turn"] == 1]

    tot_in = sum(s["total_prompt_tokens"] for s in sessions)
    tot_cached = sum(s["total_cached_tokens"] for s in sessions)
    tot_out = sum(s["total_output_tokens"] for s in sessions)
    per_stream_decode = [s["mean_decode_tps"] for s in sessions]
    turn_decode = [t["decode_tps"] for t in all_turns]
    ttfts = [t["ttft_ms"] for t in all_turns]
    itls = [t["itl_ms"] for t in all_turns if t["itl_ms"] > 0]

    # Approximate aggregate decode TPS during overlapping decode window: sum(per-stream decode TPS)
    agg_e2e_tps = tot_out / wall_s
    agg_decode_tps_est = sum(per_stream_decode)

    drafts_delta = m_after.get("vllm:spec_decode_num_drafts_total", 0.0) - m_before.get("vllm:spec_decode_num_drafts_total", 0.0)
    draft_tok_delta = m_after.get("vllm:spec_decode_num_draft_tokens_total", 0.0) - m_before.get("vllm:spec_decode_num_draft_tokens_total", 0.0)
    acc_tok_delta = m_after.get("vllm:spec_decode_num_accepted_tokens_total", 0.0) - m_before.get("vllm:spec_decode_num_accepted_tokens_total", 0.0)
    avg_spec_acc = (acc_tok_delta / drafts_delta) if drafts_delta > 0 else None

    return {
        "concurrency": concurrency,
        "wall_s": round(wall_s, 3),
        "total_prompt_tokens": tot_in,
        "total_cached_tokens": tot_cached,
        "cache_hit_pct": round(100.0 * tot_cached / tot_in, 1) if tot_in > 0 else 0.0,
        "total_output_tokens": tot_out,
        "max_turn_decode_tps": round(max(turn_decode), 2) if turn_decode else 0.0,
        "per_stream_mean_decode_tps": round(statistics.mean(per_stream_decode), 2) if per_stream_decode else 0.0,
        "aggregate_decode_tps_sum": round(agg_decode_tps_est, 2),
        "aggregate_e2e_tps": round(agg_e2e_tps, 2),
        "cold_ttft_mean_ms": round(statistics.mean(t["ttft_ms"] for t in cold_turns), 1) if cold_turns else 0.0,
        "warm_ttft_mean_ms": round(statistics.mean(t["ttft_ms"] for t in warm_turns), 1) if warm_turns else 0.0,
        "ttft_p50_ms": round(statistics.median(ttfts), 1) if ttfts else 0.0,
        "itl_mean_ms": round(statistics.mean(itls), 2) if itls else 0.0,
        "dspark_drafts": int(drafts_delta),
        "dspark_draft_tokens": int(draft_tok_delta),
        "dspark_accepted_tokens": int(acc_tok_delta),
        "dspark_avg_accepted_per_step": round(avg_spec_acc, 2) if avg_spec_acc is not None else None,
        "sessions": sessions,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Multi-turn coding benchmark (C=1 and C=4)")
    ap.add_argument("--url", default="http://127.0.0.1:8002", help="Base URL of running ds serve")
    ap.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature (default: 1.0 per model card)")
    ap.add_argument("--top-p", type=float, default=1.0, help="Nucleus top_p (default: 1.0 per model card)")
    ap.add_argument("--effort", default="low", help="Reasoning effort (default: low for crisp 3-turn coding timing)")
    ap.add_argument("--max-tokens", type=int, default=384, help="Max output tokens per turn (default: 384)")
    ap.add_argument("--greedy", action="store_true", help="Shortcut for --temperature 0.0 --top-p 1.0")
    args = ap.parse_args()

    base_url = args.url.rstrip("/")
    temp = 0.0 if args.greedy else args.temperature
    top_p = 1.0 if args.greedy else args.top_p

    try:
        health = fetch_json(f"{base_url}/health")
    except Exception as e:
        print(f"ERROR: server at {base_url}/health is not reachable: {e}", file=sys.stderr)
        print("Start the server first (e.g. `ds serve -p 8002`).", file=sys.stderr)
        return 1

    engine_mode = health.get("engine_mode", "unknown")
    model_name = health.get("model", "unknown")
    flight = health.get("flight") or {}
    if flight.get("running", 0) > 0:
        print(
            f"NOTE: {base_url} currently has running={flight.get('running')} active requests; "
            "measured TPS will reflect shared GPU load.",
            file=sys.stderr,
        )

    print(
        f"=== Multi-turn Coding Benchmark (3 turns × ~4k shared repo prefix) ===\n"
        f"  endpoint={base_url}  engine={engine_mode}  model={model_name}\n"
        f"  temp={temp}  top_p={top_p}  effort={args.effort}  max_tokens/turn={args.max_tokens}",
        flush=True,
    )

    salt = uuid.uuid4().hex[:8]
    print("\n[1/2] Running C=1 single-stream multi-turn coding session...", flush=True)
    c1 = run_concurrency_stage(base_url, 1, f"{salt}-c1", temp, top_p, args.effort, args.max_tokens)

    print("[2/2] Running C=4 concurrent multi-turn coding sessions...", flush=True)
    c4 = run_concurrency_stage(base_url, 4, f"{salt}-c4", temp, top_p, args.effort, args.max_tokens)

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    receipt_path = ROOT / "results" / f"bench-coding-{stamp}.json"
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt = {
        "timestamp": stamp,
        "url": base_url,
        "engine_mode": engine_mode,
        "model": model_name,
        "settings": {
            "temperature": temp,
            "top_p": top_p,
            "reasoning_effort": args.effort,
            "max_output_tokens_per_turn": args.max_tokens,
            "turns_per_session": 3,
        },
        "health_before": health,
        "c1": c1,
        "c4": c4,
    }
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")

    print("\n=== Summary ===")
    print(f"{'CONC':<5} {'MAX TURN':>10} {'STREAM TPS':>11} {'AGG DECODE':>11} {'AGG E2E':>9} {'COLD TTFT':>10} {'WARM TTFT':>10} {'ITL':>7} {'CACHE%':>7} {'SPEC ACC':>9}")
    for r in (c1, c4):
        spec = f"{r['dspark_avg_accepted_per_step']:.2f}" if r["dspark_avg_accepted_per_step"] is not None else "—"
        print(
            f"C={r['concurrency']:<3} {r['max_turn_decode_tps']:>8.1f}/s "
            f"{r['per_stream_mean_decode_tps']:>9.1f}/s "
            f"{r['aggregate_decode_tps_sum']:>9.1f}/s "
            f"{r['aggregate_e2e_tps']:>7.1f}/s "
            f"{r['cold_ttft_mean_ms']:>8.0f}ms "
            f"{r['warm_ttft_mean_ms']:>8.0f}ms "
            f"{r['itl_mean_ms']:>5.1f}ms "
            f"{r['cache_hit_pct']:>6.1f}% "
            f"{spec:>9}"
        )
    print(f"\nReceipt saved: {receipt_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
