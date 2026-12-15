#!/usr/bin/env python3
"""End-to-end KV prefix-cache eval for a live native `ds` server.

This is a *serving invariant* eval, not a LightEval model-quality task: every
assertion here needs the sequence of requests (cold, then warm, then a second
distinct prompt sharing the first prompt's prefix), per-request TTFT, and the
reported `usage.input_tokens_details.cached_tokens`. Inspect/LightEval issues
independently scored samples and cannot observe cross-request cache state, so
this lives beside `custom_tasks.py` as its own bounded runner instead of being
registed as a `@task`.

What it measures on a real GB300 server:

  gate `cold_miss`              first request of a unique prompt reports 0 cached tokens
  gate `exact_repeat_hit`       an identical repeat reports ~all prompt tokens cached
                                *and* actually gets faster (TTFT ratio >= 3x)
  gate `no_false_hit`           a same-length prompt with a different first token
                                reports 0 cached (reported hits must be real reuse)
  gate `shared_prefix_reuse`    a different tail under an identical long prefix
                                reuses the prefix (AGENTS.md: "automatic shared-prefix reuse")
  gate `capacity_survives`      after more distinct prompts than server slots, an
                                early prompt still answers coherently (evicted or hit,
                                never a crash / wrong output)
  gate `correctness_cold_warm`  a fact embedded deep in the prefix is answered
                                correctly on the cold request and identically on the
                                warm (cache-hit) request
  gate `no_stale_kv`            two prompts with an identical long prefix but
                                different embeded facts each return their own fact
                                (catches wrong KV reuse once shared-prefix caching lands)
  gate `health_after`           /health and /v1/models are unchanged afterwards

Severity: `gate` failures set a non-zero exit code. A check may also be declared
`gap` when it names a contract requirement that is known to be unmet but must not
block the suite; `--strict-gaps` promotes those to gates. No check is currently a
`gap`: `shared_prefix_reuse` was one until the GPU prefix-snapshot path landed
(2026-11-29) and now passes as a gate.

Usage (from the repo root):

    uv --project evals run --no-sync python evals/cache_eval.py
    uv --project evals run --no-sync python evals/cache_eval.py --base-url http://127.0.0.1:8000/v1
    ./scripts/run_test_cycle.sh --command uv --project evals run --no-sync python evals/cache_eval.py
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

DEFALT_BASE_URL = "http://127.0.0.1:8000/v1"
SECRET_RE = re.compile(r"\b(\d{6})\b")

# ---------------------------------------------------------------------------
# Prompt construction (no tokenizer dependency: the server reports `input_tokens`)
# ---------------------------------------------------------------------------


def _filler_block(n: int, salt: str = "") -> str:
    lines = []
    for i in range(n):
        lines.append(f"fn helper_{i}_{salt}(x: u64) -> u64 {{ x.wrapping_mul({i * 7 + 3}) ^ {i * 31 + 7} }}")
    return "\n".join(lines)


def _long_prefix(approx_tokens: int, salt: str = "") -> str:
    """Rust-ish filler sized to ~`approx_tokens` (≈2.3 chars/token on this tokenizer)."""
    n_lines = max(8, int(approx_tokens / 25.5))
    return "You are a coding agent working in a Rust workspace.\n" + _filler_block(n_lines, salt)


def _embed_fact(prompt: str, code: int, depth: float = 0.6) -> str:
    """Insert a distinctive fact ~`depth` of the way into the prompt."""
    marker = f"\n// SECRET_CODE: {code}\n"
    cut = int(len(prompt) * depth)
    cut = prompt.find("\n", cut)
    if cut < 0:
        cut = len(prompt)
    return prompt[:cut] + marker + prompt[cut:]


# ---------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------


class Server:
    def __init__(self, base_url: str, model: str, timeout: float):
        self.base_url = base_url.rsplit("/v1", 1)[0]
        self.model = model
        self.timeout = timeout

    def health(self) -> dict:
        r = httpx.get(f"{self.base_url}/health", timeout=10)
        return r.json()

    def models(self) -> dict:
        r = httpx.get(f"{self.base_url}/v1/models", timeout=10)
        return r.json()

    def generate(
        self,
        prompt: str,
        max_output_tokens: int | None = None,
        temperature: float = 0.6,
        effort: str | None = "none",
        stream: bool = True,
    ) -> dict:
        """POST /v1/responses and return timings, usage and the produced text."""
        body: dict = {
            "model": self.model,
            "input": prompt,
            "temperature": temperature,
            "stream": stream,
        }
        if max_output_tokens is not None:
            body["max_output_tokens"] = max_output_tokens
        if effort:
            body["reasoning"] = {"effort": effort}

        t0 = time.perf_counter()
        ttft_ms = None
        text_parts: list[str] = []
        usage: dict = {}
        status: str | None = None
        err: str | None = None

        if not stream:
            r = httpx.post(f"{self.base_url}/v1/responses", json=body, timeout=self.timeout)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            d = r.json()
            if r.status_code >= 400:
                err = json.dumps(d)[:300]
            usage = d.get("usage") or {}
            text_parts = [_responstext(d)]
            return _result(wall_ms, wall_ms, usage, "".join(text_parts), err)

        with httpx.stream("POST", f"{self.base_url}/v1/responses", json=body, timeout=self.timeout) as r:
            if r.status_code >= 400:
                wall_ms = (time.perf_counter() - t0) * 1000.0
                return _result(wall_ms, None, {}, "", f"HTTP {r.status_code}: {r.read()[:300]}")
            for line in r.iter_lines():
                if not line.startswith("data: "):
                    continue
                payload = line[6:].strip()
                if not payload or payload == "[DONE]":
                    continue
                try:
                    ev = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                etype = ev.get("type")
                if etype in ("response.output_text.delta", "response.reasoning_text.delta"):
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    delta = ev.get("delta")
                    if etype == "response.output_text.delta" and delta:
                        text_parts.append(delta)
                elif etype in ("response.completed", "response.incomplete"):
                    status = ev.get("response", {}).get("status")
                    usage = ev.get("response", {}).get("usage") or {}
                elif etype == "response.failed":
                    err = json.dumps(ev)[:300]
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if ttft_ms is None:
            ttft_ms = wall_ms
        return _result(wall_ms, ttft_ms, usage, "".join(text_parts), err, status)


def _responstext(d: dict) -> str:
    out = d.get("output_text") or ""
    if out:
        return out
    parts = []
    for item in d.get("output") or []:
        for c in item.get("content") or []:
            if c.get("text"):
                parts.append(c["text"])
    return "".join(parts)


def _result(
    wall_ms: float,
    ttft_ms: float | None,
    usage: dict,
    text: str,
    err: str | None,
    status: str | None = None,
) -> dict:
    details = usage.get("input_tokens_details") or {}
    return {
        "wall_ms": round(wall_ms, 1),
        "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
        "input_tokens": usage.get("input_tokens"),
        "cached_tokens": details.get("cached_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "text": text,
        "status": status,
        "error": err,
    }


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def _chek(checks: list, cid: str, severity: str, ok: bool | None, detail: str, **metrics):
    checks.append(
        {
            "id": cid,
            "severity": severity,
            "status": "skip" if ok is None else ("pass" if ok else "fail"),
            "detail": detail,
            "metrics": metrics,
        }
    )


def run(base_url: str, model: str, prefix_tokens: int, timeout: float, strict_gaps: bool = False) -> dict:
    srv = Server(base_url, model, timeout)
    checks: list[dict] = []

    health0 = srv.health()
    models0 = srv.models()
    model_ids = [d.get("id") for d in models0.get("data") or []]
    max_len0 = next((d.get("max_model_len") for d in models0.get("data") or [] if d.get("id") == model), None)

    # --- 1/2/3: cold miss, exact repeat hit, no false hit -------------------
    salt = datetime.now(timezone.utc).strftime("%H%M%S")
    prefix = _long_prefix(prefix_tokens, salt)
    cold = srv.generate(prefix + "\n\nReply with exactly: ALPHA")
    warm = srv.generate(prefix + "\n\nReply with exactly: ALPHA")

    promt = cold.get("input_tokens") or 0
    c_cold = cold.get("cached_tokens")
    c_warm = warm.get("cached_tokens")

    _chek(
        checks,
        "cold_miss",
        "gate",
        cold.get("error") is None and c_cold == 0,
        f"first request of a unique prompt reported cached_tokens={c_cold} (expected 0)",
        promt_tokens=promt,
        caced_tokens=c_cold,
        ttft_ms=cold.get("ttft_ms"),
    )

    hit_ok = None
    ratio = None
    if warm.get("error") is not None or not promt:
        _chek(checks, "exact_repeat_hit", "gate", False, f"warm request failed: {warm.get('error')}")
    else:
        # Prefill always recomputes at least the final block (never cache the last token).
        hit_ok = (c_warm or 0) >= max(0, promt - 16)
        ratio = (cold.get("ttft_ms") or 0.0) / max(1.0, warm.get("ttft_ms") or 1.0)
        _chek(
            checks,
            "exact_repeat_hit",
            "gate",
            hit_ok and ratio >= 3.0,
            f"identical repeat reported cached_tokens={c_warm}/{promt} and TTFT "
            f"{cold.get('ttft_ms')}ms -> {warm.get('ttft_ms')}ms ({ratio:.1f}x)",
            caced_tokens=c_warm,
            promt_tokens=promt,
            ttft_cold_ms=cold.get("ttft_ms"),
            ttft_warm_ms=warm.get("ttft_ms"),
            ttft_speedup=round(ratio, 2),
        )

    # Same length, same body, different *first* token => no shared prefix at all.
    mutated = prefix.replace("You are", "We were", 1)
    if mutated == prefix:
        mutated = "We were" + prefix[7:]
    false_hit = srv.generate(mutated + "\n\nReply with exactly: ALPHA")
    c_false = false_hit.get("cached_tokens")
    _chek(
        checks,
        "no_false_hit",
        "gate",
        false_hit.get("error") is None and c_false == 0,
        f"prompt with a different first token reported cached_tokens={c_false} (expected 0: no shared prefix)",
        caced_tokens=c_false,
        promt_tokens=false_hit.get("input_tokens"),
    )

    # --- 4: shared prefix, different tail (KNOWN GAP today) -----------------
    tail_a = prefix + "\n\nReply with exactly: ALPHA"
    tail_b = prefix + "\n\nReply with exactly: BETA"
    ra = srv.generate(tail_a)
    rb = srv.generate(tail_b)
    c_b = rb.get("cached_tokens") or 0
    # The shared prefix is the whole prompt minus the differing tail (a few tokens).
    expacted = max(0, (rb.get("input_tokens") or 0) - 16)
    shared_ok = rb.get("error") is None and c_b >= expacted * 0.95 and expacted > 0
    _chek(
        checks,
        "shared_prefix_reuse",
        "gate",
        shared_ok,
        f"identical {expacted}-token prefix with a different tail reported "
        f"cached_tokens={c_b} (expected ~{expacted}); TTFT {ra.get('ttft_ms')}ms -> {rb.get('ttft_ms')}ms",
        caced_tokens=c_b,
        expacted_caced=expacted,
        ttft_ms=rb.get("ttft_ms"),
    )

    # --- 5: capacity / eviction across more prompts than slots --------------
    slots = health0.get("max_num_seqs") or 16
    fillers = []
    for i in range(slots + 4):
        fillers.append(srv.generate(f"Filler request {i} ({salt}): say OK."))
    fill_errs = [f for f in fillers if f.get("error") is not None]
    reask = srv.generate(tail_a)
    healt_ok = True
    try:
        healt_ok = srv.health().get("status") == "ok"
    except Exception:
        healt_ok = False
    cap_ok = not fill_errs and reask.get("error") is None and healt_ok and bool(reask.get("text") or reask.get("output_tokens"))
    _chek(
        checks,
        "capacity_survives",
        "gate",
        cap_ok,
        f"{slots} slots, {len(fillers)} extra distinct prompts: errors={len(fill_errs)}, "
        f"re-ask cached_tokens={reask.get('cached_tokens')}, health_ok={healt_ok}",
        slots=slots,
        fillers=len(fillers),
        caced_tokens=reask.get("cached_tokens"),
    )

    # --- 6: correctness cold vs warm on a fact embedded deep in the prefix --
    fact = (int(salt[-6:].zfill(6)) % 900000) + 100000
    q = _embed_fact(prefix, fact) + (
        "\n\nThe comment above contains `// SECRET_CODE: <number>`. Reply with only that number."
    )
    cold_ans = srv.generate(q, temperature=0.0, effort="none")
    warm_ans = srv.generate(q, temperature=0.0, effort="none")
    m_cold = SECRET_RE.search(cold_ans.get("text") or "")
    m_warm = SECRET_RE.search(warm_ans.get("text") or "")
    cold_right = bool(m_cold) and int(m_cold.group(1)) == fact
    warm_right = bool(m_warm) and int(m_warm.group(1)) == fact
    _chek(
        checks,
        "correctness_cold_warm",
        "gate",
        cold_ans.get("error") is None
        and warm_ans.get("error") is None
        and cold_right
        and warm_right
        and m_cold.group(1) == m_warm.group(1),
        f"embedded fact {fact}: cold={m_cold.group(1) if m_cold else None} "
        f"warm={m_warm.group(1) if m_warm else None} cached_tokens={warm_ans.get('cached_tokens')}",
        fact=fact,
        caced_tokens=warm_ans.get("cached_tokens"),
    )

    # --- 7: stale-KV contamination across a shared prefix -------------------
    fact2 = (fact * 7 + 13) % 900000 + 100000
    q2 = _embed_fact(prefix, fact2) + (
        "\n\nThe comment above contains `// SECRET_CODE: <number>`. Reply with only that number."
    )
    a1 = srv.generate(q, temperature=0.0, effort="none")
    a2 = srv.generate(q2, temperature=0.0, effort="none")
    g1 = SECRET_RE.search(a1.get("text") or "")
    g2 = SECRET_RE.search(a2.get("text") or "")
    stale_ok = (
        bool(g1) and bool(g2) and int(g1.group(1)) == fact and int(g2.group(1)) == fact2 and g1.group(1) != g2.group(1)
    )
    _chek(
        checks,
        "no_stale_kv",
        "gate",
        stale_ok,
        f"shared-prefix pair must answer their own fact: got {g1.group(1) if g1 else None} "
        f"(want {fact}) and {g2.group(1) if g2 else None} (want {fact2}); "
        f"second request cached_tokens={a2.get('cached_tokens')}",
        caced_tokens=a2.get("cached_tokens"),
    )

    # --- 8: server state unchanged -----------------------------------------
    health1 = srv.health()
    models1 = srv.models()
    max_len1 = next((d.get("max_model_len") for d in models1.get("data") or [] if d.get("id") == model), None)
    _chek(
        checks,
        "health_after",
        "gate",
        health1.get("status") == "ok" and health1.get("engine_mode") == health0.get("engine_mode") and max_len1 == max_len0,
        f"health={health1.get('status')} engine={health1.get('engine_mode')} "
        f"max_model_len {max_len0} -> {max_len1}",
        max_model_len=max_len1,
        engine_mode=health1.get("engine_mode"),
    )

    gates = [c for c in checks if c["severity"] == "gate"]
    gaps = [c for c in checks if c["severity"] == "gap"]
    failed = [c["id"] for c in gates if c["status"] == "fail"]
    failed_gaps = [c["id"] for c in gaps if c["status"] == "fail"]
    return {
        "base_url": base_url,
        "model": model,
        "engine_mode": health0.get("engine_mode"),
        "max_num_seqs": health0.get("max_num_seqs"),
        "model_ids": model_ids,
        "promt_tokens": promt,
        "checks": checks,
        "gates_passed": sum(1 for c in gates if c["status"] == "pass"),
        "gates_failed": failed,
        "known_gaps": failed_gaps,
        "strict_gaps": strict_gaps,
        "succes": not failed and not (strict_gaps and failed_gaps),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="KV prefix-cache / paged-KV serving eval for a live ds server")
    ap.add_argument("--base-url", default=None, help=f"OpenAI base URL (default: auto-detect, else {DEFALT_BASE_URL})")
    ap.add_argument("--model", default="current", help="Served model ID")
    ap.add_argument("--prefix-tokens", type=int, default=5000, help="Approximate shared-prefix length in tokens (default: 5000)")
    ap.add_argument("--timeout", type=float, default=280.0, help="Per-request timeout in seconds")
    ap.add_argument("--out-dir", default=None, help="Directory for the JSON summary (default: evals/logs/cache-eval-<stamp>)")
    ap.add_argument(
        "--strict-gaps",
        action="store_true",
        default=False,
        help="Treat known contract gaps (e.g. shared-prefix reuse) as gate failures for the exit code",
    )
    args = ap.parse_args()

    base_url = args.base_url or DEFALT_BASE_URL
    try:
        httpx.get(f"{base_url.rsplit('/v1', 1)[0]}/health", timeout=5)
    except Exception as e:
        print(f"ERROR: no live ds server at {base_url} ({e}); pass --base-url", file=sys.stderr)
        return 2

    print(f"KV prefix-cache eval: base_url={base_url} model={args.model} prefix~{args.prefix_tokens} tokens")
    try:
        summary = run(base_url, args.model, args.prefix_tokens, args.timeout, strict_gaps=args.strict_gaps)
    except Exception as e:
        print(f"ERROR: eval crashe: {type(e).__name__}: {e}", file=sys.stderr)
        return 3

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else Path(__file__).parent / "logs" / f"cache-eval-{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "summary.json"
    out_json.write_text(json.dumps(summary, indent=2))

    print("\n=== KV PREFIX-CACHE EVAL ===")
    for c in summary["checks"]:
        tag = {"pass": "PASS", "fail": "FAIL", "skip": "SKIP"}[c["status"]]
        mark = " (KNOWN GAP)" if c["status"] == "fail" and c["severity"] == "gap" else ""
        print(f"  [{tag}] {c['id']:<22} {mark}{c['detail']}")
    print(
        f"\ngates: {summary['gates_passed']} passed"
        + (f", FAILED {summary['gates_failed']}" if summary["gates_failed"] else "")
        + (f" | known gaps: {summary['known_gaps']}" if summary["known_gaps"] else "")
        + (" (gating: --strict-gaps)" if summary["strict_gaps"] else "")
    )
    print(f"Saved summary: {out_json}")
    return 0 if summary["succes"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
