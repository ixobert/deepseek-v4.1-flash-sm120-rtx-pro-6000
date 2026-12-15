#!/usr/bin/env python3
"""Bounded LightEval / Inspect-AI evaluation runner for deepseek-scratch.

Runs both our ported custom coherence/quality tasks (`ds_python_fib`, `ds_ruby_gol`,
`ds_mmlu_pro_200`), sandboxed `ds_terminal_bench`, and built-in LightEval tasks (`mmlu_pro`, `gpqa:diamond`,
`gsm8k`, etc.) against a live native `ds` server over either `/v1/responses`
(`--api responses`, default) or `/v1/chat/completions` (`--api chat`).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from inspect_ai import eval_retry as inspect_eval_retry
from inspect_ai import eval_set as inspect_eval_set
from inspect_ai.log import read_eval_log
from lighteval.main_inspect import get_inspect_ai_task
from lighteval.tasks.registry import Registry

from custom_tasks import ds_mmlu_pro_200, ds_mmlu_pro_full, ds_python_fib, ds_ruby_gol

LOCAL_TASKS = {
    "ds_python_fib": ds_python_fib,
    "ds_ruby_gol": ds_ruby_gol,
    "ds_mmlu_pro_200": ds_mmlu_pro_200,
    "ds_mmlu_pro_full": ds_mmlu_pro_full,
}


def detect_live_ds_base_url() -> str | None:
    """Find a live native `ds` server listening on localhost via `ss`."""
    try:
        out = subprocess.check_output(["ss", "-ltnp"], text=True, stderr=subprocess.DEVNULL)
    except Exception:
        return None
    for line in out.splitlines():
        if '("ds",' in line:
            parts = line.split()
            for tok in parts:
                if tok.startswith("127.0.0.1:") or tok.startswith("0.0.0.0:"):
                    port = tok.rsplit(":", 1)[1]
                    return f"http://127.0.0.1:{port}/v1"
    return None


def resolve_tasks(
    task_spec: str, mmlu_samples: int, start: int = 0, end: int | None = None,
    terminal_kwargs: dict | None = None,
) -> list:
    names = [t.strip() for t in task_spec.split(",") if t.strip()]
    resolved = []
    builtin_names = []
    for name in names:
        if name == "ds_terminal_bench":
            from terminal_tasks import ds_terminal_bench

            resolved.append(ds_terminal_bench(**(terminal_kwargs or {})))
        elif name == "ds_mmlu_pro_full":
            resolved.append(ds_mmlu_pro_full(start=start, end=end))
        elif name == "ds_mmlu_pro_200":
            resolved.append(ds_mmlu_pro_200(total=mmlu_samples, start=start, end=end))
        elif name in LOCAL_TASKS:
            resolved.append(LOCAL_TASKS[name]())
        else:
            builtin_names.append(name)

    if builtin_names:
        reg = Registry(
            tasks=",".join(builtin_names),
            custom_tasks=str(Path(__file__).parent / "custom_tasks.py"),
            load_multilingual=False,
        )
        for _tname, cfgs in reg.task_to_configs.items():
            for cfg in cfgs:
                resolved.append(get_inspect_ai_task(cfg))
    return resolved


def main() -> int:
    ap = argparse.ArgumentParser(description="Run LightEval / Inspect-AI evals against native ds server")
    ap.add_argument(
        "--tasks",
        default="ds_python_fib,ds_ruby_gol",
        help="Comma-separated tasks: ds_python_fib, ds_ruby_gol, ds_mmlu_pro_200, ds_mmlu_pro_full, ds_terminal_bench, or any LightEval task (e.g. mmlu_pro)",
    )
    ap.add_argument("--base-url", default=None, help="OpenAI base URL (auto-detects live native ds server if omitted)")
    ap.add_argument("--model", default="current", help="Served model ID")
    ap.add_argument("--api", choices=("responses", "chat"), default="responses", help="Endpoint transport")
    ap.add_argument("--max-samples", type=int, default=None, help="Cap samples per task (for built-in tasks)")
    ap.add_argument("--mmlu-samples", type=int, default=200, help="Total stratified samples for ds_mmlu_pro_200")
    ap.add_argument("--slice", default=None, help="Optional START:END slice of a custom MMLU-Pro task (e.g. 0:100, 100:200)")
    ap.add_argument("--max-connections", type=int, default=4, help="Concurrent requests (default: 4)")
    ap.add_argument("--max-tokens", type=int, default=None, help="Optional output-token cap; omitted from requests by default")
    ap.add_argument("--timeout", type=int, default=90, help="Per-request timeout in seconds (default: 90)")
    ap.add_argument("--max-retries", type=int, default=1, help="Provider retry attempts; set 0 for individually recorded campaign attempts")
    ap.add_argument("--temperature", type=float, default=0.6, help="Sampling temperature")
    ap.add_argument("--reasoning-effort", default="low", help="Reasoning effort (none/low/medium/high/max)")
    ap.add_argument("--log-dir", default=None, help="Directory for inspect-ai .eval logs")
    ap.add_argument("--resume", default=None, help="Path to an incomplete .eval log to retry (successful samples reused)")
    ap.add_argument("--terminal-path", default=None, help="Local Harbor task/dataset directory (otherwise use pinned Terminal-Bench v2)")
    ap.add_argument("--terminal-task", action="append", default=None, help="Terminal task name/glob; repeatable (default: polyglot-c-py)")
    ap.add_argument("--terminal-ref", default=None, help="Pinned sha256 digest for the official Terminal-Bench v2 dataset")
    ap.add_argument("--terminal-images", default=None, help="Validated native ARM64 image manifest (original task files remain unchanged)")
    ap.add_argument("--terminal-time-limit", type=int, default=180, help="Terminal agent time limit in seconds (external 300s cycle cap still applies)")
    ap.add_argument("--terminal-verifier-timeout", type=int, default=45, help="Cap Terminal verifier time in seconds")
    args = ap.parse_args()

    base_url = args.base_url or detect_live_ds_base_url()
    if not base_url:
        print("ERROR: no live native `ds` server found; pass --base-url http://127.0.0.1:<port>/v1", file=sys.stderr)
        return 2

    os.environ.setdefault("OPENAI_API_KEY", "ds-local")
    os.environ["OPENAI_BASE_URL"] = base_url

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    log_dir = Path(args.log_dir) if args.log_dir else Path(__file__).parent / "logs" / f"run-{stamp}"
    log_dir.mkdir(parents=True, exist_ok=True)

    if args.resume:
        resume_path = Path(args.resume)
        log_dir = resume_path.parent
        print(
            f"Resuming LightEval log={resume_path} base_url={base_url} api={args.api} "
            f"max_connections={args.max_connections} "
            f"effort={args.reasoning_effort} temp={args.temperature}"
        )
        retry_kwargs = {"max_tokens": args.max_tokens} if args.max_tokens is not None else {}
        logs = inspect_eval_retry(
            str(resume_path),
            max_connections=args.max_connections,
            retry_on_error=0,
            max_retries=2,
            log_dir=str(log_dir),
            display="plain",
            **retry_kwargs,
        )
        success = all(log.status == "success" for log in logs)
    else:
        slice_start, slice_end = 0, None
        if args.slice:
            parts = args.slice.split(":")
            slice_start = int(parts[0]) if parts[0] else 0
            slice_end = int(parts[1]) if len(parts) > 1 and parts[1] else None
        terminal_kwargs = dict(
            path=args.terminal_path, task_names=args.terminal_task,
            time_limit=args.terminal_time_limit, verifier_timeout=args.terminal_verifier_timeout,
            image_manifest=args.terminal_images,
        )
        if args.terminal_ref is not None:
            terminal_kwargs["ref"] = args.terminal_ref
        tasks = resolve_tasks(
            args.tasks, args.mmlu_samples, start=slice_start, end=slice_end,
            terminal_kwargs=terminal_kwargs,
        )
        model_args = {"responses_api": args.api == "responses"}

        print(
            f"Running LightEval tasks={[t.name for t in tasks]} "
            f"model=openai/{args.model} base_url={base_url} api={args.api} "
            f"max_connections={args.max_connections} "
            f"timeout={args.timeout}s effort={args.reasoning_effort} temp={args.temperature}"
        )

        eval_kwargs = dict(
            model=f"openai/{args.model}",
            model_base_url=base_url,
            model_args=model_args,
            max_connections=args.max_connections,
            timeout=args.timeout,
            temperature=args.temperature,
            retry_on_error=0,
            max_retries=args.max_retries,
            fail_on_error=False,
            limit=args.max_samples,
            log_dir=str(log_dir),
            log_dir_allow_dirty=True,
            display="plain",
        )
        if any(task.name == "ds_terminal_bench" for task in tasks):
            eval_kwargs["max_sandboxes"] = args.max_connections
        if args.max_tokens is not None:
            eval_kwargs["max_tokens"] = args.max_tokens
        if args.reasoning_effort:
            eval_kwargs["reasoning_effort"] = args.reasoning_effort

        success, logs = inspect_eval_set(tasks, **eval_kwargs)

    summary = []
    for log_hdr in logs:
        log = read_eval_log(log_hdr.location) if log_hdr.location else log_hdr
        metrics = {}
        if log.results and log.results.scores:
            for sc in log.results.scores:
                for mname, mval in sc.metrics.items():
                    metrics[f"{sc.name}/{mname}"] = mval.value

        total_samples = len(log.samples or [])
        correct = 0
        errors = 0
        trunc = 0
        cat_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for s in log.samples or []:
            if s.error is not None:
                errors += 1
            if s.output and s.output.choices and s.output.stop_reason == "max_tokens":
                trunc += 1
            is_ok = False
            if s.scores:
                first_score = next(iter(s.scores.values()))
                # Harbor returns numeric rewards; multiple-choice returns "C"/"I".
                value = first_score.value
                is_ok = value == "C" or (isinstance(value, (int, float)) and value == 1)
            if is_ok:
                correct += 1
            cat = (s.metadata or {}).get("category")
            if cat:
                cat_stats[cat][1] += 1
                if is_ok:
                    cat_stats[cat][0] += 1

        entry = {
            "task": log.eval.task,
            "status": log.status,
            "samples": total_samples,
            "correct": correct,
            "accuracy": (correct / total_samples) if total_samples else None,
            "errors": errors,
            "truncated": trunc,
            "metrics": metrics,
            "metadata": log.eval.metadata,
            "categories": {
                k: {"correct": v[0], "total": v[1], "acc": round(v[0] / v[1], 4)}
                for k, v in sorted(cat_stats.items())
            },
            "log": log.location,
        }
        summary.append(entry)

    out_json = log_dir / "summary.json"
    out_json.write_text(json.dumps({"success": success, "base_url": base_url, "api": args.api, "results": summary}, indent=2))
    print("\n=== LIGHTEVAL SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved summary: {out_json}")
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
