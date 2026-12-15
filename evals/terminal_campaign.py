#!/usr/bin/env python3
"""Run a resumable, capped Terminal-Bench testing campaign via evals/run.py.

The campaign itself does not hold a GPU or run a model. Preparation and every
batch run through the mandatory 300s cycle wrapper. No token cap is imposed.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
CYCLE = ROOT / "scripts/run_test_cycle.sh"


def save(path: Path, value: dict) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def prepare(args, directory: Path) -> None:
    from terminal_tasks import TERMINAL_BENCH_REF, ds_terminal_bench

    image_manifest = getattr(args, "terminal_images", None)
    if image_manifest:
        frozen_images = directory / "images.json"
        save(frozen_images, json.loads(Path(image_manifest).read_text()))
        image_manifest = str(frozen_images)
    ready_only = getattr(args, "ready_images_only", False)
    if ready_only and not image_manifest:
        raise ValueError("--ready-images-only requires --terminal-images")
    task = ds_terminal_bench(path=args.terminal_path, task_names=["*"], image_manifest=None if ready_only else image_manifest)
    samples = sorted(task.dataset, key=lambda sample: str(sample.id))
    if args.terminal_path is None and len(samples) != 89:
        raise ValueError(f"Expected 89 tasks from the pinned v2 dataset, got {len(samples)}")
    excluded = []
    if ready_only:
        images = json.loads(Path(image_manifest).read_text())["tasks"]
        excluded = [str(sample.id) for sample in samples if images.get(str(sample.id), {}).get("status") != "ready"]
        samples = [sample for sample in samples if str(sample.id) not in excluded]
        if not samples:
            raise ValueError("No tasks have ready native images")
        from terminal_images import apply_images
        apply_images(samples, image_manifest)
    random.Random(42).shuffle(samples)
    tasks = directory / "tasks"
    tasks.mkdir()
    entries = []
    for sample in samples:
        name = str(sample.id).replace("/", "__")
        source = Path(sample.metadata["task_dir"]).resolve()
        (tasks / name).symlink_to(source, target_is_directory=True)
        entries.append({"task_id": sample.id, "directory_name": name, "source": str(source)})
    from terminal_agent import agent_setup

    plan = {
        "agent_setup": agent_setup(180),
        "benchmark": "terminal-bench@2.0" if args.terminal_path is None else "local-harbor-tasks",
        "dataset_ref": TERMINAL_BENCH_REF if args.terminal_path is None else None,
        "scope": ("ready-image subset; " if ready_only else "") + "capped testing campaign with Inspect ReAct; not a Terminus-2 leaderboard score",
        "excluded_tasks": excluded,
        "continue_task_errors": getattr(args, "continue_task_errors", False),
        "unique_tasks": len(entries), "requested_trials": args.trials,
        "concurrency": args.concurrency, "temperature": 0.6, "reasoning_effort": "high",
        "base_url": args.base_url, "tasks": entries,
        "image_manifest": image_manifest,
        "trials": [dict(entries[i % len(entries)], trial=i, repeat=i // len(entries) + 1) for i in range(args.trials)],
    }
    save(directory / "plan.json", plan)
    print(f"Prepared {len(entries)} tasks and {args.trials} trials", flush=True)


def collect_batch(path: Path, expected: list[dict], returncode: int) -> dict:
    from inspect_ai.log import read_eval_log

    # One batch is one eval attempt. Successful batches are never rerun; an
    # interrupted/infrastructure-failed batch remains recorded and stops the run.
    records = {}
    for eval_file in sorted(path.glob("*.eval")):
        log = read_eval_log(str(eval_file))
        for sample in log.samples or []:
            score = next(iter(sample.scores.values())).value if sample.scores else None
            records[str(sample.id)] = {
                "task_id": sample.id, "reward": score,
                "error": sample.error.message if sample.error else None,
                "log": str(eval_file),
            }
    trials = [dict(trial, **{k: v for k, v in records.get(str(trial["task_id"]), {}).items() if k != "task_id"}) for trial in expected]
    for trial in trials:
        if "reward" not in trial:
            trial.update(reward=None, error="No completed sample recorded")
    return {"exit_code": returncode, "trials": trials}


def summarize(directory: Path, plan: dict, status: str, blocker: str | None = None) -> None:
    trials = []
    for result in sorted(directory.glob("batch-*/result.json")):
        trials.extend(json.loads(result.read_text())["trials"])
    scored = [t for t in trials if t["reward"] is not None and not t["error"]]
    correct = sum(t["reward"] == 1 for t in scored)
    if status == "completed" and len(scored) < plan["requested_trials"]:
        status = "completed_with_errors"
    save(directory / "summary.json", {
        "status": status, "blocker": blocker, "scope": plan["scope"],
        "requested_trials": plan["requested_trials"], "recorded_trials": len(trials),
        "scored_trials": len(scored), "passed": correct,
        "accuracy_on_scored_trials": correct / len(scored) if scored else None,
        "unscored_or_errored_trials": sum(t["reward"] is None or bool(t["error"]) for t in trials),
        "not_attempted": plan["requested_trials"] - len(trials),
        "concurrency": plan["concurrency"], "trials": trials,
        "unique_tasks": plan.get("unique_tasks"), "excluded_tasks": plan.get("excluded_tasks", []),
        "agent_setup": plan.get("agent_setup"),
    })
    print(f"{status}: {len(trials)}/{plan['requested_trials']} recorded, {len(scored)} scored, {correct} passed", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--terminal-path", default=None, help="Optional local task/dataset; otherwise pinned official v2")
    parser.add_argument("--terminal-images", default=None, help="Validated native image manifest; frozen into the campaign plan")
    parser.add_argument("--ready-images-only", action="store_true", help="Select only ready images and record excluded tasks explicitly")
    parser.add_argument("--continue-task-errors", action="store_true", help="Continue past recorded per-sample errors; still stop on batch/process or endpoint failure")
    parser.add_argument("--run-dir", default=None, help="Existing directory resumes at first unrecorded batch")
    parser.add_argument("--prepare-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.trials <= 0 or args.concurrency <= 0:
        parser.error("trials and concurrency must be positive")
    directory = Path(args.run_dir) if args.run_dir else ROOT / "evals/logs" / datetime.now(timezone.utc).strftime("terminal-200-%Y%m%d-%H%M%S")
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if args.prepare_only:
        prepare(args, directory)
        return 0
    print(f"Campaign artifacts: {directory}", flush=True)
    plan_file = directory / "plan.json"
    if not plan_file.exists():
        command = [str(CYCLE), "--command", sys.executable, __file__, "--prepare-only", "--run-dir", str(directory), "--trials", str(args.trials), "--concurrency", str(args.concurrency)]
        if args.terminal_path:
            command += ["--terminal-path", args.terminal_path]
        if args.base_url:
            command += ["--base-url", args.base_url]
        if args.terminal_images:
            command += ["--terminal-images", args.terminal_images]
        if args.ready_images_only:
            command += ["--ready-images-only"]
        if args.continue_task_errors:
            command += ["--continue-task-errors"]
        if subprocess.run(command, cwd=ROOT).returncode:
            print("Campaign preparation failed; no model trials started", flush=True)
            return 1
    plan = json.loads(plan_file.read_text())
    from terminal_agent import agent_setup
    if plan.get("agent_setup") != agent_setup(180):
        summarize(directory, plan, "blocked", "Agent setup differs from frozen plan; use a new campaign directory")
        return 1
    from run import detect_live_ds_base_url
    base_url = args.base_url or plan["base_url"] or detect_live_ds_base_url()
    if not base_url:
        summarize(directory, plan, "blocked", "No live native ds endpoint")
        return 1
    # At most one instance of a task in a batch: repeated trials get fresh logs
    # and fresh containers in later batches, never Inspect's response cache.
    batch_size = min(plan["concurrency"], plan["unique_tasks"])
    for start in range(0, plan["requested_trials"], batch_size):
        if (directory / "pause.request").exists():
            summarize(directory, plan, "paused", "pause.request found at batch boundary")
            return 0
        batch = directory / f"batch-{start:04d}"
        if (batch / "result.json").exists():
            prior = json.loads((batch / "result.json").read_text())
            if prior["exit_code"] != 0 or (any(t["error"] for t in prior["trials"]) and not plan.get("continue_task_errors")):
                summarize(directory, plan, "blocked", f"Batch {start} needs review; existing receipts preserved")
                return 1
            continue
        try:
            response = httpx.get(base_url.removesuffix("/v1") + "/health", timeout=10)
            response.raise_for_status()
            if response.json().get("status") != "ok":
                raise RuntimeError("Endpoint is not healthy")
        except Exception as exc:
            summarize(directory, plan, "blocked", f"Endpoint unavailable: {exc}")
            return 1
        expected = plan["trials"][start:start + batch_size]
        batch.mkdir(exist_ok=True)
        if list(batch.glob("*.eval")):
            summarize(directory, plan, "blocked", f"Batch {start} has interrupted logs; review before retrying")
            return 1
        command = [str(CYCLE), "--command", sys.executable, str(ROOT / "evals/run.py"), "--tasks", "ds_terminal_bench", "--terminal-path", str(directory / "tasks"), "--base-url", base_url, "--max-connections", str(plan["concurrency"]), "--reasoning-effort", "high", "--timeout", "180", "--log-dir", str(batch)]
        if plan.get("image_manifest"):
            command += ["--terminal-images", plan["image_manifest"]]
        for trial in expected:
            command += ["--terminal-task", trial["directory_name"]]
        print(f"Starting trials {start + 1}–{start + len(expected)}", flush=True)
        with (batch / "run.log").open("w") as output:
            process = subprocess.run(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
        try:
            result = collect_batch(batch, expected, process.returncode)
        except Exception as exc:
            summarize(directory, plan, "blocked", f"Could not read batch {start}: {exc}")
            return 1
        save(batch / "result.json", result)
        if process.returncode or (any(t["error"] for t in result["trials"]) and not plan.get("continue_task_errors")):
            summarize(directory, plan, "blocked", f"Batch {start} has errors or timed out; no failures counted as model quality")
            return 1
        if not any(t["reward"] is not None and not t["error"] for t in result["trials"]):
            summarize(directory, plan, "blocked", f"Batch {start} produced no scored samples; review infrastructure before continuing")
            return 1
        summarize(directory, plan, "running")
    summarize(directory, plan, "completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
