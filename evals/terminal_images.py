#!/usr/bin/env python3
"""Rebuild original Terminal-Bench environments for this ARM64 host.

No task, verifier, solution, or Dockerfile is edited. Each build/validation runs
in a separate mandatory 300s cycle. Failed tasks remain explicit in the manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLATFORM = "linux/arm64"


def environment_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for file in sorted(path.rglob("*")):
        if file.is_file():
            if not file.resolve().is_relative_to(path.resolve()):
                raise ValueError(f"Environment file escapes build context: {file}")
            digest.update(str(file.relative_to(path)).encode() + b"\0")
            digest.update(str(file.stat().st_mode & 0o777).encode() + b"\0")
            digest.update(file.read_bytes())
    return digest.hexdigest()


def config_hash(task_dir: Path) -> str:
    return hashlib.sha256((task_dir / "task.toml").read_bytes()).hexdigest()


def save(path: Path, value: dict) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def inspect_image(image: str) -> dict:
    return json.loads(subprocess.check_output(["docker", "image", "inspect", image], text=True))[0]


def build_task(task_dir: Path, receipt: Path) -> None:
    environment = task_dir / "environment"
    if not (environment / "Dockerfile").is_file():
        raise ValueError(f"No original Dockerfile: {environment}")
    if (environment / "docker-compose.yaml").exists():
        raise ValueError("Multi-service tasks need an explicit per-service build plan")
    fingerprint = environment_hash(environment)
    config = config_hash(task_dir)
    image = f"ds-terminal-arm64:{fingerprint}"
    subprocess.run([
        "docker", "build", "--platform", PLATFORM, "--progress", "plain",
        "--label", f"ds.terminal.environment_sha256={fingerprint}",
        "--tag", image, str(environment),
    ], check=True, stdin=subprocess.DEVNULL)
    info = inspect_image(image)
    if (info["Os"], info["Architecture"]) != ("linux", "arm64"):
        raise ValueError(f"Build did not produce a native ARM64 image: {image}")
    # Validate the actual shell/coreutils used by Inspect, not just image metadata.
    # No GPU, model call, credentials, or network is supplied to the sandbox.
    subprocess.run([
        "docker", "run", "--rm", "--network", "none", "--platform", PLATFORM,
        "--entrypoint", "/bin/sh", info["Id"], "-c",
        'test "$(uname -m)" = aarch64 && test -x /usr/bin/timeout '
        '&& test ! -e /tests/test.sh && test ! -e /solution/solve.sh',
    ], check=True, stdin=subprocess.DEVNULL)
    if environment_hash(environment) != fingerprint or config_hash(task_dir) != config:
        raise ValueError("Source environment/config changed during build")
    save(receipt, {
        "status": "ready", "platform": PLATFORM, "source": str(task_dir),
        "environment_sha256": fingerprint, "config_sha256": config,
        "image": image, "image_id": info["Id"],
        "validation": "native shell, timeout executable, no injected verifier/solution",
    })


def apply_images(samples, manifest_path: str) -> None:
    """Use validated local image IDs without mutating cached task files."""
    manifest = json.loads(Path(manifest_path).read_text())
    if manifest.get("platform") != PLATFORM:
        raise ValueError("Terminal image manifest must target linux/arm64")
    for sample in samples:
        entry = manifest["tasks"].get(str(sample.id))
        if not entry or entry.get("status") != "ready":
            raise ValueError(f"No validated ARM64 image for task {sample.id}")
        task_dir = Path(sample.metadata["task_dir"]).resolve()
        if Path(entry["source"]).resolve() != task_dir or config_hash(task_dir) != entry["config_sha256"] or environment_hash(task_dir / "environment") != entry["environment_sha256"]:
            raise ValueError(f"ARM64 image manifest does not match source task {sample.id}")
        services = sample.sandbox.config.services
        if len(services) != 1:
            raise ValueError(f"ARM64 manifest only covers single-service tasks: {sample.id}")
        service = next(iter(services.values()))
        # Immutable local image ID; never overwrite or retag the upstream AMD64 image.
        service.image = entry["image_id"]
        service.build = None
        service.platform = PLATFORM
        service.pull_policy = "never"
        sample.metadata["native_image"] = entry


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", help="Existing frozen campaign plan.json")
    parser.add_argument("--output", help="Persistent rebuild/manifest directory (reusable to resume)")
    parser.add_argument("--task", action="append", help="Optional exact task ID; repeatable")
    parser.add_argument("--build-task", help=argparse.SUPPRESS)
    parser.add_argument("--receipt", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.build_task:
        build_task(Path(args.build_task).resolve(), Path(args.receipt))
        return 0
    if not args.plan:
        parser.error("--plan is required")
    directory = Path(args.output) if args.output else ROOT / "evals/logs" / datetime.now(timezone.utc).strftime("terminal-arm64-%Y%m%d-%H%M%S")
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    plan = json.loads(Path(args.plan).read_text())
    manifest_path = directory / "images.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {
        "platform": PLATFORM, "dataset_ref": plan["dataset_ref"], "plan": str(Path(args.plan).resolve()), "tasks": {},
    }
    print(f"ARM64 rebuild artifacts: {directory}", flush=True)
    for task in plan["tasks"]:
        task_id = str(task["task_id"])
        if args.task and task_id not in args.task:
            continue
        prior = manifest["tasks"].get(task_id)
        if prior and prior.get("status") == "ready":
            try:
                info = inspect_image(prior["image_id"])
                if info["Architecture"] == "arm64" and environment_hash(Path(task["source"]) / "environment") == prior["environment_sha256"] and config_hash(Path(task["source"])) == prior["config_sha256"]:
                    print(f"Already ready: {task_id}", flush=True)
                    continue
            except (subprocess.CalledProcessError, KeyError):
                pass
        task_output = directory / task_id.replace("/", "__")
        task_output.mkdir(exist_ok=True)
        # Keep every attempt; never overwrite a previous failed build's receipt.
        attempt = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        receipt = task_output / f"{attempt}.json"
        log = task_output / f"{attempt}.log"
        command = [str(ROOT / "scripts/run_test_cycle.sh"), "--command", sys.executable, __file__, "--build-task", task["source"], "--receipt", str(receipt)]
        print(f"Building: {task_id} (log: {log})", flush=True)
        with log.open("w") as output:
            proc = subprocess.run(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
        if proc.returncode == 0 and receipt.is_file():
            entry = json.loads(receipt.read_text())
        else:
            entry = {"status": "failed", "exit_code": proc.returncode, "source": task["source"], "error": "Build/validation failed or exceeded bounded cycle"}
        entry["log"] = str(log)
        manifest["tasks"][task_id] = entry
        manifest["ready"] = sum(t["status"] == "ready" for t in manifest["tasks"].values())
        manifest["failed"] = sum(t["status"] == "failed" for t in manifest["tasks"].values())
        save(manifest_path, manifest)
        print(f"{entry['status']}: {task_id}; ready={manifest['ready']} failed={manifest['failed']}", flush=True)
    print(f"Rebuild pass finished. Manifest: {manifest_path}", flush=True)
    return 1 if manifest.get("failed", 0) else 0


if __name__ == "__main__":
    raise SystemExit(main())
