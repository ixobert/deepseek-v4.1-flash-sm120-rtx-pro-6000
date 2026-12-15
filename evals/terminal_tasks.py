"""Terminal-Bench tasks for the shared LightEval / Inspect runner.

Uses inspect-harbor's Docker loader and verifier, not the Harbor CLI or Terminus-2.
Tests are copied into the sandbox by the scorer only after the agent finishes.
"""

from __future__ import annotations

from fnmatch import fnmatch
from pathlib import Path
from typing import Any

from inspect_ai import Task, task

# Pin the official 89-task v2 dataset, never a moving `latest` reference.
TERMINAL_BENCH_REF = "sha256:c6fc2e2382c1dbae99b2d5ecd2f4f4a60c3c01e0d84642d69b4afd92e99d078b"


@task
def ds_terminal_bench(
    path: str | None = None,
    task_names: list[str] | None = None,
    ref: str = TERMINAL_BENCH_REF,
    time_limit: int = 180,
    verifier_timeout: int = 45,
    image_manifest: str | None = None,
) -> Task:
    """Run unchanged Harbor tasks with a deadline-aware Inspect ReAct scaffold.

    Defaults to one polyglot-c-py smoke task. `path` accepts an existing local
    Harbor task or dataset directory, so the old runner's cache can be reused.
    The external 300s cycle cap remains mandatory, including Docker startup.
    """
    if time_limit <= 0 or verifier_timeout <= 0:
        raise ValueError("Terminal-Bench time limits must be positive")
    if not ref.startswith("sha256:") or len(ref) != 71:
        raise ValueError("Terminal-Bench ref must be a pinned sha256:<64 hex digits> digest")
    try:
        int(ref[7:], 16)
    except ValueError as exc:
        raise ValueError("Terminal-Bench ref must contain a hexadecimal digest") from exc

    try:
        from inspect_harbor import harbor
    except ImportError as exc:
        raise RuntimeError("Terminal-Bench needs the optional adapter: uv sync --project evals --extra terminal") from exc

    kwargs: dict[str, Any] = {"dataset_task_names": task_names or ["polyglot-c-py"]}
    if path is not None:
        local_path = Path(path).expanduser().resolve()
        if not local_path.is_dir():
            raise ValueError(f"Terminal-Bench path is not a directory: {local_path}")
        kwargs["path"] = str(local_path)
        # A single task is already selected by its path.
        if (local_path / "task.toml").is_file():
            kwargs.pop("dataset_task_names")
    else:
        # Hub releases can expose org-qualified slugs; accept short task names too.
        names = kwargs["dataset_task_names"]
        kwargs["dataset_task_names"] = names + [f"*/{name}" for name in names if "/" not in name]
        kwargs.update(package_name="terminal-bench/terminal-bench-2", package_ref=ref)

    result = harbor(**kwargs)
    if not result.dataset:
        raise ValueError("No Terminal-Bench tasks selected")
    for sample in result.dataset:
        if path is not None and (local_path / "task.toml").is_file() and task_names:
            if not any(fnmatch(str(sample.id), pattern) or fnmatch(str(sample.id).rsplit("/", 1)[-1], pattern) for pattern in task_names):
                raise ValueError("--terminal-task does not match the supplied single task path")
        # Do not let benchmark sandboxes reserve either GPU on this live host.
        env = sample.metadata["harbor_config"]["environment"]
        if env.get("gpus"):
            raise ValueError(f"GPU sandbox task is not permitted on this inference host: {sample.id}")
        compose = sample.sandbox.config
        for service in compose.services.values():
            config = service.model_dump(exclude_none=True)
            reservations = config.get("deploy", {}).get("resources", {}).get("reservations", {})
            if config.get("devices") or config.get("gpus") or reservations.get("devices"):
                raise ValueError(f"Sandbox device access is not permitted: {sample.id}")
        # Preserve smaller task-defined verifier limits, never silently increase them.
        sample.metadata["verifier_timeout_sec"] = min(
            sample.metadata["verifier_timeout_sec"], verifier_timeout
        )

    if image_manifest is not None:
        from terminal_images import apply_images
        apply_images(result.dataset, image_manifest)

    from terminal_agent import AGENT_VERSION, agent_setup, deadline_react

    metadata = {
        "agent_setup": agent_setup(time_limit),
        "image_manifest": str(Path(image_manifest).resolve()) if image_manifest else None,
        "benchmark": "terminal-bench@2.0" if path is None else "local-harbor-tasks",
        "dataset_ref": ref if path is None else None,
        "local_path": str(local_path) if path is not None else None,
        "agent": f"{AGENT_VERSION} (not terminus-2)",
        "scope": "selected-task capped evaluation; not a full-suite or Terminus-2 score",
        "agent_time_limit_seconds": time_limit,
        "verifier_timeout_seconds": verifier_timeout,
    }
    return Task(
        name="ds_terminal_bench", dataset=result.dataset,
        solver=deadline_react(time_limit), scorer=result.scorer,
        time_limit=time_limit, metadata=metadata,
    )
