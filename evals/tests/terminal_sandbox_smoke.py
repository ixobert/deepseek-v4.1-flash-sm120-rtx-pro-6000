"""Docker-only wiring test: pass/fail verifier rewards with no model/GPU use.

Run through scripts/run_test_cycle.sh. This is a synthetic fixture, NOT a
Terminal-Bench score. Tests and solution stay off the agent filesystem until
scoring. Requires the terminal extra and Docker (pulls debian:bookworm-slim if absent).
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inspect_ai import eval
from inspect_ai.solver import solver
from inspect_ai.util import sandbox

from terminal_tasks import ds_terminal_bench


@solver
def fixture_agent():
    async def solve(state, generate):
        # Verify the scorer does not leak tests/solution to the agent phase.
        check = await sandbox().exec(["sh", "-c", "test ! -e /tests/test.sh && test ! -e /solution/solve.sh"])
        if check.returncode:
            raise AssertionError("Verifier or solution leaked into agent sandbox")
        if state.sample_id == "pass-fixture":
            await sandbox().exec(["sh", "-c", "echo OK > /tmp/terminal-answer"])
        return state
    return solve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-manifest", help="Validate against the first rebuilt native image instead of Debian")
    args = parser.parse_args()
    image = "debian:bookworm-slim"
    if args.image_manifest:
        manifest = json.loads(Path(args.image_manifest).read_text())
        assert manifest["platform"] == "linux/arm64"
        image = next(entry["image_id"] for entry in manifest["tasks"].values() if entry["status"] == "ready")
    with tempfile.TemporaryDirectory(prefix="ds-terminal-fixture-") as root:
        for name in ("pass-fixture", "fail-fixture"):
            path = Path(root) / name
            for subdir in ("environment", "tests", "solution"):
                (path / subdir).mkdir(parents=True)
            (path / "instruction.md").write_text("Write OK to /tmp/terminal-answer.\n")
            (path / "task.toml").write_text(
                f'version = "1.0"\n[environment]\ndocker_image = "{image}"\n'
                'cpus = 1\nmemory_mb = 128\n[verifier]\ntimeout_sec = 10\n'
            )
            (path / "solution/solve.sh").write_text("#!/bin/sh\necho OK > /tmp/terminal-answer\n")
            (path / "tests/test.sh").write_text(
                '#!/bin/sh\nmkdir -p /logs/verifier\n'
                'if [ "$(cat /tmp/terminal-answer 2>/dev/null)" = OK ]; then\n'
                '  echo 1 > /logs/verifier/reward.txt\n'
                'else\n  echo 0 > /logs/verifier/reward.txt\nfi\n'
            )
        task = ds_terminal_bench(path=root, task_names=["*-fixture"])
        logs = eval(
            task, model="mockllm/model", solver=fixture_agent(),
            log_dir="evals/logs/terminal-sandbox-fixture", display="plain",
            max_sandboxes=1, max_retries=0,
        )
        log = logs[0]
        if log.status != "success" or any(sample.error for sample in log.samples):
            raise AssertionError(f"Sandbox fixture failed: {log.error or log.status}")
        rewards = {sample.id: next(iter(sample.scores.values())).value for sample in log.samples}
        assert rewards == {"pass-fixture": 1.0, "fail-fixture": 0.0}, rewards
        print(json.dumps({"synthetic_fixture": True, "image": image, "rewards": rewards, "log": log.location}))


if __name__ == "__main__":
    main()
