"""Offline adapter/runner tests; no model or Docker required."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from terminal_tasks import TERMINAL_BENCH_REF, ds_terminal_bench


class TerminalTaskTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "fixture"
        (self.path / "environment").mkdir(parents=True)
        (self.path / "tests").mkdir()
        (self.path / "solution").mkdir()
        (self.path / "instruction.md").write_text("Write OK to /tmp/terminal-answer.\n")
        (self.path / "task.toml").write_text(
            'version = "1.0"\n[environment]\ndocker_image = "busybox:1.37.0"\n'
            '[verifier]\ntimeout_sec = 20\n'
        )
        (self.path / "tests/test.sh").write_text("#!/bin/sh\necho verifier-secret\n")
        (self.path / "solution/solve.sh").write_text("#!/bin/sh\necho oracle-secret\n")

    def test_rejects_invalid_limits_and_unpinned_ref(self):
        for kwargs in ({"time_limit": 0}, {"verifier_timeout": -1}, {"ref": "latest"}, {"ref": "sha256:" + "z" * 64}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ds_terminal_bench(**kwargs)

    def test_missing_extra_has_actionable_error(self):
        with patch.dict(sys.modules, {"inspect_harbor": None}), self.assertRaisesRegex(RuntimeError, "--extra terminal"):
            ds_terminal_bench()

    @unittest.skipUnless(importlib.util.find_spec("inspect_harbor"), "optional terminal extra not installed")
    def test_local_task_keeps_tests_and_solution_out_of_input(self):
        task = ds_terminal_bench(path=str(self.path))
        sample = task.dataset[0]
        self.assertEqual(task.name, "ds_terminal_bench")
        self.assertEqual(task.time_limit, 180)
        self.assertEqual(sample.input, "Write OK to /tmp/terminal-answer.\n")
        self.assertFalse(sample.files)
        self.assertEqual(sample.sandbox.type, "docker")
        self.assertEqual(sample.metadata["verifier_timeout_sec"], 20)
        self.assertEqual(task.metadata["agent"], "inspect-react-deadline-v1 (not terminus-2)")
        self.assertEqual(task.metadata["agent_setup"]["finalization_reserve_seconds"], 60)
        self.assertIsNone(task.metadata["dataset_ref"])

    @unittest.skipUnless(importlib.util.find_spec("inspect_harbor"), "optional terminal extra not installed")
    def test_local_dataset_filters_and_caps_verifier(self):
        task = ds_terminal_bench(path=str(self.path.parent), task_names=["fix*"], verifier_timeout=7)
        self.assertEqual(len(task.dataset), 1)
        self.assertEqual(task.dataset[0].metadata["verifier_timeout_sec"], 7)

    def test_default_source_is_pinned_and_smoke_only(self):
        sample = SimpleNamespace(
            id="polyglot-c-py", metadata={"harbor_config": {"environment": {}}, "verifier_timeout_sec": 100},
            sandbox=SimpleNamespace(config=SimpleNamespace(services={})),
        )
        result = SimpleNamespace(dataset=[sample], solver=None, scorer=None)
        with patch("terminal_tasks.Task", side_effect=lambda **kwargs: SimpleNamespace(**kwargs)), \
             patch("inspect_harbor.harbor", return_value=result) as loader:
            task = ds_terminal_bench()
        loader.assert_called_once_with(
            dataset_task_names=["polyglot-c-py", "*/polyglot-c-py"], package_name="terminal-bench/terminal-bench-2",
            package_ref=TERMINAL_BENCH_REF,
        )
        self.assertEqual(task.metadata["dataset_ref"], TERMINAL_BENCH_REF)
        self.assertEqual(sample.metadata["verifier_timeout_sec"], 45)

    def test_no_gpu_sandbox_requests(self):
        sample = SimpleNamespace(id="gpu-task", metadata={"harbor_config": {"environment": {"gpus": 1}}})
        with patch("inspect_harbor.harbor", return_value=SimpleNamespace(dataset=[sample])), self.assertRaisesRegex(ValueError, "GPU sandbox"):
            ds_terminal_bench()

    @unittest.skipUnless(importlib.util.find_spec("inspect_harbor"), "optional terminal extra not installed")
    def test_single_task_name_must_match(self):
        with self.assertRaisesRegex(ValueError, "does not match"):
            ds_terminal_bench(path=str(self.path), task_names=["other"])
        task = ds_terminal_bench(path=str(self.path), task_names=["fix*"])
        self.assertEqual(len(task.dataset), 1)

    def test_runner_resolves_terminal_task(self):
        from run import resolve_tasks
        with patch("terminal_tasks.ds_terminal_bench", return_value="terminal-task") as make:
            self.assertEqual(resolve_tasks("ds_terminal_bench", 200, terminal_kwargs={"time_limit": 10}), ["terminal-task"])
        make.assert_called_once_with(time_limit=10)

    def test_openai_responses_provider_initializes_without_network(self):
        from inspect_ai.model import get_model
        model = get_model("openai/current", base_url="http://127.0.0.1:1/v1", api_key="fixture", responses_api=True)
        self.assertTrue(model.api.responses_api)
        self.assertIsNone(model.api.max_tokens())

    def test_cache_requests_omit_token_caps_by_default(self):
        from cache_eval import Server
        response = SimpleNamespace(status_code=200, json=lambda: {"output_text": "OK", "usage": {}})
        server = Server("http://unused/v1", "current", 10)
        with patch("cache_eval.httpx.post", return_value=response) as post:
            server.generate("Reply OK", stream=False)
            self.assertNotIn("max_output_tokens", post.call_args.kwargs["json"])
            server.generate("Reply OK", stream=False, max_output_tokens=123)
            self.assertEqual(post.call_args.kwargs["json"]["max_output_tokens"], 123)

    def test_summary_handles_empty_output_and_numeric_reward(self):
        from inspect_ai.model import ModelOutput
        from inspect_ai.scorer import Score
        import run

        # Connection failures have a ModelOutput with no choices; accessing its
        # stop_reason property raises IndexError (the earlier MMLU summary bug).
        log = SimpleNamespace(
            status="success", location=None, eval=SimpleNamespace(task="fixture", metadata={"agent": "fixture"}),
            results=None, samples=[
                SimpleNamespace(error=None, output=ModelOutput(), scores={"reward": Score(value=1.0)}, metadata={}),
                SimpleNamespace(error=None, output=ModelOutput(), scores=None, metadata={}),
            ],
        )
        log_dir = Path(self.tmp.name) / "logs"
        with patch.object(sys, "argv", ["run.py", "--base-url", "http://unused/v1", "--log-dir", str(log_dir)]), \
             patch.object(run, "resolve_tasks", return_value=[]), \
             patch.object(run, "inspect_eval_set", return_value=(True, [log])) as evaluate:
            self.assertEqual(run.main(), 0)
            self.assertEqual(evaluate.call_args.kwargs["max_connections"], 4)
            self.assertNotIn("max_tokens", evaluate.call_args.kwargs)
        with patch.object(sys, "argv", ["run.py", "--base-url", "http://unused/v1", "--log-dir", str(log_dir), "--max-tokens", "123"]), \
             patch.object(run, "resolve_tasks", return_value=[]), \
             patch.object(run, "inspect_eval_set", return_value=(True, [log])) as evaluate:
            self.assertEqual(run.main(), 0)
            self.assertEqual(evaluate.call_args.kwargs["max_tokens"], 123)
        result = json.loads((log_dir / "summary.json").read_text())["results"][0]
        self.assertEqual(result["correct"], 1)
        self.assertEqual(result["samples"], 2)
        self.assertEqual(result["truncated"], 0)


if __name__ == "__main__":
    unittest.main()
