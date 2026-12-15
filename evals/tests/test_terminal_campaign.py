"""Campaign bookkeeping tests; no network, model, or Docker."""

import argparse
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import terminal_campaign as campaign


class CampaignTests(unittest.TestCase):
    def test_200_trials_have_two_complete_passes_and_22_extra(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            samples = [SimpleNamespace(id=f"terminal-bench/task-{i:02d}", metadata={"task_dir": root}) for i in range(89)]
            args = argparse.Namespace(terminal_path=None, trials=200, concurrency=6, base_url=None)
            with patch("terminal_tasks.ds_terminal_bench", return_value=SimpleNamespace(dataset=samples)):
                campaign.prepare(args, directory)
            plan = json.loads((directory / "plan.json").read_text())
            self.assertEqual(plan["unique_tasks"], 89)
            self.assertEqual(len(plan["trials"]), 200)
            counts = Counter(t["task_id"] for t in plan["trials"])
            self.assertEqual(Counter(counts.values()), {2: 67, 3: 22})
            self.assertEqual(plan["concurrency"], 6)
            for start in range(0, 200, 6):
                names = [t["task_id"] for t in plan["trials"][start:start + 6]]
                self.assertEqual(len(names), len(set(names)))
            self.assertEqual(len(list((directory / "tasks").iterdir())), 89)

    def test_ready_image_subset_schedules_200_over_83_tasks(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root) / "campaign"
            directory.mkdir()
            samples = [SimpleNamespace(id=f"terminal-bench/task-{i:02d}", metadata={"task_dir": root}) for i in range(89)]
            manifest = Path(root) / "images.json"
            campaign.save(manifest, {"tasks": {sample.id: {"status": "ready" if i < 83 else "failed"} for i, sample in enumerate(samples)}})
            args = argparse.Namespace(terminal_path=None, trials=200, concurrency=4, base_url=None,
                                      terminal_images=str(manifest), ready_images_only=True, continue_task_errors=True)
            with patch("terminal_tasks.ds_terminal_bench", return_value=SimpleNamespace(dataset=samples)), \
                 patch("terminal_images.apply_images") as apply:
                campaign.prepare(args, directory)
            plan = json.loads((directory / "plan.json").read_text())
            self.assertEqual(plan["unique_tasks"], 83)
            self.assertEqual(plan["concurrency"], 4)
            for start in range(0, 200, 4):
                self.assertEqual(len({t["task_id"] for t in plan["trials"][start:start + 4]}), 4)
            self.assertEqual(len(plan["excluded_tasks"]), 6)
            self.assertEqual(len(plan["trials"]), 200)
            counts = Counter(t["task_id"] for t in plan["trials"])
            self.assertEqual(Counter(counts.values()), {2: 49, 3: 34})
            self.assertTrue(plan["continue_task_errors"])
            self.assertIn("subset", plan["scope"])
            self.assertEqual(len(apply.call_args.args[0]), 83)
            self.assertEqual(plan["image_manifest"], str(directory / "images.json"))

    def test_subset_requires_manifest(self):
        with tempfile.TemporaryDirectory() as root:
            args = argparse.Namespace(terminal_path=None, ready_images_only=True)
            with self.assertRaisesRegex(ValueError, "requires --terminal-images"):
                campaign.prepare(args, Path(root))

    def test_scaffold_change_cannot_silently_resume_old_results(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            campaign.save(directory / "plan.json", {"scope": "fixture", "requested_trials": 200, "concurrency": 6})
            with patch.object(sys, "argv", ["terminal_campaign.py", "--run-dir", root]), patch("terminal_campaign.subprocess.run") as run:
                self.assertEqual(campaign.main(), 1)
            run.assert_not_called()
            summary = json.loads((directory / "summary.json").read_text())
            self.assertIn("Agent setup differs", summary["blocker"])
            self.assertEqual(summary["recorded_trials"], 0)

    def test_pause_request_stops_before_network_or_next_batch(self):
        from terminal_agent import agent_setup
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            campaign.save(directory / "plan.json", {"scope": "fixture", "requested_trials": 200,
                "concurrency": 4, "unique_tasks": 83, "base_url": "http://unused/v1", "agent_setup": agent_setup(180)})
            (directory / "pause.request").write_text("pause for review\n")
            with patch.object(sys, "argv", ["terminal_campaign.py", "--run-dir", root]), patch("terminal_campaign.httpx.get") as get:
                self.assertEqual(campaign.main(), 0)
            get.assert_not_called()
            self.assertEqual(json.loads((directory / "summary.json").read_text())["status"], "paused")

    def test_missing_samples_are_not_scored(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            batch = directory / "batch-0000"
            batch.mkdir()
            result = campaign.collect_batch(batch, [{"task_id": "missing", "trial": 0}], 124)
            self.assertIsNone(result["trials"][0]["reward"])
            campaign.save(batch / "result.json", result)
            campaign.summarize(directory, {"requested_trials": 200, "scope": "fixture", "concurrency": 6}, "blocked")
            summary = json.loads((directory / "summary.json").read_text())
            self.assertEqual(summary["scored_trials"], 0)
            self.assertEqual(summary["not_attempted"], 199)
            self.assertEqual(summary["unscored_or_errored_trials"], 1)
            self.assertIsNone(summary["accuracy_on_scored_trials"])


if __name__ == "__main__":
    unittest.main()
