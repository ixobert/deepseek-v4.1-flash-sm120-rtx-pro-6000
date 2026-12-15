"""Native rebuild/image-binding tests; Docker calls are mocked."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import terminal_images as images


class ImageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.task = self.root / "task"
        self.env = self.task / "environment"
        self.env.mkdir(parents=True)
        (self.env / "Dockerfile").write_text("FROM debian:bookworm-slim\n")
        (self.task / "task.toml").write_text('version = "1.0"\n')
        self.service = SimpleNamespace(image="upstream/amd64", build="old-build", platform=None, pull_policy=None)
        self.sample = SimpleNamespace(
            id="terminal-bench/fixture", metadata={"task_dir": str(self.task)},
            sandbox=SimpleNamespace(config=SimpleNamespace(services={"default": self.service})),
        )
        self.entry = {
            "status": "ready", "source": str(self.task), "platform": "linux/arm64",
            "environment_sha256": images.environment_hash(self.env),
            "config_sha256": images.config_hash(self.task), "image_id": "sha256:fixture",
        }
        self.manifest = self.root / "images.json"

    def save_manifest(self, entry=None):
        images.save(self.manifest, {"platform": "linux/arm64", "tasks": {self.sample.id: entry or self.entry}})

    def test_uses_immutable_native_image_without_mutating_task(self):
        original = (self.task / "task.toml").read_bytes()
        self.save_manifest()
        images.apply_images([self.sample], str(self.manifest))
        self.assertEqual(self.service.image, "sha256:fixture")
        self.assertIsNone(self.service.build)
        self.assertEqual(self.service.platform, "linux/arm64")
        self.assertEqual(self.service.pull_policy, "never")
        self.assertEqual((self.task / "task.toml").read_bytes(), original)

    def test_manifest_binds_real_inspect_compose_model(self):
        from terminal_tasks import ds_terminal_bench
        for name in ("tests", "solution"):
            (self.task / name).mkdir()
        (self.task / "instruction.md").write_text("Fixture instruction only")
        (self.task / "tests/test.sh").write_text("#!/bin/sh\nexit 0\n")
        (self.task / "solution/solve.sh").write_text("#!/bin/sh\nexit 0\n")
        # Legacy local task IDs are their directory names, unlike hub slugs.
        images.save(self.manifest, {"platform": "linux/arm64", "tasks": {"task": self.entry}})
        task = ds_terminal_bench(path=str(self.task), image_manifest=str(self.manifest))
        service = next(iter(task.dataset[0].sandbox.config.services.values()))
        self.assertEqual(service.image, "sha256:fixture")
        self.assertEqual(service.platform, "linux/arm64")
        self.assertEqual(service.pull_policy, "never")
        self.assertIsNone(service.build)
        self.assertEqual(task.dataset[0].input, "Fixture instruction only")

    def test_source_changes_fail_closed(self):
        self.save_manifest()
        (self.env / "Dockerfile").write_text("FROM something-else\n")
        with self.assertRaisesRegex(ValueError, "does not match"):
            images.apply_images([self.sample], str(self.manifest))
        self.assertEqual(self.service.image, "upstream/amd64")

    def test_failed_images_never_fall_back_to_upstream(self):
        self.save_manifest(dict(self.entry, status="failed"))
        with self.assertRaisesRegex(ValueError, "No validated ARM64"):
            images.apply_images([self.sample], str(self.manifest))

    def test_wrong_platform_manifest_is_rejected(self):
        images.save(self.manifest, {"platform": "linux/amd64", "tasks": {}})
        with self.assertRaisesRegex(ValueError, "linux/arm64"):
            images.apply_images([self.sample], str(self.manifest))

    def test_build_uses_only_original_environment_and_validates_native_shell(self):
        receipt = self.root / "build.json"
        info = {"Id": "sha256:fixture", "Os": "linux", "Architecture": "arm64"}
        with patch.object(images.subprocess, "run") as run, patch.object(images, "inspect_image", return_value=info):
            images.build_task(self.task, receipt)
        build = run.call_args_list[0].args[0]
        self.assertEqual(build[:4], ["docker", "build", "--platform", "linux/arm64"])
        self.assertEqual(build[-1], str(self.env))
        self.assertNotIn(str(self.task), build)
        validate = run.call_args_list[1].args[0]
        self.assertIn("--network", validate)
        self.assertIn("none", validate)
        self.assertNotIn("--gpus", validate)
        self.assertEqual(json.loads(receipt.read_text())["status"], "ready")

    def test_wrong_architecture_build_has_no_success_receipt(self):
        receipt = self.root / "build.json"
        info = {"Id": "sha256:fixture", "Os": "linux", "Architecture": "amd64"}
        with patch.object(images.subprocess, "run"), patch.object(images, "inspect_image", return_value=info):
            with self.assertRaisesRegex(ValueError, "native ARM64"):
                images.build_task(self.task, receipt)
        self.assertFalse(receipt.exists())

    def test_external_context_symlink_is_rejected(self):
        outside = self.root / "secret"
        outside.write_text("must not be sent to Docker")
        (self.env / "escape").symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "escapes build context"):
            images.environment_hash(self.env)


if __name__ == "__main__":
    unittest.main()
