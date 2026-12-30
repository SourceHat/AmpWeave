"""CPU-only release staging and failure-path checks."""

import importlib.util
import json
from pathlib import Path
import tarfile
import tempfile
import tomllib
import unittest
from unittest.mock import patch

from release_sbom import staged_pins


spec = importlib.util.spec_from_file_location("stage_release", Path(__file__).with_name("stage-release.py"))
stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage)


class StageReleaseTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.binary = self.root / "ampweave"
        self.binary.write_bytes(b"candidate")
        self.digest = stage.binary_digest(self.binary)

    def info(self, **extra):
        doctor = {"native_build": True, "cuda_toolkit": "13.1", "devices": None, **extra}
        with patch.object(stage.subprocess, "check_output",
                          side_effect=["ampweave 1.2.3\n", json.dumps(doctor)]):
            return stage.native_build_info(self.binary, "1.2.3", self.digest)

    def test_rejects_other_binary_before_executing_it(self):
        self.binary.write_bytes(b"different")
        with patch.object(stage.subprocess, "check_output") as run:
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                stage.native_build_info(self.binary, "1.2.3", self.digest)
            run.assert_not_called()

    def test_rejects_old_versions_cpu_builds_and_device_metadata(self):
        with patch.object(stage.subprocess, "check_output", return_value="ampweave 1.2.2"):
            with self.assertRaisesRegex(ValueError, "release version"):
                stage.native_build_info(self.binary, "1.2.3", self.digest)
        for data in ({"native_build": False}, {"devices": [{"id": 123}]}, {"cuda_toolkit": "12.0"}):
            with self.subTest(data=data), self.assertRaises(ValueError):
                self.info(**data)

    def test_engine_drift_does_not_publish_a_partial_archive(self):
        files = {"bin/ampweave": self.binary, "notices/engine-build.json": self.info()}
        out = self.root / "release.tar.gz"
        self.binary.write_bytes(b"changed after qualification")
        with self.assertRaisesRegex(ValueError, "changed"):
            stage.write_archive(out, files)
        self.assertFalse(out.exists())

    def test_repack_is_repeatable_and_checksums_cover_the_engine(self):
        files = {"bin/ampweave": self.binary, "notices/engine-build.json": self.info()}
        first, second = self.root / "first.tar.gz", self.root / "second.tar.gz"
        stage.write_archive(first, files)
        stage.write_archive(second, dict(reversed(list(files.items()))))
        self.assertEqual(first.read_bytes(), second.read_bytes())
        with tarfile.open(first) as archive:
            info = json.load(archive.extractfile("ampweave/notices/engine-build.json"))
            self.assertEqual(info["executable_sha256"], self.digest)
            self.assertEqual(info["version"], "1.2.3")
            sums = archive.extractfile("ampweave/SHA256SUMS").read().decode()
            self.assertIn(f"{self.digest}  bin/ampweave\n", sums)
        with self.assertRaises(FileExistsError):
            stage.write_archive(first, files)

    def test_incomplete_native_notices_and_duplicate_pins(self):
        notices = self.root / "licenses"
        notices.mkdir()
        (notices / "vllm.LICENSE").write_bytes(b"notice")
        with self.assertRaisesRegex(ValueError, "native notices"):
            stage.native_notices(self.root)
        (self.root / "revisions.txt").write_text("foo a\nfoo b\n")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            staged_pins(self.root)

    def test_container_example_uses_matching_non_root_release(self):
        root = Path(__file__).resolve().parents[1]
        version = tomllib.loads((root / "Cargo.toml").read_text())["workspace"]["package"]["version"]
        recipe = (root / "Containerfile").read_text()
        self.assertRegex(recipe, r"^FROM \S+@sha256:[0-9a-f]{64}\n")
        self.assertIn(f'org.opencontainers.image.version="{version}"', recipe)
        self.assertIn('USER 65534:65534', recipe)
        self.assertIn('ENTRYPOINT ["/usr/local/bin/ampweave"]', recipe)
        self.assertIn("doctor --build-only", recipe)
        example = (root / "docs/serving.md").read_text().split("## Containers", 1)[1]
        self.assertIn(f"ampweave:{version} serve-qwen4", example)
