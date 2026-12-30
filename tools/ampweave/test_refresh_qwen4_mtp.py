import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import refresh_qwen4_mtp as mtp


def shard(payload):
    header = json.dumps({
        name: {"dtype": "U8", "shape": [1], "data_offsets": [i, i + 1]}
        for i, name in enumerate(["model.weight", "mtp.weight"])
    }).encode()
    return len(header).to_bytes(8, "little") + header + payload


class RefreshTests(unittest.TestCase):
    def test_published_pack_preserves_target_and_requires_exact_output(self):
        with tempfile.TemporaryDirectory() as work:
            base, old, new, dest = (Path(work) / name for name in ("base", "old", "new", "out"))
            for root, name, payload in ((base, "pack", b"Q1"), (old, "up", b"F1"), (new, "up", b"F2")):
                root.mkdir()
                (root / name).write_bytes(shard(payload))
                (root / mtp.INDEX).write_text(json.dumps({"weight_map": {"mtp.weight": name}}))
            manifest = {
                "target_source_revision": "original",
                "changed_weight_shards": {
                    "up": {"bytes": (new / "up").stat().st_size, "sha256": mtp.sha(new / "up")},
                },
                "base_pack": {
                    "source_revision": "original",
                    "index_sha256": mtp.sha(base / mtp.INDEX),
                    "weight_files": {"pack": {"sha256": mtp.sha(base / "pack")}},
                },
                "expected_output_sha256": {"pack": mtp.sha(new / "up")},
            }
            with self.assertRaisesRegex(ValueError, "benchmark pack"):
                mtp.make_view(base, old, new, manifest, dest)
            self.assertFalse(dest.exists())
            manifest["expected_output_sha256"]["pack"] = hashlib.sha256(shard(b"Q2")).hexdigest()
            mtp.make_view(base, old, new, manifest, dest)
            self.assertEqual((dest / "pack").read_bytes(), shard(b"Q2"))
            self.assertEqual((base / "pack").read_bytes(), shard(b"Q1"))
            self.assertTrue((dest / mtp.INDEX).samefile(base / mtp.INDEX))
