#!/usr/bin/env python3
"""Verify a public Hub snapshot against the pinned revision, then lock local files."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PINS = json.loads((ROOT / "configs/pins.json").read_text())["models"]


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", choices=PINS)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    a = parser.parse_args()
    pack = PINS[a.pack]
    repo, rev = pack["repo"], pack["revision"]
    if a.download:
        subprocess.run(
            ["hf", "download", repo, "--revision", rev, "--local-dir", str(a.dir)],
            check=True,
        )
    subprocess.run(
        ["hf", "cache", "verify", repo, "--revision", rev, "--local-dir",
         str(a.dir), "--fail-on-missing-files"],
        check=True,
    )
    # Hub's local-dir bookkeeping is outside the snapshot.
    meta = a.dir / ".cache/huggingface"
    if not meta.is_dir():
        raise SystemExit("use hf download --local-dir so source metadata is available")
    files = {}
    for path in sorted(a.dir.iterdir()):
        if path.name.startswith(".") or not path.is_file():
            continue
        if path.is_symlink():
            raise SystemExit(f"refusing snapshot symlink: {path.name}")
        m = meta / "download" / f"{path.name}.metadata"
        if not m.is_file() or m.read_text().splitlines()[0] != rev:
            raise SystemExit(f"file has no download metadata for the pinned revision: {path.name}")
        files[path.name] = sha256(path)
    seal = {"schema": 1, "repo": repo, "revision": rev, "sha256": files}
    with a.out.open("x") as f:
        json.dump(seal, f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"sealed {len(files)} files at {rev}")


if __name__ == "__main__":
    main()
