#!/usr/bin/env python3
"""Record installed distributions without importing any GPU libraries."""

from importlib.metadata import distributions
import hashlib
import json
import platform


def main():
    installed = {}
    for d in distributions():
        name = d.metadata["Name"]
        if not name or name in installed:
            continue
        files = {}
        for f in ("METADATA", "WHEEL", "RECORD", "direct_url.json"):
            contents = d.read_text(f)
            if contents is not None:
                files[f] = hashlib.sha256(contents.encode()).hexdigest()
        installed[name] = {"version": d.version, "metadata": files}
    print(json.dumps({"python": platform.python_version(), "packages": installed}, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
