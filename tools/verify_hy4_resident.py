"""Run a sealed HY4 resident smoke and retain its numeric receipt."""

import json
import subprocess
import sys
from pathlib import Path


def main():
    binary, fixed, experts, engram, config, report = map(Path, sys.argv[1:])
    try:
        result = subprocess.run(
            [binary, fixed, experts, engram, config],
            timeout=1400, capture_output=True, check=False,
        )
        try:
            data = json.loads(result.stdout)
        except ValueError:
            data = {"passed": False}
        data["exit_code"] = result.returncode
        if result.returncode:
            data["passed"] = False
            data["failure_classes"] = [
                label for label in ("HY4", "CUDA", "cuBLAS", "expert", "weight", "peer", "budget")
                if label.encode() in result.stderr
            ]
    except subprocess.TimeoutExpired:
        data = {"passed": False, "timed_out": True}
    with report.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    return int(not data.get("passed", False))


if __name__ == "__main__":
    raise SystemExit(main())
