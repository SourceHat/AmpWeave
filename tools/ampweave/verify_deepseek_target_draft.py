#!/usr/bin/env python3
"""Run a real target-to-DSpark handoff without writing inputs or proposals."""
import json
import subprocess
import sys
from pathlib import Path
from time import monotonic


binary, model, tables, progress, receipt = map(Path, sys.argv[1:])
started = monotonic()
run = subprocess.run(
    [binary, model, tables, progress, "--dspark"], capture_output=True, timeout=1170,
)
report = dict(passed=False, wall_s=monotonic() - started, exit=run.returncode)
if run.stdout:
    report.update(json.loads(run.stdout))
if run.returncode:
    markers = ("DeepSeek", "DSpark", "out of memory", "CUDA", "EXL3", "cuBLAS")
    report["sites"] = [s for s in markers if s.encode() in run.stderr]
with receipt.open("x") as out:
    json.dump(report, out, indent=2, allow_nan=False)
    out.write("\n")
raise SystemExit(not report["passed"])
