"""Run the native logits test and keep only its exit status and failure stage."""

import argparse
import json
import os
from pathlib import Path
import subprocess


STAGES = (
    (b"checkpoint path", "checkpoint_argument"),
    (b"GPU UUID is not visible", "gpu_visibility"),
    (b"requires a compatible build", "gpu_architecture"),
    (b"cold and restored Inkling logits differ", "prefix_restore"),
    (b"replay changed decode logits", "graph_logits"),
    (b"reuse or interleaving changed", "slot_isolation"),
    (b"batched device greedy selection differs", "batched_greedy"),
    (b"device greedy selection differs", "greedy_selection"),
)


def run(args):
    env = dict(os.environ, AMPWEAVE_CHECKPOINT=str(args.checkpoint))
    env["LD_LIBRARY_PATH"] = args.cuda_lib + ":" + env.get("LD_LIBRARY_PATH", "")
    report = {"passed": False}
    try:
        proc = subprocess.run(
            [args.test, "--ignored", "--exact", "cold_and_restored_prefix_logits_are_bit_identical"],
            env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        passed = proc.returncode == 0 and b"1 passed; 0 failed" in proc.stdout
        report.update(passed=passed, exit_status=proc.returncode)
        if not passed:
            report["failure_stage"] = next(
                (stage for message, stage in STAGES if message in proc.stdout), "unclassified"
            )
    except OSError as err:
        report.update(failure_stage="launch", error_number=err.errno)
    with args.out.open("x") as receipt:
        json.dump(report, receipt)
        receipt.write("\n")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("test", "checkpoint", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--cuda-lib", default="/usr/local/cuda-13.1/lib64")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("receipt already exists")
    raise SystemExit(run(args))
