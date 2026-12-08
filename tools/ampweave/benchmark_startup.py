"""Compare two AmpWeave loaders with the same executable and checkpoint."""

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
from time import monotonic

from smoke_native import MODEL, readiness, request_json


def process_io(pid):
    counters = dict(line.split(":", 1) for line in Path(f"/proc/{pid}/io").read_text().splitlines())
    status = dict(line.split(":", 1) for line in Path(f"/proc/{pid}/status").read_text().splitlines())
    return {
        "bytes_read_by_process": int(counters["rchar"]),
        "bytes_fetched_from_storage": int(counters["read_bytes"]),
        "rss_peak_kib": int(status["VmHWM"].split()[0]),
    }


def sample(args, stream):
    device = os.environ["CUDA_VISIBLE_DEVICES"]
    if not device.startswith("GPU-") or "," in device:
        raise RuntimeError("one admitted GPU UUID is required")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    cmd = [
        str(args.engine), "serve", "--model-dir", str(args.checkpoint),
        "--snapshot-lock", str(args.checkpoint / "snapshot.lock.json"),
        "--device", device, "--bind", f"127.0.0.1:{port}", "--max-context", "65536",
        "--kv-tokens", "131072", "--max-running", "2", "--idle-chunk", "256",
        "--vram-limit-mib", "36864",
    ]
    if stream:
        cmd.append("--stream-weights")
    began = monotonic()
    with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL) as proc:
        try:
            readiness(port, proc)
            receipt = {"load_s": monotonic() - began, **process_io(proc.pid)}
            result = request_json(port, "/v1/chat/completions", {
                "model": MODEL, "messages": [{"role": "user", "content":
                    "What is six times seven? Give only the number."}],
                "temperature": 0, "seed": 100, "reasoning_effort": "none", "max_tokens": 16,
            })
            answer = result["choices"][0]["message"]["content"]
            if not answer or not result["usage"]["completion_tokens"]:
                raise ValueError("empty startup correctness response")
            return receipt, (answer, result["usage"]["completion_tokens"])
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=90)


def run(args):
    report = {"state": "running", "arms": {}}

    def write():
        tmp = args.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2) + "\n")
        tmp.replace(args.out)

    answers = []
    for arm, stream in (("control_before", False), ("stream", True), ("control_after", False)):
        report["active"] = arm
        write()
        try:
            receipt, answer = sample(args, stream)
        except Exception as failure:
            report.update(state="failed", error=type(failure).__name__)
            write()
            return 1
        report["arms"][arm] = receipt
        answers.append(answer)
        write()
    arms = report["arms"]
    fastest = min(arms[arm]["load_s"] for arm in ("control_before", "control_after"))
    before = min(arms[arm]["bytes_read_by_process"] for arm in ("control_before", "control_after"))
    report.update(
        state="measured", active=None,
        responses_identical=answers[0] == answers[1] == answers[2],
        readiness_improvement=1 - arms["stream"]["load_s"] / fastest,
        process_read_reduction=before - arms["stream"]["bytes_read_by_process"],
    )
    write()
    return 0 if report["responses_identical"] else 1


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("engine", "checkpoint", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    settings = cli.parse_args()
    if settings.out.exists():
        cli.error("benchmark output already exists")
    raise SystemExit(run(settings))
