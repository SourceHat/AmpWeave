#!/usr/bin/env python3
"""Replay ordered private benchmark fixtures with before/after device and API receipts."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import time
from urllib.parse import urlsplit
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def smi(query):
    return list(csv.reader(subprocess.check_output(
        ["nvidia-smi", query, "--format=csv,noheader,nounits"], text=True
    ).splitlines(), skipinitialspace=True))


def observe(expected, expected_pids=None, *, diagnostic=False):
    uuid = expected["uuid"]
    apps = smi("--query-compute-apps=gpu_uuid,pid,process_name")
    target_apps = [row for row in apps if row[0] == uuid]
    if not target_apps or (not diagnostic and len(target_apps) != len(apps)):
        raise RuntimeError("benchmark server is absent or another GPU is active")
    pids = {int(row[1]) for row in target_apps}
    if expected_pids is not None and pids != expected_pids:
        raise RuntimeError("benchmark GPU process set changed")
    for row in smi("--query-gpu=uuid,power.limit,memory.used,temperature.gpu,clocks.sm,clocks.mem"):
        if row[0] == uuid:
            watts = float(row[1])
            if watts != expected["power_limit_w"]:
                raise RuntimeError("GPU board power limit changed")
            return {"at_unix": time.time(), "gpu": row, "apps": apps}, pids
    raise RuntimeError("locked GPU is absent")


def metrics(endpoint, out):
    with urlopen(endpoint.rstrip("/") + "/metrics", timeout=5) as response:
        out.write_bytes(response.read(4 * 1024 * 1024))


def replay_checked(argv, device, pids, *, diagnostic):
    child = subprocess.Popen(argv)
    try:
        while True:
            try:
                code = child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                observe(device, pids, diagnostic=diagnostic)
                continue
            if code:
                raise subprocess.CalledProcessError(code, argv)
            return
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm-lock", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replay", type=Path, default=ROOT / "target/release/meshify-replay")
    parser.add_argument("--diagnostic-peers", action="store_true",
                        help="collect unscored smoke receipts while other cards are in use")
    parser.add_argument("manifests", nargs="+", type=Path)
    a = parser.parse_args()
    url = urlsplit(a.endpoint)
    if url.scheme != "http" or url.hostname not in ("127.0.0.1", "::1") or url.username is not None:
        parser.error("the benchmark endpoint must be on loopback")
    arm = json.loads(a.arm_lock.read_text())
    a.out.mkdir(mode=0o700)
    if a.diagnostic_peers:
        (a.out / "diagnostic-allocation.json").write_text(json.dumps(arm, indent=2) + "\n")
    seen = set()
    for manifest in a.manifests:
        if manifest.stem in seen:
            raise RuntimeError(f"duplicate manifest name: {manifest.stem}")
        seen.add(manifest.stem)
        prefix = a.out / manifest.stem
        before, pids = observe(arm["device"], diagnostic=a.diagnostic_peers)
        (a.out / f"{manifest.stem}.before.json").write_text(json.dumps(before) + "\n")
        metrics(a.endpoint, a.out / f"{manifest.stem}.before.prom")
        with manifest.open() as f:
            suite = json.loads(next(f))["suite"]
        route = [] if suite == "tool" else ["--rendered"]
        if suite == "tool" and arm["engine"] in ("vllm", "sglang"):
            route = ["--template-kwargs"]
        lock_flags = ["--smoke"] if a.diagnostic_peers else ["--arm-lock", str(a.arm_lock)]
        if suite == "tool":
            lock_flags = ["--smoke", "--native-tool-check"]
        replay_checked(
            [str(a.replay), "replay", "--model-dir", str(a.model_dir), "--manifest", str(manifest),
             "--endpoint", a.endpoint, "--model", a.model, *lock_flags,
             "--out", str(prefix), *route],
            arm["device"], pids, diagnostic=a.diagnostic_peers,
        )
        after, _ = observe(arm["device"], pids, diagnostic=a.diagnostic_peers)
        (a.out / f"{manifest.stem}.after.json").write_text(json.dumps(after) + "\n")
        metrics(a.endpoint, a.out / f"{manifest.stem}.after.prom")
        report = subprocess.check_output([str(a.replay), "report", str(prefix)])
        (prefix / "report.json").write_bytes(report)
        r = json.loads(report)
        print(manifest.stem, f"{r['valid_completions']}/{r['offered']}",
              f"mixed SLO={r['mixed_slo_pass']}" if suite == "mixed" else r["failures"],
              flush=True)


if __name__ == "__main__":
    main()
