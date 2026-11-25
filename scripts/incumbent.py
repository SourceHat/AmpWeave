#!/usr/bin/env python3
"""Prepare, launch, and seal a pinned local comparator on a released GPU."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
PINS = json.loads((ROOT / "configs/pins.json").read_text())
CAP = 22528


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n")


def smi(query):
    return subprocess.check_output(
        ["nvidia-smi", query, "--format=csv,noheader,nounits"], text=True
    ).strip().splitlines()


def gpu_record(uuid):
    for line in smi("--query-gpu=uuid,name,driver_version,memory.total,power.limit,compute_cap,memory.used"):
        dev, name, driver, mib, watts, compute, used = (s.strip() for s in line.split(","))
        if dev == uuid:
            if compute not in ("8.0", "12.0"):
                raise SystemExit(f"unsupported compute capability: {compute}")
            return {"uuid": dev, "name": name, "driver": driver, "memory_mib": int(mib),
                    "power_limit_w": float(watts), "used_mib": int(used)}
    raise SystemExit("GPU UUID not found")


def stage(a):
    if a.chunk not in (128, 256, 512, 896, 1024, 2048):
        raise SystemExit("unsupported tuning chunk")
    src = (a.checkout or ROOT / ".work/upstream" / ("tabbyapi" if a.engine == "tabby" else a.engine))
    out = a.out.resolve()
    pack = PINS["models"][PINS["comparators"][a.engine]["model"]]
    exe = str(a.executable.absolute())
    if not a.executable.is_file() or not a.python.is_file():
        raise SystemExit("comparator executable or Python is missing")
    model = a.model_dir.resolve(strict=True)
    seal = json.loads(a.snapshot_lock.read_text())
    if not all(seal.get(k) == pack[k] for k in ("repo", "revision")):
        raise SystemExit("model lock does not match this comparator")
    alloc = {"context": 32768, "slots": 4, "kv_tokens": a.kv_tokens, "peak_limit_mib": CAP}
    frac = CAP / a.card_memory_mib
    if not 0 < frac <= 1:
        raise SystemExit("card cannot provide the configured peak budget")
    out.mkdir(mode=0o700)
    if a.engine == "vllm":
        argv = [exe, "serve", str(model), "--host", "127.0.0.1", "--port", str(a.port),
                "--served-model-name", pack["repo"], "--dtype", "bfloat16", "--kv-cache-dtype", "auto",
                "--quantization", "awq_marlin", "--max-model-len", "32768", "--max-num-seqs", "4",
                "--kv-cache-memory-bytes", str(a.kv_tokens * 163840), "--gpu-memory-utilization", str(frac),
                "--enable-chunked-prefill", "--max-num-batched-tokens", str(a.chunk),
                "--enable-prefix-caching", "--enable-prompt-tokens-details",
                "--generation-config", "vllm", "--enable-auto-tool-choice", "--tool-call-parser", "hermes"]
        argv += ["--enforce-eager"] if a.eager else ["--cudagraph-capture-sizes", "1", "2", "4"]
        if a.attention:
            argv += ["--attention-backend", a.attention.upper()]
    elif a.engine == "sglang":
        argv = [exe, "-m", "sglang.launch_server", "--model-path", str(model), "--host", "127.0.0.1",
                "--port", str(a.port), "--served-model-name", pack["repo"], "--dtype", "bfloat16",
                "--kv-cache-dtype", "bf16", "--quantization", "awq_marlin", "--context-length", "32768",
                "--max-running-requests", "4", "--max-total-tokens", str(a.kv_tokens),
                "--mem-fraction-static", str(frac), "--chunked-prefill-size", str(a.chunk),
                "--enable-cache-report", "--enable-metrics", "--tool-call-parser", "qwen"]
        argv += ["--disable-cuda-graph"] if a.eager else ["--cuda-graph-max-bs-decode", "4"]
        if a.attention:
            argv += ["--attention-backend", a.attention.lower()]
    else:
        if a.eager or a.attention:
            raise SystemExit("Tabby uses its native graph and attention settings")
        src = src.resolve(strict=True)
        rev = subprocess.check_output(["git", "-C", str(src), "rev-parse", "HEAD"], text=True).strip()
        if rev != PINS["comparators"]["tabby"]["revision"]:
            raise SystemExit("Tabby source is not pinned")
        if (model / "tabby_config.yml").exists():
            raise SystemExit("model-local Tabby overrides would invalidate this arm")
        # YAML accepts JSON mappings. Use a private working directory for config and logs.
        write(out / "config.yml", {
            "network": {"host": "127.0.0.1", "port": a.port, "disable_auth": True,
                        "allowed_origins": [], "disable_fetch_requests": True, "enable_metrics": True},
            "logging": {"log_prompt": False, "log_requests": False, "log_auth_keys": False,
                        "log_chat_completion_requests": False, "log_live_status": False},
            "model": {"model_dir": str(model.parent), "model_name": model.name, "backend": "exllamav3",
                      "max_seq_len": 32768, "cache_size": a.kv_tokens, "cache_mode": "FP16",
                      "max_batch_size": 4, "chunk_size": a.chunk, "gpu_split_auto": True},
        })
        argv = [exe, str(src / "main.py")]
    alloc["kv_dtype"] = "fp16" if a.engine == "tabby" else "bf16"
    pin = PINS["comparators"][a.engine]
    lock = {
        "schema": 1, "engine": a.engine, "version": pin["version"], "source_revision": pin["revision"],
        "pack": {"repo": seal["repo"], "revision": seal["revision"], "files_sha256": sha256(a.snapshot_lock)},
        "artifact_sha256": sha256(a.artifact), "dependencies_sha256": sha256(a.dependencies),
        "lane": "exl3" if a.engine == "tabby" else "awq",
        "allocation": alloc, "launch_argv": argv, "cwd": str(out),
        "model_dir": str(model), "card_memory_mib": a.card_memory_mib,
        "service_model": model.name if a.engine == "tabby" else pack["repo"],
        "artifact": str(a.artifact.resolve()), "dependencies": str(a.dependencies.resolve()),
        "snapshot_lock": str(a.snapshot_lock.resolve()),
        "version_python": str(a.python.absolute()),
    }
    if a.engine == "tabby":
        lock["config_sha256"] = sha256(out / "config.yml")
    if a.cuda_glibc_shim:
        shim = (ROOT / "native/cuda_glibc_compat.h").resolve()
        lock["launch_env"] = {
            "CUDA_HOME": "/usr/local/cuda-13.1",
            "NVCC_PREPEND_FLAGS": f"-U_GNU_SOURCE -D_DEFAULT_SOURCE -include {shim}",
        }
        lock["build_files"] = {str(shim): sha256(shim)}
    write(out / "launch.json", lock)


def load(path):
    with path.open() as f:
        record = json.load(f)
    pin = PINS["comparators"][record["engine"]]
    if record["version"] != pin["version"] or record["source_revision"] != pin["revision"]:
        raise SystemExit("comparator revision changed")
    for f in ("artifact", "dependencies"):
        if sha256(record[f]) != record[f"{f}_sha256"]:
            raise SystemExit(f"{f} digest changed")
    if sha256(record["snapshot_lock"]) != record["pack"]["files_sha256"]:
        raise SystemExit("model seal changed")
    for path, digest in record.get("build_files", {}).items():
        if sha256(path) != digest:
            raise SystemExit(f"comparator build input changed: {path}")
    if record["engine"] == "tabby":
        if sha256(Path(record["cwd"]) / "config.yml") != record["config_sha256"]:
            raise SystemExit("Tabby config changed")
        source = Path(record["launch_argv"][1]).parent
        rev = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
        if rev != record["source_revision"] or subprocess.run(
            ["git", "-C", str(source), "diff", "--quiet", "HEAD"], check=False,
        ).returncode:
            raise SystemExit("external Tabby checkout changed")
    return record


def launch(a):
    arm = load(a.launch)
    gpu = gpu_record(a.released_gpu)
    if gpu["memory_mib"] != arm["card_memory_mib"]:
        raise SystemExit("staged GPU memory size differs from the released card")
    apps = smi("--query-compute-apps=gpu_uuid,pid")
    if any(s.split(",")[0].strip() == gpu["uuid"] for s in apps):
        raise SystemExit("released GPU is occupied")
    package = "exllamav3" if arm["engine"] == "tabby" else arm["engine"]
    expected = PINS["comparators"][arm["engine"]].get("exllamav3_version", arm["version"])
    env = {**os.environ, **arm.get("launch_env", {}), "CUDA_VISIBLE_DEVICES": gpu["uuid"],
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    version = subprocess.check_output(
        [arm["version_python"], "-c",
         "import importlib.metadata as m, sys; print(m.version(sys.argv[1]))", package],
        env={**env, "CUDA_VISIBLE_DEVICES": ""}, text=True,
    ).strip()
    if version.split("+", 1)[0] != expected:
        raise SystemExit(f"{package} is {version}, expected {expected}")
    installed = subprocess.check_output(
        [arm["version_python"], str(ROOT / "scripts/package-receipt.py")],
        env={**env, "CUDA_VISIBLE_DEVICES": ""},
    )
    if hashlib.sha256(installed).hexdigest() != arm["dependencies_sha256"]:
        raise SystemExit("installed comparator dependencies changed")
    lockdir = ROOT / ".work/gpu-locks"
    lockdir.mkdir(exist_ok=True)
    with (lockdir / gpu["uuid"]).open("a") as lockfile:
        fcntl.flock(lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
        apps = smi("--query-compute-apps=gpu_uuid,pid")
        if any(s.split(",")[0].strip() == gpu["uuid"] for s in apps):
            raise SystemExit("GPU became occupied")
        write(a.launch.parent / "hardware-start.json", gpu)
        with (a.launch.parent / "server.log").open("x") as log:
            proc = subprocess.Popen(arm["launch_argv"], env=env, cwd=arm["cwd"], stdout=log, stderr=log)
            peak = gpu["used_mib"]
            breached = False
            changed = False
            stopping = False
            def stop(_sig, _frame):
                nonlocal stopping
                if not stopping and proc.poll() is None:
                    stopping = True
                    proc.terminate()
            signal.signal(signal.SIGINT, stop)
            signal.signal(signal.SIGTERM, stop)
            try:
                while proc.poll() is None:
                    current = gpu_record(gpu["uuid"])
                    peak = max(peak, current["used_mib"])
                    breached |= peak > CAP
                    changed |= current["power_limit_w"] != gpu["power_limit_w"]
                    if breached or changed:
                        stop(None, None)
                    time.sleep(0.5)
            finally:
                stop(None, None)
                code = proc.wait()
                write(a.launch.parent / "hardware-end.json", {"peak_mib_sampled": peak, "cap_exceeded": breached,
                      "power_changed": changed, "engine_exit_status": code})
            if breached or changed:
                raise SystemExit("run invalid: exceeded VRAM cap or power limit changed")
            if code and not stopping:
                raise SystemExit(f"comparator exited with status {code}; see server.log")


def seal(a):
    arm = load(a.launch)
    info = json.loads(a.evidence.read_text())
    gpu = json.loads((a.launch.parent / "hardware-start.json").read_text())
    for key, value in arm["allocation"].items():
        if info.get(key) != value:
            raise SystemExit(f"observed {key} differs from the requested resource match")
    page = info["page_tokens"]
    if page < 1 or info["kv_tokens"] % page or (arm["lane"] == "exl3" and page != 256):
        raise SystemExit("observed page shape does not meet the lane")
    if info["gpu_uuid"] != gpu["uuid"] or info["sm_count"] <= 0:
        raise SystemExit("observed device differs from the locked card")
    gpu.pop("used_mib")
    gpu["sm_count"] = info["sm_count"]
    lock = {k: arm[k] for k in ("schema", "engine", "version", "source_revision", "pack",
                               "artifact_sha256", "dependencies_sha256", "lane", "launch_argv")}
    lock["allocation"] = {**arm["allocation"], "page_tokens": page}
    config = json.dumps({
        "argv": arm["launch_argv"], "config_sha256": arm.get("config_sha256"),
        "env": arm.get("launch_env", {}), "build_files": arm.get("build_files", {}),
    }, sort_keys=True).encode()
    lock["launch_config_sha256"] = hashlib.sha256(config).hexdigest()
    lock["device"] = gpu
    lock["allocation_evidence_sha256"] = sha256(a.evidence)
    write(a.out, lock)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    stage_p = sub.add_parser("stage")
    stage_p.set_defaults(fn=stage)
    stage_p.add_argument("engine", choices=PINS["comparators"])
    for p in ("model-dir", "snapshot-lock", "executable", "python", "artifact", "dependencies", "out"):
        stage_p.add_argument(f"--{p}", type=Path, required=True)
    stage_p.add_argument("--checkout", type=Path)
    stage_p.add_argument("--port", type=int, required=True)
    stage_p.add_argument("--chunk", type=int, default=512)
    stage_p.add_argument("--kv-tokens", type=int, choices=(49152, 40960), default=49152)
    stage_p.add_argument("--card-memory-mib", type=int, default=65536)
    stage_p.add_argument("--eager", action="store_true")
    stage_p.add_argument("--attention")
    stage_p.add_argument("--cuda-glibc-shim", action="store_true",
                         help="scope the CUDA 13.1/glibc 2.42+ compiler shim to this launch")
    launch_p = sub.add_parser("launch")
    launch_p.set_defaults(fn=launch)
    launch_p.add_argument("--launch", type=Path, required=True)
    launch_p.add_argument("--released-gpu", required=True)
    seal_p = sub.add_parser("seal")
    seal_p.set_defaults(fn=seal)
    for p in ("launch", "evidence", "out"):
        seal_p.add_argument(f"--{p}", type=Path, required=True)
    a = parser.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
