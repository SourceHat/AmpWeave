"""Smoke test the native Qwen AWQ and EXL3 routes on one admitted GPU."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess
from time import monotonic

from benchmark_native import port
from smoke_native import readiness, request_json


def run(args, name, gpu, result):
    server_port = port()
    command = [
        args.engine, "serve", "--device", gpu, "--bind", f"127.0.0.1:{server_port}",
        "--model-dir", args.models / name, "--snapshot-lock", args.seals / f"{name}.json",
        "--max-context", "32768", "--max-running", "4", "--kv-tokens", "49152",
    ]
    env = {**os.environ, "LD_LIBRARY_PATH": args.cuda_lib + ":" + os.environ.get("LD_LIBRARY_PATH", "")}
    for key in ("AMPWEAVE_API_TOKEN", "MESHIFY_API_TOKEN"):
        env.pop(key, None)
    with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL, env=env) as process:
        start = monotonic()
        try:
            readiness(server_port, process)
            result["ready_s"] = monotonic() - start
            model, = request_json(server_port, "/v1/models")["data"]

            def retrieve(marker):
                prompt = (f"The archive code is {marker}. " + "The other entries do not matter. " * 120
                          + "What is the archive code? Respond with the code alone.")
                reply = request_json(server_port, "/v1/chat/completions", {
                    "model": model["id"], "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0, "max_tokens": 24,
                })
                content = reply["choices"][0]["message"]["content"]
                usage = reply["usage"]
                return content, {
                    "correct": bool(re.search(r"\b" + marker + r"\b", content, re.IGNORECASE)),
                    "prompt_tokens": usage["prompt_tokens"],
                    "cached_tokens": usage.get("prompt_tokens_details", {}).get("cached_tokens", 0),
                }

            first, result["cold"] = retrieve("sundial")
            second, result["warm"] = retrieve("sundial")
            result["same_output"] = first == second
            with ThreadPoolExecutor(2) as pool:
                result["pair"] = [stats for _, stats in pool.map(retrieve, ("cobalt", "tamarind"))]
            result["passed"] = (all(row["correct"] for row in (result["cold"], result["warm"], *result["pair"]))
                                and not result["cold"]["cached_tokens"]
                                and result["warm"]["cached_tokens"] > 0 and result["same_output"])
        finally:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=90)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("engine", "models", "seals", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--cuda-lib", default="/usr/local/cuda-13.1/lib64")
    args = cli.parse_args()
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not gpu.startswith("GPU-") or "," in gpu:
        cli.error("one admitted GPU UUID is required")
    results = {}
    with args.out.open("x") as stream:
        for name in ("awq14", "exl3"):
            results[name] = {"passed": False}
            try:
                run(args, name, gpu, results[name])
            except Exception as error:
                results[name].update(passed=False, error=type(error).__name__)
                break
        json.dump(results, stream, indent=2)
        stream.write("\n")
    raise SystemExit(0 if len(results) == 2 and all(case["passed"] for case in results.values()) else 1)
