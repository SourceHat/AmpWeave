"""Compare Qwen draft depth or rejection handling on one admitted GPU."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
from threading import Barrier
from time import monotonic, sleep
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from smoke_native import request_json


MODEL = "ampweave-qwen-mtp-test"
TOPICS = ("folding a paper crane", "caring for a houseplant", "making a sundial",
          "reading a tide chart", "building a terrarium", "repairing a bicycle bell")
DRAFT = ("draft_proposed_tokens_total", "draft_accepted_tokens_total", "draft_rounds_total")


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def metrics(port):
    with urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as response:
        data = {}
        for line in response.read().decode().splitlines():
            name, _, value = line.partition(" ")
            if name.startswith("ampweave_") and "{" not in name and value.isdecimal():
                data[name.removeprefix("ampweave_")] = int(value)
        return data


def completion(port, prompt, cap, temperature=0):
    payload = {
        "model": MODEL, "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature, "seed": 621, "max_tokens": cap,
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": True, "stream_options": {"include_usage": True},
    }
    request = Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                      json.dumps(payload).encode(), {"Content-Type": "application/json"})
    content = []
    first = last = None
    usage = {}
    finish = None
    started = monotonic()
    with urlopen(request, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            wire = line[6:].strip()
            if wire == b"[DONE]":
                break
            event = json.loads(wire)
            if event.get("error"):
                raise RuntimeError("stream failed")
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices", []):
                fragment = choice.get("delta", {}).get("content")
                if fragment:
                    last = monotonic()
                    first = last if first is None else first
                    content.append(fragment)
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
    count = usage.get("completion_tokens", 0)
    if first is None or not count or finish not in ("stop", "length"):
        raise RuntimeError("incomplete stream")
    wall = monotonic() - started
    return "".join(content), {
        "prompt_tokens": usage["prompt_tokens"], "tokens": count, "finish": finish,
        "cached": usage.get("prompt_tokens_details", {}).get("cached_tokens", 0),
        "wall_s": wall, "ttft_s": first - started,
        "decode_tps": (count - 1) / (last - first) if last > first else None,
    }


def call_group(port, prompts, cap):
    gate = Barrier(len(prompts))

    def call(prompt):
        gate.wait(20)
        return completion(port, prompt, cap)

    peak = 0
    start = monotonic()
    with ThreadPoolExecutor(len(prompts)) as pool:
        work = [pool.submit(call, prompt) for prompt in prompts]
        while not all(f.done() for f in work):
            peak = max(peak, metrics(port).get("active", 0))
            sleep(0.15)
        result = [f.result() for f in work]
    return result, peak, monotonic() - start


def exercise(args, row):
    port = args.port
    transcript = {}
    row["stage"] = "decode"
    row["decode"] = []
    start_counts = metrics(port)
    for i, topic in enumerate(TOPICS):
        prompt = f"Write a detailed practical guide to {topic}. Use full sentences and give examples."
        transcript[f"decode_{i}"], numbers = completion(port, prompt, args.tokens)
        row["decode"].append(numbers)
    row["decode_median_tps"] = median(x["decode_tps"] for x in row["decode"] if x["decode_tps"])
    row["decode_draft"] = {k: metrics(port).get(k, 0) - start_counts.get(k, 0) for k in DRAFT}

    row["stage"] = "prefix"
    keyword = ("Archive keyword: sundial.\n" +
               "The next page has a table and a blue folder.\n" * 64 +
               "What is the archive keyword? Answer with the keyword only.")
    first, cold = completion(port, keyword, 32)
    next_text, warm = completion(port, keyword, 32)
    transcript["retrieval"] = first
    row["prefix"] = {"cold": cold, "warm": warm, "match": first == next_text,
                     "correct": re.search(r"\bsundial\b", first, flags=re.I) is not None}

    row["stage"] = "concurrent"
    prompts = [f"Write a practical example and a full explanation of {topic}." for topic in TOPICS[:4]]
    paired, peak, wall = call_group(port, prompts, args.tokens)
    for i, (answer, _) in enumerate(paired):
        transcript[f"concurrent_{i}"] = answer
    row["concurrent"] = {
        "peak": peak, "wall_s": wall,
        "aggregate_tps": sum(stats["tokens"] for _, stats in paired) / wall,
        "cases": [stats for _, stats in paired],
    }

    row["stage"] = "sampling"
    before = metrics(port)
    transcript["sampled"], row["sampled"] = completion(
        port, "Write a short paragraph about the smell of rain on stone.", 24, 0.6)
    after = metrics(port)
    row["sampled_target_only"] = all(before.get(k) == after.get(k) for k in DRAFT)
    row["totals"] = {k: after.get(k, 0) for k in DRAFT}
    row["passed"] = row["prefix"]["correct"] and row["prefix"]["match"] and warm["cached"] > 0 \
        and peak == 4 and row["sampled_target_only"]
    row["stage"] = "complete"
    return transcript


def wait_ready(port, process):
    start = monotonic()
    while monotonic() - start < 300:
        if process.poll() is not None:
            raise RuntimeError("server exited during load")
        try:
            if request_json(port, "/health", timeout=2)["status"] == "ready":
                return monotonic() - start
        except (HTTPError, OSError):
            sleep(0.8)
    raise TimeoutError("server load timed out")


def arm(args, depth, rewind, row):
    command = [
        args.engine, "serve", "--experimental-hybrid-text", "--hybrid-mul1-decode",
        "--mtp-depth", str(depth), "--model-dir", args.model_dir, "--snapshot-lock", args.seal,
        "--host", "127.0.0.1", "--port", str(args.port), "--served-model-name", MODEL,
        "--max-context", str(args.context), "--max-running", "4", "--kv-tokens", str(args.pool),
        "--vram-limit-mib", str(args.limit), "--idle-chunk", str(args.idle_chunk),
    ]
    if rewind:
        command.append("--mtp-rewind")
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                               stderr=subprocess.PIPE)
    try:
        row["stage"] = "loading"
        row["ready_s"] = wait_ready(args.port, process)
        state = subprocess.check_output(
            ["nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"],
             "--query-gpu=memory.used,power.limit", "--format=csv,noheader,nounits"],
            text=True, timeout=8,
        )
        memory, power = map(str.strip, state.split(","))
        row.update(memory_mib=int(memory), power_w=float(power))
        return exercise(args, row)
    except HTTPError as error:
        row.update(error_type=type(error).__name__, http_status=error.code)
        raise
    except Exception as error:
        row["error_type"] = type(error).__name__
        raise
    finally:
        if process.poll() is None:
            process.terminate()
        _, stderr = process.communicate(timeout=45)
        detail = stderr[-8192:].decode("utf8", "replace")
        row["exit_code"] = process.returncode
        row["native_codes"] = [int(x) for x in re.findall(r"native status (\d+)", detail)]
        row["driver_codes"] = re.findall(r"CUDA_ERROR_[A-Z0-9_]+", detail)
        row["error_sites"] = [name for message, name in {
            "unverified projection": "projection_layout",
            "VRAM budget shortfall": "memory_plan",
            "invalid verified draft output": "draft_commit",
            "request is not awaiting a further decode step": "decode_cursor",
            "invalid Qwen forward batch": "forward_geometry",
            "paged Q8 attention": "q8_attention",
            "invalid GEMM": "gemm_geometry",
            "Qwen gated delta scan": "recurrent_scan",
            "invalid gated delta checkpoint span": "recurrent_checkpoint",
            "non-finite device logits": "device_argmax",
        }.items() if message in detail]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--engine", required=True, type=Path)
    cli.add_argument("--model-dir", required=True, type=Path)
    cli.add_argument("--seal", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--port", type=int, default=8199)
    cli.add_argument("--context", type=int, default=262144)
    cli.add_argument("--pool", type=int, default=866560)
    cli.add_argument("--limit", type=int, default=65000)
    cli.add_argument("--idle-chunk", type=int, default=1024)
    cli.add_argument("--tokens", type=int, default=64)
    cli.add_argument("--depth", default=3, type=int, choices=(1, 2, 3))
    cli.add_argument("--compare-rewind", action="store_true",
                     help="compare replay and checkpoint restore at the same draft depth")
    args = cli.parse_args()
    uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not uuid.startswith("GPU-") or "," in uuid or args.out.exists():
        cli.error("one admitted GPU and a fresh report are required")
    report = {"state": "running", "pool": args.pool, "context": args.context, "arms": []}
    answers = []
    try:
        modes = ((args.depth, False), (args.depth, True), (args.depth, False)) if args.compare_rewind \
            else ((0, False), (args.depth, False), (0, False))
        for depth, rewind in modes:
            row = {"depth": depth, "rewind": rewind}
            report["arms"].append(row)
            write_json(args.out, report)
            answers.append(arm(args, depth, rewind, row))
            write_json(args.out, report)
        before, candidate, after = report["arms"]
        report["comparison"] = {
            "exact_vs_before": sum(answers[0][k] == v for k, v in answers[1].items()),
            "exact_vs_after": sum(answers[2][k] == v for k, v in answers[1].items()),
            "controls_match": sum(answers[0][k] == v for k, v in answers[2].items()),
            "cases": len(answers[1]),
            "c1_ratio": candidate["decode_median_tps"] / max(before["decode_median_tps"], after["decode_median_tps"]),
            "c4_ratio": candidate["concurrent"]["aggregate_tps"] / max(
                before["concurrent"]["aggregate_tps"], after["concurrent"]["aggregate_tps"]),
        }
        report["state"] = "measured"
    except Exception:
        report["state"] = "failed"
    write_json(args.out, report)
    return (report["state"] == "measured" and all(r["passed"] for r in report["arms"])
            and report["arms"][1]["totals"]["draft_accepted_tokens_total"] > 0
            and all(report["comparison"][key] == report["comparison"]["cases"]
                    for key in ("exact_vs_before", "exact_vs_after", "controls_match")))


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
