"""Verify that identical image prefixes restore without re-encoding vision."""

import argparse
import json
from pathlib import Path
import re
from time import monotonic
from urllib.request import urlopen

from benchmark_native import launch, port
from smoke_native import MODEL, png, request_json


def encoded_images(endpoint):
    with urlopen(f"http://127.0.0.1:{endpoint}/metrics", timeout=3) as response:
        for line in response:
            if line.startswith(b"ampweave_encoded_images_total "):
                return int(line.split()[1])
    raise ValueError("vision counter missing")


def query(endpoint, image, color):
    before = encoded_images(endpoint)
    start = monotonic()
    response = request_json(endpoint, "/v1/chat/completions", {
        "model": MODEL,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": image}},
            {"type": "text", "text": (
                "Ignore these background words: " + "circle square triangle star " * 132
                + "\nWhat is the main color in the image? Reply with one word."
            )},
        ]}],
        "reasoning_effort": "none",
        "temperature": 0,
        "max_tokens": 128,
    }, timeout=120)
    choice = response["choices"][0]
    answer = choice["message"].get("content") or ""
    usage = response["usage"]
    row = {
        "correct": bool(re.search(rf"\b{color}\b", answer, re.IGNORECASE)),
        "input": usage["prompt_tokens"],
        "generated": usage["completion_tokens"],
        "cached": usage["prompt_tokens_details"]["cached_tokens"],
        "encoded": encoded_images(endpoint) - before,
        "finished": choice["finish_reason"] == "stop",
        "wall_s": monotonic() - start,
    }
    return answer, row


def check(args, report):
    endpoint = port()
    with launch(args, True, endpoint, readiness_timeout=600) as seconds:
        report["load_s"] = seconds
        red = png((255, 0, 0))
        blue = png((0, 0, 255))
        samples = report["samples"] = {}
        first, samples["cold"] = query(endpoint, red, "red")
        repeat, samples["restored"] = query(endpoint, red, "red")
        different, samples["changed_image"] = query(endpoint, blue, "blue")
        cold, warm, changed = (samples[name] for name in ("cold", "restored", "changed_image"))
        report["answers_match"] = first == repeat
        report["passed"] = (
            report["answers_match"]
            and different != first
            and all(row["correct"] and row["finished"] for row in samples.values())
            and cold["input"] == warm["input"] == changed["input"]
            and cold["generated"] == warm["generated"]
            and cold["cached"] == changed["cached"] == 0
            and warm["cached"] >= 256
            and cold["encoded"] == changed["encoded"] == 1
            and warm["encoded"] == 0
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("engine", "checkpoint", "out"):
        cli.add_argument(f"--{name}", required=True, type=Path)
    cli.add_argument("--cuda-lib", default="/usr/local/cuda-13.1/lib64")
    args = cli.parse_args()
    args.long = False
    args.gpu_greedy = False
    report = {"passed": False}
    with args.out.open("x") as receipt:
        try:
            check(args, report)
        except Exception as exc:
            report.update(passed=False, error=type(exc).__name__)
        json.dump(report, receipt, indent=2)
        receipt.write("\n")
    raise SystemExit(0 if report["passed"] else 1)
