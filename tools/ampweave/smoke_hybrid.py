"""Check Qwen hybrid text serving with numeric-only evidence."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
from threading import Barrier
from time import monotonic, sleep
from urllib.error import HTTPError
from urllib.request import urlopen

from smoke_native import request_json


def check(port, model, parallel):
    ids = [item["id"] for item in request_json(port, "/v1/models")["data"]]
    assert ids == [model]

    def retrieve(key):
        prompt = (f"Archive keyword: {key}.\n" +
                  "The next page has a table and a blue folder.\n" * 64 +
                  "What is the archive keyword? Answer with the keyword only.")
        start = monotonic()
        result = request_json(port, "/v1/chat/completions", {
            "model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 24, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False},
        }, timeout=180)
        choice = result["choices"][0]
        text = choice["message"]["content"] or ""
        usage = result["usage"]
        return text, {
            "correct": re.search(r"\b" + key + r"\b", text, re.I) is not None,
            "tokens": usage["completion_tokens"],
            "prompt_tokens": usage["prompt_tokens"],
            "cached_tokens": usage.get("prompt_tokens_details", {}).get("cached_tokens", 0),
            "finish": choice["finish_reason"],
            "wall_s": monotonic() - start,
        }

    cold, first = retrieve("sundial")
    warm, restored = retrieve("sundial")
    barrier = Barrier(parallel)

    def paired(key):
        barrier.wait(timeout=20)
        return retrieve(key)[1]

    peak = 0
    with ThreadPoolExecutor(parallel) as pool:
        keys = ("cobalt", "tamarind", "acacia", "quartz", "lantern", "harbor", "pebble", "cypress")
        pending = [pool.submit(paired, key) for key in keys[:parallel]]
        while not all(f.done() for f in pending):
            with urlopen(f"http://127.0.0.1:{port}/metrics", timeout=3) as response:
                for row in response.read().splitlines():
                    if row.startswith(b"ampweave_active "):
                        peak = max(peak, int(row.split()[1]))
            sleep(0.1)
        pair = [future.result() for future in pending]
    return {
        "cold": first, "restored": restored, "pair": pair, "same_output": cold == warm,
        "peak_active": peak,
        "passed": all(x["correct"] for x in [first, restored, *pair])
                  and not first["cached_tokens"] and restored["cached_tokens"] > 0
                  and cold == warm and peak >= parallel,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, required=True)
    cli.add_argument("--model", required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--parallel", type=int, choices=(2, 4, 8), default=2)
    args = cli.parse_args()
    try:
        result = check(args.port, args.model, args.parallel)
    except HTTPError as failure:
        result = {"passed": False, "http_error": failure.code}
    except Exception as failure:
        result = {"passed": False, "error_type": type(failure).__name__}
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    raise SystemExit(0 if result["passed"] else 1)
