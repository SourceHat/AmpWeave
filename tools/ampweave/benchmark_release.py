"""Measure cold prefill, visible TTFT and verified decode on an idle AmpWeave server."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import random
import re
from statistics import median
from time import monotonic
from urllib.request import Request, urlopen
from uuid import uuid4


COUNT = "Count from 1 through 20 in ascending order. Write only the integers, separated by commas."
KEYS = ("HARBOR819", "MARBLE642", "ORANGE274", "VIOLET836", "JASPER472", "BAMBOO185")


def archive(seed, rows):
    rng = random.Random(seed)
    key = KEYS[seed % len(KEYS)]
    lines = ["Read the archive. Return the value of the only special access key. Ignore all other records."]
    for i in range(rows):
        lines.append("Record %d: package %d delivered to shelf %d, box %d." % (
            i % 997, rng.randrange(1000, 9999), rng.randrange(10, 99), rng.randrange(10, 99)))
    lines.insert(rows * 2 // 5 + 1, f"The special access key is {key}. This is the only access key.")
    lines.append("What was the special access key? Reply with just the key. Plain text only, no Markdown, punctuation, or formatting.")
    return "\n".join(lines), key


def streamed(response, start):
    content, finishes, usage = [], [], None
    first = None
    for line in response:
        if not line.startswith(b"data:"):
            continue
        if line[5:].strip() == b"[DONE]":
            break
        event = json.loads(line[5:])
        if event.get("error"):
            raise ValueError("server reported an SSE error")
        for choice in event.get("choices", []):
            text = choice.get("delta", {}).get("content")
            if text:
                if first is None:
                    first = monotonic() - start
                content.append(text)
            if choice.get("finish_reason"):
                finishes.append(choice["finish_reason"])
        usage = event.get("usage") or usage
    else:
        raise ValueError("missing SSE terminator")
    if finishes != ["stop"] or first is None or not usage:
        raise ValueError("incomplete stream or missing usage")
    return "".join(content), usage, first


def request(args, seed, rows=0, stream=False):
    text, expected = archive(610 + seed, rows) if rows else (COUNT, None)
    data = dict(model=args.model, temperature=0, reasoning_effort="none", max_tokens=192,
                seed=1729, cache_salt=uuid4().hex, stream=stream,
                messages=[{"role": "user", "content": text}])
    if stream:
        data["stream_options"] = {"include_usage": True}
    headers = {"Content-Type": "application/json"}
    if token := os.getenv("AMPWEAVE_API_TOKEN"):
        headers["Authorization"] = "Bearer " + token
    req = Request(args.url.rstrip("/") + "/v1/chat/completions",
                  data=json.dumps(data).encode(), headers=headers)
    start = monotonic()
    with urlopen(req, timeout=args.timeout) as response:
        if stream:
            answer, usage, first = streamed(response, start)
            result = {"ttft_s": first}
        else:
            payload = json.load(response)
            usage, t = payload["usage"], payload["timings"]
            choice = payload["choices"][0]
            if choice["finish_reason"] != "stop":
                raise ValueError("generation did not complete")
            answer = choice["message"]["content"]
            result = dict(t, prefill_tps=usage["prompt_tokens"] * 1000 / t["prefill_ms"],
                          decode_tps=(usage["completion_tokens"] - 1) * 1000 / t["decode_ms"])
    duration = monotonic() - start
    if usage["completion_tokens"] <= 1:
        raise ValueError("need at least two output tokens to measure decode")
    if stream:
        result["mean_itl_ms"] = 1000 * (duration - first) / (usage["completion_tokens"] - 1)
    if usage.get("prompt_tokens_details", {}).get("cached_tokens", 0):
        raise ValueError("expected a cold prompt")
    if expected is not None:
        if answer.strip() != expected:
            raise ValueError("retrieval mismatch")
    elif re.findall(r"\d+", answer) != list(map(str, range(1, 21))):
        raise ValueError("count mismatch")
    return dict(result, seconds=duration, input=usage["prompt_tokens"],
                output=usage["completion_tokens"], seed=seed)


def aggregate(args, seed):
    start = monotonic()
    with ThreadPoolExecutor(args.width) as workers:
        rows = list(workers.map(lambda i: request(args, seed * 10 + i, stream=True),
                                range(args.width)))
    seconds = monotonic() - start
    elapsed = seconds - min(row["ttft_s"] for row in rows)
    decode = sum(row["output"] - 1 for row in rows) / elapsed
    return dict(rows=rows, seconds=seconds, aggregate_decode_tps=decode,
                aggregate_per_client_tps=decode / len(rows),
                aggregate_e2e_tps=sum(row["output"] for row in rows) / seconds)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--url", default="http://127.0.0.1:8000")
    cli.add_argument("--model", required=True)
    cli.add_argument("--width", type=int, choices=range(1, 9), default=1)
    cli.add_argument("--repeats", type=int, default=5)
    cli.add_argument("--timeout", type=int, default=900)
    args = cli.parse_args()
    if args.repeats < 1 or args.timeout < 1:
        cli.error("expected positive repeats and timeout")
    request(args, 400)
    request(args, 401, 64)
    rate = (request(args, 402, 192)["input"] - 64) / 192
    cases = [("decode", "decode_tps", lambda i: request(args, i)),
             ("stream", "ttft_s", lambda i: request(args, i, stream=True))]
    if args.width > 1:
        cases.append(("aggregate", "aggregate_decode_tps", lambda i: aggregate(args, i)))
    cases.extend([("prefill4k", "prefill_tps", lambda i: request(args, i, int(4050 / rate))),
                  ("prefill16k", "prefill_tps", lambda i: request(args, i, int(16320 / rate)))])
    result = {"model": args.model, "width": args.width, "repeats": args.repeats, "cases": {}}
    for name, field, run in cases:
        rows = [run(1500 + i) for i in range(args.repeats)]
        values = [row[field] for row in rows]
        center = median(values)
        result["cases"][name] = dict(metric=field, median=center,
                                     mad=median(abs(x - center) for x in values),
                                     min=min(values), max=max(values), samples=rows)
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
