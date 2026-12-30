"""Time a short stream during an uncached prefill on an idle local server."""

import argparse
from http.client import HTTPConnection
import json
import os
import re
from statistics import median
from time import monotonic, sleep
from uuid import uuid4

from benchmark_release import COUNT, archive, streamed
from check_chat import request, require


def metrics(port):
    raw = request(port, "/metrics")
    return {k: int(v) for k, v in re.findall(r"^ampweave_(\w+) (\d+)$", raw, re.M)}


def wait(port, condition, timeout):
    until = monotonic() + timeout
    while True:
        state = metrics(port)
        require(state["ready"] == 1, "server stopped during measurement")
        if condition(state):
            return state
        require(monotonic() < until, "expected scheduler transition did not occur")
        sleep(0.05)


def submit(port, model, prompt, limit, **options):
    conn = HTTPConnection("127.0.0.1", port, timeout=180)
    body = dict(model=model, messages=[{"role": "user", "content": prompt}],
                max_tokens=limit, stream=True, reasoning_effort="none", cache_salt=uuid4().hex,
                **options)
    headers = {"Content-Type": "application/json"}
    if token := os.getenv("AMPWEAVE_API_TOKEN"):
        headers["Authorization"] = "Bearer " + token
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body).encode(), headers)
    except BaseException:
        conn.close()
        raise
    return conn


def trial(port, model, seed, *, drafting=True, sampled=False):
    initial = metrics(port)
    require(initial["active"] == initial["queued"] == 0, "use a dedicated idle server")
    require(initial["max_running_requests"] > 1, "at least two active slots required")
    prompt, _ = archive(571 + seed, 1700)
    long = submit(port, model, prompt, 64, temperature=0, seed=1729)
    try:
        def started(state):
            return (state["active"] == 1 and
                    state["computed_prompt_tokens_total"] > initial["computed_prompt_tokens_total"])

        before = wait(port, started, 120)
        start = monotonic()
        short = submit(port, model, COUNT, 192, seed=131, temperature=0.6 if sampled else 0,
                       speculative_decoding=drafting, stream_options={"include_usage": True})
        try:
            with short.getresponse() as response:
                require(response.status == 200, f"count request returned HTTP {response.status}")
                answer, usage, ttft = streamed(response, start)
            duration = monotonic() - start
        finally:
            short.close()
        after = wait(port, lambda state: state["completed_total"] > before["completed_total"], 5)
        require(after["active"] == 1 and after["queued"] == 0 and
                after["requests_total"] == initial["requests_total"] + 2 and
                after["completed_total"] == initial["completed_total"] + 1,
                "expected only a short completion and an unfinished long prefill")
        require(re.findall(r"\d+", answer) == list(map(str, range(1, 21))), "wrong answer")
        count = usage["completion_tokens"]
        require(count > 1 and after["generated_tokens_total"] - before["generated_tokens_total"] == count,
                "competing prompt reached decode before the end of the trial")
        require(after["cached_prompt_tokens_total"] == initial["cached_prompt_tokens_total"],
                "unexpected cached input")
        other = (after["computed_prompt_tokens_total"] - before["computed_prompt_tokens_total"]
                 - usage["prompt_tokens"])
        require(other > 0, "competing prompt did not make progress")
    finally:
        # Deliberately disconnect the background stream and wait for full slot recovery.
        long.close()
    idle = wait(port, lambda state: state["active"] == state["queued"] == 0, 60)
    require(idle["failed_total"] == initial["failed_total"] + 1, "expected one cancellation")
    return dict(seed=seed, drafting=drafting, sampled=sampled, seconds=duration, ttft=ttft,
                output=count, answer=answer.strip(), decode_tps=(count - 1) / (duration - ttft),
                long_prefill=other, concurrent_prefill_tps=other / duration,
                proposed=after["draft_proposed_tokens_total"] - before["draft_proposed_tokens_total"],
                accepted=after["draft_accepted_tokens_total"] - before["draft_accepted_tokens_total"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("expected a positive repeat count")
    trial(args.port, args.model, 0)
    rows = [trial(args.port, args.model, i + 1) for i in range(args.repeats)]
    results = {"trials": rows}
    for field in ("decode_tps", "concurrent_prefill_tps", "ttft"):
        values = [row[field] for row in rows]
        center = median(values)
        results[field] = {"median": center, "mad": median(abs(x - center) for x in values)}
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
