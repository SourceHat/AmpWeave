"""Compare greedy AmpWeave serving with and without drafts on one loaded model."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from statistics import median
from threading import Barrier
from time import monotonic, sleep
from urllib.error import HTTPError
from urllib.request import Request, urlopen


TOPICS = ("a piano", "a windmill", "a lens", "a compass", "a sundial", "a spring")
OUTPUT = 56
SAMPLES = 6


def compare(args, report):
    base = f"http://127.0.0.1:{args.port}"

    def get(path, timeout=4):
        return urlopen(base + path, timeout=timeout)

    def metrics():
        with get("/metrics") as response:
            return {k.removeprefix("ampweave_"): int(v) for k, v in
                    (line.decode().split() for line in response)}

    with get("/readyz"):
        pass
    with get("/v1/models") as response:
        assert [entry["id"] for entry in json.load(response)["data"]] == [args.model]
    first_metrics = metrics()
    report["kv_tokens"] = 256 * sum(v for k, v in first_metrics.items()
                                   if k.startswith("kv_pages{"))

    def request(text, draft, barrier):
        body = json.dumps({
            "model": args.model, "messages": [{"role": "user", "content": text}],
            "temperature": 0, "enable_thinking": False,
            "speculative_decoding": draft, "max_tokens": OUTPUT, "stream": True,
            "stream_options": {"include_usage": True},
        }).encode()
        if barrier is not None:
            barrier.wait(timeout=20)
        start = monotonic()
        text_start, content, usage, finish, complete = None, [], None, None, False
        with urlopen(Request(base + "/v1/chat/completions", data=body,
                             headers={"Content-Type": "application/json"}), timeout=120) as res:
            for line in res:
                if not line.startswith(b"data: "):
                    continue
                if line.strip() == b"data: [DONE]":
                    complete = True
                    break
                event = json.loads(line[6:])
                usage = event.get("usage") or usage
                for choice in event["choices"]:
                    if value := choice["delta"].get("content"):
                        if text_start is None:
                            text_start = monotonic()
                        content.append(value)
                    finish = choice["finish_reason"] or finish
        finish_time = monotonic()
        assert complete and finish and usage and content
        assert usage["prompt_tokens_details"]["cached_tokens"] == 0
        return ("".join(content), usage["completion_tokens"], usage["prompt_tokens"], finish,
                start, text_start, finish_time)

    def arm(texts, draft):
        before = metrics()
        if len(texts) == 1:
            responses = [request(texts[0], draft, None)]
            peak = 1
        else:
            peak = 0
            gate = Barrier(len(texts))
            with ThreadPoolExecutor(max_workers=len(texts)) as pool:
                pending = [pool.submit(request, text, draft, gate) for text in texts]
                while not all(task.done() for task in pending):
                    peak = max(peak, metrics()["active"])
                    sleep(0.1)
                responses = [task.result() for task in pending]
        after = metrics()
        assert after["failed_total"] == before["failed_total"]
        n = sum(row[1] for row in responses)
        start = min(row[4] for row in responses)
        first = min(row[5] for row in responses)
        end = max(row[6] for row in responses)
        rate = (n - 1) / (end - first) if len(texts) == 1 else n / (end - start)
        return [row[:4] for row in responses], {
            "tok_s": rate, "first_s": first - start, "elapsed_s": end - start,
            "tokens": n, "peak_active": peak,
            "proposed": after["draft_proposed_tokens_total"] - before["draft_proposed_tokens_total"],
            "accepted": after["draft_accepted_tokens_total"] - before["draft_accepted_tokens_total"],
            "rounds": after["draft_rounds_total"] - before["draft_rounds_total"],
        }

    for count in args.concurrency:
        report["phase"] = f"c{count}"
        rows = report[f"c{count}"] = []
        for sample in range(args.samples):
            texts = [
                f"Essay {sample + 1}, entry {i + 1}: Explain how {TOPICS[(sample + i) % len(TOPICS)]}"
                " works in two detailed paragraphs. Use plain text."
                for i in range(count)
            ]
            before, a = arm(texts, False)
            candidate, b = arm(texts, True)
            after, c = arm(texts, False)
            rows.append({"target_before": a, "draft": b, "target_after": c,
                         "exact": sum(x == y == z for x, y, z in zip(before, candidate, after)),
                         "target_exact": sum(x == y for x, y in zip(before, after))})
        report[f"c{count}_median"] = {
            key: median(r[key]["tok_s"] for r in rows)
            for key in ("target_before", "draft", "target_after")
        }
    report["passed"] = (
        report["kv_tokens"] == args.cache
        and all(row["exact"] == count and row["draft"]["proposed"] > 0
                and row["target_before"]["proposed"] == row["target_after"]["proposed"] == 0
                and all(row[arm]["peak_active"] == count
                        for arm in ("target_before", "draft", "target_after"))
                for count in args.concurrency for row in report[f"c{count}"])
    )
    if args.require_depth_two:
        evidence = [row["draft"] for count in args.concurrency for row in report[f"c{count}"]]
        report["depth_two_seen"] = any(r["proposed"] > r["rounds"] for r in evidence)
        report["acceptance_seen"] = any(r["accepted"] > 0 for r in evidence)
        report["rejection_seen"] = any(r["proposed"] > r["accepted"] for r in evidence)
        report["passed"] &= all(report[k] for k in ("depth_two_seen", "acceptance_seen", "rejection_seen"))
    report["phase"] = "done"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--cache", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, choices=range(1, 9), nargs="+", default=[1, 4])
    parser.add_argument("--samples", type=int, choices=range(1, 17), default=SAMPLES)
    parser.add_argument("--require-depth-two", action="store_true")
    args = parser.parse_args()
    report = {"passed": False, "phase": "readiness"}
    try:
        compare(args, report)
    except HTTPError as error:
        report["http_status"] = error.code
    except Exception as error:
        report["error_type"] = type(error).__name__
    with args.out.open("x") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    raise SystemExit(not report["passed"])
