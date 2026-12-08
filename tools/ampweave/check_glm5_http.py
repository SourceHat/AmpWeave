"""Verify native GLM5 serving using synthetic requests and numeric receipts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
from threading import Barrier
from time import monotonic, sleep
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def check(port, model, slots, result):
    base = f"http://127.0.0.1:{port}"

    def request(path, payload=None, timeout=120):
        if payload is None:
            return urlopen(base + path, timeout=timeout)
        return urlopen(Request(
            base + path, data=json.dumps(payload).encode(),
            headers={"content-type": "application/json"},
        ), timeout=timeout)

    def metrics():
        with request("/metrics", timeout=4) as stream:
            return {k: int(v) for k, v in (line.decode().split() for line in stream)}

    def chat(text, **extra):
        return {
            "model": model, "messages": [{"role": "user", "content": text}],
            "temperature": 0, "max_tokens": 18, "enable_thinking": False, **extra,
        }

    def complete(payload):
        with request("/v1/chat/completions", payload) as stream:
            return json.load(stream)

    def contents(choice, key):
        return bool(re.search(r"\b" + re.escape(key) + r"\b", choice or "", re.I))

    def retrieve(key, extended=False):
        prompt = (
            f"{key} is the archive keyword.\n" + "The page has a table and a blue folder.\n" * 115
            + ("This is a supplemental note.\n" * 30 if extended else "")
            + "What is the archive keyword? Answer with the keyword only."
        )
        started = monotonic()
        response = complete(chat(prompt))
        choice, usage = response["choices"][0], response["usage"]
        answer = choice["message"]["content"]
        return answer, {
            "correct": contents(answer, key),
            "prompt_tokens": usage["prompt_tokens"],
            "completion_tokens": usage["completion_tokens"],
            "cached_tokens": usage["prompt_tokens_details"]["cached_tokens"],
            "elapsed_s": monotonic() - started,
        }

    with request("/v1/models") as stream:
        result["served_model"] = [item["id"] for item in json.load(stream)["data"]] == [model]
    before = metrics()
    result["kv_pages_at_readiness"] = sum(v for k, v in before.items() if k.startswith("ampweave_kv_pages{"))
    cold_text, result["cold"] = retrieve("sundial")
    restored_text, result["restored"] = retrieve("sundial")
    _, result["extended"] = retrieve("sundial", True)
    result["same_answer"] = cold_text == restored_text

    barrier = Barrier(slots)

    def paired(key):
        barrier.wait(timeout=20)
        return retrieve(key)[1]

    keys = ("cobalt", "tamarind", "acacia", "quartz", "lantern", "harbor", "pebble", "cypress")
    peak = 0
    with ThreadPoolExecutor(max_workers=slots) as pool:
        jobs = [pool.submit(paired, key) for key in keys[:slots]]
        while not all(job.done() for job in jobs):
            peak = max(peak, metrics()["ampweave_active"])
            sleep(0.25)
        result["concurrent"] = [job.result() for job in jobs]
    result["peak_active"] = peak

    streamed = ""
    end, usage = False, False
    payload = chat("What is seven plus five? Answer just 12.", stream=True,
                   stream_options={"include_usage": True})
    start = monotonic()
    with request("/v1/chat/completions", payload) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                end = True
                break
            event = json.loads(line[6:])
            usage |= bool(event.get("usage"))
            for choice in event["choices"]:
                streamed += choice["delta"].get("content") or ""
    result["stream"] = {"done": end, "usage": usage, "correct": contents(streamed, "12"),
                        "elapsed_s": monotonic() - start}

    thought = complete(chat("What is 37 times 17?", reasoning_effort="low",
                            enable_thinking=True, max_tokens=96))
    message = thought["choices"][0]["message"]
    result["reasoning"] = {"separate": bool(message.get("reasoning_content")),
                           "correct": contents(message.get("content"), "629")}

    tool = {"type": "function", "function": {
        "name": "add_numbers", "description": "Add two integers.",
        "parameters": {"type": "object", "properties": {"a": {"type": "integer"},
                       "b": {"type": "integer"}}, "required": ["a", "b"]},
    }}
    tool_request = chat("Call add_numbers with a=219 and b=542. Use the tool.",
                        max_tokens=160, tools=[tool])
    tool_reply = complete(tool_request)["choices"][0]
    calls = tool_reply["message"].get("tool_calls") or []
    valid = (tool_reply["finish_reason"] == "tool_calls" and len(calls) == 1
             and calls[0]["function"]["name"] == "add_numbers"
             and json.loads(calls[0]["function"]["arguments"]) == {"a": 219, "b": 542})
    result["tool"] = {"typed_call": valid, "round_trip": False}
    if valid:
        tool_request["messages"].extend([
            {"role": "assistant", "content": tool_reply["message"]["content"], "tool_calls": calls},
            {"role": "tool", "tool_call_id": calls[0]["id"], "content": "761"},
        ])
        followup = complete(tool_request)["choices"][0]["message"]
        result["tool"]["round_trip"] = contents(followup["content"], "761")

    result["failed_requests"] = metrics()["ampweave_failed_total"] - before["ampweave_failed_total"]
    result["passed"] = (
        result["served_model"] and result["same_answer"] and peak == slots
        and all(v["correct"] for v in (result["cold"], result["restored"], result["extended"],
                                      *result["concurrent"]))
        and result["cold"]["cached_tokens"] == 0
        and result["restored"]["cached_tokens"] == result["extended"]["cached_tokens"] > 0
        and all(result["stream"][k] for k in ("done", "usage", "correct"))
        and all(result["reasoning"].values()) and all(result["tool"].values())
        and result["failed_requests"] == 0
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--slots", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = {"passed": False}
    try:
        check(args.port, args.model, args.slots, report)
    except HTTPError as err:
        report["http_error"] = err.code
    except Exception as err:
        report["error_type"] = type(err).__name__
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    raise SystemExit(not report["passed"])
