"""Check the isolated native HY4 endpoint without recording prompts or replies."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def check(args):
    base = f"http://127.0.0.1:{args.port}"
    start = time.monotonic()

    def get(path):
        with urlopen(base + path, timeout=3) as r:
            return json.load(r)

    def chat(messages, **opts):
        body = {"model": args.model, "messages": messages, "temperature": 0, **opts}
        request = Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                          {"Content-Type": "application/json"})
        with urlopen(request, timeout=300) as r:
            if not body.get("stream"):
                return json.load(r)
            frames = [line[6:].strip() for line in r if line.startswith(b"data: ")]
            assert frames and frames[-1] == b"[DONE]"
            return [json.loads(f) for f in frames[:-1]]

    deadline = start + 900
    while True:
        try:
            if (get("/health").get("status") == "ready"
                    and [x["id"] for x in get("/v1/models")["data"]] == [args.model]):
                break
        except (URLError, ValueError):
            pass
        if time.monotonic() >= deadline:
            raise TimeoutError("HY4 listener did not become ready")
        time.sleep(2)
    ready_seconds = time.monotonic() - start

    def answer(body):
        choice, = body["choices"]
        usage = body["usage"]
        return choice["message"]["content"], usage["prompt_tokens_details"]["cached_tokens"], usage["prompt_tokens"]

    def query(content, **opts):
        return chat([{"role": "user", "content": content}], **opts)

    memo = "The archive name is moss-7142.\n"
    filler = "\n".join(f"Archive entry {i:03d} was inspected and cataloged." for i in range(80))
    content = f"{memo}{filler}\nWhat is the archive name? Reply only with the name."
    cold, warm = [answer(query(content, max_tokens=24, cache_salt="probe-repeat")) for _ in range(2)]
    isolated = answer(query(content, max_tokens=24, cache_salt="probe-isolated"))
    cached = cold[1] == 0 and warm[1] >= 256 and isolated[1] == 0
    exact = cold[0] == warm[0] == isolated[0] and "moss-7142" in cold[0].lower()

    nums = [113, 251, 337, 469]
    with ThreadPoolExecutor(max_workers=len(nums)) as pool:
        answers = list(pool.map(
            lambda n: answer(query(f"Write only the exact number {n}.", max_tokens=20))[0],
            nums,
        ))
    concurrent = sum(bool(re.search(rf"\b{n}\b", text or "")) for n, text in zip(nums, answers))

    frames = query("What is 13 plus 9? Think briefly and give the result.", max_tokens=160,
                   reasoning_effort="high", stream=True, stream_options={"include_usage": True})
    deltas = [c.get("delta", {}) for f in frames for c in f.get("choices", [])]
    reasoned = any(d.get("reasoning_content") for d in deltas)
    visible = "".join(d.get("content", "") or "" for d in deltas)
    thought = reasoned and bool(re.search(r"\b22\b", visible)) and ":opensource" not in visible

    schema = [{"type": "function", "function": {
        "name": "record_example",
        "description": "Record a number in this synthetic example.",
        "parameters": {"type": "object", "properties": {"count": {"type": "integer"}},
                       "required": ["count"], "additionalProperties": False},
    }}]
    tools = query("Call record_example with count 7. Use the offered function.", tools=schema,
                  max_tokens=128, parallel_tool_calls=False)
    choice, = tools["choices"]
    calls = choice["message"].get("tool_calls", [])
    tool_ok = (choice["finish_reason"] == "tool_calls" and len(calls) == 1
               and calls[0]["function"]["name"] == "record_example"
               and json.loads(calls[0]["function"]["arguments"]) == {"count": 7})
    def invalid_draft(**kwargs):
        try:
            query("One token.", max_tokens=4, dfly2=True, **kwargs)
            return False
        except HTTPError as e:
            return e.code == 400

    if args.with_dfly2:
        fields = ("draft_proposed_tokens_total", "draft_accepted_tokens_total",
                  "draft_rounds_total", "decode_us_total")

        def read_counters():
            with urlopen(base + "/metrics", timeout=3) as r:
                values = {key: int(val) for line in r.read().decode().splitlines()
                          for key, _, val in [line.partition(" ")]
                          if key in {"ampweave_" + name for name in fields}}
            return [values["ampweave_" + name] for name in fields]

        prompts = [
            "List the integers from 11 up to 75, separated by commas. Include each once.",
            "Write a short, three-paragraph explanation of why shadows move across a sundial.",
        ]

        def trial(mode, salt):
            before = read_counters()
            with ThreadPoolExecutor(max_workers=2) as pool:
                rows = list(pool.map(
                    lambda i: query(prompts[i], dfly2=mode, cache_salt=f"{salt}-{i}", max_tokens=100),
                    range(2),
                ))
            after = read_counters()
            for row in rows:
                assert row["usage"]["completion_tokens"] >= 16
            return rows, dict(zip(fields, (a - b for a, b in zip(after, before, strict=True))))

        a, control1 = trial(False, "plain-a")
        b, candidate = trial(True, "b6")
        c, control2 = trial(False, "plain-c")
        comparable = lambda rows: [(r["choices"][0]["message"], r["choices"][0]["finish_reason"],
                                    r["usage"]["completion_tokens"]) for r in rows]
        parity = comparable(a) == comparable(b) == comparable(c)
        draft_pass = (
            parity and invalid_draft(temperature=0.7)
            and control1[fields[0]] == control2[fields[0]] == 0
            and candidate[fields[0]] >= 6 and 0 < candidate[fields[1]] <= candidate[fields[0]]
        )
        draft_checks = {"draft_greedy_parity": parity, "draft_candidate": candidate,
                        "draft_controls": [control1, control2]}
    else:
        draft_pass = invalid_draft()
        draft_checks = {"unsupported_draft_rejected": draft_pass}
    return {
        "passed": exact and cached and concurrent == 4 and thought and tool_ok and draft_pass,
        "ready_seconds": ready_seconds, "prompt_tokens": cold[2],
        "repeat_cached_tokens": warm[1], "isolated_cached_tokens": isolated[1],
        "restored_reply_exact": exact, "prefix_reuse_and_isolation": cached,
        "concurrent_requests_correct": concurrent, "reasoning_stream_passed": thought,
        "typed_tool_passed": tool_ok, **draft_checks,
        "seconds": time.monotonic() - start,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--with-dfly2", action="store_true")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    try:
        data = check(args)
    except Exception as e:
        where = e.__traceback__
        while where.tb_next is not None:
            where = where.tb_next
        data = {"passed": False, "error_type": type(e).__name__,
                "line": where.tb_lineno, "site": where.tb_frame.f_code.co_name}
    with args.report.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    return int(not data["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
