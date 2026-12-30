"""Check a local AmpWeave chat server with synthetic, verifiable prompts."""

import argparse
from http.client import HTTPConnection, HTTPException
import json
import os
import re
from time import monotonic, sleep


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def request(port, path, body=None):
    headers = {"Content-Type": "application/json"}
    if token := os.environ.get("AMPWEAVE_API_TOKEN"):
        headers["Authorization"] = "Bearer " + token
    connection = HTTPConnection("127.0.0.1", port, timeout=180)
    try:
        data = json.dumps(body).encode() if body is not None else None
        connection.request("POST" if data else "GET", path, data, headers)
        response = connection.getresponse()
        require(response.status == 200, f"{path}: HTTP {response.status}")
        if body and body.get("stream"):
            require(response.getheader("Content-Type", "").startswith("text/event-stream"),
                    "expected an event stream")
            parts, endings = [], []
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    require(endings == ["stop"], "incomplete stream")
                    return "".join(parts)
                event = json.loads(payload)
                require("error" not in event, "stream error")
                for choice in event["choices"]:
                    parts.append(choice["delta"].get("content") or "")
                    if choice.get("finish_reason"):
                        endings.append(choice["finish_reason"])
            raise ValueError("missing [DONE]")
        raw = response.read()
        return raw.decode() if path in ("/readyz", "/metrics") else json.loads(raw)
    finally:
        connection.close()


def counters(port):
    metrics = request(port, "/metrics")
    values = dict(re.findall(r"^ampweave_(\w+) (\d+)$", metrics, re.M))
    return {key: int(values[key]) for key in (
        "draft_proposed_tokens_total", "draft_accepted_tokens_total", "requests_total",
        "active", "queued", "draft_depth_tokens", "prompt_lookup_proposed_tokens_total",
        "generated_lookup_proposed_tokens_total",
    )}


def idle_counters(port):
    # Slot retirement can follow the final SSE frame by one scheduler tick.
    deadline = monotonic() + 2
    while True:
        current = counters(port)
        if current["active"] == current["queued"] == 0:
            return current
        require(monotonic() < deadline, "use an idle, dedicated endpoint")
        sleep(0.05)


def run(port, model, drafts, copy_draft=False):
    request(port, "/readyz")
    models = request(port, "/v1/models")["data"]
    require(any(row["id"] == model for row in models), "model not advertised")
    tested = []

    def chat(text, *, stream=False, **kwargs):
        body = {
            "model": model, "messages": [{"role": "user", "content": text}],
            "temperature": 0, "max_tokens": 256, "stream": stream, **kwargs,
        }
        result = request(port, "/v1/chat/completions", body)
        if stream:
            return result.strip()
        choice, = result["choices"]
        require(choice["finish_reason"] == "stop", "incomplete completion")
        return choice["message"]["content"].strip()

    expected = {"ok": True, "number": 37}
    schema = {
        "type": "object", "additionalProperties": False, "required": ["ok", "number"],
        "properties": {"ok": {"type": "boolean"}, "number": {"type": "integer"}},
    }
    formats = [
        {"type": "json_object"},
        {"type": "json_schema", "json_schema": {"name": "answer", "strict": True, "schema": schema}},
    ]
    for fmt in formats:
        for stream in (False, True):
            raw = chat('Reply with exactly this JSON: {"ok":true,"number":37}',
                       response_format=fmt, stream=stream, max_tokens=60)
            obj = json.loads(raw)
            require(obj == expected and obj["ok"] is True and type(obj["number"]) is int,
                    "incorrect JSON result")
            tested.append(fmt["type"] + ("_stream" if stream else ""))
    report = {"model": model, "checks": tested}
    if drafts or copy_draft:
        text = "Copy this list exactly. Return only the comma-separated numbers:\n" + ", ".join(
            map(str, range(1, 21)))
        before = idle_counters(port)
        answer = chat(text, reasoning_effort="none", seed=131)
        middle = idle_counters(port)
        control = chat(text, reasoning_effort="none", seed=131, speculative_decoding=False,
                       cache_salt="draft-control")
        after = idle_counters(port)
        proposed = middle["draft_proposed_tokens_total"] - before["draft_proposed_tokens_total"]
        accepted = middle["draft_accepted_tokens_total"] - before["draft_accepted_tokens_total"]
        require(after["requests_total"] - before["requests_total"] == 2,
                "concurrent traffic invalidates the counter comparison")
        require(0 < accepted <= proposed, "no accepted speculative tokens")
        require(after["draft_proposed_tokens_total"] == middle["draft_proposed_tokens_total"],
                "control request proposed tokens")
        require(answer == control and re.findall(r"\d+", answer) == list(map(str, range(1, 21))),
                "incorrect count or draft/control mismatch")
        report.update(proposed=proposed, accepted=accepted)
        tested.append("greedy_draft_parity")
        if copy_draft:
            # Early decode has no matching history. Later rows can copy the list.
            lookups = sum(middle[key] - before[key] for key in (
                "prompt_lookup_proposed_tokens_total", "generated_lookup_proposed_tokens_total"))
            require(before["draft_depth_tokens"] == 5, "expected DSpark5 fallback depth")
            require(0 < lookups < proposed and lookups % 3 == 0,
                    "expected both three-token copies and neural proposals")
            report.update(copy_proposed=lookups, neural_proposed=proposed - lookups)
            tested.append("copy_and_dspark_fallback")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, default=8000)
    cli.add_argument("--model", required=True)
    cli.add_argument("--drafts", action="store_true", help="check draft parity on an idle server")
    cli.add_argument("--copy-draft", action="store_true",
                     help="check lookup hits and DSpark5 fallback on a single-slot DeepSeek server")
    args = cli.parse_args()
    start = monotonic()
    try:
        result = run(args.port, args.model, args.drafts, args.copy_draft)
    except (HTTPException, OSError, ValueError, TypeError, KeyError, IndexError) as error:
        cli.exit(1, f"Chat check failed: {error}\n")
    print(json.dumps(dict(result, elapsed_s=round(monotonic() - start, 3)), indent=2))
