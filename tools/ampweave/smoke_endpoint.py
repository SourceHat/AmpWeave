"""Check a live Inkling endpoint while retaining only pass/fail and counters."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
from time import monotonic
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from smoke_native import request_json


def check(port, primary, alias, request_compat):
    checked = {}
    assert request_json(port, "/health")["status"] == "ready"
    ids = [model["id"] for model in request_json(port, "/v1/models")["data"]]
    checked["models_match"] = ids == [primary, alias]

    def payload(model, code):
        return {
            "model": model,
            "messages": [{
                "role": "user",
                "content": (f"The archive keyword is {code}. " +
                            "The blue folder belongs in the cabinet. " * 240 +
                            "What is the archive keyword? Reply with just the keyword."),
            }],
            "temperature": 0,
            "max_tokens": 512,
        }

    def completion(model, code, salt=None):
        start = monotonic()
        body = payload(model, code)
        if model is None:
            body.pop("model")
        if request_compat:
            body.update(enable_thinking=False, max_output_tokens=body.pop("max_tokens"))
        if salt is not None:
            body["cache_salt"] = salt
        out = request_json(port, "/v1/chat/completions", body, timeout=180)
        choice = out["choices"][0]
        response = choice["message"]["content"] or ""
        usage = out["usage"]
        return response, {
            "correct": re.search(r"\b" + code + r"\b", response, re.I) is not None,
            "canonical_model": out["model"] == primary,
            "prompt": usage["prompt_tokens"],
            "generated": usage["completion_tokens"],
            "visible_chars": len(response),
            "finish": choice["finish_reason"],
            "cached": usage.get("prompt_tokens_details", {}).get("cached_tokens", 0),
            "wall_s": monotonic() - start,
        }

    cold, checked["cold"] = completion(primary, "cedar")
    warm, checked["warm"] = completion(alias, "cedar")
    checked["same_output"] = cold == warm
    if request_compat:
        isolated, checked["isolated"] = completion(None, "cedar", "qualification")
        restored, checked["isolated_restore"] = completion(alias, "cedar", "qualification")
        checked["cache_salt_passed"] = (
            isolated == restored == cold
            and checked["isolated"]["cached"] == 0
            and checked["isolated_restore"]["cached"] > 0
            and checked["isolated"]["canonical_model"]
        )
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(completion, alias, "sequoia")
        second = pool.submit(completion, primary, "chestnut")
        checked["pair"] = [first.result()[1], second.result()[1]]

    stream = payload(alias, "hemlock")
    stream.update(stream=True, stream_options={"include_usage": True})
    request = Request(
        f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(stream).encode(),
        {"Content-Type": "application/json"},
    )
    content = []
    frames = 0
    done = False
    usage = False
    with urlopen(request, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            data = line[6:].strip()
            if data == b"[DONE]":
                done = True
                break
            chunk = json.loads(data)
            assert "error" not in chunk and chunk["model"] == primary
            frames += 1
            usage |= bool(chunk.get("usage"))
            content.extend(choice["delta"].get("content") or "" for choice in chunk["choices"])
    checked["stream"] = {
        "frames": frames, "done": done, "usage": usage,
        "correct": re.search(r"\bhemlock\b", "".join(content), re.I) is not None,
    }
    try:
        request_json(port, "/v1/chat/completions", payload("unknown-model", "cedar"))
        checked["unknown_model_code"] = 200
    except HTTPError as failure:
        checked["unknown_model_code"] = failure.code
    checked["passed"] = (
        checked["models_match"]
        and all(row["correct"] and row["canonical_model"]
                for row in [checked["cold"], checked["warm"], *checked["pair"]])
        and checked["cold"]["cached"] == 0 and checked["warm"]["cached"] > 0
        and checked["same_output"] and all(checked["stream"].values())
        and checked["unknown_model_code"] == 400
        and checked.get("cache_salt_passed", True)
    )
    return checked


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, required=True)
    cli.add_argument("--primary", required=True)
    cli.add_argument("--alias", required=True)
    cli.add_argument("--request-compat", action="store_true")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    try:
        result = check(args.port, args.primary, args.alias, args.request_compat)
    except Exception as failure:
        result = {"passed": False, "error_type": type(failure).__name__}
    with args.out.open("x") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    raise SystemExit(0 if result["passed"] else 1)
