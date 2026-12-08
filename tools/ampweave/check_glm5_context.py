"""Check retrieval and prefix restoration near a configured GLM context limit."""

import argparse
import json
from pathlib import Path
import re
from time import monotonic
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from long_panel import document
from tokenizers import Tokenizer


WORDS = ("woodlark", "sundial", "tamarind")


def check(args, result, save):
    tokenizer = Tokenizer.from_file(str(args.checkpoint / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    fixture = document(tokenizer, args.tokens, 1747, WORDS)
    # Keep the markers and the tail position from the common long-context panel.
    text = fixture.text[:fixture.text.index("End of the archive.")]
    text += "End of the archive. Give the three verification words in key order, with no other text."
    prompt_tokens = len(tokenizer.encode(text, add_special_tokens=False).ids)
    result["fixture_tokens"] = prompt_tokens
    result["anchor_depths"] = fixture.depths
    if args.fixture_only:
        result["passed"] = abs(prompt_tokens - args.tokens) <= 256
        return
    base = f"http://127.0.0.1:{args.port}"
    with urlopen(base + "/v1/models", timeout=4) as response:
        assert [row["id"] for row in json.load(response)["data"]] == [args.model]

    def retrieve(prompt):
        body = json.dumps({
            "model": args.model, "messages": [{"role": "user", "content": prompt}],
            "enable_thinking": False, "temperature": 0, "max_tokens": 48,
        }).encode()
        start = monotonic()
        with urlopen(Request(base + "/v1/chat/completions", data=body,
                             headers={"Content-Type": "application/json"}),
                     timeout=args.timeout) as response:
            row = json.load(response)
        choice = row["choices"][0]
        text = choice["message"].get("content") or ""
        usage = row["usage"]
        correct = bool(re.search(r"\b" + r"\b.*?\b".join(WORDS) + r"\b", text, re.I | re.S))
        return text, {
            "correct": correct, "elapsed_s": monotonic() - start,
            "prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"],
            "cached_tokens": usage["prompt_tokens_details"]["cached_tokens"],
        }

    samples, answers = [], []
    result["samples"] = samples
    for phase, prompt in (
        ("cold", text), ("repeat", text), ("extension", text + "\nUse lowercase words."),
    ):
        result["phase"] = phase
        save()
        text_out, measurement = retrieve(prompt)
        answers.append(text_out)
        samples.append(measurement)
    cold, repeat, extension = samples
    result["exact_repeat"] = answers[0] == answers[1]
    result["passed"] = (
        result["exact_repeat"] and all(row["correct"] for row in samples)
        and abs(cold["prompt_tokens"] - args.tokens) <= 256 and cold["cached_tokens"] == 0
        and repeat["cached_tokens"] == extension["cached_tokens"] > cold["prompt_tokens"] - 512
    )
    result["phase"] = "done"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8197)
    parser.add_argument("--model", default="glm-5.3-flash")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=524_032)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fixture-only", action="store_true")
    args = parser.parse_args()
    result = {"target_tokens": args.tokens, "passed": False, "phase": "fixture"}

    def save():
        tmp = args.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2) + "\n")
        tmp.replace(args.out)

    try:
        check(args, result, save)
    except HTTPError as error:
        result["http_status"] = error.code
    except Exception as error:
        result["error_type"] = type(error).__name__
    save()
    raise SystemExit(not result["passed"])
