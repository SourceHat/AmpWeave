"""Diagnose empty Inkling responses without recording generated text."""

import argparse
import json
from pathlib import Path
from time import monotonic
from urllib.request import Request, urlopen

from benchmark_native import launch, port
from long_panel import KEYS, SHAPES, document, grade
from smoke_native import MODEL


def stream_case(api, tokenizer, prompt, words, limit, *, timeout=540):
    body = json.dumps({
        "model": MODEL, "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "seed": 100, "max_tokens": limit, "reasoning_effort": "none",
        "stream": True, "stream_options": {"include_usage": True},
    }).encode()
    request = Request(f"http://127.0.0.1:{api}/v1/chat/completions", data=body,
                      headers={"Content-Type": "application/json"})
    visible, reasoning = [], []
    start = monotonic()
    usage = first_reasoning = first_visible = finish = None
    done = False
    with urlopen(request, timeout=timeout) as response:
        for line in response:
            if monotonic() - start > timeout:
                raise TimeoutError("stream wall deadline")
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            frame = json.loads(data)
            if "error" in frame:
                raise RuntimeError("stream execution failed")
            if frame.get("usage"):
                usage = frame["usage"]
            for choice in frame.get("choices", []):
                delta = choice.get("delta", {})
                if text := delta.get("reasoning_content"):
                    if first_reasoning is None and text.strip():
                        first_reasoning = monotonic() - start
                    reasoning.append(text)
                if text := delta.get("content"):
                    if first_visible is None and text.strip():
                        first_visible = monotonic() - start
                    visible.append(text)
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
    if not done or usage is None or finish is None:
        raise ValueError("stream did not complete with usage")
    answer = "".join(visible)
    retrieved, sequence = grade(answer, words)
    return {
        "input": usage["prompt_tokens"], "generated": usage["completion_tokens"],
        "cached": usage.get("prompt_tokens_details", {}).get("cached_tokens", 0),
        "reasoning_retokenized": len(tokenizer.encode("".join(reasoning), add_special_tokens=False).ids),
        "visible_retokenized": len(tokenizer.encode(answer, add_special_tokens=False).ids),
        "first_reasoning_s": first_reasoning, "first_visible_s": first_visible,
        "retrieval": retrieved, "visible_sequence": sequence, "finish": finish,
    }


def retrieval_text(doc):
    archive, _ = doc.text.rsplit("End of the archive.", 1)
    return (archive + "End of the archive. Read the verification words at " + ", ".join(KEYS)
            + ". Reply with only those three words in that order, separated by commas.")


def cases_for(tokenizer):
    a, b = [document(tokenizer, 16384, seed, words) for seed, words in SHAPES]
    small = document(tokenizer, 2048, *SHAPES[1])
    return [
        ("joint_96", a.text, a.words, 96),
        ("joint_512", a.text, a.words, 512),
        ("retrieval_16k", retrieval_text(b), b.words, 256),
        ("retrieval_2k", retrieval_text(small), small.words, 256),
    ]


def run(args):
    from tokenizers import Tokenizer

    report = {"state": "preparing", "arms": {}}

    def save():
        tmp = args.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2) + "\n")
        tmp.replace(args.out)

    save()
    try:
        tokenizer = Tokenizer.from_file(str(args.checkpoint / "tokenizer.json"))
        tokenizer.no_truncation()
        tokenizer.no_padding()
        cases = cases_for(tokenizer)
    except Exception as error:
        report.update(state="failed", phase="fixtures", error=type(error).__name__)
        save()
        return 1
    report["state"] = "running"
    for arm, native in (("control", False), ("ampweave", True)):
        report.update(active=arm, case=None)
        rows = report["arms"][arm] = {}
        save()
        try:
            api = port()
            with launch(args, native, api) as load:
                rows["load_s"] = load
                for name, prompt, words, limit in cases:
                    report["case"] = name
                    save()
                    rows[name] = stream_case(api, tokenizer, prompt, words, limit)
                    save()
        except Exception as error:
            report.update(state="failed", error=type(error).__name__)
            save()
            return 1
    report.update(state="complete", active=None, case=None)
    save()
    return 0


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("engine", "checkpoint", "control", "control-python", "control-server", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--cuda-lib", default="/usr/local/cuda-13.1/lib64")
    args = cli.parse_args()
    if args.out.exists():
        cli.error("report already exists")
    args.long = False
    args.gpu_greedy = True
    raise SystemExit(run(args))
