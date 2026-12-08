"""Compare full-model cold prefill and exact last logits on two builds."""

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import median
import subprocess

from long_panel import SHAPES, digest, document


def arm(executable, checkpoint, inputs, lengths):
    run = subprocess.run(
        [executable, checkpoint], input=inputs, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True,
    )
    lines = iter(run.stdout.splitlines())
    ready, elapsed = next(lines).split()
    load = float(elapsed)
    if ready != "ready" or not isfinite(load) or load <= 0:
        raise ValueError("invalid load measurement")
    measurements, logits = [], []
    for expected, line in zip(lengths, lines, strict=True):
        tag, tokens, elapsed, fingerprint = line.split()
        elapsed = float(elapsed)
        if (tag != "prefill" or int(tokens) != expected or not isfinite(elapsed)
                or elapsed <= 0 or len(bytes.fromhex(fingerprint)) != 32):
            raise ValueError("invalid prefill measurement")
        measurements.append({"tokens": expected, "seconds": elapsed})
        logits.append(fingerprint)
    return {"load_s": load, "prefill": measurements}, logits


def run(args):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(args.checkpoint / "tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    docs = [document(tok, args.tokens, seed, words) for seed, words in SHAPES]
    ids = [tok.encode(doc.text, add_special_tokens=False).ids for doc in docs]
    inputs = "".join(" ".join(map(str, seq)) + "\n" for seq in ids)
    lengths = [len(seq) for seq in ids]
    report = {"state": "running", "arms": {}, "artifact_sha256": {
        "candidate": digest(args.candidate),
        "control": digest(args.control),
        "checkpoint_seal": digest(args.checkpoint / "snapshot.lock.json"),
    }}

    def save():
        tmp = args.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2) + "\n")
        tmp.replace(args.out)

    logits = []
    for label, exe in (("control_before", args.control), ("candidate", args.candidate),
                       ("control_after", args.control)):
        report["active"] = label
        save()
        try:
            receipt, scores = arm(exe, args.checkpoint, inputs, lengths)
        except Exception as error:
            report.update(state="failed", error=type(error).__name__)
            save()
            return 1
        report["arms"][label] = receipt
        logits.append(scores)
        save()
    exact = logits[0] == logits[1] == logits[2]
    a, b, c = [report["arms"][label]["prefill"] for label in
               ("control_before", "candidate", "control_after")]
    gains = [1 - y["seconds"] / min(x["seconds"], z["seconds"]) for x, y, z in zip(a, b, c)]
    report.update(
        state="measured" if exact else "parity_failure", active=None, exact_logits=exact,
        per_prompt_latency_reduction=gains if exact else None,
        median_latency_reduction=median(gains) if exact else None,
    )
    save()
    return 0 if exact else 1


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "candidate", "checkpoint", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--tokens", type=int, default=32768)
    args = cli.parse_args()
    if not 8192 <= args.tokens <= 65536:
        cli.error("tokens must be between 8192 and 65536")
    if args.out.exists():
        cli.error("report already exists")
    raise SystemExit(run(args))
