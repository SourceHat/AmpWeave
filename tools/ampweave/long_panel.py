"""Compare matched long requests without treating hidden output as a speed win."""

import argparse
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from hashlib import file_digest
import json
from math import isfinite
from pathlib import Path
from random import Random
import re
from statistics import median
from time import monotonic
from urllib.request import urlopen

from benchmark_native import control_payload, launch, port, request
from smoke_native import MODEL, request_json


OUTPUT = 96
PAGE = 256
KEYS = ("KQ17", "KQ38", "KQ61")
SHAPES = ((4107, ("woodlark", "tamarind", "sundial")),
          (8109, ("snowdrop", "cardamom", "millstone")))
SITES = ("an orchard", "the river bank", "a stone bridge", "a shaded field",
         "the railway yard", "a hilltop garden")
ITEMS = ("a grey umbrella", "a small notebook", "a copper bowl", "two seed packets",
         "a weathered lamp", "a paper parcel", "a wooden compass")
NOTES = ("Rain started before dusk.", "The shelves were still dry.",
         "Someone marked the parcel for Monday.", "No one returned before lunch.",
         "The window was open for an hour.", "There was no wind that afternoon.")


@dataclass(frozen=True, repr=False)
class Document:
    seed: int
    text: str
    words: tuple
    tokens: int
    depths: tuple


def document(tokenizer, target, seed, words):
    rng = Random(seed)
    lead = (f"Read archive {seed}. Find the verification words in the records keyed "
            + ", ".join(KEYS) + ". Ordinary entries contain no verification words.\n")
    marks = [f"Archive record {key}: the verification word is {word}.\n"
             for key, word in zip(KEYS, words)]
    tail = ("End of the archive. Write the three verification words in key order, "
            "separated by commas. On the next line print the integers from 1 to 400 "
            "in order, separated by spaces. Do not explain.\n")
    budget = target - 40 - len(tokenizer.encode(lead + "".join(marks) + tail, add_special_tokens=False).ids)
    records = "".join(
        f"Ordinary entry {i:05d}: they found {rng.choice(ITEMS)} near {rng.choice(SITES)}. "
        f"{rng.choice(NOTES)}\n"
        for i in range(target // 15 + 100)
    )
    offsets = tokenizer.encode(records, add_special_tokens=False).offsets
    if len(offsets) <= budget:
        raise ValueError("synthetic filler did not reach the requested length")
    fractions = (12, 48, 86, 100)
    places = [budget * step // 100 for step in fractions]
    if target < 4096:
        # Account for the header and preceding markers in the short fixture.
        for i, step in enumerate(fractions[:-1]):
            prefix = len(tokenizer.encode(lead + "".join(marks[:i]), add_special_tokens=False).ids)
            places[i] = (target - 40) * step // 100 - prefix
    cuts = [records.rfind("\n", 0, offsets[at][0]) + 1 for at in places]
    parts = [lead]
    previous = 0
    for end, marker in zip(cuts, [*marks, tail]):
        parts.extend((records[previous:end], marker))
        previous = end
    text = "".join(parts)
    encoded = tokenizer.encode(text, add_special_tokens=False)
    token_count = len(encoded.ids)
    offsets = [start for start, _ in encoded.offsets]
    depths = tuple(bisect_left(offsets, text.index(mark)) for mark in marks)
    if abs(token_count - target) > 128 or any(
        abs(depth / token_count - step / 100) > .025 for depth, step in zip(depths, fractions)
    ):
        raise ValueError("fixture length or anchor depth did not match the panel")
    return Document(seed, text, words, token_count, depths)


def grade(content, words):
    end = 0
    for word in words:
        found = re.search(r"\b" + re.escape(word) + r"\b", content[end:], re.IGNORECASE)
        if found is None:
            return False, 0
        end += found.end()
    numbers = re.findall(r"\b[0-9]+\b", content[end:])
    count = 0
    for index, number in enumerate(numbers, 1):
        if number != str(index):
            break
        count += 1
    return True, count


def run_request(api, native, doc, tokenizer, timeout):
    body = {"model": MODEL, "messages": [{"role": "user", "content": doc.text}],
            "temperature": 0, "seed": 100, "max_tokens": OUTPUT, "reasoning_effort": "none"}
    start = monotonic()
    result = request_json(api, "/v1/chat/completions", body, timeout=timeout)
    wall = monotonic() - start
    usage = result["usage"]
    times = result["timings"] if native else result["inkling_metrics"]
    ttft = (times["prefill_ms"] + times["prefill_wait_ms"]) / 1000 if native else times["ttft_seconds"]
    decode = times["decode_ms"] / 1000 if native else times["decode_seconds"]
    content = result["choices"][0]["message"].get("content") or ""
    retrieval, sequence = grade(content, doc.words)
    n = usage["completion_tokens"]
    return {
        "input": usage["prompt_tokens"], "output": n,
        "cached": usage.get("prompt_tokens_details", {}).get("cached_tokens", 0),
        "visible_tokens": len(tokenizer.encode(content, add_special_tokens=False).ids),
        "retrieval": retrieval, "visible_sequence": sequence,
        "wall_s": wall, "ttft_s": ttft,
        "decode_tps": (n - 1) / decode if n > 1 and decode > 0 and isfinite(decode) else None,
    }


def useful(row, target, warm):
    cached_ok = row["cached"] >= row["input"] - PAGE if warm else not row["cached"]
    speed = row["decode_tps"]
    return (abs(row["input"] - target) <= PAGE and row["output"] == OUTPUT
            and row["visible_tokens"] >= 4 * OUTPUT // 5
            and row["retrieval"] and row["visible_sequence"] >= 16
            and speed is not None and speed > 0 and isfinite(speed) and cached_ok)


def assess(control, candidate, target):
    result = {}
    for phase, warm in (("cold", False), ("parallel", True)):
        a, b = control[phase], candidate[phase]
        valid = len(a) == len(b) == len(SHAPES) and all(
            x["input"] == y["input"] and useful(x, target, warm) and useful(y, target, warm)
            for x, y in zip(a, b)
        )
        if warm:
            speeds = [control["parallel_wall_tps"], candidate["parallel_wall_tps"]]
            valid = valid and all(x > 0 and isfinite(x) for x in speeds) and all(
                side.get("parallel_active_peak") == len(SHAPES)
                and [row["input"] for row in side["cold"]] == [row["input"] for row in side["parallel"]]
                for side in (control, candidate)
            )
        elif valid:
            speeds = [median(row["decode_tps"] for row in side) for side in (a, b)]
        result[phase + "_comparable"] = valid
        result[phase + "_relative_gain"] = speeds[1] / speeds[0] - 1 if valid else None
    return result


def bracket(before, after):
    result = {}
    for phase in ("cold", "parallel"):
        valid = before[phase + "_comparable"] and after[phase + "_comparable"]
        result[phase + "_comparable"] = valid
        key = phase + "_relative_gain"
        result[key] = min(before[key], after[key]) if valid else None
    return result


def matched(comparison):
    return comparison["cold_comparable"] and comparison["parallel_comparable"]


def active_requests(api, native):
    metric = b"ampweave_active" if native else b"meshify_inkling_cache_active_jobs"
    try:
        with urlopen(f"http://127.0.0.1:{api}/metrics", timeout=1) as response:
            for line in response:
                if line.startswith(metric + b" "):
                    return int(line.partition(b" ")[2])
    except (OSError, ValueError):
        pass
    return 0


def measure(args, native, docs, tokenizer, progress):
    api = port()
    with launch(args, native, api) as load_s:
        request(api, native, "Warmup.", 12, 40)

        def call(doc):
            return run_request(api, native, doc, tokenizer, args.timeout)

        cold = []
        for doc in docs:
            cold.append(call(doc))
            progress(cold)

        def timed_call(doc):
            result = call(doc)
            return result, monotonic()

        peak = 0
        with ThreadPoolExecutor(2) as pool:
            start = monotonic()
            futures = [pool.submit(timed_call, doc) for doc in docs]
            pending = set(futures)
            while pending:
                _, pending = wait(pending, timeout=.25)
                if pending and peak < len(futures):
                    peak = max(peak, active_requests(api, native))
            parallel, ends = zip(*(future.result() for future in futures))
            combined = sum(row["output"] for row in parallel) / (max(ends) - start)
    return {"load_s": load_s, "cold": cold, "parallel": parallel,
            "parallel_active_peak": peak, "parallel_wall_tps": combined}


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def main(args):
    from tokenizers import Tokenizer

    report = {"state": "preparing", "target": args.tokens}

    def save():
        tmp = args.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2) + "\n")
        tmp.replace(args.out)

    if args.control is not None:
        for name in ("tokenizer.json", "chat_template.jinja"):
            if digest(args.checkpoint / name) != digest(args.control / name):
                raise ValueError(f"the control and candidate have different {name}")
    tokenizer = Tokenizer.from_file(str(args.checkpoint / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    docs = [document(tokenizer, args.tokens, seed, words) for seed, words in SHAPES]
    report["fixtures"] = [
        {"seed": d.seed, "text_tokens": d.tokens, "anchor_tokens": d.depths, "bytes": len(d.text)}
        for d in docs
    ]
    if args.fixture_only:
        report["state"] = "fixtures_verified"
        save()
        return 0
    report["artifact_sha256"] = {
        "engine": digest(args.engine),
        "candidate_seal": digest(args.checkpoint / "snapshot.lock.json"),
    }
    if args.control_engine is not None:
        report["artifact_sha256"]["control_engine"] = digest(args.control_engine)
    else:
        report["control_payload"] = control_payload(args.control, 8.29)
        report["artifact_sha256"].update(
            control_index=digest(args.control / "model.safetensors.index.json"),
            control_entrypoint=digest(args.control_server),
        )
    args.long = args.tokens + PAGE + OUTPUT > 65536
    args.gpu_greedy = True
    report.update(state="running", arms={}, bracketed=False)

    def arm(name, candidate):
        report.update(active=name, progress=[])
        save()

        def progress(rows):
            report["progress"] = rows
            save()

        try:
            settings = argparse.Namespace(**vars(args))
            if not candidate and args.control_engine is not None:
                settings.engine = args.control_engine
            native = candidate or args.control_engine is not None
            report["arms"][name] = measure(settings, native, docs, tokenizer, progress)
        except Exception as error:
            report.update(state="failed", error=type(error).__name__)
            save()
            return False
        save()
        return True

    if not (arm("control", False) and arm("ampweave", True)):
        return 1
    runs = report["arms"]
    results = assess(runs["control"], runs["ampweave"], args.tokens)
    if args.bracket_control:
        report["comparison_before"] = results
        if matched(results):
            if not arm("control_after", False):
                return 1
            after = assess(runs["control_after"], runs["ampweave"], args.tokens)
            report.update(comparison_after=after, bracketed=True)
            results = bracket(results, after)
        else:
            # A second control cannot make an invalid first comparison scoreable.
            results = {key: False if key.endswith("_comparable") else None for key in results}
    del report["progress"]
    comparable = matched(results)
    report.update(state="measured" if comparable else "diagnostic", active=None, comparison=results)
    save()
    return 0 if comparable else 1


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    controls = cli.add_mutually_exclusive_group(required=True)
    controls.add_argument("--control", type=Path, help="Pinned EXL3 checkpoint and control server")
    controls.add_argument("--control-engine", type=Path, help="Compare two AmpWeave builds of the same checkpoint")
    for name in ("engine", "control-python", "control-server"):
        cli.add_argument(f"--{name}", type=Path)
    cli.add_argument("--tokens", type=int, default=16384)
    cli.add_argument("--timeout", type=int, default=3600)
    cli.add_argument("--cuda-lib", default="/usr/local/cuda-13.1/lib64")
    cli.add_argument("--fixture-only", action="store_true")
    cli.add_argument("--bracket-control", action="store_true",
                     help="Repeat the control after a comparable first pair and use the smaller gains")
    args = cli.parse_args()
    if not 8192 <= args.tokens <= 475000:
        cli.error("--tokens must be between 8192 and 475000")
    if not args.fixture_only and not args.engine:
        cli.error("measurement needs --engine")
    if not args.fixture_only and args.control and not (args.control_python and args.control_server):
        cli.error("an EXL3 control needs --control-python and --control-server")
    if args.out.exists():
        cli.error("benchmark output already exists")
    raise SystemExit(main(args))
