"""Compare visible streaming speed on complete, exactly scored transcripts."""

import argparse
from array import array
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from random import Random
from statistics import median
import subprocess
import sys
from time import monotonic
from urllib.request import Request, urlopen

from benchmark_native import control_payload, launch, port
from long_panel import ITEMS, NOTES, PAGE, SITES, digest
from smoke_native import MODEL


TARGET = 2048
LONG_TARGET = 475_000
LONG_PREFIX = LONG_TARGET // PAGE * PAGE
SINGLES = 6
PAIRS = 3
ARMS = (("control_before", False), ("ampweave", True), ("control_after", False))
COPY = ("\nCopy the transcript between BEGIN and END verbatim as your answer. "
        "Output only the transcript, without the markers or an introduction.\nBEGIN\n")
LINES = (
    "The caretaker opened the courtyard gate before sunrise so the delivery crew could bring in the benches.",
    "Beyond the courtyard, a narrow path followed the wall until it reached the old pump house.",
    "The first crate contained a map, a dry pair of gloves, and a short coil of blue rope.",
    "At the far end of the shed, someone had placed a lantern on a shelf beside several empty jars.",
    "No one could find the spare key, but the repair crew had already left the window open.",
    "The last page of the notebook listed the supplies we needed for the next trip to the coast.",
    "At midday, we put the empty bottles back in the case and set it outside the office door.",
    "The caretaker asked us to move the spare chairs indoors before the evening rain reached the garden.",
    "Before closing, we wiped the counters and left a note beside the clock for the morning crew.",
    "The next morning, the driver collected the crate and returned the unused blankets to the station.",
)


def background(rng, target):
    return "".join(
        f"File {i}: a visitor saw {rng.choice(ITEMS)} by {rng.choice(SITES)}. {rng.choice(NOTES)}\n"
        for i in range(target // 10)
    )


def cut(tokenizer, filler, budget):
    offsets = tokenizer.encode(filler, add_special_tokens=False).offsets
    end = filler.rfind("\n", 0, offsets[budget][0])
    if end < 0:
        raise ValueError("no complete background line fits")
    return filler[:end]


def make_case(tokenizer, number, *, target=TARGET):
    rng = Random(7123 + number)
    transcript = " ".join(rng.sample(LINES, len(LINES)))
    head = f"Archive {number:03d}. The background notes below are unrelated to the transcript.\n"
    tail = COPY + transcript + "\nEND"
    budget = target - 32 - len(tokenizer.encode(head + tail, add_special_tokens=False).ids)
    filler = cut(tokenizer, background(rng, target), budget)
    return head + filler + tail, transcript


def make_long_cases(tokenizer):
    head = "Cedar archive. The background notes below are unrelated to the transcript.\n"
    # Fit the differing transcripts in the last page of one long document.
    # The two template renderers verify the exact boundary before any GPU load.
    budget = LONG_PREFIX + 18 - len(tokenizer.encode(head + COPY, add_special_tokens=False).ids)
    filler = cut(tokenizer, background(Random(16071), LONG_TARGET), budget)
    prefixes = head + filler + COPY
    transcripts = [" ".join(Random(23270 + i).sample(LINES, len(LINES)))
                   for i in range(1 + SINGLES)]
    return [(prefixes + transcript + "\nEND", transcript) for transcript in transcripts]


def verify_inputs(args, cases, *, targets=None):
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(args.control, local_files_only=True)
    prompts = [prompt for prompt, _ in cases]
    receipts = json.loads(subprocess.run(
        [args.renderer, args.checkpoint], input=json.dumps(prompts), text=True,
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True,
    ).stdout)
    sizes, pages = [], set()
    shared = None
    if targets is None:
        targets = [LONG_TARGET if args.long else TARGET] * len(cases)
    for receipt, prompt, target in zip(receipts, prompts, targets, strict=True):
        encoded = processor.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt", reasoning_effort="none",
        )["input_ids"][0]
        ids = array("I", encoded.tolist())
        if sys.byteorder != "little":
            ids.byteswap()
        if (receipt != {"tokens": len(ids), "sha256": sha256(ids).hexdigest()}
                or (target is not None and abs(len(ids) - target) > PAGE)):
            raise ValueError("transcript input mismatch")
        if args.long:
            boundary = (len(ids) - 1) // PAGE * PAGE
            if boundary != LONG_PREFIX:
                raise ValueError("transcript does not fit after the exact long cache boundary")
            prefix = sha256(ids[:boundary]).digest()
            if shared is not None and prefix != shared:
                raise ValueError("the long cases do not share the cached prefix")
            shared = prefix
            page = ids[boundary:].tobytes()
        else:
            page = ids[:PAGE].tobytes()
        if page in pages:
            raise ValueError("two cases have the same distinguishing page")
        pages.add(page)
        sizes.append(len(ids))
    return sizes


def stream(api, tokenizer, prompt, transcript, expected_input, *, timeout=540, on_first_visible=None):
    body = json.dumps({
        "model": MODEL, "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "seed": 100, "max_tokens": 768, "reasoning_effort": "none",
        "stream": True, "stream_options": {"include_usage": True},
    }).encode()
    request = Request(f"http://127.0.0.1:{api}/v1/chat/completions", data=body,
                      headers={"Content-Type": "application/json"})
    visible = []
    visible_gaps = []
    start = monotonic()
    first = last = first_generated = usage = finish = None
    first_end = 0
    done = False
    with urlopen(request, timeout=timeout) as response:
        for line in response:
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
                content = delta.get("content")
                if first_generated is None and (content or delta.get("reasoning_content")):
                    first_generated = monotonic()
                if content:
                    visible.append(content)
                    if content.strip():
                        now = monotonic()
                        if last is not None:
                            visible_gaps.append(now - last)
                        last = now
                        if first is None:
                            first = last
                            first_end = sum(map(len, visible))
                            if on_first_visible is not None:
                                on_first_visible()
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
    end = monotonic()
    if not done or usage is None or finish is None:
        raise ValueError("stream did not complete with usage")
    raw = "".join(visible)
    answer = raw.strip()
    encoded = tokenizer.encode(answer, add_special_tokens=False)
    count = len(encoded.ids)
    correct = (answer == transcript and count >= 128 and finish == "stop"
               and usage["prompt_tokens"] == expected_input)
    cached = usage.get("prompt_tokens_details", {}).get("cached_tokens")
    # Exclude tokens from the first visible frame, including any that span its boundary.
    boundary = first_end - (len(raw) - len(raw.lstrip()))
    after_first = sum(offset >= boundary for offset, _ in encoded.offsets)
    rate = after_first / (last - first) if first is not None and last > first else None
    visible_gaps.sort()
    p95_gap = visible_gaps[(95 * len(visible_gaps) - 1) // 100] if visible_gaps else None
    row = {"correct": correct, "cached": cached, "visible_tokens": count,
           "generated_tokens": usage["completion_tokens"], "finish": finish,
           "input": usage["prompt_tokens"], "wall_s": end - start,
           "first_generated_s": first_generated - start if first_generated is not None else None,
           "first_visible_s": first - start if first is not None else None, "visible_tps": rate,
           "p95_visible_gap_s": p95_gap}
    return row, (start, first, last, end)


def measure(args, native, tokenizer, cases, sizes):
    endpoint = port()

    def call(index):
        return stream(endpoint, tokenizer, *cases[index], sizes[index])

    with launch(args, native, endpoint) as load_s, ThreadPoolExecutor(2) as pool:
        single = [call(i)[0] for i in range(SINGLES)]
        pairs = []
        for i in range(SINGLES, len(cases), 2):
            futures = [pool.submit(call, j) for j in (i, i + 1)]
            rows, spans = zip(*(future.result() for future in futures))
            starts, first, last, ends = zip(*spans)
            overlap = all(t is not None for t in first + last) and max(first) < min(last)
            pairs.append({
                "rows": rows, "visible_overlap": overlap,
                "wall_tps": sum(row["visible_tokens"] for row in rows) / (max(ends) - min(starts)),
            })
    return {"load_s": load_s, "single": single, "pairs": pairs}


def useful(row, cached=0):
    rate = row["visible_tps"]
    return row["correct"] and row["cached"] == cached and rate is not None and isfinite(rate) and rate > 0


def measure_long(args, native, tokenizer, cases, sizes, arm, save):
    endpoint = port()
    with launch(args, native, endpoint, readiness_timeout=600) as load_s:
        arm.update(load_s=load_s, phase="cold", restored=[])
        save()
        for i, (case, size) in enumerate(zip(cases, sizes, strict=True)):
            row, _ = stream(endpoint, tokenizer, *case, size, timeout=4800 if i == 0 else 540)
            if i == 0:
                arm["cold"] = row
                arm["phase"] = "restored"
            else:
                arm["restored"].append(row)
            save()
            if not useful(row, LONG_PREFIX if i else 0):
                arm["phase"] = "invalid_transcript_or_restore"
                return
        arm["phase"] = "complete"


def compare_long(arms):
    key = "c1_long_visible_stream"
    samples = []
    for name, _ in ARMS:
        arm = arms.get(name, {})
        rows = arm.get("restored", [])
        if (arm.get("phase") != "complete" or not useful(arm["cold"])
                or len(rows) != SINGLES or not all(useful(row, LONG_PREFIX) for row in rows)):
            return {key: {"comparable": False}}
        samples.append([row["visible_tps"] for row in rows])

    def ratio(before, candidate, after):
        return candidate / max(before, after)

    before, candidate, after = map(median, samples)
    rng = Random(90711)
    ratios = []
    for _ in range(10_000):
        # Each resampled index is the same transcript on all three arms.
        indices = rng.choices(range(SINGLES), k=SINGLES)
        ratios.append(ratio(*(median(arm[i] for i in indices) for arm in samples)))
    ratios.sort()
    low, high = ratios[250], ratios[9749]
    gain = ratio(before, candidate, after) - 1
    drift = max(before, after) / min(before, after) - 1
    return {key: {
        "comparable": True, "control_tps": max(before, after), "ampweave_tps": candidate,
        "relative_gain": gain, "relative_gain_ci95": [low - 1, high - 1],
        "relative_control_drift": drift,
        "passes_30pct": ratio(before, candidate, after) >= 1.30 and low > 1 and gain > drift,
    }}


def compare(arms):
    def score(arm, paired):
        if not paired:
            rows = arm["single"]
            if len(rows) == SINGLES and all(map(useful, rows)):
                return median(row["visible_tps"] for row in rows)
            return None
        pairs = arm["pairs"]
        if len(pairs) == PAIRS and all(
            pair["visible_overlap"] and len(pair["rows"]) == 2
            and all(map(useful, pair["rows"])) and 0 < pair["wall_tps"] < float("inf")
            for pair in pairs
        ):
            return median(pair["wall_tps"] for pair in pairs)
        return None

    result = {}
    for key, paired in (("c1_visible_stream", False), ("c2_visible_wall", True)):
        before, candidate, after = (score(arms[name], paired)
                                    for name in ("control_before", "ampweave", "control_after"))
        valid = all(x is not None for x in (before, candidate, after))
        result[key] = {"comparable": valid}
        if valid:
            result[key].update(control_tps=max(before, after), ampweave_tps=candidate,
                               relative_gain=candidate / max(before, after) - 1)
    return result


def run(args):
    from tokenizers import Tokenizer

    report = {"state": "verifying_inputs", "active": None, "arms": {},
              "target": LONG_TARGET if args.long else TARGET}

    def save():
        tmp = args.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2) + "\n")
        tmp.replace(args.out)

    save()
    try:
        tokenizer = Tokenizer.from_file(str(args.checkpoint / "tokenizer.json"))
        tokenizer.no_truncation()
        tokenizer.no_padding()
        cases = (make_long_cases(tokenizer) if args.long else
                 [make_case(tokenizer, i + 1) for i in range(SINGLES + 2 * PAIRS)])
        sizes = verify_inputs(args, cases)
        report["inputs"] = sizes
        if args.long:
            report.update(shared_prefix_tokens=LONG_PREFIX, distinct_final_pages=True)
        else:
            report["independent_first_pages"] = True
        if args.fixtures_only:
            report["state"] = "fixtures_verified"
            save()
            return 0
        report.update(state="running", engine_sha256=digest(args.engine),
                      control_payload=control_payload(args.control, 8.29))
        for name, native in ARMS:
            report["active"] = name
            save()
            if args.long:
                arm = report["arms"][name] = {"phase": "startup"}
                measure_long(args, native, tokenizer, cases, sizes, arm, save)
                save()
                if arm["phase"] != "complete":
                    break
            else:
                report["arms"][name] = measure(args, native, tokenizer, cases, sizes)
        comparison = (compare_long if args.long else compare)(report["arms"])
        comparable = all(metric["comparable"] for metric in comparison.values())
        report.update(state="measured" if comparable else "diagnostic", active=None, comparison=comparison)
        save()
        return 0 if comparable else 1
    except Exception as error:
        report.update(failure_phase=report["state"], state="failed", error=type(error).__name__)
        save()
        return 1


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "control", "renderer", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("engine", "control-python", "control-server"):
        cli.add_argument(f"--{name}", type=Path)
    cli.add_argument("--tokens", type=int, choices=(TARGET, LONG_TARGET), default=TARGET)
    cli.add_argument("--fixtures-only", action="store_true")
    cli.add_argument("--cuda-lib", default="/usr/local/cuda-13.1/lib64")
    args = cli.parse_args()
    if args.out.exists():
        cli.error("use a fresh output path")
    if not args.fixtures_only and not all((args.engine, args.control_python, args.control_server)):
        cli.error("GPU timing requires --engine, --control-python and --control-server")
    args.long = args.tokens == LONG_TARGET
    args.gpu_greedy = True
    raise SystemExit(run(args))
