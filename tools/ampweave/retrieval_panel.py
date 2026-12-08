"""Measure visible retrieval answers on two independent cold and warm prefixes."""

import argparse
from concurrent.futures import ThreadPoolExecutor, wait
import json
from math import isfinite
from pathlib import Path
from statistics import median
from time import monotonic

from benchmark_native import control_payload, launch, port
from long_panel import PAGE, SHAPES, active_requests, digest, document
from probe_reasoning import retrieval_text, stream_case


LONG_TARGET = 475000


def rendered_inputs(path, target):
    report = json.loads(path.read_text())
    matches = [case for case in report["cases"] if case["target"] == target]
    if report.get("passed") is not True or len(matches) != 1:
        raise ValueError("render check did not pass for this context")
    case = matches[0]
    inputs = case["inputs"]
    if (case.get("identical_tokens") is not True or case.get("distinct_first_pages") is not True
            or len(inputs) != len(SHAPES)
            or any(type(n) is not int or abs(n - target) > PAGE for n in inputs)):
        raise ValueError("render check did not certify two independent matched inputs")
    return inputs


def measure(args, native, prompts, tokenizer, progress):
    endpoint = port()
    with launch(args, native, endpoint, readiness_timeout=args.readiness_timeout) as load_s:
        def call(prompt, words):
            start = monotonic()
            row = stream_case(endpoint, tokenizer, prompt, words, args.output_limit,
                              timeout=args.request_timeout)
            row["wall_s"] = monotonic() - start
            return row

        cold = []
        progress("cold", load_s, cold)
        for prompt in prompts:
            cold.append(call(*prompt))
            progress("cold", load_s, cold)
        progress("warm", load_s, cold)
        active_peak = 0
        with ThreadPoolExecutor(2) as pool:
            futures = [pool.submit(call, *prompt) for prompt in prompts]
            pending = set(futures)
            while pending:
                _, pending = wait(pending, timeout=.25)
                if pending and active_peak < 2:
                    active_peak = max(active_peak, active_requests(endpoint, native))
            warm = [future.result() for future in futures]
    return {"load_s": load_s, "cold": cold, "warm": warm, "active_peak": active_peak}


def compare(arms, target, expected_inputs=None):
    result = {}
    for phase in ("cold", "warm"):
        a, b = (arms[arm][phase] for arm in ("control", "ampweave"))
        rows = a + b
        valid = (
            len(a) == len(b) == len(SHAPES)
            and all(x["input"] == y["input"] for x, y in zip(a, b))
            and (expected_inputs is None or [row["input"] for row in a] == expected_inputs)
            and all(abs(row["input"] - target) <= PAGE for row in rows)
            and all(row["retrieval"] and row["finish"] == "stop"
                    and 1 <= row["visible_retokenized"] <= 32
                    and row["first_visible_s"] is not None and isfinite(row["first_visible_s"])
                    and 0 < row["first_visible_s"] <= row["wall_s"] for row in rows)
        )
        if phase == "cold":
            valid = valid and all(not row["cached"] for row in rows)
        else:
            valid = (valid and all(row["input"] - PAGE <= row["cached"] <= row["input"] for row in rows)
                     and all(arm["active_peak"] == 2
                             and [row["input"] for row in arm["cold"]]
                             == [row["input"] for row in arm["warm"]]
                             for arm in arms.values()))
        result[phase] = {"comparable": valid}
        if valid:
            result[phase].update(
                control_first_visible_s=median(row["first_visible_s"] for row in a),
                ampweave_first_visible_s=median(row["first_visible_s"] for row in b),
                control_completed_s=median(row["wall_s"] for row in a),
                ampweave_completed_s=median(row["wall_s"] for row in b),
            )
    return result


def run(args):
    from tokenizers import Tokenizer

    expected_inputs = rendered_inputs(args.render_check, args.tokens) if args.render_check else None
    for name in ("tokenizer.json", "chat_template.jinja"):
        if digest(args.checkpoint / name) != digest(args.control / name):
            raise ValueError(f"the engines have different {name}")
    tokenizer = Tokenizer.from_file(str(args.checkpoint / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    docs = [document(tokenizer, args.tokens, seed, words) for seed, words in SHAPES]
    prompts = [(retrieval_text(doc), doc.words) for doc in docs]
    report = {
        "state": "running", "arms": {}, "target": args.tokens, "output_limit": args.output_limit,
        "readiness_timeout_s": args.readiness_timeout, "request_timeout_s": args.request_timeout,
        "control_payload": control_payload(args.control, 8.29),
        "engine_sha256": digest(args.engine),
    }
    if expected_inputs is not None:
        report.update(rendered_inputs=expected_inputs, render_check_sha256=digest(args.render_check))

    def save():
        tmp = args.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2) + "\n")
        tmp.replace(args.out)

    for name, native in (("control", False), ("ampweave", True)):
        report.update(active=name, phase="startup", active_load_s=None, progress=[])
        save()

        def progress(phase, load_s, rows):
            report.update(phase=phase, active_load_s=load_s, progress=rows)
            save()

        try:
            report["arms"][name] = measure(args, native, prompts, tokenizer, progress)
        except Exception as error:
            report.update(state="failed", error=type(error).__name__)
            save()
            return 1
    comparison = compare(report["arms"], args.tokens, expected_inputs)
    comparable = all(phase["comparable"] for phase in comparison.values())
    report.pop("progress")
    report.pop("active_load_s")
    report.update(state="measured" if comparable else "diagnostic", active=None, phase=None,
                  comparison=comparison)
    save()
    return 0 if comparable else 1


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("engine", "checkpoint", "control", "control-python", "control-server", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--tokens", type=int, default=16384, choices=(8192, 16384, 32768, LONG_TARGET))
    cli.add_argument("--render-check", type=Path, help="Receipt from check_long_render.py --retrieval")
    cli.add_argument("--output-limit", type=int, default=512)
    cli.add_argument("--cuda-lib", default="/usr/local/cuda-13.1/lib64")
    args = cli.parse_args()
    if args.out.exists() or not 96 <= args.output_limit <= 1024:
        cli.error("use a fresh output path and a generation limit from 96 to 1024")
    args.long = args.tokens == LONG_TARGET
    if args.long and args.render_check is None:
        cli.error("475K inputs require an independent --render-check receipt")
    args.readiness_timeout = 600 if args.long else 300
    args.request_timeout = 4800 if args.long else 540
    args.gpu_greedy = True
    raise SystemExit(run(args))
