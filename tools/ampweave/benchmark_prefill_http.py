"""Compare cold 32K HTTP latency and decode during concurrent prefill."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from math import isfinite
from pathlib import Path
from statistics import median
from threading import Event
from time import monotonic, sleep
from urllib.request import urlopen

from benchmark_native import control_payload, launch, port
from long_panel import digest
from visible_decode import TARGET, make_case, stream, useful, verify_inputs


CONTEXT = 32768
SAMPLES = 3
ARMS = ("control_before", "ampweave", "control_after")
MIXED_FORWARD = 'ampweave_forward_batches_total{prefill="true",decode_width="1"}'


def metrics(api, native):
    active = "ampweave_active" if native else "meshify_inkling_cache_active_jobs"
    values = {}
    with urlopen(f"http://127.0.0.1:{api}/metrics", timeout=3) as response:
        for line in response:
            name, _, value = line.decode().partition(" ")
            if name in (active, MIXED_FORWARD):
                values[name] = int(value)
    return values.get(active, 0), values.get(MIXED_FORWARD, 0)


def mixed(api, native, pool, call, short, long):
    _, forward_before = metrics(api, native)
    ready = Event()
    short_work = pool.submit(call, short, on_first_visible=ready.set)
    started = monotonic()
    while not ready.wait(.025):
        if short_work.done() or monotonic() - started > 60:
            raise RuntimeError("short request did not start streaming")
    long_work = pool.submit(call, long)
    peak = 0
    while not short_work.done() and not long_work.done():
        active, _ = metrics(api, native)
        peak = max(peak, active)
        sleep(.05)
    short_row, (_, short_first, short_last, _) = short_work.result()
    long_row, (long_start, _, _, _) = long_work.result()
    _, forward_after = metrics(api, native)
    first = long_row["first_generated_s"]
    between = (first is not None and short_first is not None and short_last is not None
               and short_first <= long_start < short_last < long_start + first)
    return {
        "short": short_row, "long": long_row, "active_peak": peak,
        "mixed_forward_batches": forward_after - forward_before if native else None,
        "overlap": peak == 2 and between and (not native or forward_after > forward_before),
    }


def score(arms, sizes):
    def valid(row, size, metric):
        value = row.get(metric)
        return (row.get("input") == size and useful(row) and isinstance(value, (int, float))
                and value > 0 and isfinite(value))

    def collect(arm, paired, metric):
        rows = arm.get("mixed" if paired else "cold", [])
        if len(rows) != SAMPLES:
            return None
        if paired:
            if any(pair["overlap"] is not True or not valid(pair["long"], size, "first_generated_s")
                   for pair, size in zip(rows, sizes[SAMPLES:2 * SAMPLES], strict=True)):
                return None
            rows = [row["short"] for row in rows]
        expected = sizes[2 * SAMPLES:] if paired else sizes[:SAMPLES]
        if not all(valid(row, size, metric) for row, size in zip(rows, expected, strict=True)):
            return None
        return median(row[metric] for row in rows), [row["visible_tokens"] for row in rows]

    results = {}
    for label, paired, metric in (("cold_ttft", False, "first_generated_s"),
                                  ("mixed_short_decode", True, "visible_tps")):
        scores = [collect(arms.get(name, {}), paired, metric) for name in ARMS]
        results[label] = {"comparable": False}
        if any(item is None for item in scores) or not scores[0][1] == scores[1][1] == scores[2][1]:
            continue
        before, candidate, after = (item[0] for item in scores)
        control = max(before, after) if paired else min(before, after)
        ratio = candidate / control
        results[label] = {
            "comparable": True, "samples_per_arm": SAMPLES, "control_before": before,
            "candidate": candidate, "control_after": after, "relative_to_faster_control": ratio,
            "within_5pct": ratio >= .95 if paired else ratio <= 1.05,
        }
        if paired:
            for name, side, field in (("short_p95_gap_s", "short", "p95_visible_gap_s"),
                                      ("long_ttft_s", "long", "first_generated_s")):
                samples = [[pair[side].get(field) for pair in arms[arm]["mixed"]] for arm in ARMS]
                if all(isinstance(v, (int, float)) and v >= 0 and isfinite(v) for row in samples for v in row):
                    results[label][name] = dict(zip(ARMS, map(median, samples), strict=True))
    return results


def run(args):
    from tokenizers import Tokenizer

    with args.out.open("x"):
        pass
    report = {"state": "verifying_inputs", "arms": {}}

    def save():
        tmp = args.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2) + "\n")
        tmp.replace(args.out)

    save()
    try:
        tokenizer = Tokenizer.from_file(str(args.checkpoint / "tokenizer.json"))
        tokenizer.no_truncation()
        tokenizer.no_padding()
        targets = [CONTEXT] * (2 * SAMPLES) + [TARGET] * SAMPLES
        cases = [make_case(tokenizer, 80 + i, target=target) for i, target in enumerate(targets)]
        sizes = verify_inputs(args, cases, targets=targets)
        report.update(inputs=sizes, first_pages_distinct=True, native_idle_chunk=args.idle_chunk,
                      native_control_chunk=args.native_control_chunk, mixed_chunk=args.mixed_chunk,
                      native_control_mixed_chunk=args.native_control_mixed_chunk,
                      mixed_prefill_target_ms=args.mixed_prefill_target_ms)
        report["control_payload"] = control_payload(args.control, 8.29)
        if args.fixtures_only:
            report["state"] = "fixtures_verified"
            save()
            return 0
        report.update(state="running", engine_sha256=digest(args.engine))
        for name in ARMS:
            candidate = name == "ampweave"
            native = candidate or args.native_control_chunk is not None
            idle_chunk = args.idle_chunk if candidate else args.native_control_chunk or 256
            mixed_chunk = args.mixed_chunk if candidate else args.native_control_mixed_chunk
            target_ms = args.mixed_prefill_target_ms if candidate else None
            api = port()

            def call(i, **kwargs):
                return stream(api, tokenizer, *cases[i], sizes[i], **kwargs)

            report["active"] = name
            arm = {"native": native, "idle_chunk": idle_chunk, "mixed_chunk": mixed_chunk,
                   "mixed_prefill_target_ms": target_ms, "cold": [], "mixed": []}
            report["arms"][name] = arm
            save()
            with launch(args, native, api, idle_chunk=idle_chunk, mixed_chunk=mixed_chunk,
                        mixed_prefill_target_ms=target_ms,
                        capture_diagnostics=False) as load_s, ThreadPoolExecutor(2) as pool:
                arm["load_s"] = load_s
                for i in range(SAMPLES):
                    arm["cold"].append(call(i)[0])
                    save()
                    arm["mixed"].append(mixed(api, native, pool, call, i + 2 * SAMPLES, i + SAMPLES))
                    save()
        comparison = score(report["arms"], sizes)
        comparable = all(metric["comparable"] for metric in comparison.values())
        report.update(state="measured" if comparable else "diagnostic", active=None, comparison=comparison)
        save()
        return 0 if comparable else 1
    except Exception as exc:
        report.update(state="failed", error=type(exc).__name__)
        save()
        return 1


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ("checkpoint", "control", "renderer", "out"):
        cli.add_argument(f"--{flag}", type=Path, required=True)
    for flag in ("engine", "control-python", "control-server"):
        cli.add_argument(f"--{flag}", type=Path)
    cli.add_argument("--cuda-lib", default="/usr/local/cuda-13.1/lib64")
    cli.add_argument("--idle-chunk", type=int, choices=(256, 512, 1024), default=512)
    cli.add_argument("--native-control-chunk", type=int, choices=(256, 512, 1024))
    cli.add_argument("--mixed-chunk", type=int, choices=(32, 64, 128, 256), default=256)
    cli.add_argument("--native-control-mixed-chunk", type=int, choices=(32, 64, 128, 256), default=256)
    cli.add_argument("--mixed-prefill-target-ms", type=int)
    cli.add_argument("--fixtures-only", action="store_true")
    args = cli.parse_args()
    if not args.fixtures_only:
        if not args.engine:
            cli.error("timing requires --engine")
        if args.native_control_chunk is None and not (args.control_python and args.control_server):
            cli.error("EXL3 timing requires --control-python and --control-server")
        if (args.native_control_chunk is not None and args.native_control_chunk != args.idle_chunk
                and args.native_control_mixed_chunk != args.mixed_chunk):
            cli.error("vary only one of idle or mixed chunk width per comparison")
        if args.mixed_prefill_target_ms is not None and (
            args.mixed_prefill_target_ms <= 0 or args.native_control_chunk != args.idle_chunk
            or args.native_control_mixed_chunk != args.mixed_chunk
        ):
            cli.error("a positive mixed prefill target requires matched AmpWeave control chunk widths")
    args.gpu_greedy = True
    args.long = False
    raise SystemExit(run(args))
