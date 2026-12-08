"""Measure short-request latency alongside an already running long prefill."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import monotonic, sleep
from urllib.request import urlopen

from benchmark_native import launch, port, request


def prefill_batches(api):
    label = 'ampweave_forward_batches_total{prefill="true",decode_width="0"} '
    with urlopen(f"http://127.0.0.1:{api}/metrics", timeout=3) as response:
        return next(
            int(row[len(label):])
            for row in response.read().decode().splitlines()
            if row.startswith(label)
        )


def run_arm(settings, engine):
    settings.engine = engine
    api = port()
    with launch(settings, True, api) as load_s:
        request(api, True, "Warmup.", 12, 40)
        initial = prefill_batches(api)
        begin = monotonic()
        with ThreadPoolExecutor(1) as pool:
            long = pool.submit(request, api, True, "Long mixed-prefill trial.", 32768 - 60, 1)
            while prefill_batches(api) == initial:
                if long.done() or monotonic() - begin > 60:
                    raise RuntimeError("could not observe the long prefill before sending the short request")
                sleep(.01)
            short = request(api, True, "Short mixed-prefill trial.", 128, 16,
                            "Give only the verification word.", "marigold")
            early = not long.done()
            large = long.result()
    return {
        "load_s": load_s, "short": short, "long": large,
        "short_completed_before_long": early,
    }


def run(settings):
    report = {"state": "running", "arms": {}}

    def save():
        tmp = settings.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2) + "\n")
        tmp.replace(settings.out)

    for name, binary in (("control_before", settings.control), ("candidate", settings.candidate),
                         ("control_after", settings.control)):
        report["active"] = name
        save()
        try:
            report["arms"][name] = run_arm(settings, binary)
        except Exception as error:
            report.update(state="failed", error=type(error).__name__)
            save()
            return 1
        save()
    arms = report["arms"]
    candidate = arms["candidate"]
    before = min(arms[k]["short"]["ttft_s"] for k in ("control_before", "control_after"))
    comparable = len({(a["long"]["input"], a["short"]["input"]) for a in arms.values()}) == 1 and all(
        a["short"]["visible"] and a["short"]["needle_found"] and not a["long"]["cached"]
        for a in arms.values()
    )
    report.update(
        state="measured", active=None, comparable=comparable,
        short_ttft_ratio=candidate["short"]["ttft_s"] / before if before > 0 else None,
    )
    save()
    return 0 if comparable and candidate["short_completed_before_long"] else 1


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "candidate", "checkpoint", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--cuda-lib", default="/usr/local/cuda-13.1/lib64")
    args = cli.parse_args()
    if args.out.exists():
        cli.error("benchmark output already exists")
    args.long = False
    args.gpu_greedy = True
    raise SystemExit(run(args))
