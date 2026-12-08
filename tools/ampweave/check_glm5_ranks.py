"""Verify a real GLM5 layer stack distributed across managed GPU ranks."""

import argparse
import io
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


def rms(actual, expected):
    a, b = actual.astype(np.float64), expected.astype(np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-20))


def run(p, matrix, stages):
    proc = subprocess.run(
        [p.binary, p.model_dir, str(p.first), str(p.layers), str(p.rows), str(stages)],
        input=matrix.tobytes(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=360,
    )
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode(errors="replace")[:1200])
    f = io.BytesIO(proc.stdout)
    load_ms, prefill_ms, append_ms = map(float, f.readline().split())
    per_rank = [tuple(map(int, f.readline().split())) for _ in range(stages)]
    output = np.frombuffer(f.read(), dtype="<f4").reshape(2, *matrix.shape)
    assert np.isfinite(output).all()
    return output, {
        "load_ms":load_ms,"prefill_ms":prefill_ms,"append_ms":append_ms,
        "ranks":[{"scratch_arenas":a,"resident_bytes":b} for a,b in per_rank],
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("binary", type=Path)
    cli.add_argument("model_dir", type=Path)
    cli.add_argument("--first", type=int, default=1)
    cli.add_argument("--layers", type=int, default=6)
    cli.add_argument("--rows", type=int, default=18)
    cli.add_argument("--output", type=Path, required=True)
    p = cli.parse_args()
    uuids = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    assert len(uuids) == 3 and all(u.startswith("GPU-") for u in uuids)
    cfg = json.loads((p.model_dir / "config.json").read_text())["text_config"]
    width = cfg["hidden_size"] * cfg["hc_mult"]
    matrix = np.random.default_rng(16471).standard_normal((p.rows, width), dtype=np.float32)
    control, a = run(p, matrix, 1)
    candidate, b = run(p, matrix, len(uuids))
    whole, split = [rms(c, r) for c,r in zip(candidate, control)]
    continuity = rms(candidate[0], candidate[1])
    ok = whole <= 0.001 and split <= 0.001 and continuity <= 0.001
    p.output.write_text(json.dumps({
        "pass":ok,"layers":list(range(p.first,p.first+p.layers)),"rows":p.rows,
        "transport":"host activation staging","cache":"Q8",
        "native_serial":a,"native_partitioned":b,
        "cross_rank_whole_relative_rms":whole,"cross_rank_split_relative_rms":split,
        "cache_continuation_relative_rms":continuity,
    },indent=2)+"\n")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        if "--output" in sys.argv:
            path = Path(sys.argv[sys.argv.index("--output")+1])
            path.write_text(json.dumps({"pass":False,"error_type":type(e).__name__,"detail":str(e)[:1200]})+"\n")
        raise SystemExit(1)
