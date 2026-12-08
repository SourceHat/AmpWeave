"""Test embedding, a resident GLM5 layer range, and the original vocabulary head."""

import argparse
import io
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--layers", type=int)
    parser.add_argument("--rows", type=int, default=18)
    parser.add_argument("--kv-tokens", type=int, default=256)
    parser.add_argument("--slots", type=int, default=1)
    parser.add_argument("--batch-rows", type=int)
    parser.add_argument("--trace-layers", action="store_true")
    parser.add_argument("--eager-projections", action="store_true")
    parser.add_argument("--full-fp32-reduction", action="store_true")
    parser.add_argument("--fp16-kv", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    uuids = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    assert all(u.startswith("GPU-") for u in uuids)
    cfg = json.loads((args.model / "config.json").read_text())["text_config"]
    layers = args.layers or cfg["num_hidden_layers"]
    vocab = cfg["vocab_size"]
    batch_rows = args.batch_rows or args.rows
    ids = np.random.default_rng(8441).integers(0, vocab, args.rows, dtype="<u4")
    command = [args.binary, args.model, "0", str(layers), str(args.rows), str(len(uuids)), "--tokens",
               f"--kv-tokens={args.kv_tokens}", f"--slots={args.slots}", f"--batch-rows={batch_rows}"]
    if args.trace_layers:
        command.append("--trace-layers")
    if args.eager_projections:
        command.append("--eager-projections")
    if args.full_fp32_reduction:
        command.append("--full-fp32-reduction")
    if args.fp16_kv:
        command.append("--fp16-kv")
    job = subprocess.run(
        command,
        input=ids.tobytes(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=540,
    )
    if job.returncode:
        raise RuntimeError(f"rank subprocess failed with status {job.returncode}")
    f = io.BytesIO(job.stdout)
    load_ms, whole_ms, append_ms = map(float, f.readline().split())
    per_rank = [tuple(map(int, f.readline().split())) for _ in uuids]
    trace = [list(map(float,f.readline().split())) for _ in range(layers)] if args.trace_layers else []
    assert [int(i) for i,_ in trace] == (list(range(layers)) if args.trace_layers else [])
    whole, append = np.frombuffer(f.read(), dtype="<f4").reshape(2, vocab)
    w, a = whole.astype(np.float64), append.astype(np.float64)
    rms = float(np.linalg.norm(w - a) / max(np.linalg.norm(w), 1e-20))
    finite = bool(np.isfinite(w).all() and np.isfinite(a).all())
    greedy_agrees = bool(w.argmax() == a.argmax())
    overlap = len(set(np.argsort(w)[-10:]) & set(np.argsort(a)[-10:]))
    ok = finite and np.std(w) > 0 and rms <= 0.02 and greedy_agrees and overlap >= 9
    args.output.write_text(json.dumps({
        "pass":bool(ok),"all_trunk_layers":layers == cfg["num_hidden_layers"],
        "layers":layers,"rows":args.rows,"vocabulary_size":vocab,"finite_logits":finite,
        "allocated_kv_tokens":args.kv_tokens,"allocated_slots":args.slots,"allocated_batch_rows":batch_rows,
        "cache_precision":"fp16" if args.fp16_kv else "q8",
        "eager_projections":args.eager_projections,"layer_relative_rms":trace,
        "full_fp32_reduction":args.full_fp32_reduction,
        "cold_vs_append_relative_rms":rms,"greedy_agreement":greedy_agrees,"top10_overlap":overlap,
        "load_ms":load_ms,"first_forward_ms":whole_ms,"append_ms":append_ms,
        "ranks":[{"scratch_arenas":n,"resident_bytes":b} for n,b in per_rank],
    },indent=2)+"\n")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        if "--output" in sys.argv:
            path = Path(sys.argv[sys.argv.index("--output")+1])
            path.write_text(json.dumps({"pass": False, "error_type": type(e).__name__}) + "\n")
        raise SystemExit(1)
