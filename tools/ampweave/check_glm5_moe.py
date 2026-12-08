"""Compare native packed experts with ExLlamaV3 on identical synthetic rows."""

import argparse
import importlib.util
import io
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
import torch


def relative_rms(x, y):
    assert x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all()
    y = y.astype(np.float64)
    return float(np.linalg.norm(x.astype(np.float64) - y) / max(np.linalg.norm(y), 1e-20))


def read_arm(f, rows, hidden, top):
    n, ms, mad = map(float, f.readline().split())
    assert n == rows
    ids = np.frombuffer(f.read(rows * top * 4), dtype="<i4").reshape(rows, top).copy()
    weights = np.frombuffer(f.read(rows * top * 4), dtype="<f4").reshape(rows, top).copy()
    out = np.frombuffer(f.read(rows * hidden * 4), dtype="<f4").reshape(1, rows, hidden).copy()
    return ids, weights, out, ms, mad


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary", type=Path)
    p.add_argument("model_dir", type=Path)
    p.add_argument("--layer", type=int, default=3)
    p.add_argument("--flash-next", action="store_true")
    p.add_argument("--rows", nargs="+", type=int, default=[1, 2, 4, 17, 129, 256])
    p.add_argument("--trials", type=int, default=7)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    assert visible.startswith("GPU-") and "," not in visible and torch.cuda.device_count() == 1
    assert args.rows[0] == 1
    if importlib.util.find_spec("exllamav3_ext") is None:
        raise RuntimeError("precompiled ExLlamaV3 extension required")
    from exllamav3.model.config import Config
    from exllamav3.modules import TransformerBlock

    cfg = Config.from_directory(str(args.model_dir))
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.flash_next:
        from exllamav3.architecture.qwen4_exp import Qwen4ExpModel
        stack = Qwen4ExpModel(cfg)
    else:
        from exllamav3.architecture.glm5_next import Glm5NextModel
        stack = Glm5NextModel(cfg)
    moe = next(m.mlp for m in stack.modules if isinstance(m, TransformerBlock) and m.layer_idx == args.layer)
    gpu = torch.device("cuda:0")
    x = torch.randn((1, max(args.rows), cfg.hidden_size),
                    generator=torch.Generator().manual_seed(1061), dtype=torch.float16)
    # Keep the two loads sequential on the card.
    run = subprocess.run(
        [args.binary, *(["--flash-next"] if args.flash_next else []),
         args.model_dir, str(args.layer), str(args.trials), *map(str, args.rows)],
        input=x.numpy().tobytes(), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        timeout=360,
    )
    if run.returncode:
        raise RuntimeError(run.stderr.decode(errors="replace")[:1000])
    f = io.BytesIO(run.stdout)
    load_ms, resident_bytes = f.readline().split()
    moe.load(gpu)
    top = cfg.num_experts_per_tok
    router = moe.routing_cfg
    results = []
    first = None
    for rows in args.rows:
        ids, weights, actual, ms, mad = read_arm(f, rows, cfg.hidden_size, top)
        inp = x[:, :rows].to(gpu)
        y = inp.view(rows, cfg.hidden_size)
        logits = y.float() @ router.gate_tensor.float()
        if args.flash_next:
            keys = logits
        else:
            gates = torch.sigmoid(logits)
            keys = gates + router.e_score_correction_bias.float()
        exact_ids = torch.argsort(keys, dim=1, descending=True, stable=True)[:, :top]
        native_ids = torch.from_numpy(ids).to(device=gpu, dtype=torch.long)
        if args.flash_next:
            want_weights = logits.gather(1, native_ids).softmax(dim=1)
        else:
            chosen = gates.gather(1, native_ids)
            want_weights = chosen * cfg.routed_scaling_factor / chosen.sum(1, keepdim=True)
        mismatch = int((~(native_ids[..., None] == exact_ids[:, None]).any(-1)).sum().item())
        weight_delta = float((torch.from_numpy(weights).to(gpu) - want_weights).abs().max().item())
        if args.flash_next and rows > 1:
            from exllamav3.modules import block_sparse_mlp_routing as routing
            reference_buffers = []
            allocate = routing._routing_buffers

            def observed_buffers(*args, **kwargs):
                buffers = allocate(*args, **kwargs)
                reference_buffers.append(buffers[0])
                return buffers

            with patch.object(routing, "_routing_buffers", observed_buffers):
                legacy_ids, _ = moe.routing_fn(rows, router, y, {})
            assert len(reference_buffers) == 1
            legacy_logits = reference_buffers[0]
        else:
            legacy_ids, _ = moe.routing_fn(rows, router, y, {})
            legacy_logits = router.router_logits_bsz1 if args.flash_next else None
        legacy_mismatch = int((~(native_ids[..., None] == legacy_ids[:, None]).any(-1)).sum().item())
        if args.flash_next:
            # Compare disputed selections on the original FP32 score scale.
            # They can differ only within the measured projection error.
            projection_error = (legacy_logits.float() - logits).abs().amax(dim=1)
            want_floor = logits.gather(1, native_ids).amin(dim=1)
            legacy_floor = logits.gather(1, legacy_ids).amin(dim=1)
            gap = (want_floor - legacy_floor).clamp_min(0)
            explained = bool((gap <= 2 * projection_error + 1e-6).all())
            route_evidence = {
                "legacy_logit_element_bits": legacy_logits.element_size() * 8,
                "legacy_max_logit_projection_error": float(projection_error.max().item()),
                "legacy_max_disputed_margin": float(gap.max().item()),
                "legacy_route_differences_within_projection_error": explained,
            }
        else:
            explained = True
            route_evidence = {}
        times = []
        for t in range(args.trials + 1):
            torch.cuda.synchronize()
            tick = time.perf_counter()
            legacy = moe.forward(inp, {})
            torch.cuda.synchronize()
            if t:
                times.append(1000 * (time.perf_counter() - tick))
        expected = legacy.float().cpu().numpy().copy()
        legacy_route = moe.routing_fn
        try:
            frozen_weights = torch.from_numpy(weights).to(device=gpu, dtype=torch.float16)
            moe.routing_fn = lambda *_: (native_ids, frozen_weights)
            matched = moe.forward(inp, {}).float().cpu().numpy().copy()
        finally:
            moe.routing_fn = legacy_route
        if first is None:
            first = actual[:, :1].copy()
        rms = relative_rms(actual, expected)
        matched_rms = relative_rms(actual, matched)
        first_rms = relative_rms(actual[:, :1], first)
        results.append({
            "rows":rows,"compared_values":actual.size,
            "native_ms_median":ms,"native_ms_mad":mad,"legacy_ms_median":statistics.median(times),
            "fp32_route_mismatches":mismatch,"legacy_route_mismatches":legacy_mismatch,
            "max_abs_weight_error":weight_delta,"legacy_relative_rms":rms,
            "same_route_relative_rms":matched_rms,"first_row_batch_relative_rms":first_rms,
            **route_evidence,
            "pass":mismatch==0 and explained
                and weight_delta<=0.0005 and matched_rms<=0.020
                and rms<=0.025 and first_rms<=0.015,
        })
        payload = {
            "pass":all(x["pass"] for x in results),"model_dir":args.model_dir.name,
            "layer":args.layer,"packed_expert_bytes":int(resident_bytes),"load_ms":float(load_ms),
            "expected_cases":len(args.rows),"cases":results,
        }
        args.output.write_text(json.dumps(payload, indent=2) + "\n")
    assert not f.read()
    if not payload["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        if "--output" in sys.argv:
            path = Path(sys.argv[sys.argv.index("--output") + 1])
            data = json.loads(path.read_text()) if path.exists() else {}
            sites = ("CUDA", "missing", "expert", "workspace", "routing", "trellis",
                     "extension", "sigmoid", "lib", "ngram", "precompiled", "FP32")
            data.update({"pass":False, "error_type":type(e).__name__,
                         "sites":[s for s in sites if s.lower() in str(e).lower()]})
            path.write_text(json.dumps(data, indent=2) + "\n")
        raise SystemExit(1)
