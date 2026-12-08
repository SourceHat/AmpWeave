"""Compare a native GLM5 transformer layer on synthetic residual streams."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np
import torch


def rms(x, y):
    assert x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all()
    return float(np.linalg.norm(x.astype(np.float64) - y) / max(np.linalg.norm(y.astype(np.float64)), 1e-20))


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary", type=Path)
    p.add_argument("model_dir", type=Path)
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--rows", nargs="+", type=int, default=[1, 2, 17])
    p.add_argument("--trials", type=int, default=7)
    p.add_argument("--fp32-router-check", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if importlib.util.find_spec("exllamav3_ext") is None:
        raise RuntimeError("precompiled ExLlamaV3 extension required")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    assert visible.startswith("GPU-") and "," not in visible and torch.cuda.device_count() == 1
    from exllamav3.architecture.glm5_next import Glm5NextModel
    from exllamav3.model.config import Config
    from exllamav3.modules import TransformerBlock

    cfg = Config.from_directory(str(args.model_dir))
    stack = Glm5NextModel(cfg)
    block = next(m for m in stack.modules if isinstance(m, TransformerBlock) and m.layer_idx == args.layer)
    block.load(torch.device("cuda:0"))
    checks = []
    for rows in args.rows:
        x = torch.randn(
            (1, rows, cfg.hc_mult, cfg.hidden_size), generator=torch.Generator().manual_seed(830 + rows),
            dtype=torch.float32,
        )
        base = x.cuda()
        times = []
        for trial in range(args.trials + 1):
            inp = base.clone()
            torch.cuda.synchronize()
            start = time.perf_counter()
            y = block.forward(inp, {})
            torch.cuda.synchronize()
            if trial > 0:
                times.append(1000 * (time.perf_counter() - start))
        expected = y.cpu().numpy()
        trial = subprocess.run(
            [args.binary, args.model_dir, str(args.layer), str(rows), str(args.trials)],
            input=x.numpy().tobytes(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180,
        )
        if trial.returncode:
            raise RuntimeError(trial.stderr.decode(errors="replace")[:1000])
        line, payload = trial.stdout.split(b"\n", 1)
        latency, split = map(float, line.split())
        outputs = np.frombuffer(payload, dtype="<f4")
        actual = outputs[:x.numel()].reshape(x.shape)
        mean = outputs[x.numel():].reshape(1, rows, cfg.hidden_size)
        full_rms = rms(actual, expected)
        delta_rms = rms(actual - x.numpy(), expected - x.numpy())
        mean_rms = rms(mean, expected.mean(axis=2))
        checks.append({
            "rows": rows, "checked_values": actual.size, "incumbent_ms": statistics.median(times),
            "native_ms": latency, "relative_rms": full_rms, "residual_delta_rms": delta_rms,
            "head_mean_rms": mean_rms, "split_rms": split,
            "pass": full_rms <= 0.015 and delta_rms <= 0.020 and mean_rms <= 0.015,
        })
        if args.fp32_router_check:
            from exllamav3.modules import mla_attn

            installed = block.mlp.routing_fn
            attention_mode = mla_attn._prefill_mode
            differing = []

            def fp32_route(n, router, x, params):
                legacy_ids, _ = installed(n, router, x, params)
                logits = x.float() @ router.gate_tensor.float()
                affinity = logits.sigmoid()
                keys = affinity + router.e_score_correction_bias.float()
                ids = torch.argsort(keys, dim=1, descending=True, stable=True)[:, :cfg.num_experts_per_tok].contiguous()
                w = affinity.gather(1, ids)
                differing.append(int((~(ids[..., None] == legacy_ids[:, None]).any(-1)).sum().item()))
                return ids, (w * cfg.routed_scaling_factor / w.sum(1, keepdim=True)).half()

            try:
                block.mlp.routing_fn = fp32_route
                exact = block.forward(base.clone(), {}).float().cpu().numpy().copy()
                checks[-1]["fp32_router_delta_rms"] = rms(actual - x.numpy(), exact - x.numpy())
                mla_attn._prefill_mode = "absorbed"
                absorbed = block.forward(base.clone(), {}).float().cpu().numpy().copy()
                checks[-1]["fp32_router_absorbed_delta_rms"] = rms(actual - x.numpy(), absorbed - x.numpy())
                checks[-1]["fp32_router_choice_diffs"] = differing
            finally:
                block.mlp.routing_fn = installed
                mla_attn._prefill_mode = attention_mode
    ok = all(check["pass"] for check in checks)
    args.output.write_text(json.dumps({
        "pass": ok, "model_dir": args.model_dir.name, "layer": args.layer, "cases": checks,
    }, indent=2) + "\n")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        if "--output" in sys.argv:
            output = Path(sys.argv[sys.argv.index("--output") + 1])
            output.write_text(json.dumps({"pass": False, "error_type": type(e).__name__, "detail": str(e)[:1000]}) + "\n")
        raise SystemExit(1)
