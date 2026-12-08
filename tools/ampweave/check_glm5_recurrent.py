"""Compare one resident GLM5 attention block with the installed ExLlamaV3."""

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


def load_reference(model_dir, layer):
    # A parity job must never start compiling an unpinned reference extension.
    if importlib.util.find_spec("exllamav3_ext") is None:
        raise RuntimeError("precompiled ExLlamaV3 extension not on PYTHONPATH")
    from exllamav3.model.config import Config
    from exllamav3.modules.gated_delta_net import GatedDeltaNet

    cfg = Config.from_directory(str(model_dir))
    block = GatedDeltaNet(
        config=cfg,
        key=f"model.language_model.layers.{layer}.self_attn",
        layer_idx=layer,
        hidden_size=cfg.hidden_size,
        k_head_dim=cfg.linear_head_dim,
        v_head_dim=cfg.linear_head_dim,
        num_k_heads=cfg.linear_num_heads,
        num_v_heads=cfg.linear_num_heads,
        rms_norm_eps=cfg.rms_norm_eps,
        conv_kernel_size=cfg.linear_conv_kernel_size,
        key_qkv="qkv_proj",
        key_qkv_alt=["q_proj", "k_proj", "v_proj"],
        key_conv1d="conv1d",
        key_conv1d_q="q_conv1d",
        key_conv1d_k="k_conv1d",
        key_conv1d_v="v_conv1d",
        key_b="b_proj",
        key_f_a="f_a_proj",
        key_f_b="f_b_proj",
        key_g_a="g_a_proj",
        key_g_b="g_b_proj",
        gate_lower_bound=cfg.linear_lower_bound,
        key_a_log="A_log",
        key_dt_bias="dt_bias",
        key_norm="o_norm",
        key_o="o_proj",
        qmap="block.attn",
        out_dtype=torch.float32,
        select_hq_bits=2,
    )
    block.load(torch.device("cuda:0"))
    return cfg, block


def relative_rms(actual, reference):
    assert actual.shape == reference.shape
    assert np.isfinite(actual).all() and np.isfinite(reference).all()
    y = reference.astype(np.float64)
    return float(np.linalg.norm(actual.astype(np.float64) - y) / max(np.linalg.norm(y), 1e-20))


def native(binary, model, layer, rows, mode, inputs, trials):
    run = subprocess.run(
        [binary, model, str(layer), str(rows), mode, str(trials)],
        input=inputs.numpy().tobytes(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=150,
    )
    if run.returncode:
        # The Rust child runs only synthetic activations and reports errors without input data.
        raise RuntimeError(run.stderr.decode(errors="replace")[:1200])
    report, output = run.stdout.split(b"\n", 1)
    latency, split, mixed, rewind, history = map(float, report.split())
    result = np.frombuffer(output, dtype="<f4").reshape(inputs.shape)
    return result, {
        "median_ms": latency,
        "split_relative_rms": split,
        "mixed_relative_rms": mixed,
        "rewind_relative_rms": rewind,
        "restore_exact": bool(history),
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--rows", nargs="+", type=int, default=[1, 2, 17])
    parser.add_argument("--modes", nargs="+", choices=["reference", "direct"], default=["reference", "direct"])
    parser.add_argument("--trials", type=int, default=7)
    parser.add_argument("--max-relative-rms", type=float, default=0.02)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    assert visible.startswith("GPU-") and "," not in visible and torch.cuda.device_count() == 1
    cfg, incumbent = load_reference(args.model_dir, args.layer)
    assert all(1 <= m < cfg.linear_num_heads for m in args.rows), "use the non-JIT control for these rows"
    reports = []
    for m in args.rows:
        x = torch.randn((1, m, cfg.hidden_size), generator=torch.Generator().manual_seed(612 + m)).half()
        device_x = x.cuda()
        incumbent.forward(device_x, {})
        torch.cuda.synchronize()
        times = []
        for _ in range(args.trials):
            start = time.perf_counter()
            y = incumbent.forward(device_x, {})
            torch.cuda.synchronize()
            times.append(1000 * (time.perf_counter() - start))
        expected = y.float().cpu().numpy()
        arms = {}
        for mode in args.modes:
            actual, stats = native(args.binary, args.model_dir, args.layer, m, mode, x, args.trials)
            stats["incumbent_relative_rms"] = relative_rms(actual, expected)
            stats["checked_values"] = actual.size
            arms[mode] = stats
        reports.append({"rows": m, "legacy_median_ms": statistics.median(times), "native": arms})
    payload = {"model_dir": args.model_dir.name, "layer": args.layer, "rows": reports,
               "max_relative_rms": args.max_relative_rms,
               "pass": all(stats["incumbent_relative_rms"] <= args.max_relative_rms
                           for r in reports for stats in r["native"].values())}
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    if not payload["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        if "--output" in sys.argv:
            p = Path(sys.argv[sys.argv.index("--output") + 1])
            p.write_text(json.dumps({"pass": False, "error_type": type(err).__name__,
                                     "detail": str(err)[:1200]}) + "\n")
        raise SystemExit(1)
