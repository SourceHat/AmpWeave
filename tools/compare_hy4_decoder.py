"""Compare the first three HY4 target layers and the vocabulary head in memory."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
from torch.nn import functional as F


def metric(words, target):
    observed = torch.tensor(words, device=target.device, dtype=torch.uint16).view(torch.bfloat16)
    observed = observed.reshape_as(target)
    a, b = observed.float(), target.float()
    delta = a - b
    return dict(
        values=target.numel(),
        finite=bool(a.isfinite().all() and b.isfinite().all()),
        relative_rms=float(delta.norm() / b.norm().clamp_min(1e-20)),
        max_absolute=float(delta.abs().max()),
        exact=int((observed == target).sum()),
    )


def compare(args, native):
    from decoder_prefix_probe import norm
    from hy4_chunked_prefill import prefill_tile
    from hy4_fixed_assets import FixedAssets
    from hy4_gpu_groups import GpuGroupedExperts
    from hy4_native_target import NativeTarget
    from hy4_standard_expert_pack import PackedExperts

    assert native["variant"] == args.variant and native["depth"] == 3
    device = torch.device("cuda:0")
    assets = FixedAssets(args.release / "local-release" / "common-fixed")
    prefix = NativeTarget(
        args.variant, (device,), (0, 0, 0), 8 * 256,
        tuple(native["offsets"]) + (0, 0), fixed_assets=assets,
    )
    for block in prefix.blocks:
        if isinstance(block.mlp, PackedExperts):
            experts = block.mlp
            for i in range(prefix.cfg.n_routed_experts):
                for name in ("gate_up", "down"):
                    experts.matrix(i, name)
            experts.gpu_expert_prefill = GpuGroupedExperts(experts).prefill

    with ExitStack() as files:
        w = assets.weights(files, device)
        with torch.device("meta"):
            collapse = prefix.scope["HYV4FlashHyperHead"](prefix.cfg)
        w.load(collapse, "model.hc_head.", {"hc_" + k: "hc_head_" + k
                                            for k in ("fn", "base", "scale")})
        gamma = w.tensor("model.norm.weight")
        head = w.tensor("lm_head.weight")

    def wave(ids, capture):
        return prefill_tile(
            prefix, torch.tensor(ids, dtype=torch.long, device=device),
            capture=capture, lane_ids=(0, 1),
        )

    seed, seed_trace = None, None
    for i, ids in enumerate(native["prefill"]):
        seed, _, seed_trace = wave(ids, i + 1 == len(native["prefill"]))
    continuation, _, trace = wave(native["next"], True)

    def check(got, hidden_streams, layers):
        hidden = norm(collapse(hidden_streams[:, -1:]), gamma, prefix.cfg.rms_norm_eps)
        logits = F.linear(hidden, head)
        layer_metrics = [metric(values, x[:, -1]) for values, (x, _) in
                         zip(got["layers"], layers, strict=True)]
        score = metric(got["logits"], logits)
        collapsed = metric(got["hidden"], hidden)
        measured = [*layer_metrics, collapsed, score]
        return dict(
            layer_metrics=layer_metrics,
            hidden=collapsed,
            logits=score,
            passed=all(r["finite"] and r["relative_rms"] < 0.03 for r in measured),
        )

    cases = [check(native["seed"], seed, seed_trace), check(native["continuation"], continuation, trace)]
    exact = native["prefix_and_rejection_exact"]
    return dict(passed=exact and all(c["passed"] for c in cases),
                prefix_and_rejection_exact=exact, load_seconds=native["load_s"], cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--exl3", type=Path, required=True)
    parser.add_argument("--extension", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    start = time.monotonic()
    try:
        uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        job = os.environ.get("AMPWEAVE_JOB_ID", os.environ.get("MESHIFY_JOB_ID", "")).strip()
        if not (job and uuid.startswith("GPU-") and "," not in uuid
                and torch.cuda.device_count() == 1):
            raise ValueError("expected an admitted single GPU")
        assets = args.release / "local-release"
        proc = subprocess.run(
            [args.binary, assets / "common-fixed",
             args.release / "standard-expert-packs" / args.variant,
             assets / "common-engram" / "manifest.json"],
            capture_output=True, check=False, timeout=520,
        )
        if proc.returncode:
            result = dict(passed=False, native_exit=proc.returncode,
                          native_sites=[p for p in ("HY4", "CUDA", "cuBLAS", "expert", "weight", "workspace")
                                        if p.encode() in proc.stderr])
        else:
            sys.path[:0] = [str(args.reference), str(args.exl3), str(args.extension)]
            torch.set_num_threads(2)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
            with torch.inference_mode():
                result = compare(args, json.loads(proc.stdout))
    except Exception as exc:
        tb = exc.__traceback__
        while tb.tb_next is not None:
            tb = tb.tb_next
        result = dict(passed=False, error_type=type(exc).__name__,
                      site=tb.tb_frame.f_code.co_name, line=tb.tb_lineno)
    result["seconds"] = time.monotonic() - start
    with args.report.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
