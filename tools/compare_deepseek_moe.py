#!/usr/bin/env python3
"""Compare native grouped DeepSeek experts with independent EXL3 projections."""

import argparse
import io
import json
import struct
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open


def verify(binary, model, layer, vision, cases):
    from vllm_exl3.exl3 import make_linear_exl3

    config = json.loads((model / "config.json").read_text())["text_config"]
    files = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    hidden, top = config["hidden_size"], config["num_experts_per_tok"]
    scale, limit = config["routed_scaling_factor"], config["swiglu_limit"]
    prefix = f"layers.{layer}.ffn"
    host = torch.randn(
        (max(cases), hidden), generator=torch.Generator().manual_seed(2307)
    ).half()
    # Repeated rows exercise shared experts across the CUDA grouping tiles.
    if len(host) > 4:
        host[4:] = host[torch.arange(len(host) - 4) % 4]
    mode = "--deepseek-vl" if vision else "--deepseek"
    run = subprocess.run(
        [binary, mode, model, str(layer), "8", *map(str, cases)],
        input=host.numpy().tobytes(),
        capture_output=True,
        timeout=360,
    )
    if run.returncode:
        sites = ("grouped EXL3", "DeepSeek expert", "cuBLAS", "CUDA")
        return dict(passed=False, native_exit=run.returncode,
                    sites=[s for s in sites if s.encode() in run.stderr])

    def read(name):
        with safe_open(model / files[name], framework="pt", device="cpu") as shard:
            return shard.get_tensor(name).cuda()

    def linear(key, x):
        pack = make_linear_exl3(
            read(key + ".trellis"),
            read(key + ".suh"),
            read(key + ".svh"),
            mul1=read(key + ".mul1"),
        )
        return pack.forward(x.contiguous(), {"reconstruct": True}, out_dtype=torch.float32)

    def ffn(key, x):
        gate = linear(key + ".w1", x).clamp(max=limit)
        up = linear(key + ".w3", x).clamp(-limit, limit)
        return linear(key + ".w2", (F.silu(gate) * up).half())

    stream = io.BytesIO(run.stdout)
    load_ms, bank_bytes = stream.readline().split()
    x = host.cuda()
    logits = (x.double() @ read(prefix + ".gate.weight").double().T).float()
    affinity = F.softplus(logits).sqrt()
    corrected = affinity + read(prefix + ".gate.bias").float()
    if vision:
        corrected[::2] = affinity[::2] + read(prefix + ".gate.bias_vl").float()
    order = torch.argsort(corrected, dim=-1, descending=True, stable=True)
    ids = order[:, :top]
    weights = affinity.gather(1, ids)
    weights = scale * weights / weights.sum(-1, keepdim=True)
    result = []
    for rows in cases:
        count, median, mad = stream.readline().split()
        if int(count) != rows:
            raise ValueError("unexpected native case size")
        n = rows * top
        observed_ids = torch.tensor(struct.unpack(f"<{n}i", stream.read(4 * n))).view(rows, top)
        observed_weights = torch.tensor(
            struct.unpack(f"<{n}f", stream.read(4 * n))
        ).view(rows, top)
        length = rows * hidden
        observed = torch.tensor(
            struct.unpack(f"<{length}f", stream.read(4 * length))
        ).view(rows, hidden).cuda()
        routed = torch.zeros_like(observed)
        for expert in ids[:rows].unique().tolist():
            rr, kk = torch.where(ids[:rows] == expert)
            value = ffn(f"{prefix}.experts.{expert}", x[rr])
            routed[rr] += value * weights[rr, kk, None]
        reference = routed + ffn(prefix + ".shared_experts", x[:rows])
        delta = (observed - reference).double()
        rms = (delta.square().sum() / reference.double().square().sum()).sqrt().item()
        weight_error = (observed_weights - weights[:rows].cpu()).abs().max().item()
        equal = int((observed_ids == ids[:rows].cpu()).sum())
        result.append(dict(rows=rows, checked_routes=n, matching_routes=equal,
                           weight_max_abs=weight_error, output_relative_rms=rms,
                           native_median_ms=float(median), native_mad_ms=float(mad),
                           passed=equal == n and weight_error <= 2e-6 and rms <= 0.02))
    if stream.read(1):
        raise ValueError("extra native output")
    return dict(passed=all(r["passed"] for r in result), layer=layer, mixed_vision_rows=vision,
                load_ms=float(load_ms), resident_routed_bytes=int(bank_bytes), cases=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--case", nargs=2, action="append", required=True,
                        metavar=("LAYER", "text|vision"))
    args = parser.parse_args()
    if any(mode not in ("text", "vision") for _, mode in args.case):
        parser.error("case mode must be text or vision")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    try:
        with torch.inference_mode():
            result = [verify(args.binary, args.model, int(layer), mode == "vision",
                             (1, 2, 19, 65)) for layer, mode in args.case]
        report = dict(passed=all(r["passed"] for r in result), layers=result)
    except Exception as error:
        trace = error.__traceback__
        while trace.tb_next is not None:
            trace = trace.tb_next
        report = dict(passed=False, error_type=type(error).__name__,
                      site=trace.tb_frame.f_code.co_name, line=trace.tb_lineno)
    with args.report.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
