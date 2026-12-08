#!/usr/bin/env python3
"""Check the original image and video ConvRot projections against Comfy."""
import json
import statistics
import subprocess
import sys
from pathlib import Path

import comfy_kitchen
import torch
from safetensors import safe_open


def error(got, expected):
    return ((got.double() - expected.double()).norm() /
            expected.double().norm().clamp_min(1e-30)).item()


def quantizer_comparison(x, weight, scale, bias, want, native):
    from comfy_kitchen.backends.cuda import quantize_int8_rowwise_convrot64
    from comfy_kitchen.tensor.int8_utils import _build_hadamard

    def project(q, xs):
        # The fixture bounds the absolute integer dot sum below 2^24.
        dots = q.float() @ weight.float().T
        values = (dots * (xs * scale.view(1, -1))).bfloat16()
        if bias is not None:
            values += bias.bfloat16()
        return values.cpu()

    diagnostics = {}
    fused_q, fused_scale = quantize_int8_rowwise_convrot64(x, 256)
    diagnostics["cuda_fused"] = project(fused_q, fused_scale)
    h = _build_hadamard(256, x.device)
    rotated = (x.reshape(-1, 256).float() @ h).reshape(x.shape)
    for dtype in (torch.float32, torch.bfloat16):
        values = rotated.to(dtype)
        scales = (values.abs().amax(-1, keepdim=True).float() / 127).clamp(min=1e-30)
        codes = (values / scales.to(dtype)).round().clamp(-127, 127).to(torch.int8)
        diagnostics[str(dtype)] = project(codes, scales)
    return {name: dict(vs_comfy=error(out, want), vs_native=error(out, native))
            for name, out in diagnostics.items()}


def fixture(rows, width):
    i = torch.arange(rows * width, dtype=torch.int64)
    x = (((i * 199 + (i // 59) * 41) % 509) - 254).float().view(rows, width) / 256
    if rows > 2:
        x[-1].zero_()
    return x.to(device="cuda", dtype=torch.bfloat16)


def compare(binary, file):
    prefix = "blocks.0.attn.qkv_proj"
    run = subprocess.run([binary, file, prefix], capture_output=True, timeout=120)
    if run.returncode:
        return dict(passed=False, exit=run.returncode,
                    sites=[s for s in ("ConvRot tag", "ConvRot scale", "ConvRot linear", "CUDA")
                           if s.encode() in run.stderr])
    native = json.loads(run.stdout)
    cases = []
    with safe_open(file, framework="pt", device="cuda") as source:
        weight = source.get_tensor(prefix + ".weight")
        scale = source.get_tensor(prefix + ".weight_scale")
        bias = source.get_tensor(prefix + ".bias") if prefix + ".bias" in source.keys() else None
        for case in native["cases"]:
            rows = case["rows"]
            x = fixture(rows, weight.shape[1])

            def forward():
                return comfy_kitchen.int8_linear(x, weight, scale, bias=bias, convrot=True,
                                                convrot_groupsize=256, out_dtype=torch.bfloat16)

            expected = forward().cpu()
            samples = []
            for _ in range(7):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                forward()
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end))
            got = torch.tensor(case["bf16"], dtype=torch.int32).short().view(torch.bfloat16)
            got = got.view(expected.shape)
            relative = error(got, expected)
            finite = bool(got.isfinite().all() and expected.isfinite().all())
            probe = quantizer_comparison(x, weight, scale, bias, expected, got) if rows <= 19 else None
            cases.append(dict(
                passed=finite and case["repeat_exact"] and relative <= 0.0025,
                rows=rows, values=got.numel(), exact=int((got == expected).sum()),
                repeat_exact=case["repeat_exact"], relative_rms=relative,
                native_median_ms=statistics.median(case["samples_ms"]),
                reference_median_ms=statistics.median(samples), quantizer_probe=probe,
            ))
    return dict(passed=all(c["passed"] for c in cases), cases=cases, load_s=native["load_s"])


if __name__ == "__main__":
    binary, image, video, report_path = map(Path, sys.argv[1:5])
    result = {}
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode():
        for name, source in (("image", image), ("video", video)):
            try:
                result[name] = compare(binary, source)
            except Exception as error:
                loc = error.__traceback__
                while loc.tb_next is not None:
                    loc = loc.tb_next
                result[name] = dict(passed=False, error=type(error).__name__,
                                    site=loc.tb_frame.f_code.co_name, line=loc.tb_lineno)
    result["passed"] = all(c["passed"] for c in result.values())
    with report_path.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    raise SystemExit(not result["passed"])
