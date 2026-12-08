#!/usr/bin/env python3
"""Find the BF16 rounding points used by the Qwen Image reference convolution."""

import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from torch.nn.functional import conv2d


def verify(root):
    tensors = [
        "encoder.conv_in", "encoder.down_blocks.0.resnets.0.conv1",
        "encoder.down_blocks.2.resnets.0.conv_shortcut", "decoder.conv_out",
    ]
    archive = root / "vae/diffusion_pytorch_model.safetensors"
    torch.backends.cudnn.allow_tf32 = False
    g = torch.Generator("cuda").manual_seed(201)
    rows = []
    with safe_open(archive, framework="pt", device="cpu") as f, torch.inference_mode():
        for i, name in enumerate(tensors):
            weight = f.get_tensor(f"{name}.weight").to("cuda", torch.bfloat16)
            bias = f.get_tensor(f"{name}.bias").to("cuda", torch.bfloat16)
            x = torch.randn((1, weight.shape[1], 32, 48), device="cuda", generator=g).bfloat16()
            pad = weight.shape[-1] // 2
            expected = conv2d(x, weight, bias, padding=pad)
            split = conv2d(x, weight, padding=pad) + bias[None, :, None, None]
            single = conv2d(x.float(), weight.float(), bias.float(), padding=pad).bfloat16()
            rows.append(dict(
                layer=i, values=expected.numel(),
                separate_bias_exact=int((expected == split).sum()),
                float_bias_exact=int((expected == single).sum()),
            ))
    return dict(checks=rows)


if __name__ == "__main__":
    torch.set_num_threads(2)
    root, receipt = map(Path, sys.argv[1:])
    try:
        report = verify(root)
    except Exception as error:
        report = dict(error_type=type(error).__name__)
    with receipt.open("x") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    raise SystemExit("error_type" in report)
