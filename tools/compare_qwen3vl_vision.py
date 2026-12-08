#!/usr/bin/env python3
"""Compare AmpWeave and Transformers on RGBA image preprocessing and vision features."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoProcessor, Qwen3VLConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel


def fixture(width, height, seed):
    y, x = np.indices((height, width))
    rgba = np.stack((13*x+5*y+seed, 7*x+11*y+3*seed, 3*x+19*y+5*seed, x+2*y+7*seed), axis=-1)
    src = Image.fromarray(rgba.astype(np.uint8), mode="RGBA")
    flat = Image.new("RGB", (width, height), "white")
    flat.paste(src, mask=src.getchannel("A"))
    return flat


def load_vision(model):
    config = Qwen3VLConfig.from_pretrained(model, local_files_only=True).vision_config
    config._attn_implementation = "sdpa"
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        network = Qwen3VLVisionModel(config)
    finally:
        torch.set_default_dtype(dtype)
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    buckets = {}
    for name, shard in index.items():
        if name.startswith("model.visual."):
            buckets.setdefault(shard, []).append(name)
    weights = {}
    for shard, keys in buckets.items():
        with safe_open(model / shard, framework="pt", device="cpu") as f:
            weights.update({k.removeprefix("model.visual."): f.get_tensor(k) for k in keys})
    network.load_state_dict(weights, strict=True, assign=True)
    return network.cuda().eval()


def metrics(got, want):
    got = got.double().view_as(want)
    want = want.double()
    err = (want - got).square().sum(-1)
    signal = want.square().sum(-1).clamp_min(1.e-30)
    rms = (err.sum() / signal.sum()).sqrt().item()
    row_rms = (err / signal).sqrt()
    worst = row_rms.max().item()
    return dict(values=got.numel(), exact=int((got == want).sum()),
                relative_rms=rms, worst_row_relative_rms=worst,
                worst_row=int(row_rms.argmax()),
                passed=rms <= .015 and worst <= .030)


def decode_words(observed):
    return torch.tensor(observed, dtype=torch.int32).short().view(torch.bfloat16)


def compare(binary, model, processor_path):
    run = subprocess.run([binary, model, processor_path / "preprocessor_config.json"],
                         capture_output=True, timeout=180)
    if run.returncode:
        markers = ("Qwen3-VL", "LayerNorm", "patch span", "cuBLAS", "CUDA")
        return dict(passed=False, native_exit=run.returncode,
                    sites=[s for s in markers if s.encode() in run.stderr])
    actual = json.loads(run.stdout)
    processor = AutoProcessor.from_pretrained(processor_path, local_files_only=True).image_processor
    vision = load_vision(model)
    result = []
    for case in actual["cases"]:
        inputs = processor(images=[fixture(*img) for img in case["images"]], return_tensors="pt")
        pixels = inputs.pixel_values.bfloat16().contiguous()
        grids = inputs.image_grid_thw.contiguous()
        patch_equal = hashlib.sha256(pixels.view(torch.int16).numpy().tobytes()).hexdigest() == case["patch_digest"]
        source = pixels.cuda()
        trace = {}
        hooks = []
        block = vision.blocks[0]
        if "trace" in case:
            samples = case["trace_rows"]
            def capture(name, value):
                trace[name] = value[samples].cpu()
            for name, module, pre in [
                ("patch", vision.patch_embed, False), ("position", block, True),
                ("norm1", block.norm1, False), ("qkv", block.attn.qkv, False),
                ("attn", block.attn.proj, True), ("attn_proj", block.attn.proj, False),
                ("norm2", block.norm2, False), ("gelu", block.mlp.act_fn, False),
                ("mlp", block.mlp, False),
            ]:
                if pre:
                    hooks.append(module.register_forward_pre_hook(
                        lambda _module, inputs, n=name: capture(n, inputs[0])))
                else:
                    hooks.append(module.register_forward_hook(
                        lambda _module, _inputs, output, n=name: capture(n, output)))
            for layer, module in enumerate(vision.blocks):
                name = f"block{layer}"
                if name in case["trace"]:
                    hooks.append(module.register_forward_hook(
                        lambda _module, _inputs, output, n=name: capture(n, output)))
        try:
            output = vision(source, grids.cuda())
        finally:
            for hook in hooks:
                hook.remove()
        diagnostic = {}
        if trace:
            if "trunk" in case["trace"]:
                trace["trunk"] = output.last_hidden_state[samples].cpu()
            diagnostic["trunk_trace"] = {
                name: metrics(decode_words(values), trace[name]) for name, values in case["trace"].items()
            }
            proj = vision.patch_embed.proj
            weight = proj.weight.flatten(start_dim=1)
            want = trace["patch"]
            diagnostic["patch_bias"] = {
                "linear": metrics(F.linear(source, weight, proj.bias)[samples].cpu(), want),
                "rounded_linear": metrics((F.linear(source, weight) + proj.bias)[samples].cpu(), want),
            }
        with sdpa_kernel(SDPBackend.MATH):
            math = vision(source, grids.cuda())
        expected = [output.pooler_output, *output.deepstack_features]
        math_expected = [math.pooler_output, *math.deepstack_features]
        observed = [decode_words(x) for x in case["values"]]
        features = [metrics(x, y.cpu()) for x, y in zip(observed, expected, strict=True)]
        diagnostic["math_comparison"] = {
            "native": [metrics(x, y.cpu()) for x, y in zip(observed, math_expected, strict=True)],
            "reference": [metrics(x.cpu(), y.cpu()) for x, y in zip(expected, math_expected, strict=True)],
        }
        grid_equal = grids.tolist() == case["grids"]
        passed = (patch_equal and grid_equal and case["repeat_exact"] and case["frames_isolated"]
                  and all(f["passed"] for f in features))
        result.append(dict(passed=passed, grids=case["grids"], patch_equal=patch_equal,
                           grid_equal=grid_equal, repeat_exact=case["repeat_exact"],
                           frames_isolated=case["frames_isolated"], native_s=case["elapsed_s"],
                           features=features, **diagnostic))
    return dict(passed=all(x["passed"] for x in result), load_s=actual["loaded_s"], cases=result)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    binary, model, processor, report = map(Path, sys.argv[1:5])
    try:
        with torch.inference_mode():
            result = compare(binary, model, processor)
    except Exception as error:
        loc = error.__traceback__
        while loc.tb_next is not None:
            loc = loc.tb_next
        result = dict(passed=False, error_type=type(error).__name__,
                      site=loc.tb_frame.f_code.co_name, line=loc.tb_lineno)
    with report.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    raise SystemExit(not result["passed"])
