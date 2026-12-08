#!/usr/bin/env python3
"""Check BF16 image and latent values with the original Qwen Image VAE."""

import json
import subprocess
import sys
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from diffusers import AutoencoderKLQwenImage21


def decode_native(binary, root, latents, scale, channels):
    return run_native(binary, root, latents, channels, lambda n: n * scale)


def run_native(binary, root, inputs, channels, output_dim, encode=False):
    dims = [str(dim) for x in inputs for dim in x.shape[-2:]]
    # Convert channel-major inputs to packed spatial rows.
    encoded = b"".join(
        x[0, :, 0].permute(1, 2, 0).contiguous().view(torch.int16).numpy().astype("<i2", copy=False).tobytes()
        for x in inputs
    )
    start = monotonic()
    cmd = [binary, root] + (["--encode"] if encode else []) + dims
    proc = subprocess.run(cmd, input=encoded, capture_output=True, timeout=480, check=False)
    if proc.returncode:
        return None, dict(native_exit=proc.returncode, native_oom=b"OUT_OF_MEMORY" in proc.stderr)
    elapsed = monotonic() - start
    view = np.frombuffer(proc.stdout, dtype="<i2")
    images, cursor = [], 0
    for item in inputs:
        height, width = (output_dim(dim) for dim in item.shape[-2:])
        count = height * width * channels
        data = torch.from_numpy(view[cursor:cursor + count].copy()).view(torch.bfloat16)
        images.append(data.reshape(height, width, channels).permute(2, 0, 1))
        cursor += count
    assert cursor == view.size
    return images, dict(native_seconds_with_load_and_transfer=elapsed)


def load_reference(root):
    return AutoencoderKLQwenImage21.from_pretrained(root / "vae", torch_dtype=torch.bfloat16,
                                                   local_files_only=True).to("cuda").eval()


def compare(actual, expected):
    actual, expected = actual.float(), expected.float()
    assert actual.shape == expected.shape
    finite = torch.isfinite(actual).all() & torch.isfinite(expected).all()
    if not finite:
        return {"finite": False, "passed": False}
    difference = actual - expected
    relative = (difference.square().mean() / expected.square().mean().clamp_min(1e-12)).sqrt().item()
    rmse = difference.square().mean().sqrt().item()
    return dict(finite=True, pixel_channels=actual.numel(), rel_rms=relative,
                rmse_8bit=rmse * 127.5, max_abs=difference.abs().max().item(),
                exact_channels=int(torch.eq(actual, expected).sum()), passed=relative < 0.01)


def verify(binary, root, full):
    config = json.loads((root / "vae/config.json").read_text())
    scale, out = config["scale_factor_spatial"], config["out_channels"]
    shapes = [(4, 6), (16, 16)]
    if full:
        shapes.append((128, 128))
    latents = []
    for h, w in shapes:
        x = torch.randn((1, config["z_dim"], 1, h, w), generator=torch.Generator().manual_seed(933))
        latents.append((x * 0.7).bfloat16())
    decoded, timing = decode_native(binary, root, latents, scale, out)
    if decoded is None:
        return dict(passed=False, **timing)
    reference = load_reference(root)
    checks = []
    with torch.inference_mode():
        for latent, native in zip(latents, decoded, strict=True):
            start = monotonic()
            original = reference.decode(latent.cuda(), return_dict=False)[0][0, :, 0].cpu()
            checks.append(dict(
                height=native.shape[1], width=native.shape[2],
                reference_seconds=monotonic() - start, **compare(native, original)
            ))
    return dict(passed=all(x["passed"] for x in checks), checks=checks, **timing)


def verify_encoder(binary, root, full):
    config = json.loads((root / "vae/config.json").read_text())
    channels, scale, z = config["in_channels"], config["scale_factor_spatial"], config["z_dim"]
    shapes = [(64, 96), (256, 256)]
    if full:
        shapes.append((2048, 2048))
    images = []
    for h, w in shapes:
        x = torch.linspace(-1, 1, w)[None, None, None, None, :]
        y = torch.linspace(-1, 1, h)[None, None, None, :, None]
        c = torch.arange(1, channels + 1, dtype=torch.float32)[None, :, None, None, None]
        image = torch.sin((x * 1.2 - y * 2.2) * c) * 0.7 + torch.cos(x * y * c) * 0.3
        images.append(image.bfloat16())
    encoded, timing = run_native(binary, root, [*images, images[0]], z, lambda n: n // scale, encode=True)
    if encoded is None:
        return dict(passed=False, **timing)
    repeat_exact = torch.equal(encoded[0].view(torch.int16), encoded.pop().view(torch.int16))
    reference = load_reference(root)
    mean = torch.tensor(config["latents_mean"], dtype=torch.bfloat16, device="cuda").view(1, -1, 1, 1, 1)
    std = torch.tensor(config["latents_std"], dtype=torch.bfloat16, device="cuda").view_as(mean)
    checks = []
    with torch.inference_mode():
        for image, native in zip(images, encoded, strict=True):
            start = monotonic()
            latent = reference.encode(image.cuda()).latent_dist.mode()
            latent = ((latent - mean) / std)[0, :, 0].cpu()
            scores = compare(native, latent)
            scores.pop("rmse_8bit", None)
            scores["values"] = scores.pop("pixel_channels", native.numel())
            checks.append(dict(height=image.shape[-2], width=image.shape[-1],
                               reference_seconds=monotonic() - start, **scores))
    return dict(passed=repeat_exact and all(x["passed"] for x in checks),
                repeat_exact=repeat_exact, checks=checks, **timing)


if __name__ == "__main__":
    torch.set_num_threads(2)
    binary, root, receipt = map(Path, sys.argv[1:4])
    try:
        fn = verify_encoder if "--encode" in sys.argv[4:] else verify
        report = fn(binary, root, "--full" in sys.argv[4:])
    except Exception as err:
        frames = list(__import__("traceback").walk_tb(err.__traceback__))
        report = dict(passed=False, error_type=type(err).__name__, line=frames[-1][1],
                      site=frames[-1][0].f_code.co_name, reference_oom=isinstance(err, torch.OutOfMemoryError))
    with receipt.open("x") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    raise SystemExit(not report["passed"])
