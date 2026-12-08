#!/usr/bin/env python3
"""Compare native generation and editing with Diffusers using identical noise."""
import json
import subprocess
import sys
from collections import deque
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np
import torch
from diffusers import QwenImage21Pipeline
from PIL import Image
from torch.nn.attention import SDPBackend, sdpa_kernel


def reference(width, height, shift, opaque=False):
    y, x = np.indices((height, width))
    alpha = np.full_like(x, 255) if opaque else np.where((x//19+y//23) % 2 == 0, 255, 167)
    rgba = np.stack((3*x+y+shift, x+5*y+2*shift, 2*x+y+3*shift, alpha), axis=-1)
    return Image.fromarray(rgba.astype(np.uint8))


def words(data):
    return torch.tensor(data, dtype=torch.int32).short().view(torch.bfloat16)


def relative_rms(got, expected):
    got, expected = got.double(), expected.double()
    return ((got - expected).norm() / expected.norm().clamp_min(1e-30)).item()


def attribute(pipe, call, actual, prompt, refs, baseline):
    native_prompt = words(actual["conditioning"]).view_as(prompt[0].cpu()).cuda()
    latent = words(actual["diffused"]).reshape_as(baseline)
    native_refs = []
    for observed, expected in zip(actual["reference_latents"], refs, strict=True):
        b, c, t, h, w = expected.shape
        packed = words(observed).view(b, t, h, w, c)
        native_refs.append(packed.permute(0, 4, 1, 2, 3).contiguous().cuda())
    with patch.object(pipe, "encode_prompt", return_value=(native_prompt, *prompt[1:])):
        text_only = call(output_type="latent").images.cpu()
        if refs:
            queue = deque(native_refs)
            with patch.object(pipe, "_encode_vae_image", side_effect=lambda *_: queue.popleft()):
                same_conditioning = call(output_type="latent").images.cpu()
            assert not queue
        else:
            same_conditioning = text_only
    height, width = actual["height"], actual["width"]
    denormalized = pipe._unpack_latents(latent.cuda(), height, width, pipe.vae_scale_factor)
    channel_shape = (1, pipe.vae.config.z_dim, 1, 1, 1)
    mean, std = (torch.tensor(v).reshape(channel_shape).to(denormalized)
                 for v in (pipe.vae.config.latents_mean, pipe.vae.config.latents_std))
    decoded = pipe.vae.decode(denormalized * std + mean, return_dict=False)[0][:, :, 0]
    decoded = torch.from_numpy(pipe.image_processor.postprocess(decoded, output_type="np")[0])
    native_pixels = (words(actual["pixels"]).float().view_as(decoded) + 1) * .5
    return dict(
        encoder_rel_rms=relative_rms(native_prompt.cpu(), prompt[0].cpu()),
        reference_vae_rel_rms=[relative_rms(x.cpu(), y.cpu()) for x, y in zip(native_refs, refs)],
        output_latent_rel_rms=relative_rms(latent, baseline),
        reference_latent_shift_from_text=relative_rms(text_only, baseline),
        reference_latent_shift_from_all_native_conditioning=relative_rms(same_conditioning, baseline),
        denoising_rel_rms_at_identical_conditioning=relative_rms(latent, same_conditioning),
        decoder_rms_8bit_at_identical_latents=255 * pixel_error(native_pixels, decoded),
    )


def pixel_error(a, b):
    return (a.double() - b.double()).square().mean().sqrt().item()


def reference_spread(pipe, call, expected, native_tensor, prompt, refs):
    def pixels(**extra):
        return torch.from_numpy(call(output_type="np", **extra).images[0])

    with sdpa_kernel(SDPBackend.MATH):
        math = pixels()
    uncached = pixels(use_kv_cache=False)
    # Preserve the default encoder and VAE tensors while changing only SDPA
    # inside the denoiser and decoder.
    queue = deque(refs)
    with patch.object(pipe, "encode_prompt", return_value=prompt), \
            patch.object(pipe, "_encode_vae_image", side_effect=lambda *_: queue.popleft()), \
            sdpa_kernel(SDPBackend.MATH):
        same_encoder = pixels()
    assert not queue
    return dict(
        default_vs_math_8bit_rms=255 * pixel_error(expected, math),
        default_vs_uncached_8bit_rms=255 * pixel_error(expected, uncached),
        default_vs_math_fixed_conditioning_8bit_rms=255 * pixel_error(expected, same_encoder),
        native_vs_math_8bit_rms=255 * pixel_error(native_tensor, math),
        native_vs_uncached_8bit_rms=255 * pixel_error(native_tensor, uncached),
    )


def compare(binary, root, flags):
    check_reference_spread = "--reference-spread" in flags
    native = [arg for arg in flags if arg != "--reference-spread"]
    run = subprocess.run([binary, root, *native], capture_output=True, timeout=420)
    if run.returncode:
        sites = [k for k in (
            "Qwen Image joint", "Qwen Image tokenizer", "reference VAE and vision grids",
            "prompt markers", "out of memory", "Qwen Image weights", "cuBLAS",
        ) if k.encode() in run.stderr]
        return dict(passed=False, native_exit=run.returncode, native_sites=sites)
    native = json.loads(run.stdout)
    start = monotonic()
    pipe = QwenImage21Pipeline.from_pretrained(
        root, torch_dtype=torch.bfloat16, local_files_only=True,
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    torch.cuda.synchronize()
    load_s = monotonic() - start
    result = []
    for case in native["cases"]:
        w, h, c = (case[k] for k in ("width", "height", "channels"))
        references = [reference(*shape, opaque=case.get("opaque_references", False))
                      for shape in case["references"]]
        channels = pipe.transformer.config.in_channels
        noise = words(case["noise"]).reshape(1, -1, channels).cuda()
        def call(**extra):
            return pipe(
                prompt=case["prompt"], width=w, height=h,
                image=references or None, latents=noise,
                num_inference_steps=case["steps"],
                output_resolution=case.get("reference_resolution", 288), **extra,
            )

        captured_prompt, captured_refs, captured_last = [], [], []
        def capture(original, destination):
            def collect(*args, **kwargs):
                values = original(*args, **kwargs)
                destination.append(values)
                return values
            return collect

        def last_step(_pipe, step, _time, values):
            if step + 1 == case["steps"]:
                captured_last.append(values["latents"].cpu())
            return values

        torch.cuda.reset_peak_memory_stats()
        start = monotonic()
        with patch.object(pipe, "encode_prompt", capture(pipe.encode_prompt, captured_prompt)), \
                patch.object(pipe, "_encode_vae_image", capture(pipe._encode_vae_image, captured_refs)):
            expected = call(output_type="np", callback_on_step_end=last_step).images[0]
        torch.cuda.synchronize()
        elapsed = monotonic() - start
        got = (words(case["pixels"]).float().reshape(h, w, c) + 1.0) * 0.5
        expected = torch.from_numpy(expected)
        valid = got.shape == expected.shape and bool(got.isfinite().all() and expected.isfinite().all())
        error = pixel_error(got, expected) if valid else None
        centered = (expected.double() - 0.5).square().mean().sqrt().item() if valid else 0
        relative = error / centered if valid and centered else None
        peak = torch.cuda.max_memory_reserved()
        attribution = (attribute(pipe, call, case, captured_prompt[0], captured_refs, captured_last[0])
                       if "conditioning" in case else None)
        spread = None
        if check_reference_spread and valid:
            spread = reference_spread(pipe, call, expected, got, captured_prompt[0], captured_refs)
        result.append(dict(
            passed=bool(valid and case["repeat_exact"] and relative is not None and relative <= 0.01),
            size=[w, h], channels=c, reference_count=len(references), steps=case["steps"],
            finite_and_shape_match=valid, native_repeat_exact=case["repeat_exact"],
            relative_rms=relative, rms_8bit_levels=255 * error if valid else None,
            native_s=case["generation_s"], reference_s=elapsed,
            reference_peak_vram_bytes=peak, attribution=attribution, reference_spread=spread,
        ))
    return dict(passed=all(c["passed"] for c in result), cases=result,
                native_load_s=native["load_s"], reference_load_s=load_s,
                native_weight_residency_bytes=native["weight_residency_bytes"])


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    binary, model, report = map(Path, sys.argv[1:4])
    try:
        with torch.inference_mode():
            result = compare(binary, model, sys.argv[4:])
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
