"""Identify the installed reference SDPA path for real Qwen Image geometries."""

import argparse
import json
import os
from pathlib import Path
import warnings

import torch
from torch.nn.functional import scaled_dot_product_attention
from torch.nn.attention import SDPBackend, sdpa_kernel


def compare(query, key, value, mask, causal, gqa):
    kwargs = dict(attn_mask=mask, is_causal=causal, enable_gqa=gqa)
    selected = SDPBackend(torch._fused_sdp_choice(query, key, value, **kwargs)).name
    baseline = scaled_dot_product_attention(query, key, value, **kwargs)
    methods = {}
    for backend in (SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION,
                    SDPBackend.CUDNN_ATTENTION, SDPBackend.MATH):
        # The math backend materializes the entire score matrix.
        if backend == SDPBackend.MATH and query.shape[-2] * key.shape[-2] > 262144:
            continue
        with warnings.catch_warnings(), sdpa_kernel(backend):
            warnings.simplefilter("ignore")
            try:
                answer = scaled_dot_product_attention(query, key, value, **kwargs)
                want, got = baseline.float(), answer.float()
                methods[backend.name] = {
                    "exact": bool(torch.equal(answer, baseline)),
                    "relative_rms": float((want - got).norm() / want.norm().clamp_min(1e-20)),
                }
            except RuntimeError:
                methods[backend.name] = None
    return {"default_backend": selected, "alternatives": methods}


def main():
    uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    job = os.environ.get("AMPWEAVE_JOB_ID", os.environ.get("MESHIFY_JOB_ID", "")).strip()
    if not (job and uuid.startswith("GPU-") and "," not in uuid):
        raise RuntimeError("expected one managed device")
    g = torch.Generator(device="cuda").manual_seed(3911)
    results = {}
    for name, rows, keys, heads, kv_heads, width, mode in [
        ("vision_window", 2048, 2048, 16, 16, 72, "none"),
        ("vision_full", 4096, 4096, 16, 16, 72, "none"),
        ("text_generation", 36, 36, 32, 8, 128, "causal"),
        ("text_edit", 204, 204, 32, 8, 128, "causal"),
        ("denoiser_text", 36, 36, 32, 32, 128, "triangle"),
        ("denoiser_suffix_text", 32, 8256, 32, 32, 128, "triangle"),
        ("denoiser_1024_generation", 4096, 4132, 32, 32, 128, "none"),
        ("denoiser_1024_edit", 4096, 12356, 32, 32, 128, "none"),
        ("denoiser_1024_edit_mask", 4096, 12356, 32, 32, 128, "padding"),
        ("vae_mid", 1024, 1024, 1, 1, 384, "none"),
    ]:
        def tensor(n, h):
            return torch.randn((1, n, h, width), dtype=torch.bfloat16, device="cuda",
                               generator=g).transpose(1, 2)

        mask = None
        if mode in ("triangle", "padding"):
            q = torch.arange(rows, device="cuda")
            k = torch.arange(keys, device="cuda")
            if mode == "triangle":
                mask = (k[None, :] <= (q[:, None] + keys - rows))[None, None]
            else:
                mask = (k != 3)[None, None, None, :]
        results[name] = compare(tensor(rows, heads), tensor(keys, kv_heads), tensor(keys, kv_heads),
                                mask, mode == "causal", kv_heads != heads)
        results[name].update(rows=rows, keys=keys, heads=heads, kv_heads=kv_heads,
                             width=width, mask=mode)
    return dict(passed=True, torch_version=torch.__version__, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    try:
        with torch.inference_mode():
            result = main()
    except Exception as error:
        loc = error.__traceback__
        while loc.tb_next is not None:
            loc = loc.tb_next
        result = dict(passed=False, error_type=type(error).__name__,
                      site=loc.tb_frame.f_code.co_name, line=loc.tb_lineno)
    with args.report.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    raise SystemExit(not result["passed"])
