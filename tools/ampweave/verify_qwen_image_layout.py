#!/usr/bin/env python3
"""Check AmpWeave's analytic operators against the installed Diffusers release."""

import json
import subprocess
import sys
from pathlib import Path

import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.models.transformers.transformer_qwenimage21 import (
    QwenImage21Rope,
    QwenImage21TemporalTimesteps,
    QwenImage21Transformer2DModel,
)
from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import QwenImage21Pipeline


def check(binary: Path, model: Path):
    vae_path = model / "vae/config.json"
    vae = json.loads(vae_path.read_text())
    scheduler_config = json.loads((model / "scheduler/scheduler_config.json").read_text())
    # Adjacent images must remain separate blocks even when there is no gap in the mask.
    cases = [
        dict(refs=[], target=[4, 6], slots=[False] * 5, valid=[True] * 4 + [False], sigmas=[1.0, 0.9237]),
        dict(refs=[[2, 4]], target=[4, 6], slots=[False, True, True, False], valid=[True] * 4,
             sigmas=[0.5417, 0.4271]),
        dict(refs=[[2, 4], [2, 2]], target=[6, 2], slots=[False, False, True, True, True, False, False],
             valid=[True] * 6 + [False], sigmas=[0.2379, 0.0]),
        dict(refs=[[2, 2], [4, 8]], target=[8, 4], slots=[False, True, False] + [True] * 8 + [False] * 2,
             valid=[True] * 12 + [False], sigmas=[0.75991, 0.345678]),
    ]
    proc = subprocess.run([binary, vae_path], input=json.dumps(cases), text=True, capture_output=True,
                          check=False, timeout=45)
    if proc.returncode != 0:
        raise RuntimeError(f"layout probe exit {proc.returncode}")
    observed = json.loads(proc.stdout)
    rope = QwenImage21Rope(10000, [16, 56, 56])
    time_proj = QwenImage21TemporalTimesteps(256)
    scheduler = FlowMatchEulerDiscreteScheduler.from_config(scheduler_config)
    channels = vae["z_dim"]
    mean = torch.tensor(vae["latents_mean"], dtype=torch.bfloat16).view(1, channels, 1, 1, 1)
    std = torch.tensor(vae["latents_std"], dtype=torch.bfloat16).view(1, channels, 1, 1, 1)

    def bits(tensor):
        return tensor.contiguous().view(torch.int16).reshape(-1).int().bitwise_and(65535).tolist()

    results = []
    for case, row in zip(cases, observed, strict=True):
        h, w = case["target"]
        mask = torch.tensor(case["slots"] + [True] * (h * w // 4))
        repeat = torch.where(mask, 4, 1)
        expanded = mask.repeat_interleave(repeat)
        shapes = [(1, *hw) for hw in [*case["refs"], case["target"]]]
        image_ids, target = QwenImage21Transformer2DModel.build_token_metadata(expanded, shapes)
        keys = torch.ones_like(expanded)
        keys[~expanded] = torch.tensor(case["valid"])[~torch.tensor(case["slots"])]
        vlm_rows = torch.arange(mask.numel()).repeat_interleave(repeat)
        vlm_rows[expanded] = torch.arange(int(expanded.sum()))
        indices = torch.arange(expanded.numel())
        same_image = (image_ids[:, None] == image_ids[None, :]) & (image_ids[:, None] >= 0)
        visible = ((indices[:, None] >= indices[None, :]) | same_image) & keys[None, :]
        end = torch.tensor(row["key_ends"])
        follow = (indices[None, :] < end[:, None]) & torch.tensor(row["key_valid"])[None, :]
        expected_rope = torch.view_as_real(rope(shapes, expanded, torch.device("cpu")))
        actual_rope = torch.tensor(row["rotary"]).reshape_as(expected_rope)
        rope_delta = (expected_rope - actual_rope).abs().max().item()

        count = channels * h * w
        ids = torch.arange(count)
        source = (((ids * 127 % 1009).float() - 501.0) / 181.0).bfloat16().reshape(1, channels, 1, h, w)
        velocity = (((ids * 149 % 499).float() - 247.0) / 127.0).bfloat16().reshape(1, h * w, channels)
        encoded = (source - mean) / std
        packed = QwenImage21Pipeline._pack_latents(encoded, 1, channels, h, w)
        sigma, next_sigma = torch.tensor(case["sigmas"], dtype=torch.float32)
        scheduler._step_index = None
        scheduler.set_begin_index(0)
        scheduler.sigmas = torch.stack([sigma, next_sigma])
        timestep = (sigma * 1000).reshape(1)
        stepped = scheduler.step(velocity, timestep[0], packed, return_dict=False)[0]
        decoded = QwenImage21Pipeline._unpack_latents(stepped, h * 16, w * 16, 16) * std + mean
        actual_time = torch.tensor(row["timestep"])
        expected_time = time_proj(timestep.bfloat16() / 1000)[0]
        time_delta = (actual_time - expected_time).abs().max().item()
        checks = {
            "layout_exact": row["image_ids"] == image_ids.tolist()
            and row["source_rows"] == vlm_rows.tolist()
            and row["key_valid"] == keys.tolist()
            and row["image_tokens"] == int(expanded.sum())
            and row["prefix"] == int((~target).sum())
            and row["end"] == expanded.numel()
            and torch.equal(visible, follow),
            "encoded_exact": row["encoded"] == bits(encoded),
            "pack_exact": row["packed"] == bits(packed),
            "euler_exact": row["stepped"] == bits(stepped),
            "decode_exact": row["decoded"] == bits(decoded),
        }
        results.append(dict(checks, references=len(case["refs"]), joint_tokens=expanded.numel(),
                            rotary_abs_max=rope_delta, time_abs_max=time_delta,
                            passed=all(checks.values()) and rope_delta < 3e-6 and time_delta < 2e-4))
    return {"passed": all(row["passed"] for row in results), "cases": results}


if __name__ == "__main__":
    torch.set_num_threads(2)
    binary, model, receipt = map(Path, sys.argv[1:])
    result = check(binary, model)
    receipt.write_text(json.dumps(result, indent=2) + "\n")
    raise SystemExit(not result["passed"])
