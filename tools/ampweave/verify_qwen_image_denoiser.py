#!/usr/bin/env python3
"""Full Qwen Image 2.1 denoiser comparison with synthetic conditioning."""
import json
import subprocess
import sys
from pathlib import Path
from time import monotonic

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from diffusers.models.transformers.transformer_qwenimage21 import (
    QwenImage21Rope,
    QwenImage21TemporalTimesteps,
    QwenImage21Transformer2DModel,
)
from safetensors import safe_open


def load_reference(root):
    path = root / "transformer"
    config = json.loads((path / "config.json").read_text())
    weights = json.loads((path / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    with torch.device('meta'):
        model = QwenImage21Transformer2DModel.from_config(config)
    model.pos_embed = QwenImage21Rope(10000, config['axes_dims_rope'])
    model.time_text_embed.time_proj = QwenImage21TemporalTimesteps(256)
    state = {}
    start = monotonic()
    for file in sorted(set(weights.values())):
        with safe_open(path / file, framework="pt", device="cpu") as shard:
            for name in shard.keys():
                state[name] = shard.get_tensor(name).to('cuda')
    model.load_state_dict(state, strict=True, assign=True)
    model.to('cuda').eval()
    return model, config, len(state), monotonic() - start


def compare(binary, root, compare_math=False):
    child = subprocess.run([binary, root], capture_output=True, timeout=360, check=False)
    if child.returncode:
        return {"passed": False, "native_exit": child.returncode,
                "native_oom": b"OUT_OF_MEMORY" in child.stderr}
    observed = json.loads(child.stdout)
    model, config, tensor_count, load_s = load_reference(root)

    def make(count, mul, modulus, scale):
        i = torch.arange(count, dtype=torch.int64)
        return ((i * mul % modulus - modulus // 2).float() / scale).bfloat16().cuda()

    def from_words(data):
        return torch.tensor(data, dtype=torch.int32).short().view(torch.bfloat16).double()

    def cache_stats(joint, cached):
        want, got = from_words(joint), from_words(cached)
        delta = got - want
        rms = (delta.square().sum() / want.square().sum()).sqrt().item()
        return dict(exact=bool((got == want).all()), rel_rms=rms, max_abs=delta.abs().max().item(),
                    passed=rms < 0.0006)

    fixtures = [
        ([(1, 4, 6)], [False] * 5, [True] * 4 + [False]),
        ([(1, 2, 4), (1, 2, 2), (1, 4, 6)],
         [False, False, True, True, True, False, False], [True] * 5 + [False, True]),
    ]
    checks = []
    cache_checks = []
    math_checks = []
    for observed_case, (shapes, slots, valid) in zip(observed['cases'], fixtures, strict=True):
        target = shapes[-1][1] * shapes[-1][2]
        image_rows = sum(height * width for _, height, width in shapes)
        text = make(len(slots) * config['context_in_dim'], 127, 1009, 384.).reshape(
            1, len(slots), config['context_in_dim'])
        images = make(image_rows * config['in_channels'], 149, 499, 256.).reshape(1, image_rows, config['in_channels'])
        mask = torch.tensor([slots + [True] * (target // 4)], dtype=torch.bool, device='cuda')
        valid = torch.tensor([valid], dtype=torch.bool, device='cuda')
        assert observed_case['references'] == len(shapes) - 1 and observed_case['target_rows'] == target
        for observed_step in observed_case['steps']:
            t = observed_step['timestep']
            time = torch.tensor([t], dtype=torch.bfloat16, device='cuda') / 1000
            with torch.inference_mode():
                want = model(images, text, time, [shapes], mask, encoder_hidden_states_mask=valid,
                             return_dict=False)[0][:, -target:].cpu().double()
            got = from_words(observed_step['velocity']).view_as(want)
            delta = got - want
            relative = (delta.square().sum() / want.square().sum()).sqrt().item()
            cosine = torch.nn.functional.cosine_similarity(got.flatten(), want.flatten(), dim=0).item()
            checks.append(dict(references=len(shapes) - 1, timestep=t, target_rows=target,
                               values=got.numel(), rel_rms=relative, max_abs=delta.abs().max().item(),
                               cosine=cosine, passed=relative < 0.01 and cosine >= 0.9999))
            if compare_math:
                with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
                    math = model(images, text, time, [shapes], mask, encoder_hidden_states_mask=valid,
                                 return_dict=False)[0][:, -target:].cpu().double()
                scale = math.square().sum()
                math_checks.append(dict(references=len(shapes) - 1, timestep=t,
                                        native_rel_rms=((got - math).square().sum() / scale).sqrt().item(),
                                        diffusers_rel_rms=((want - math).square().sum() / scale).sqrt().item()))
            if 'cached' in observed_step:
                cache_checks.append(dict(cache_stats(observed_step['velocity'], observed_step['cached']),
                                         references=len(shapes) - 1, timestep=t, target_changed=False))
        if 'changed_cached' in observed_case:
            cache_checks.append(dict(cache_stats(observed_case['changed_joint'], observed_case['changed_cached']),
                                     references=len(shapes) - 1, timestep=475., target_changed=True))
    result = dict(passed=all(row['passed'] for row in checks + cache_checks), native_load_s=observed['load_s'],
                  reference_load_s=load_s, layers=config['num_layers'], weights=tensor_count, steps=checks,
                  cache_checks=cache_checks)
    if compare_math:
        result['math_comparison'] = math_checks
    return result


if __name__ == '__main__':
    torch.set_num_threads(2)
    binary, model, path = map(Path, sys.argv[1:4])
    try:
        result = compare(binary, model, compare_math=sys.argv[4:] == ['math'])
    except Exception as err:
        result = {"passed": False, "error_type": type(err).__name__,
                  "reference_oom": isinstance(err, torch.OutOfMemoryError)}
    with path.open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write('\n')
    raise SystemExit(not result['passed'])
