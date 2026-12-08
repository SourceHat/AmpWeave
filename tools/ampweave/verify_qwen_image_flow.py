#!/usr/bin/env python3
"""Compare native latent trajectories with the original Diffusers scheduler and denoiser."""
import json
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21KVCache
from torch.nn.attention import SDPBackend, sdpa_kernel

from verify_qwen_image_denoiser import load_reference


def make(count, mul, mod, scale):
    i = torch.arange(count, dtype=torch.int64)
    return ((i * mul % mod - mod // 2).float() / scale).bfloat16().cuda()


def floats(words):
    return torch.tensor(words, dtype=torch.int32).short().view(torch.bfloat16).double()


def compare(a, b):
    a, b = a.flatten(), b.flatten()
    rel = ((a - b).square().sum() / b.square().sum()).sqrt().item()
    cosine = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
    return dict(rel_rms=rel, cosine=cosine, max_abs=(a - b).abs().max().item())


def run(binary, model_root, decoder=None):
    child = subprocess.run([binary, model_root], capture_output=True, timeout=540, check=False)
    if child.returncode:
        return dict(passed=False, native_exit=child.returncode, native_oom=b'OUT_OF_MEMORY' in child.stderr)
    native = json.loads(child.stdout)
    model, config, weights, load_s = load_reference(model_root)
    sched_cfg = json.loads((model_root / 'scheduler/scheduler_config.json').read_text())
    sigmas = torch.tensor(native['euler_schedule'], device='cuda', dtype=torch.float32)
    euler = make(8193, 109, 617, 256.)
    velocity = make(8193, 173, 1237, 384.)
    for a, b in zip(sigmas[:-1], sigmas[1:]):
        euler = (euler.float() + (b - a) * velocity).bfloat16()
    euler_exact = torch.equal(euler.cpu().double(), floats(native['euler']))

    fixtures = [
        ([(1, 8, 8)], [False] * 5, [True] * 4 + [False]),
        ([(1, 4, 8), (1, 6, 4), (1, 16, 16)],
         [False] * 2 + [True] * 14 + [False] * 2, [True] * 17 + [False]),
    ]
    cases, endpoints = [], []
    for data, (shapes, slots, valid) in zip(native['cases'], fixtures, strict=True):
        target = shapes[-1][1] * shapes[-1][2]
        image_rows = sum(h * w for _, h, w in shapes)
        assert target == data['target_rows'] and len(shapes) - 1 == data['references']
        channels = config['in_channels']
        text = make(len(slots) * config['context_in_dim'], 127, 1009, 384.).reshape(1, len(slots), -1)
        images = make(image_rows * channels, 149, 499, 256.).reshape(1, image_rows, -1)
        refs = images[:, :-target]
        mask = torch.tensor([slots + [True] * (target // 4)], dtype=torch.bool, device='cuda')
        valid = torch.tensor([valid], dtype=torch.bool, device='cuda')
        steps = data['steps']
        slope = (sched_cfg['max_shift'] - sched_cfg['base_shift']) / (sched_cfg['max_image_seq_len'] - sched_cfg['base_image_seq_len'])
        mu = sched_cfg['base_shift'] + slope * (target - sched_cfg['base_image_seq_len'])
        observed = {x['step']: floats(x['bf16']) for x in data['snapshots']}
        refs_by_attention = {}
        durations = {}
        for backend in ('default', 'math'):
            scheduler = FlowMatchEulerDiscreteScheduler.from_config(sched_cfg)
            scheduler.set_timesteps(steps, device='cuda', sigmas=np.linspace(1, 1 / steps, steps), mu=mu)
            scheduler.set_begin_index(0)
            schedule_abs = (scheduler.sigmas.cpu() - torch.tensor(data['sigmas'])).abs().max().item()
            attn = sdpa_kernel(SDPBackend.MATH) if backend == 'math' else nullcontext()
            latent = images[:, -target:].clone()
            cache = QwenImage21KVCache(config['num_layers'])
            snapshots = {}
            start = monotonic()
            with torch.inference_mode(), attn:
                for i, t in enumerate(scheduler.timesteps):
                    hidden = torch.cat((refs, latent), dim=1)
                    v = model(hidden, text, t.bfloat16().view(1) / 1000, [shapes], mask,
                              encoder_hidden_states_mask=valid, kv_cache=cache,
                              kv_cache_mode='cached' if i else 'extract', return_dict=False)[0][:, -target:]
                    latent = scheduler.step(v, t, latent, return_dict=False)[0]
                    if i + 1 in observed:
                        snapshots[i + 1] = latent.cpu().double()
            durations[backend] = monotonic() - start
            refs_by_attention[backend] = snapshots
        scores = []
        for step, got in observed.items():
            default = refs_by_attention['default'][step]
            math = refs_by_attention['math'][step]
            scores.append(dict(step=step, native_vs_default=compare(got, default),
                               native_vs_math=compare(got, math), default_vs_math=compare(default, math)))
        final = scores[-1]['native_vs_default']
        cases.append(dict(references=data['references'], target_rows=target, steps=steps,
                          schedule_max_abs=schedule_abs, native_s=data['native_s'], reference_s=durations,
                          snapshots=scores, passed=(final['rel_rms'] < 0.01 and final['cosine'] >= 0.9999
                                                   and schedule_abs < 4e-7)))
        if decoder is not None:
            endpoints.append((shapes[-1], observed[steps], refs_by_attention['default'][steps],
                              refs_by_attention['math'][steps]))
    if decoder is not None:
        del model
        torch.cuda.empty_cache()
        attach_decoded_pixels(decoder, model_root, cases, endpoints)
    return dict(passed=euler_exact and all(c['passed'] for c in cases), euler_exact=euler_exact,
                euler_values=8193, native_load_s=native['load_s'], reference_load_s=load_s,
                weights=weights, cases=cases)


def attach_decoded_pixels(decoder, root, cases, endpoints):
    from verify_qwen_image_vae import (
        compare as compare_pixels,
        decode_native,
        load_reference as load_vae,
    )

    config = json.loads((root / 'vae/config.json').read_text())
    mean = torch.tensor(config['latents_mean'], dtype=torch.bfloat16).view(1, -1, 1, 1, 1)
    std = torch.tensor(config['latents_std'], dtype=torch.bfloat16).view_as(mean)

    def unpack(packed, height, width):
        x = packed.reshape(1, 1, height, width, -1).permute(0, 4, 1, 2, 3).bfloat16()
        return x * std + mean

    triplets = [
        [unpack(x, h, w) for x in (native, default, math)]
        for (_, h, w), native, default, math in endpoints
    ]
    native_decoded, timing = decode_native(
        decoder, root, [t[0] for t in triplets], config['scale_factor_spatial'], config['out_channels']
    )
    if native_decoded is None:
        for case in cases:
            case.update(passed=False, decoder=timing)
        return
    reference = load_vae(root)
    with torch.inference_mode():
        for case, source, actual in zip(cases, triplets, native_decoded, strict=True):
            same, default, math = [
                reference.decode(x.cuda(), return_dict=False)[0][0, :, 0].cpu() for x in source
            ]
            case['decoder'] = dict(
                same_latent=compare_pixels(actual, same),
                native_vs_default=compare_pixels(actual, default),
                default_vs_math=compare_pixels(default, math),
            )
            case['passed'] = case['passed'] and all(
                case['decoder'][key]['passed'] for key in ('same_latent', 'native_vs_default')
            )


if __name__ == '__main__':
    torch.set_num_threads(2)
    binary, root, receipt = map(Path, sys.argv[1:4])
    decoder = Path(sys.argv[4]) if len(sys.argv) > 4 else None
    try:
        report = run(binary, root, decoder)
    except Exception as err:
        report = dict(passed=False, error_type=type(err).__name__, reference_oom=isinstance(err, torch.OutOfMemoryError))
    with receipt.open('x') as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write('\n')
    raise SystemExit(not report['passed'])
