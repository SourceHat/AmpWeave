#!/usr/bin/env python3
"""Compare one original image denoiser block without saving activations."""

import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import torch
from diffusers.models.transformers.transformer_qwenimage21 import (
    QwenImage21AttnProcessor,
    QwenImage21Rope,
    QwenImage21Transformer2DModel,
    QwenImage21TransformerBlock,
    _qwenimage21_prefix_segments,
    apply_rotary_emb_qwen,
)
from safetensors import safe_open


def evaluate(binary, model, trace=False, reference_device="cpu", full_reduction=False):
    result = {"passed": False}
    proc = subprocess.run([binary, model, *(['trace'] if trace else [])], capture_output=True,
                          timeout=160, check=False)
    if proc.returncode:
        return dict(result, device_exit=proc.returncode,
                    device_oom=b'OUT_OF_MEMORY' in proc.stderr)
    transformer = model / 'transformer'
    cfg = json.loads((transformer / 'config.json').read_text())
    heads, dim = cfg['num_attention_heads'], cfg['attention_head_dim']
    width = heads * dim
    index = json.loads((transformer / 'diffusion_pytorch_model.safetensors.index.json').read_text())
    prefix = 'transformer_blocks.0.'
    entries = defaultdict(list)
    for key, shard in index['weight_map'].items():
        if key.startswith(prefix):
            entries[shard].append(key)
    state = {}
    for shard, keys in entries.items():
        with safe_open(transformer / shard, framework='pt', device='cpu') as weights:
            for key in keys:
                state[key.removeprefix(prefix)] = weights.get_tensor(key)
    with torch.device('meta'):
        block = QwenImage21TransformerBlock(width, heads, dim, cfg['mlp_ratio'], cfg['eps'])
    block.load_state_dict(state, strict=True, assign=True)
    block.attn.set_processor(QwenImage21AttnProcessor())
    device = torch.device(reference_device)
    if device.type == 'cuda' and full_reduction:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    block.to(device).eval()

    image_mask = torch.tensor([False] * 2 + [True] * 24 + [False] * 3 + [True] * 40)
    shapes = [(1, 4, 4), (1, 2, 4), (1, 4, 10)]
    keep = torch.ones_like(image_mask)
    keep[[26, 28]] = False
    images, target = QwenImage21Transformer2DModel.build_token_metadata(image_mask, shapes)
    rope = QwenImage21Rope(10000, cfg['axes_dims_rope'])(shapes, image_mask, torch.device('cpu'))[keep].to(device)
    target = target[keep].to(device)
    segments = _qwenimage21_prefix_segments(images[keep], int((~target).sum()))

    def make(size, mul, modulus):
        ids = torch.arange(size, dtype=torch.int64)
        return ((ids * mul % modulus - modulus // 2).float() / 512.0).bfloat16().to(device)

    rows = int(keep.sum())
    x = make(rows * width, 127, 1009).view(1, rows, width)
    modulation = make(8 * width, 149, 499).view(2, 4 * width)
    with torch.inference_mode():
        expected = block(x, modulation, rope, target_token_mask=target, segments=segments).float()
    payload = json.loads(proc.stdout)

    def compare(bits, want):
        observed = torch.tensor(bits, dtype=torch.int32).short().view(torch.bfloat16).view_as(want).double()
        want = want.cpu().double()
        delta = observed - want
        at = delta.abs().argmax()
        return dict(rel_rms=(delta.square().sum() / want.square().sum()).sqrt().item(),
                    max_abs=delta.abs().max().item(), expected_rms=want.square().mean().sqrt().item(),
                    observed_rms=observed.square().mean().sqrt().item(),
                    reference_at_max_abs=want.flatten()[at].item(),
                    observed_at_max_abs=observed.flatten()[at].item())

    output = compare(payload['output'] if trace else payload, expected)
    result = dict(output, passed=output['rel_rms'] < 0.005 and output['max_abs'] < 0.125,
                  reference_device=reference_device, full_reduction=full_reduction,
                  tensor_count=len(state), rows=rows, values=expected.numel())
    if trace:
        with torch.inference_mode():
            a, b = modulation.chunk(2, dim=-1)
            norm, gate = block._modulate(block.img_norm1(x), a, target)
            q, k, v = (proj(norm) for proj in (block.attn.to_q, block.attn.to_k, block.attn.to_v))
            qr = apply_rotary_emb_qwen(block.attn.norm_q(q.unflatten(-1, (heads, dim))), rope, use_real=False)
            kr = apply_rotary_emb_qwen(block.attn.norm_k(k.unflatten(-1, (heads, dim))), rope, use_real=False)
            original_ids = images[keep].to(device)
            i = torch.arange(rows, device=device)
            mask = (i[:, None] >= i[None, :]) | ((original_ids[:, None] == original_ids[None, :])
                                                & (original_ids[:, None] >= 0))
            attn = torch.nn.functional.scaled_dot_product_attention(
                qr.transpose(1, 2), kr.transpose(1, 2), v.unflatten(-1, (heads, dim)).transpose(1, 2),
                attn_mask=mask).transpose(1, 2).flatten(2)
            update = block.attn.to_out[0](attn)
            attended = x + gate.tanh() * update
            mlp_norm, _ = block._modulate(block.img_norm2(attended), b, target)
            mlp_gate = block.img_mlp.gate_layer(mlp_norm)
            mlp_up = block.img_mlp.proj(mlp_norm)
            refs = dict(attn_norm=norm, q_linear=q, k_linear=k, v_linear=v,
                        q=qr, k=kr, attention=attn, attn_update=update, attention_residual=attended,
                        mlp_norm=mlp_norm, gate=mlp_gate, up=mlp_up,
                        activated=block.img_mlp.activation_fn(mlp_gate) * mlp_up)
        result['stages'] = {key: compare(payload[key], reference) for key, reference in refs.items()}
    return result


if __name__ == '__main__':
    torch.set_num_threads(2)
    binary, model, receipt = map(Path, sys.argv[1:4])
    try:
        options = sys.argv[4:]
        result = evaluate(binary, model, 'trace' in options, 'cuda' if 'cuda' in options else 'cpu',
                          'full-reduction' in options)
    except Exception as err:
        result = {"passed": False, "error_type": type(err).__name__}
    with receipt.open('x') as file:
        json.dump(result, file, indent=2)
        file.write('\n')
    raise SystemExit(not result['passed'])
